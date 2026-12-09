"""Plain fp32 PyTorch forward pass over the exported weights: the spec the Metal engine is checked against.

    reference.py check [--model-dir LOCAL_SOURCE] <wav>...   same tokens as Cohere's code? (dither off on both sides)
    reference.py dump <wav> <out.npz>    intermediate tensors, to compare with the Metal engine stage by stage
    reference.py stats <manifest>        largest activation per stage over a manifest (fp16 headroom)

Reads COHERE_METAL_DIR (default ~/.cache/cohere-metal/nano, from export.py). Prints token ids and numbers only, never text.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DIR = Path(os.environ.get("COHERE_METAL_DIR", Path.home() / ".cache/cohere-metal/nano"))


class Weights:
    """Every tensor of a bundle as fp32, whatever export.py stored it as: fp32, fp16, or one of the two quantized
    types, which are turned back into the values the engine multiplies by (so a compact bundle reads like any other)."""

    def __init__(self, folder: Path = DIR) -> None:
        meta = json.loads((folder / "index.json").read_text())
        self.config = meta["config"]
        raw = np.memmap(folder / "weights.bin", dtype=np.uint8, mode="r")
        entries = meta["tensors"]

        def read(name: str, dtype: type, shape: list[int]) -> np.ndarray:
            return np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=entries[name]["offset"]).reshape(shape)

        self.t: dict[str, torch.Tensor] = {}
        for name, e in entries.items():
            shape, kind = e["shape"], e["dtype"]
            if kind == "i8":  # int8 [rows, K], and an fp32 scale per row in <name>.s (export.quantize_i8)
                arr = read(name, np.int8, shape).astype(np.float32) * read(name + ".s", np.float32, [shape[0], 1])
            elif kind == "q4":  # 4 bits each in groups of 32, and an fp16 (scale, offset) per group (export.quantize_q4)
                rows, k = shape
                packed = read(name, np.uint8, [rows, k // 32, 16])  # a byte holds elements i (low half) and i + 16
                q = np.concatenate([packed & 15, packed >> 4], axis=-1).astype(np.float32)
                sm = read(name + ".s", np.float16, [rows, k // 32, 2]).astype(np.float32)
                arr = (q * sm[..., :1] + sm[..., 1:]).reshape(rows, k)
            elif kind in ("f16", "f32"):
                arr = read(name, np.float16 if kind == "f16" else np.float32, shape).astype(np.float32)
            else:
                raise ValueError(f"{name} has unknown type {kind}")
            self.t[name] = torch.from_numpy(arr)

    def __getitem__(self, k: str) -> torch.Tensor:
        return self.t[k]


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def mel(W: Weights, audio: np.ndarray) -> torch.Tensor:
    c = W.config["mel"]
    x = torch.from_numpy(audio.astype(np.float32))
    x = torch.cat([x[:1], x[1:] - c["preemphasis"] * x[:-1]])
    stft = torch.stft(x, c["n_fft"], hop_length=c["hop"], win_length=c["win"], window=W["mel.window"],
                      return_complex=True, pad_mode="constant")
    power = stft.real**2 + stft.imag**2  # [257, frames]
    m = torch.log(W["mel.filters"] @ power + c["log_guard"])  # [128, frames]
    n = (len(audio) + c["n_fft"] // 2 * 2 - c["n_fft"]) // c["hop"]
    m = m[:, :n].T  # [n, 128]  (the extractor's mask keeps the first n frames)
    mean = m.mean(0, keepdim=True)
    std = torch.sqrt(((m - mean) ** 2).sum(0, keepdim=True) / (n - 1))
    return (m - mean) / (std + c["norm_eps"])


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    f = pos[:, None].float() * inv[None]
    cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def encoder(W: Weights, feats: torch.Tensor, record: dict | None = None) -> torch.Tensor:
    c = W.config["encoder"]
    D, H, eps = c["dim"], c["heads"], c["eps"]
    hd = D // H
    x = feats[None, None]  # [1,1,T,128]
    x = F.silu(F.conv2d(x, W["sub.conv0.w"].reshape(256, 1, 3, 3), W["sub.conv0.b"], stride=2, padding=1))
    for k in ("1", "2"):
        x = F.conv2d(x, W[f"sub.dw{k}.w"].reshape(256, 1, 3, 3), W[f"sub.dw{k}.b"], stride=2, padding=1, groups=256)
        x = F.silu(F.conv2d(x, W[f"sub.pw{k}.w"].reshape(256, 256, 1, 1), W[f"sub.pw{k}.b"]))
    T = x.shape[2]
    x = x[0].permute(1, 2, 0).reshape(T, -1)  # [T, 16*256], channel-last like the engine (export reorders sub.out.w)
    x = x @ W["sub.out.w"].T + W["sub.out.b"]
    if record is not None:
        record["sub"] = x.clone()
    pos = torch.arange(T)
    for i in range(c["layers"]):
        o = f"enc.{i}."
        for ff in ("ff1",):
            h = rms(x, W[o + "norm_feed_forward1"], eps) @ W[o + "ff1.gu.w"].T + W[o + "ff1.gu.b"]
            g, u = h.chunk(2, -1)
            x = x + 0.5 * ((F.silu(g) * u) @ W[o + "ff1.down.w"].T + W[o + "ff1.down.b"])
        h = rms(x, W[o + "norm_self_att"], eps) @ W[o + "attn.qkv.w"].T
        q, k, v = (t.reshape(T, H, hd).transpose(0, 1) for t in h.chunk(3, -1))
        q = rope(rms(q, W[o + "attn.qn"], eps), pos, c["rope_theta"])
        k = rope(rms(k, W[o + "attn.kn"], eps), pos, c["rope_theta"])
        a = torch.softmax(q @ k.transpose(1, 2) / hd**0.5, -1) @ v
        x = x + a.transpose(0, 1).reshape(T, D) @ W[o + "attn.o.w"].T + W[o + "attn.o.b"]
        h = rms(x, W[o + "norm_conv"], eps) @ W[o + "conv.pw1.w"].T + W[o + "conv.pw1.b"]
        g = h[:, :D] * torch.sigmoid(h[:, D:])  # GLU over channels
        g = F.conv1d(g.T[None], W[o + "conv.dw.w"][:, None, :], W[o + "conv.dw.b"], padding=4, groups=D)[0].T
        x = x + F.silu(g) @ W[o + "conv.pw2.w"].T + W[o + "conv.pw2.b"]
        h = rms(x, W[o + "norm_feed_forward2"], eps) @ W[o + "ff2.gu.w"].T + W[o + "ff2.gu.b"]
        g, u = h.chunk(2, -1)
        x = x + 0.5 * ((F.silu(g) * u) @ W[o + "ff2.down.w"].T + W[o + "ff2.down.b"])
        if record is not None:
            record[f"enc{i}"] = x.clone()
    return rms(x, W["enc.out_norm"], eps)


def decode(W: Weights, enc: torch.Tensor, prompt: list[int], record: dict | None = None) -> list[int]:
    c = W.config["decoder"]
    D, H, KV, hd, eps = c["dim"], c["heads"], c["kv_heads"], c["head_dim"], c["eps"]
    L, S = c["layers"], enc.shape[0]
    cross = []
    for i in range(L):
        kv = enc @ W[f"dec.{i}.cross.kv.w"].T
        k, v = (t.reshape(S, H, hd).transpose(0, 1) for t in kv.chunk(2, -1))
        cross.append((rms(k, W[f"dec.{i}.cross.kn"], eps), v))
    cache_k = [torch.zeros(KV, 0, hd) for _ in range(L)]
    cache_v = [torch.zeros(KV, 0, hd) for _ in range(L)]
    tokens = list(prompt)
    step_in = torch.tensor(prompt)
    pos0 = 0
    while True:
        n = len(step_in)
        x = W["dec.embed"][step_in]
        pos = torch.arange(pos0, pos0 + n)
        for i in range(L):
            o = f"dec.{i}."
            h = rms(x, W[o + "input_layernorm"], eps) @ W[o + "self.qkv.w"].T
            q, k, v = h.split([H * hd, KV * hd, KV * hd], -1)
            q = rope(rms(q.reshape(n, H, hd).transpose(0, 1), W[o + "self.qn"], eps), pos, c["rope_theta"])
            k = rope(rms(k.reshape(n, KV, hd).transpose(0, 1), W[o + "self.kn"], eps), pos, c["rope_theta"])
            v = v.reshape(n, KV, hd).transpose(0, 1)
            cache_k[i] = torch.cat([cache_k[i], k], 1)
            cache_v[i] = torch.cat([cache_v[i], v], 1)
            kk = cache_k[i].repeat_interleave(H // KV, 0)
            vv = cache_v[i].repeat_interleave(H // KV, 0)
            s = q @ kk.transpose(1, 2) / hd**0.5
            total = kk.shape[1]
            mask = torch.arange(total)[None, :] > (torch.arange(n)[:, None] + pos0)
            s = s.masked_fill(mask[None], float("-inf"))
            a = torch.softmax(s, -1) @ vv
            x = x + a.transpose(0, 1).reshape(n, H * hd) @ W[o + "self.o.w"].T
            q = rms((rms(x, W[o + "post_attention_layernorm"], eps) @ W[o + "cross.q.w"].T).reshape(n, H, hd).transpose(0, 1),
                    W[o + "cross.qn"], eps)
            ck, cv = cross[i]
            a = torch.softmax(q @ ck.transpose(1, 2) / hd**0.5, -1) @ cv
            x = x + a.transpose(0, 1).reshape(n, H * hd) @ W[o + "cross.o.w"].T
            h = rms(x, W[o + "final_layernorm"], eps) @ W[o + "mlp.gu.w"].T
            g, u = h.chunk(2, -1)
            x = x + (F.silu(g) * u) @ W[o + "mlp.down.w"].T
        # the output head: its own matrix when the bundle stores one (untied or quantized), else the embedding
        logits = rms(x[-1:], W["dec.norm"], eps) @ W.t.get("dec.head.w", W["dec.embed"]).T
        if record is not None and "logits0" not in record:
            record["logits0"] = logits[0].clone()
        nxt = int(logits[0].argmax())
        tokens.append(nxt)
        if nxt == W.config["eos"] or len(tokens) >= W.config["max_length"]:
            return tokens
        pos0 += n
        step_in = torch.tensor([nxt])


def transcribe_ids(W: Weights, audio: np.ndarray, mode: str = "clean", record: dict | None = None) -> list[int]:
    feats = mel(W, audio)
    if record is not None:
        record["mel"] = feats.clone()
    enc = encoder(W, feats, record)
    if record is not None:
        record["enc"] = enc.clone()
    prompts = W.config["prompts"]
    return decode(W, enc, prompts.get("en", prompts)[mode], record)


def main() -> int:
    cmd, *rest = sys.argv[1:]
    if cmd == "check":
        parser = argparse.ArgumentParser(prog="reference.py check")
        parser.add_argument("--model-dir", type=Path, help="original local checkpoint (required if the export has no Hub commit)")
        parser.add_argument("wavs", nargs="+")
        args = parser.parse_args(rest)
        if args.model_dir is not None and not args.model_dir.is_dir():
            parser.error("--model-dir must be a local checkpoint directory")
    W = Weights()
    torch.set_grad_enabled(False)
    if cmd == "check":
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        source = args.model_dir or W.config.get("source_repo", W.config["model"])
        revision = None if args.model_dir else W.config.get("revision")
        if args.model_dir is None and (not source or not re.fullmatch(r"[0-9a-f]{40}", revision or "")):
            parser.error("this bundle has no pinned Hub source; pass --model-dir with the original checkpoint")
        processor = AutoProcessor.from_pretrained(source, revision=revision)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(source, revision=revision, dtype=torch.float32).eval()
        processor.feature_extractor.dither = 0.0
        same = 0
        for path in args.wavs:
            audio = read_wav(path)
            ours = transcribe_ids(W, audio)
            inputs = processor.apply_transcription_request(audio, language="en", transcript_mode="clean")
            theirs = model.generate(**inputs, max_length=W.config["max_length"], do_sample=False)[0].tolist()
            # HF output starts with the prompt too; compare the generated part
            match = ours == theirs
            same += match
            print(f"{Path(path).name}: {'same' if match else 'DIFFERENT'} ({len(ours)} vs {len(theirs)} tokens)")
        print(f"{same}/{len(args.wavs)} identical")
        return int(same != len(args.wavs))
    elif cmd == "dump":
        rec: dict = {}
        ids = transcribe_ids(W, read_wav(rest[0]), "clean", rec)
        np.savez(rest[1], ids=np.array(ids), **{k: v.numpy() for k, v in rec.items()})
        print(f"dumped {len(rec)} tensors, {len(ids)} tokens")
    elif cmd == "stats":
        peaks: dict[str, float] = {}
        for line in Path(rest[0]).read_text().splitlines()[: int(rest[1]) if len(rest) > 1 else None]:
            rec = {}
            transcribe_ids(W, read_wav(json.loads(line)["wav"]), "clean", rec)
            for k, v in rec.items():
                peaks[k] = max(peaks.get(k, 0.0), float(v.abs().max()))
        print(json.dumps(peaks, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
