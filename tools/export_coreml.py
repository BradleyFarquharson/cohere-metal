"""Exports the encoder for the Neural Engine as one Core ML model, encoder.mlpackage, and compiles it to the
encoder.mlmodelc the engine loads (both in ~/.cache/cohere-metal/nano, or $COHERE_METAL_DIR).

    export_coreml.py [--fp16] [B...]         every bucket, or only the ones listed; --fp16 keeps fp16 weights
    export_coreml.py --check <16 kHz wav>    the clip's output vs the fp32 reference encoder, on the Neural Engine

Needs tools/requirements-coreml.txt (coremltools 9.0 on top of requirements.txt) and Xcode, for xcrun coremlcompiler.
The full export takes about 17 minutes on an M5 Pro and leaves encoder.mlpackage (366 MB) and encoder.mlmodelc
(367 MB); only the .mlmodelc is read at runtime. It needs about 2 GB of free disk while it runs.

Reads the weights export.py wrote. The model is one multifunction package: a function "b<B>" for each padded mel
length B in BUCKETS, all sharing one copy of the weights, stored as INT8 per output channel. Each function takes the
Metal engine's raw log-mel frames padded to B and does everything from the normalisation to the encoder's output
norm. Padding is masked at every stage, so the real frames come out as if the clip had been run at its own length.

Inputs:  mel   float32 [B, 128]  log-mel frames; rows past the clip's length must be zero
         stats float32 [128, 2]  per-bin (mean, 1 / (std + eps)) over the clip's frames, from mel_stats
         lens  float32 [4]       the clip's length at each stage: T, T1, T2, T3
Output:  enc   float16 [B / 8, 768]; rows past T3 are padding

Layout for the Neural Engine: activations are (1, C, 1, T), channels first and time last, every linear a 1x1 conv and
attention split per head (Apple's ml-ane-transformers layout). The feed-forward 0.5 and the attention scale are folded
into the neighbouring weights; the norm weights are not, since folding them in costs INT8 accuracy (cosine on a 10 s
clip 0.99923, against 0.99987 unfolded and 0.99993 for fp16 weights). The residual stream is carried RS times larger:
the Neural Engine flushes fp16 subnormals inside a matmul, and the convs that write into the residual stream have
small weights.
"""

from __future__ import annotations

import shutil
import subprocess
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import reference as R  # noqa: E402

F = torch.nn.functional

# Padded mel lengths (frames, 100 a second). The Neural Engine works on the encoder's time axis in chunks of 64
# frames, which is 512 mel frames, so these waste nothing; the last covers the engine's 35 s limit (3,501 frames).
BUCKETS = list(range(512, 3585, 512))
# The residual stream's scale (see the docstring). Every norm is scale-free, so only the convs writing into it change.
RS = 8.0


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS-normalise over channels (dim 1), without weight. Activations reach ~850 x RS and squares would overflow
    fp16, so each column is divided by its largest magnitude first."""
    y = x / (x.abs().amax(1, keepdim=True) + 1e-4)
    return y * torch.rsqrt(y.pow(2).mean(1, keepdim=True) + eps)


class Encoder(torch.nn.Module):
    def __init__(self, W: R.Weights, B: int) -> None:
        """The encoder for padded mel length B, every size a constant."""
        super().__init__()
        self.W, self.c = W, W.config["encoder"]
        c = self.c
        D, H, N = c["dim"], c["heads"], c["ffn"]
        hd = D // H
        self.hd = hd
        self.pos = [torch.arange(B >> s, dtype=torch.float32) for s in range(4)]  # frame indices per stage
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        f = self.pos[3][:, None] * inv[None]
        cs = torch.cat([f, f], -1).T[None, :, None, :]  # [1, hd, 1, T]
        self.cos, self.sin = cs.cos().contiguous(), cs.sin().contiguous()

        def conv(w: torch.Tensor) -> torch.Tensor:
            return w[:, :, None, None].contiguous()

        p: dict[str, torch.Tensor] = {}
        for i in range(c["layers"]):
            o = f"enc.{i}."
            for n in ("1", "2"):
                p[o + f"ff{n}.norm"] = W[o + f"norm_feed_forward{n}"][None, :, None, None]
                gu, b = W[o + f"ff{n}.gu.w"], W[o + f"ff{n}.gu.b"]
                p[o + f"ff{n}.gate.w"], p[o + f"ff{n}.gate.b"] = conv(gu[:N]), b[:N]
                p[o + f"ff{n}.up.w"], p[o + f"ff{n}.up.b"] = conv(gu[N:]), b[N:]
                p[o + f"ff{n}.down.w"] = conv(W[o + f"ff{n}.down.w"] * (0.5 * RS))
                p[o + f"ff{n}.down.b"] = W[o + f"ff{n}.down.b"] * (0.5 * RS)
            p[o + "attn.norm"] = W[o + "norm_self_att"][None, :, None, None]
            p[o + "qkv.w"] = conv(W[o + "attn.qkv.w"])
            p[o + "qn"] = (W[o + "attn.qn"] / hd**0.5)[None, :, None, None]  # attention scale folded into q's norm
            p[o + "kn"] = W[o + "attn.kn"][None, :, None, None]
            p[o + "o.w"], p[o + "o.b"] = conv(W[o + "attn.o.w"] * RS), W[o + "attn.o.b"] * RS
            p[o + "conv.norm"] = W[o + "norm_conv"][None, :, None, None]
            p[o + "pw1.w"], p[o + "pw1.b"] = conv(W[o + "conv.pw1.w"]), W[o + "conv.pw1.b"]
            p[o + "dw.w"], p[o + "dw.b"] = W[o + "conv.dw.w"][:, None, None, :].contiguous(), W[o + "conv.dw.b"]  # [D, 1, 1, 9]
            p[o + "pw2.w"], p[o + "pw2.b"] = conv(W[o + "conv.pw2.w"] * RS), W[o + "conv.pw2.b"] * RS
        p["out_norm"] = W["enc.out_norm"][None, :, None, None]
        # the subsampler works on (C, freq, time), so its 3x3 kernels are transposed
        p["c0.w"] = W["sub.conv0.w"].reshape(256, 1, 3, 3).transpose(2, 3).contiguous()
        for k in ("1", "2"):
            p[f"dw{k}.w"] = W[f"sub.dw{k}.w"].reshape(256, 1, 3, 3).transpose(2, 3).contiguous()
            p[f"pw{k}.w"] = W[f"sub.pw{k}.w"].reshape(256, 256, 1, 1)
        # sub.out's columns are indexed freq * 256 + channel: as a conv over (256 channels, 16 freq, time), [768, 256, 16, 1]
        p["out.w"] = W["sub.out.w"].reshape(768, 16, 256).permute(0, 2, 1)[..., None].contiguous() * RS
        p["out.b"] = W["sub.out.b"] * RS
        self.p = p

    def mask(self, stage: int, lens: torch.Tensor) -> torch.Tensor:
        """1 for the clip's frames at this stage, 0 for padding; [T at that stage]."""
        return (self.pos[stage] < lens[stage]).float()

    def forward(self, mel: torch.Tensor, stats: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        W, p, c = self.W, self.p, self.c
        D, H, eps = c["dim"], c["heads"], c["eps"]
        hd, h2 = self.hd, self.hd // 2
        x = (mel - stats[:, 0]) * stats[:, 1] * self.mask(0, lens)[:, None]  # [B, 128]
        x = F.silu(F.conv2d(x.T[None, None], p["c0.w"], W["sub.conv0.b"], stride=2, padding=1))  # [1, 256, 64, T1]
        x = x * self.mask(1, lens)[None, None, None, :]
        for k, stage in (("1", 2), ("2", 3)):
            x = F.conv2d(x, p[f"dw{k}.w"], W[f"sub.dw{k}.b"], stride=2, padding=1, groups=256)
            x = F.silu(F.conv2d(x, p[f"pw{k}.w"], W[f"sub.pw{k}.b"]))
            x = x * self.mask(stage, lens)[None, None, None, :]
        x = F.conv2d(x, p["out.w"], p["out.b"])  # [1, 768, 1, T3]
        m3 = self.mask(3, lens)
        keep = m3[None, None, None, :]
        bias = ((1.0 - m3) * -1e4)[None, :, None, None]  # [1, Tk, 1, 1]: padded keys get no attention
        cos, sin = self.cos, self.sin

        def rope(t: torch.Tensor) -> torch.Tensor:  # [1, hd, 1, T]
            return t * cos + torch.cat([-t[:, h2:], t[:, :h2]], 1) * sin

        def ff(x: torch.Tensor, o: str) -> torch.Tensor:
            n = rms(x, eps) * p[o + ".norm"]
            g = F.silu(F.conv2d(n, p[o + ".gate.w"], p[o + ".gate.b"])) * F.conv2d(n, p[o + ".up.w"], p[o + ".up.b"])
            return F.conv2d(g, p[o + ".down.w"], p[o + ".down.b"])

        for i in range(c["layers"]):
            o = f"enc.{i}."
            x = x + ff(x, o + "ff1")
            h = F.conv2d(rms(x, eps) * p[o + "attn.norm"], p[o + "qkv.w"])  # [1, 3D, 1, T]
            heads = []
            for j in range(H):
                q = rope(rms(h[:, j * hd:(j + 1) * hd], eps) * p[o + "qn"])
                k = rope(rms(h[:, D + j * hd:D + (j + 1) * hd], eps) * p[o + "kn"])
                v = h[:, 2 * D + j * hd:2 * D + (j + 1) * hd]
                a = torch.softmax(torch.einsum("bchq,bchk->bkhq", q, k) + bias, 1)  # [1, Tk, 1, Tq]
                heads.append(torch.einsum("bkhq,bchk->bchq", a, v))
            x = x + F.conv2d(torch.cat(heads, 1), p[o + "o.w"], p[o + "o.b"])
            h = F.conv2d(rms(x, eps) * p[o + "conv.norm"], p[o + "pw1.w"], p[o + "pw1.b"])
            g = h[:, :D] * torch.sigmoid(h[:, D:]) * keep  # the depthwise conv must see zeros past the clip
            g = F.conv2d(g, p[o + "dw.w"], p[o + "dw.b"], padding=(0, 4), groups=D)
            x = x + F.conv2d(F.silu(g), p[o + "pw2.w"], p[o + "pw2.b"])
            x = x + ff(x, o + "ff2")
        return (rms(x, eps) * p["out_norm"])[0, :, 0].T  # [T3, D]


def stage_lens(T: int) -> list[int]:
    out = [T]
    for _ in range(3):
        out.append((out[-1] - 1) // 2 + 1)
    return out


def raw_mel(W: R.Weights, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Metal engine's mel buffer (log-mel, not normalised) and stats, computed the reference's way."""
    c = W.config["mel"]
    x = torch.from_numpy(audio.astype(np.float32))
    x = torch.cat([x[:1], x[1:] - c["preemphasis"] * x[:-1]])
    st = torch.stft(x, c["n_fft"], hop_length=c["hop"], win_length=c["win"], window=W["mel.window"], return_complex=True, pad_mode="constant")
    m = torch.log(W["mel.filters"] @ (st.real**2 + st.imag**2) + c["log_guard"])
    n = len(audio) // c["hop"]
    m = m[:, :n].T
    mean = m.mean(0)
    inv = 1.0 / (torch.sqrt(((m - mean) ** 2).sum(0) / (n - 1)) + c["norm_eps"])
    return m.numpy(), torch.stack([mean, inv], -1).numpy()


def convert(W: R.Weights, B: int, int8: bool):
    """One bucket as a Core ML program; weights INT8 per output channel unless `int8` is false."""
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    ex = (torch.randn(B, 128), torch.randn(128, 2), torch.tensor(stage_lens(B - 20), dtype=torch.float32))
    ml = ct.convert(
        torch.jit.trace(Encoder(W, B).eval(), ex),
        inputs=[
            ct.TensorType(name="mel", shape=(B, 128), dtype=np.float32),
            ct.TensorType(name="stats", shape=(128, 2), dtype=np.float32),
            ct.TensorType(name="lens", shape=(4,), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="enc", dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,  # nothing is compiled here
    )
    if int8:
        cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2048)
        ml = cto.linear_quantize_weights(ml, cto.OptimizationConfig(global_config=cfg))
    return ml


def build(folder: Path, buckets: list[int], int8: bool) -> None:
    """Converts one bucket at a time and merges it into the package at once, so at most three copies of the weights
    are on disk. Then compiles the package to encoder.mlmodelc."""
    import coremltools as ct

    dst, work = folder / "encoder.mlpackage", folder / "encoder.work"
    shutil.rmtree(dst, ignore_errors=True)
    # coremltools leaves a temporary package (up to 0.7 GB) per model it makes until the process ends: keep them in a
    # folder that goes after each bucket
    tempfile.tempdir = str(work)
    W = R.Weights(folder)
    for n, B in enumerate(buckets):
        t0 = time.time()
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        one, merged = work / "one.mlpackage", work / "merged.mlpackage"
        convert(W, B, int8).save(str(one))
        d = ct.utils.MultiFunctionDescriptor()
        for b in buckets[:n]:
            d.add_function(str(dst), src_function_name=f"b{b}", target_function_name=f"b{b}")
        d.add_function(str(one), src_function_name="main", target_function_name=f"b{B}")
        d.default_function_name = f"b{buckets[0]}"
        ct.utils.save_multifunction(d, str(merged))
        shutil.rmtree(dst, ignore_errors=True)
        merged.rename(dst)
        shutil.rmtree(work)
        print(f"b{B}: {time.time() - t0:.0f} s", flush=True)
    compiled = folder / "encoder.mlmodelc"
    shutil.rmtree(compiled, ignore_errors=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(dst), str(folder)], check=True, stdout=subprocess.DEVNULL)
    size = sum(f.stat().st_size for f in compiled.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {dst} and {compiled.name} ({size:.0f} MB)", flush=True)


def check(folder: Path, wav: str) -> None:
    import coremltools as ct

    W = R.Weights(folder)
    audio = R.read_wav(wav)
    mel, stats = raw_mel(W, audio)
    T = mel.shape[0]
    lens = stage_lens(T)
    B = next(b for b in BUCKETS if b >= T)
    padded = np.zeros((B, 128), np.float32)
    padded[:T] = mel
    ref = R.encoder(W, R.mel(W, audio)).numpy()
    m = ct.models.CompiledMLModel(str(folder / "encoder.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=f"b{B}")
    y = m.predict({"mel": padded, "stats": stats, "lens": np.array(lens, np.float32)})["enc"].astype(np.float32)[: lens[3]]
    cos = (y * ref).sum() / (np.linalg.norm(y) * np.linalg.norm(ref))
    print(f"T={T} function b{B}: max diff {np.abs(y - ref).max():.4f}, mean {np.abs(y - ref).mean():.5f}, cosine {cos:.6f}")


def main() -> int:
    torch.set_grad_enabled(False)
    if json.loads((R.DIR / "index.json").read_text())["config"]["encoder"]["dim"] != 768:
        raise SystemExit("the Neural Engine encoder supports Cohere Transcribe 2.0 Nano only")
    args = sys.argv[1:]
    if "--check" in args:
        check(R.DIR, args[args.index("--check") + 1])
    else:
        build(R.DIR, [int(a) for a in args if a.isdigit()] or BUCKETS, int8="--fp16" not in args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
