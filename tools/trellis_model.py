#!/usr/bin/env python3
"""Nano in PyTorch over whole transcripts at once, with gradients: what trellis_decoder_stats.py and trellis_mix.py run."""
import os, sys
from pathlib import Path

import soundfile
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as R

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")  # don't let the allocator's cache push the Mac into swap
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")
DEV = "mps"


class Encoder:
    def __init__(self, W):
        self.c = W.config["encoder"]
        self.fixed = {n: t.to(DEV, torch.float16 if t.dim() == 2 and t.shape[1] > 9 else torch.float32)
                      for n, t in W.t.items() if n.startswith(("enc.", "sub."))}

    def lin(self, x, n):
        y = x @ self.fixed[n].float().T
        b = n[:-1] + "b"
        return y + self.fixed[b] if b in self.fixed else y

    @torch.no_grad()
    def subsample(self, feats):  # [T, 128] -> [T / 8, D]
        feats = feats[None]
        x = F.silu(F.conv2d(feats[:, None], self.fixed["sub.conv0.w"].reshape(256, 1, 3, 3), self.fixed["sub.conv0.b"], stride=2, padding=1))
        for k in "12":
            x = F.conv2d(x, self.fixed[f"sub.dw{k}.w"].reshape(256, 1, 3, 3), self.fixed[f"sub.dw{k}.b"], stride=2, padding=1, groups=256)
            x = F.silu(F.conv2d(x, self.fixed[f"sub.pw{k}.w"].float().reshape(256, 256, 1, 1), self.fixed[f"sub.pw{k}.b"]))
        T = x.shape[2]
        return x[0].permute(1, 2, 0).reshape(T, -1) @ self.fixed["sub.out.w"].float().T + self.fixed["sub.out.b"]

    def __call__(self, x, mask):  # subsampled clips padded to [B, T, D]; mask [B, T] is true on real frames
        c, eps = self.c, self.c["eps"]
        D, H = c["dim"], c["heads"]
        B, T = mask.shape
        hd, amask, cmask = D // H, mask[:, None, None], mask[..., None]
        with torch.no_grad():
            f = torch.arange(T, device=DEV)[:, None] / (c["rope_theta"] ** (torch.arange(0, hd, 2, device=DEV).float() / hd))[None]
            cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
        rope = lambda t: t * cos + torch.cat([-t[..., hd // 2:], t[..., : hd // 2]], -1) * sin
        for i in range(c["layers"]):
            o = f"enc.{i}."
            norm = lambda name: R.rms(x, self.fixed[o + name], eps)

            def ff(y, m):
                a, u = self.lin(y, o + m + ".gu.w").chunk(2, -1)
                return 0.5 * self.lin(F.silu(a) * u, o + m + ".down.w")

            x = x + ff(norm("norm_feed_forward1"), "ff1")
            q, k, v = (t.reshape(B, T, H, hd).transpose(1, 2) for t in self.lin(norm("norm_self_att"), o + "attn.qkv.w").chunk(3, -1))
            q, k = rope(R.rms(q, self.fixed[o + "attn.qn"], eps)), rope(R.rms(k, self.fixed[o + "attn.kn"], eps))
            a = torch.softmax((q @ k.transpose(-1, -2) / hd**0.5).masked_fill(~amask, -1e9), -1) @ v
            x = x + self.lin(a.transpose(1, 2).reshape(B, T, D), o + "attn.o.w")
            y = F.glu(self.lin(norm("norm_conv"), o + "conv.pw1.w"), -1) * cmask
            y = F.conv1d(y.transpose(1, 2), self.fixed[o + "conv.dw.w"][:, None], self.fixed[o + "conv.dw.b"], padding=4, groups=D).transpose(1, 2)
            x = x + self.lin(F.silu(y), o + "conv.pw2.w")
            x = x + ff(norm("norm_feed_forward2"), "ff2")
        return R.rms(x, self.fixed["enc.out_norm"], eps)


def batch(rows, W, encoder, tok):
    eos, prompts = W.config["eos"], W.config["prompts"]
    xs, ts, starts = [], [], []
    for r in rows:
        prompt = (prompts[r.get("lang") or "en"] if "en" in prompts else prompts)["clean"]  # older exports: English only
        audio, _ = soundfile.read(r["wav"], dtype="float32")
        xs.append(encoder.subsample(R.mel(W, audio).to(DEV)))
        starts.append(len(prompt) - 1)
        ts.append(prompt + tok.encode(r["hyp"], add_special_tokens=False).ids + [eos])
    T, n = -(-max(map(len, xs)) // 16) * 16, -(-max(map(len, ts)) // 16) * 16
    x = torch.stack([F.pad(t, (0, 0, 0, T - len(t))) for t in xs])
    mask = torch.tensor([[j < len(t) for j in range(T)] for t in xs], device=DEV)
    tokens = torch.tensor([t + [eos] * (n - len(t)) for t in ts], device=DEV)
    asks = torch.tensor([[s <= j < len(t) - 1 for j in range(n)] for s, t in zip(starts, ts)], device=DEV)
    return x, mask, tokens, asks


class Decoder:
    """The full decoder over whole transcripts at once: logits for every next token."""

    mul = None  # stands in for every matrix multiply: mul(x, name)

    def __init__(self, W):
        self.c = W.config["decoder"]
        self.t = {n: t.to(DEV, torch.float16 if t.dim() == 2 else torch.float32) for n, t in W.t.items() if n.startswith("dec.")}

    def __call__(self, enc, mask, tokens):
        c, eps = self.c, self.c["eps"]
        H, KV, hd = c["heads"], c["kv_heads"], c["head_dim"]
        (B, S), n = mask.shape, tokens.shape[1]
        def w(name):
            return self.t[name].float()

        def lin(x, name):
            return self.mul(x, name) if self.mul else x @ w(name).T
        split = lambda t, heads: t.reshape(B, -1, heads, hd).transpose(1, 2)
        f = torch.arange(n, device=DEV)[:, None] / (c["rope_theta"] ** (torch.arange(0, hd, 2, device=DEV).float() / hd))[None]
        cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
        rope = lambda t: t * cos + torch.cat([-t[..., hd // 2:], t[..., : hd // 2]], -1) * sin
        later = torch.ones(n, n, device=DEV, dtype=torch.bool).triu(1)
        x = self.t["dec.embed"][tokens].float()
        for i in range(c["layers"]):
            o = f"dec.{i}."
            q, k, v = lin(R.rms(x, w(o + "input_layernorm"), eps), o + "self.qkv.w").split([H * hd, KV * hd, KV * hd], -1)
            q, k, v = rope(R.rms(split(q, H), w(o + "self.qn"), eps)), rope(R.rms(split(k, KV), w(o + "self.kn"), eps)), split(v, KV)
            k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
            a = torch.softmax((q @ k.transpose(-1, -2) / hd**0.5).masked_fill(later, -1e9), -1) @ v
            x = x + lin(a.transpose(1, 2).reshape(B, n, H * hd), o + "self.o.w")
            q = R.rms(split(lin(R.rms(x, w(o + "post_attention_layernorm"), eps), o + "cross.q.w"), H), w(o + "cross.qn"), eps)
            k, v = (split(t, H) for t in lin(enc, o + "cross.kv.w").chunk(2, -1))
            k = R.rms(k, w(o + "cross.kn"), eps)
            a = torch.softmax((q @ k.transpose(-1, -2) / hd**0.5).masked_fill(~mask[:, None, None], -1e9), -1) @ v
            x = x + lin(a.transpose(1, 2).reshape(B, n, H * hd), o + "cross.o.w")
            g, u = lin(R.rms(x, w(o + "final_layernorm"), eps), o + "mlp.gu.w").chunk(2, -1)
            x = x + lin(F.silu(g) * u, o + "mlp.down.w")
        return lin(R.rms(x, w("dec.norm"), eps), "dec.embed")
