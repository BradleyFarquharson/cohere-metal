#!/usr/bin/env python3
"""Decides which matrices deserve 3 bits instead of 2, by how much each upgrade should help the model's next-word choices.

The all-2-bit model is run on speech next to the full one. For every matrix, the slope of the difference (KL) along the
step from its 2-bit to its 3-bit version says how much that step would help; the best ones per byte get it.

    trellis_mix.py <2-bit bundle> <3-bit bundle> --train clips.jsonl --tokenizer tokenizer.json --mb 4,8,16 --out <prefix>
"""
import argparse, json, os, random, subprocess, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as R
from trellis_model import DEV, Decoder, Encoder, batch

score = {}


class Probe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, step, name):
        ctx.save_for_backward(x, W, step)  # as attributes they'd never be freed
        ctx.name = name
        return x @ W.float().T

    @staticmethod
    def backward(ctx, gy):
        x, W, step = ctx.saved_tensors
        W = W.float()
        G = gy.reshape(-1, gy.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        score[ctx.name] = score.get(ctx.name, 0) - (G * step.float()).sum()
        return gy @ W, None, None, None


class ProbeEncoder(Encoder):
    def lin(self, x, n):
        y = Probe.apply(x, self.fixed[n], self.step[n], n) if n in self.step else x @ self.fixed[n].float().T
        b = n[:-1] + "b"
        return y + self.fixed[b] if b in self.fixed else y


def main():
    a = argparse.ArgumentParser()
    a.add_argument("two", type=Path); a.add_argument("three", type=Path)
    a.add_argument("--train", required=True); a.add_argument("--tokenizer", required=True)
    a.add_argument("--mb", default="4,8,16"); a.add_argument("--out", required=True); a.add_argument("--clips", type=int, default=240)
    a = a.parse_args()
    from tokenizers import Tokenizer
    W, W2, W3 = R.Weights(R.DIR), R.Weights(a.two), R.Weights(a.three)
    prompt = W.config["prompts"]; prompt = prompt.get("en", prompt)["clean"]
    packed = [p.name[:-4] for p in (a.two / "codes").iterdir() if (a.three / "codes" / p.name).exists()]
    teacher, decoder, student, sdec = Encoder(W), Decoder(W), ProbeEncoder(W2), Decoder(W2)
    student.step = {n: (W3[n] - W2[n]).half().to(DEV) for n in packed}
    sdec.mul = lambda x, n: Probe.apply(x, sdec.t[n], student.step[n], n) if n in student.step else x @ sdec.t[n].float().T
    env = (W, teacher, Tokenizer.from_file(a.tokenizer), prompt, W.config["eos"])
    size = {n: W2[n].numel() / 8e6 for n in packed}  # one more bit each
    rows = [r for r in map(json.loads, open(a.train)) if 1.5 < r["dur"] <= 22 and r.get("hyp")]
    rows = sorted(random.Random(2).sample(rows, min(a.clips, len(rows))), key=lambda r: r["dur"])
    del W2, W3
    total = count = 0
    groups = [[]]
    for r in rows:  # about 40 s of speech at a time: the gradients need memory
        if groups[-1] and r["dur"] * (len(groups[-1]) + 1) > 40:
            groups.append([])
        groups[-1].append(r)
    for g in groups:
        x, mask, tokens, asks = batch(g, *env)
        with torch.no_grad():
            lt = torch.log_softmax(decoder(teacher(x, mask), mask, tokens)[asks], -1)
        ls = torch.log_softmax(sdec(student(x.requires_grad_(), mask), mask, tokens)[asks], -1)
        kl = (lt.exp() * (lt - ls)).sum()
        kl.backward()
        total += float(kl.detach()); count += len(lt)
    s = {n: float(v) / count for n, v in score.items()}
    order = sorted(s, key=lambda n: -s[n] / size[n])
    print(f"KL now {total / count:.4f}; upgrading everything ({sum(size.values()):.1f} MB) promises {sum(s.values()):.4f}")
    for n in order[:12]:
        print(f"  {n:22s} {1e4 * s[n]:.2f}e-4 for {size[n]:.2f} MB")
    kinds = {}
    for n in s:
        k = n.split(".", 2)[2] if n.count(".") > 1 else n
        kinds.setdefault(k, [0, 0]); kinds[k][0] += s[n]; kinds[k][1] += size[n]
    print("  by kind, 1e-5 per MB:", {k: round(1e5 * v / m, 1) for k, (v, m) in sorted(kinds.items(), key=lambda t: -t[1][0] / t[1][1])})
    meta = json.loads((a.two / "index.json").read_text())["tensors"]
    raw3 = np.memmap(a.three / "weights.bin", dtype=np.uint8, mode="r")
    for mb in map(float, a.mb.split(",")):
        out, left, picked = Path(f"{a.out}{mb:g}"), mb, []
        for n in order:
            if size[n] <= left and s[n] > 0:
                left -= size[n]; picked.append(n)
        (out / "codes").mkdir(parents=True, exist_ok=True)
        for f in ("index.json", "vocab.json", "alignment.json"):
            (out / f).unlink(missing_ok=True); (out / f).symlink_to((a.two / f).resolve())
        subprocess.run(["cp", "-c", str(a.two / "weights.bin"), str(out / "weights.bin")], check=True)
        mm = np.memmap(out / "weights.bin", dtype=np.uint8, mode="r+")
        for p in (a.two / "codes").iterdir():
            n = p.name[:-4]
            src = a.three if n in picked else a.two
            (out / "codes" / p.name).unlink(missing_ok=True); os.link(src / "codes" / p.name, out / "codes" / p.name)
            if n in picked:
                o, b = meta[n]["offset"], 2 * int(np.prod(meta[n]["shape"]))
                mm[o:o + b] = raw3[o:o + b]
        mm.flush()
        print(f"+{mb - left:.1f} MB: {len(picked)} matrices at 3 bits, promises {sum(s[n] for n in picked):.4f} -> {out}")


if __name__ == "__main__":
    main()
