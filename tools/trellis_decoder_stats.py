#!/usr/bin/env python3
"""How the decoder's inputs look on real speech (H = X'X / n for each matrix), for trellis.py --decoder.

    trellis_decoder_stats.py <out_dir> --train clips.jsonl --tokenizer tokenizer.json

A clips file has {"wav", "dur", "hyp"} per line, with the full model's own text as hyp.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as R
from trellis_model import Decoder, Encoder, batch


@torch.no_grad()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path); a.add_argument("--train", required=True); a.add_argument("--tokenizer", required=True)
    a = a.parse_args()
    from tokenizers import Tokenizer
    W = R.Weights(R.DIR)
    prompt = W.config["prompts"]; prompt = prompt.get("en", prompt)["clean"]
    enc, dec = Encoder(W), Decoder(W)
    env = (W, enc, Tokenizer.from_file(a.tokenizer), prompt, W.config["eos"])
    rows = [r for r in map(json.loads, open(a.train)) if 1.5 < r["dur"] <= 22 and r.get("hyp")]
    rows = sorted(rows, key=lambda r: r["dur"])
    H, n = {}, {}
    for i in range(0, len(rows), 8):
        x, mask, tokens, asks = batch(rows[i:i + 8], *env)
        used = torch.arange(tokens.shape[1], device=x.device)[None] <= (asks * torch.arange(tokens.shape[1], device=x.device)).amax(1, keepdim=True)

        def tap(x, name):
            v = x[mask if name.endswith("cross.kv.w") else asks if name == "dec.embed" else used]
            H[name] = H.get(name, 0) + v.T @ v
            n[name] = n.get(name, 0) + len(v)
            return x @ dec.t[name].float().T

        dec.mul = tap
        dec(enc(x, mask), mask, tokens)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, h in H.items():
        (h / n[name]).cpu().numpy().astype(np.float32).tofile(a.out / f"H_{name}.f32")
    print(f"{len(H)} matrices, {n['dec.embed']} next-word choices, {n['dec.0.cross.kv.w']} encoder frames")


if __name__ == "__main__":
    main()
