#!/usr/bin/env python3
"""Packs a trellis-coded model (trellis.py, trellis_mix.py) into a compact one the engine can run.

    export_trellis.py <compact model> <out> --codes <bundle>

Matrices without trellis codes are copied from the compact model.

A tr2_g64 or tr3_g64 matrix [N, K] is stored as
  codes  per 64 weights: uint32[4] with the low 2 bits (weight j of 16 at bit 2j); at 3 bits, uint32[2] more with the third
         (weight j of quarter q in word q/2, at bit 8*(j/4) + j%4 + 4*(q%2))
  scales int8[N * K/64]     log2 of the scale, in eighths
  book   float16[256]       the value for each 8-bit window (own bits lowest, then those of the rows above)
"""
import argparse, json, shutil
from pathlib import Path

import numpy as np

PAGE = 16384


def pack(c, bits):  # [N, K] of 0..2^bits - 1
    q = c.reshape(-1, 4, 16).astype(np.uint32)
    j = np.arange(16, dtype=np.uint32)
    words = np.bitwise_or.reduce((q & 3) << (2 * j), axis=2)
    if bits == 3:
        hi = np.bitwise_or.reduce((q >> 2) << (8 * (j // 4) + j % 4), axis=2)
        words = np.concatenate([words, hi[:, 0::2] | (hi[:, 1::2] << 4)], axis=1)
    return words.astype(np.uint32)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("base", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--codes", type=Path, required=True)
    a = a.parse_args()
    man = json.loads((a.base / "compact.json").read_text())
    raw = np.memmap(a.base / "weights.compact.bin", dtype=np.uint8, mode="r")
    buf, out, packed = bytearray(), {}, 0

    def put(b):
        buf.extend(b"\0" * (-len(buf) % 256))  # 256: a constant buffer's offset
        off = len(buf)
        buf.extend(b)
        return off

    def trellis(name):
        z = np.load(a.codes / "codes" / f"{name}.npz")
        w, bits = z["windows"].T, int(z["bits"])
        N, K = w.shape
        c = (w & ((1 << bits) - 1)).astype(np.uint8)
        above = np.zeros_like(w)  # the windows must really be made of the rows above
        for i in range(-(-8 // bits)):
            above[i:] |= (c[:N - i] << (bits * i)).astype(w.dtype)
        assert int(z["window"]) == 8 and np.array_equal(above, w), name
        parts = [pack(c, bits).tobytes(), z["scales"].astype(np.int8).tobytes(), z["book"].astype(np.float16).tobytes()]
        offs = [put(p) for p in parts]
        return dict(zip(("offset", "scales_offset", "book_offset"), offs), shape=[N, K], dtype=f"tr{bits}_g64", h32=True), sum(map(len, parts))

    names = {p.name[:-4] for p in (a.codes / "codes").iterdir()}
    tensors = dict(man["tensors"])
    if "dec.0.cross.kv.w" in names:  # one matrix per layer instead of the merged one
        tensors.pop("dec.cross.kv.all.w")
        tensors.update({n: None for n in names if n.endswith("cross.kv.w")})
    for name, e in sorted(tensors.items()):
        if name in names:
            t, size = trellis(name)
            packed += size
        elif "scales_offset" in e:
            N, K = e["shape"]
            groups = N * K // (32 if e["dtype"].endswith("g32") else 64)
            size = {"q4_g32": (16, 4), "nf4_g64": (32, 2), "nf3_g64": (24, 2), "q3bp_g64": (24, 4)}[e["dtype"]]
            t = dict(e, offset=put(raw[e["offset"]: e["offset"] + groups * size[0]].tobytes()),
                     scales_offset=put(raw[e["scales_offset"]: e["scales_offset"] + groups * size[1]].tobytes()))
        else:
            n = int(np.prod(e["shape"])) * (2 if e["dtype"] == "f16" else 4)
            t = dict(e, offset=put(raw[e["offset"]: e["offset"] + n].tobytes()))
        out[name] = t
    buf.extend(b"\0" * (-len(buf) % PAGE))
    a.out.mkdir(parents=True, exist_ok=True)
    for f in ("vocab.json", "alignment.json"):
        shutil.copyfile(a.base / f, a.out / f)
    (a.out / "weights.compact.bin").write_bytes(buf)
    (a.out / "compact.json").write_text(json.dumps(dict(man, tensors=out), indent=2))
    print(f"{len(buf) / 1e6:.1f} MB, of which {packed / 1e6:.1f} MB in {len(names)} trellis-coded matrices")


if __name__ == "__main__":
    main()
