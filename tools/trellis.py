#!/usr/bin/env python3
"""Trellis-coded GPTQ (see trellis.c): 2 or 3 bits a weight. Also writes the result as fp16, so the standard engine can score it.

    trellis.py <hessian_dir> <out_dir> [--bits 2] [--decoder] [--window 8] [--group 64] [--threads 8] [--only substr] [--damp 0.01]
"""
import argparse, ctypes, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gptq_quantize import INDEX, SRC_DIR, load_f16, load_H, rot_H_H32, rot_W_H32, unrot_W_H32, write_f16

HERE = Path(__file__).resolve().parent
F32 = ctypes.POINTER(ctypes.c_float)
STEP = 8.0  # scale codes per doubling


def library():
    so = Path(tempfile.gettempdir()) / f"libtrellis-{int((HERE / 'trellis.c').stat().st_mtime)}.dylib"
    if not so.exists():
        part = so.with_name(f"{os.getpid()}-{so.name}")  # moved into place whole, in case two runs start together
        subprocess.run(["clang", "-O3", "-mcpu=native", "-ffast-math", "-shared", "-fPIC", "-DACCELERATE_NEW_LAPACK",
                        "-framework", "Accelerate", str(HERE / "trellis.c"), "-o", str(part)], check=True)
        os.replace(part, so)
    lib = ctypes.CDLL(str(so))
    lib.trellis_fit.restype = ctypes.c_double
    return lib


LIB = library()
ptr = lambda a: a.ctypes.data_as(F32)


def codebook(k: int, L: int) -> np.ndarray:
    """2^L values fitted to unit Gaussian weights, the shape Walsh-Hadamard rotation gives them. Cached."""
    f = Path(tempfile.gettempdir()) / f"trellis-codebook-{k}-{L}.npy"
    if f.exists():
        return np.load(f)
    from statistics import NormalDist
    v = np.random.default_rng(0).permutation(np.vectorize(NormalDist().inv_cdf)((np.arange(1 << L) + 0.5) / (1 << L))).astype(np.float32)
    x = np.random.default_rng(1).standard_normal(1 << 20 if L <= 12 else 1 << 21).astype(np.float32)
    LIB.trellis_fit(ptr(x), len(x), k, L, ptr(v), 25)
    part = f.with_name(f"{os.getpid()}-{f.name}")
    np.save(part, v)
    os.replace(part, f)
    return v


def inverse_factor(H: np.ndarray, damp: float) -> np.ndarray:
    H = H.astype(np.float64)
    d = np.diag(H).copy()
    H[np.diag_indices_from(H)] += damp * d.mean()
    return np.linalg.cholesky(np.linalg.inv(H)).T.astype(np.float32).copy()


def quantize(W: np.ndarray, H: np.ndarray, k=2, L=12, g=64, damp=0.01, gain=1.0):
    """Returns the quantized W (unrotated), scale codes [N, K/g], windows [K, N], and the output SNR in dB."""
    N, K = W.shape
    Wr, Hr = np.ascontiguousarray(rot_W_H32(W.astype(np.float32))), rot_H_H32(H.astype(np.float64))
    U = np.ascontiguousarray(inverse_factor(Hr, damp))
    Q = Wr.copy()
    sc, st = np.zeros((N, K // g), np.int8), np.zeros((K, N), np.uint16)
    v = codebook(k, L)
    LIB.trellis_gptq(ptr(Q), N, K, ptr(U), k, L, ptr(v), g, ctypes.c_float(STEP), ctypes.c_float(gain),
                     sc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
    e = (Wr - Q).astype(np.float64)
    w = Wr.astype(np.float64)
    snr = 10 * np.log10(np.sum((w @ Hr) * w) / np.sum((e @ Hr) * e))
    return unrot_W_H32(Q), sc, st, snr


def matrix_names(part):
    return [n for n, e in sorted(INDEX["tensors"].items())
            if n.startswith(part) and e["dtype"] == "f16" and len(e["shape"]) == 2]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("hessians", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--bits", type=int, default=2); a.add_argument("--window", type=int, default=8)
    a.add_argument("--group", type=int, default=64); a.add_argument("--threads", type=int, default=8)
    a.add_argument("--damp", type=float, default=0.01); a.add_argument("--only", default="")
    a.add_argument("--decoder", action="store_true", help="the decoder's matrices, added to an existing <out_dir>")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in ("index.json", "vocab.json", "alignment.json"):
        (a.out / f).unlink(missing_ok=True); (a.out / f).symlink_to(SRC_DIR / f)
    if not (a.decoder and (a.out / "weights.bin").exists()):
        subprocess.run(["cp", "-c", str(SRC_DIR / "weights.bin"), str(a.out / "weights.bin")], check=True)
    mm = np.memmap(a.out / "weights.bin", dtype=np.uint8, mode="r+")
    (a.out / "codes").mkdir(exist_ok=True)
    codebook(a.bits, a.window)
    t0, snrs, bits, count = time.time(), {}, 0, 0

    def one(name):
        W = load_f16(mm, name)
        Q, sc, st, snr = quantize(W, load_H(a.hessians, name, W.shape[1]), a.bits, a.window, a.group, a.damp)
        np.savez(a.out / "codes" / f"{name}.npz", scales=sc, windows=st.astype(np.uint8 if a.window <= 8 else np.uint16),
                 bits=a.bits, window=a.window, group=a.group, book=codebook(a.bits, a.window))
        write_f16(mm, name, Q)
        return name, snr, W.size

    names = [n for n in matrix_names("dec." if a.decoder else "enc.") if a.only in n]
    with ThreadPoolExecutor(a.threads) as ex:
        for name, snr, n in ex.map(one, names):
            snrs[name] = snr; bits += n * (a.bits + 8 / a.group); count += n
    mm.flush()
    (a.out / "snr.json").write_text(json.dumps(snrs))
    print(f"{len(names)} matrices, {bits / 8e6:.1f} MB ({bits / count:.3f} bits each), SNR mean {np.mean(list(snrs.values())):.2f} dB, "
          f"min {min(snrs.values()):.2f}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
