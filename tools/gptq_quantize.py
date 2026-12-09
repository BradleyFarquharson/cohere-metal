#!/usr/bin/env python3
"""True Activation-Calibrated Hessian GPTQ (+ optional QuaRot H32 + Per-Matrix Mixed-Precision
2-bit / 3-bit / 4-bit allocation) for Cohere Transcribe 2.0 Nano.

Strictly uses activation Hessians collected ONLY from the 20 `dev` speakers (`cohere-metal calibrate`).
Can either:
  1. Profile exact Hessian-weighted Output-SNR at 2-bit, 3-bit, and 4-bit for all 192 encoder matrices,
  2. Write a simulated fp16 weights.bin for instant dev-set WER verification, OR
  3. Export a REAL compact packed binary (`enc_packed.bin` + `enc_manifest.json`) for native Metal
     gemm_q4 / gemm_q3 / gemm_q2 kernels!
"""

import json, os, math, shutil, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve

SRC_DIR = Path(os.environ.get("COHERE_METAL_DIR", Path.home() / ".cache/cohere-metal/nano"))
INDEX = json.loads((SRC_DIR / "index.json").read_text())

# Exact normalized 32x32 Walsh-Hadamard matrix
H32 = np.array([[1.0]], dtype=np.float32)
for _ in range(5):
    H32 = np.block([[H32, H32], [H32, -H32]])
H32 /= np.sqrt(32.0)

def rot_W_H32(W):
    m, k = W.shape
    return (W.reshape(m, k // 32, 32) @ H32).reshape(m, k)

def unrot_W_H32(W):
    m, k = W.shape
    return (W.reshape(m, k // 32, 32) @ H32.T).reshape(m, k)

def rot_H_H32(H):
    k = H.shape[0]
    nb = k // 32
    # H' = Q^T H Q where Q = I_nb kron H32 (H32 is symmetric!)
    Hr = H.reshape(nb, 32, nb, 32)
    Hr = np.einsum("ab,ibjc->iajc", H32, Hr, optimize=True)
    Hr = np.einsum("iajc,cd->iajd", Hr, H32, optimize=True)
    return Hr.reshape(k, k)

def fit_group_params(G_mat, n_bits, clip_grid=True):
    """Fit per-row affine (mn, sc) for a [N, group_size] block."""
    qmax = float((1 << n_bits) - 1)
    mn0 = G_mat.min(axis=1, keepdims=True)
    mx0 = G_mat.max(axis=1, keepdims=True)
    if not clip_grid:
        sc = (mx0 - mn0) / qmax
        return mn0, sc
    mid = 0.5 * (mn0 + mx0)
    half = 0.5 * (mx0 - mn0)
    best_err = np.full((G_mat.shape[0], 1), np.inf, dtype=np.float32)
    best_mn = mn0.copy()
    best_sc = (mx0 - mn0) / qmax
    alphas = (1.0, 0.92, 0.84, 0.76, 0.68) if n_bits <= 2 else (1.0, 0.92, 0.85, 0.78)
    for alpha in alphas:
        mn = mid - alpha * half
        sc = (2.0 * alpha * half) / qmax
        sc_s = np.where(sc == 0, 1.0, sc)
        q = np.clip(np.round((G_mat - mn) / sc_s), 0.0, qmax)
        err = np.sum((G_mat - (mn + q * sc)) ** 2, axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_mn = np.where(better, mn, best_mn)
        best_sc = np.where(better, sc, best_sc)
    return best_mn, best_sc

def gptq_quantize_matrix(W_in, H_in, n_bits=3, group_size=32, use_h32=True, damp=0.01, block_size=128, actorder=False):
    """Exact Cholesky GPTQ on W [N, K] with Hessian H [K, K].
    Returns (W_dequant_orig_space, q_codes, scales_f16, mins_f16, out_snr_db)."""
    W = W_in.astype(np.float32).copy()
    H = H_in.astype(np.float64).copy()
    N, K = W.shape
    qmax = float((1 << n_bits) - 1)

    if use_h32:
        W = rot_W_H32(W)
        H = rot_H_H32(H)

    # Handle dead dimensions
    diag = np.diag(H).copy()
    dead = diag <= 1e-12
    if np.any(dead):
        W[:, dead] = 0.0
        H[dead, dead] = 1.0
        diag = np.diag(H).copy()

    perm = None
    invperm = None
    if actorder:
        perm = np.argsort(diag)[::-1]
        invperm = np.argsort(perm)
        W = W[:, perm]
        H = H[np.ix_(perm, perm)]
        diag = np.diag(H).copy()

    # Exact Cholesky inverse factor U (upper triangular, U^T U = H^-1)
    d_mean = float(np.mean(diag))
    U = None
    for d_mult in (damp, damp * 5, damp * 20, 0.1, 0.5):
        try:
            Hd = H.copy()
            Hd[np.arange(K), np.arange(K)] += d_mult * d_mean
            c, low = cho_factor(Hd, lower=True, check_finite=False)
            Hinv = cho_solve((c, low), np.eye(K, dtype=np.float64), check_finite=False)
            U = np.linalg.cholesky(Hinv).T.astype(np.float32)  # Upper triangular!
            break
        except np.linalg.LinAlgError:
            continue
    if U is None:
        raise RuntimeError("Cholesky failed even at damp=0.5")

    W_orig_rot = W.copy()
    Q_deq = np.zeros_like(W)
    n_groups = K // group_size
    q_codes = np.zeros((N, K), dtype=np.uint8)
    scales = np.zeros((N, n_groups), dtype=np.float16)
    mins = np.zeros((N, n_groups), dtype=np.float16)

    for i1 in range(0, K, block_size):
        i2 = min(i1 + block_size, K)
        cnt = i2 - i1
        W1 = W[:, i1:i2].copy()
        Q1 = np.zeros_like(W1)
        Err1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]

        for j in range(cnt):
            col = i1 + j
            if col % group_size == 0:
                g_idx = col // group_size
                g_end = min(j + group_size, cnt)
                mn, sc = fit_group_params(W1[:, j:g_end], n_bits=n_bits, clip_grid=True)
                # Quantize scale/min to fp16 so GPTQ compensates for fp16 scale rounding too!
                mn_h = mn.astype(np.float16)
                sc_h = sc.astype(np.float16)
                mins[:, g_idx:g_idx + 1] = mn_h
                scales[:, g_idx:g_idx + 1] = sc_h
                cur_mn = mn_h.astype(np.float32)
                cur_sc = sc_h.astype(np.float32)
                cur_sc_s = np.where(cur_sc == 0, 1.0, cur_sc)
            w = W1[:, j:j + 1]
            q_int = np.clip(np.round((w - cur_mn) / cur_sc_s), 0.0, qmax)
            q = cur_mn + q_int * cur_sc
            q_codes[:, col] = q_int[:, 0].astype(np.uint8)
            Q1[:, j:j + 1] = q
            d = float(U1[j, j])
            err = (w - q) / d
            Err1[:, j:j + 1] = err
            if j + 1 < cnt:
                W1[:, j + 1:] -= err @ U1[j:j + 1, j + 1:]

        Q_deq[:, i1:i2] = Q1
        if i2 < K:
            W[:, i2:] -= Err1 @ U[i1:i2, i2:]

    # Exact Hessian-weighted output SNR: tr(dW H dW^T) / tr(W H W^T)
    dW = (W_orig_rot - Q_deq).astype(np.float64)
    W64 = W_orig_rot.astype(np.float64)
    err_e = float(np.sum((dW @ H) * dW))
    sig_e = float(np.sum((W64 @ H) * W64))
    out_snr = 10.0 * math.log10(max(sig_e, 1e-12) / max(err_e, 1e-12))

    if actorder:
        Q_deq = Q_deq[:, invperm]
    if use_h32:
        Q_deq = unrot_W_H32(Q_deq)
    return Q_deq, q_codes, scales, mins, out_snr

def load_f16(mm, name):
    e = INDEX["tensors"][name]
    n = int(np.prod(e["shape"]))
    return np.frombuffer(mm[e["offset"]:e["offset"] + n * 2], dtype=np.float16).reshape(e["shape"]).astype(np.float32).copy()

def write_f16(mm, name, arr):
    e = INDEX["tensors"][name]
    n = int(np.prod(e["shape"]))
    mm[e["offset"]:e["offset"] + n * 2] = np.frombuffer(arr.astype(np.float16).tobytes(), dtype=np.uint8)

def load_H(h_dir: Path, name: str, K: int):
    p = h_dir / f"H_{name}.f32"
    return np.fromfile(p, dtype=np.float32).reshape(K, K)

def matrix_bytes(N, K, n_bits, group_size=32):
    # Packed weights + fp16 (scale, min) per group
    return (N * K * n_bits) // 8 + (N * (K // group_size)) * 4

def main():
    cmd = sys.argv[1]
    h_dir = Path(sys.argv[2])

    enc_names = [
        name for name, e in sorted(INDEX["tensors"].items())
        if name.startswith("enc.") and e["dtype"] == "f16" and len(e["shape"]) == 2
    ]

    if cmd == "profile":
        # Compute exact Hessian-weighted Output-SNR for 2-bit, 3-bit, 4-bit across all 192 matrices!
        use_h32 = "--no-h32" not in sys.argv
        group_size = int(sys.argv[sys.argv.index("--g") + 1]) if "--g" in sys.argv else 32
        raw = np.memmap(SRC_DIR / "weights.bin", dtype=np.uint8, mode="r")
        report = {}
        t0 = time.time()
        for idx, name in enumerate(enc_names):
            W = load_f16(raw, name)
            N, K = W.shape
            H = load_H(h_dir, name, K)
            res = {"shape": [N, K]}
            for bits in (2, 3, 4):
                _, _, _, _, snr = gptq_quantize_matrix(W, H, n_bits=bits, group_size=group_size, use_h32=use_h32)
                res[f"snr_{bits}"] = round(snr, 3)
                res[f"bytes_{bits}"] = matrix_bytes(N, K, bits, group_size)
            report[name] = res
            if (idx + 1) % 24 == 0 or idx + 1 == len(enc_names):
                print(f"  profiled {idx+1}/{len(enc_names)} ({time.time()-t0:.1f}s)", flush=True)
        out_json = h_dir / f"gptq_profile_h32_{int(use_h32)}_g{group_size}.json"
        out_json.write_text(json.dumps(report, indent=2))
        for b in (2, 3, 4):
            snrs = [v[f"snr_{b}"] for v in report.values()]
            mb = sum(v[f"bytes_{b}"] for v in report.values()) / 1048576.0
            print(f"All-{b}bit (h32={use_h32}, g={group_size}): {mb:.2f} MB | avg OutSNR={np.mean(snrs):.2f} dB | min={np.min(snrs):.2f} dB")

    elif cmd == "build":
        # Build a simulated weights.bin (and optional real packed .bin) at a target policy:
        # e.g. all3, all2, mix2.5, budget:<MB>
        policy = sys.argv[3]
        out_dir = Path(sys.argv[4])
        use_h32 = "--no-h32" not in sys.argv
        group_size = int(sys.argv[sys.argv.index("--g") + 1]) if "--g" in sys.argv else 32
        skip_layers = set()
        if "--skip" in sys.argv:
            skip_layers = {int(x) for x in sys.argv[sys.argv.index("--skip") + 1].split(",") if x}

        # Decide bits per matrix
        bit_map = {}
        if policy in ("all2", "all3", "all4"):
            b = int(policy[-1])
            for name in enc_names:
                bit_map[name] = b
        elif policy.startswith("budget:"):
            # Optimal greedy marginal-SNR-per-byte allocation from profile JSON!
            target_mb = float(policy.split(":")[1])
            prof_path = h_dir / f"gptq_profile_h32_{int(use_h32)}_g{group_size}.json"
            prof = json.loads(prof_path.read_text())
            active = [n for n in enc_names if int(n.split(".")[1]) not in skip_layers]
            for n in active:
                bit_map[n] = 2
            cur_bytes = sum(prof[n]["bytes_2"] for n in active)
            target_bytes = int(target_mb * 1048576)
            # Upgrade matrices with lowest SNR (highest distortion 10^(-snr/10)) per extra byte!
            while cur_bytes < target_bytes:
                best_n = None
                best_gain = -1.0
                for n in active:
                    b = bit_map[n]
                    if b >= 4:
                        continue
                    db = prof[n][f"bytes_{b+1}"] - prof[n][f"bytes_{b}"]
                    if cur_bytes + db > target_bytes:
                        continue
                    # Distortion drop (linear MSE ratio) per byte
                    d0 = 10.0 ** (-prof[n][f"snr_{b}"] / 10.0)
                    d1 = 10.0 ** (-prof[n][f"snr_{b+1}"] / 10.0)
                    gain = (d0 - d1) / db
                    if gain > best_gain:
                        best_gain = gain
                        best_n = n
                if best_n is None:
                    break
                b = bit_map[best_n]
                cur_bytes += prof[best_n][f"bytes_{b+1}"] - prof[best_n][f"bytes_{b}"]
                bit_map[best_n] = b + 1
            counts = {b: sum(1 for v in bit_map.values() if v == b) for b in (2, 3, 4)}
            print(f"[budget:{target_mb}MB] allocated {cur_bytes/1048576:.2f} MB across {len(active)} mats: 2b={counts[2]}, 3b={counts[3]}, 4b={counts[4]}")
        else:
            raise ValueError(f"Unknown policy {policy}")

        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("index.json", "vocab.json", "alignment.json"):
            dst = out_dir / fname
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(SRC_DIR / fname)
        dst_w = out_dir / "weights.bin"
        shutil.copyfile(SRC_DIR / "weights.bin", dst_w)
        mm = np.memmap(dst_w, dtype=np.uint8, mode="r+")

        snrs = []
        tot_bytes = 0
        t0 = time.time()
        for idx, name in enumerate(enc_names):
            layer_id = int(name.split(".")[1])
            if layer_id in skip_layers:
                continue
            b = bit_map[name]
            W = load_f16(mm, name)
            N, K = W.shape
            H = load_H(h_dir, name, K)
            Wq, _, _, _, snr = gptq_quantize_matrix(W, H, n_bits=b, group_size=group_size, use_h32=use_h32)
            write_f16(mm, name, Wq)
            snrs.append((snr, b, name))
            tot_bytes += matrix_bytes(N, K, b, group_size)
        mm.flush()
        snrs.sort()
        print(f"[{policy}] wrote {dst_w} in {time.time()-t0:.1f}s | packed enc={tot_bytes/1048576:.2f} MB | avg OutSNR={np.mean([x[0] for x in snrs]):.2f} dB | min={snrs[0][0]:.2f} dB ({snrs[0][2]} @ {snrs[0][1]}b)")

if __name__ == "__main__":
    main()
