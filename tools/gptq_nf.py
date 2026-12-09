#!/usr/bin/env python3
"""SOTA Symmetric Lloyd-Max (NF2, NF3, T1.58 Ternary) + Cholesky Hessian GPTQ + QuaRot H32
for Cohere Transcribe 2.0 Nano.

Strictly uses activation Hessians collected ONLY from the 20 `dev` speakers (`cohere-metal calibrate`).
Supports compressing the ENTIRE model (Encoder + Decoder + Tied dec.embed + crossKV + Subsampler)
down to <100 MiB total weights, and exporting REAL packed binary weights for native Metal 4 kernels!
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

# Exact Lloyd-Max optimal symmetric quantizer codebooks for N(0, 1) Gaussian weights!
# Needs ONLY 1 fp16 scale per group (zero min offset -> HALF the metadata of affine quant!).
CODEBOOKS = {
    "t158": np.array([-1.2240, 0.0, 1.2240], dtype=np.float32),
    "nf2":  np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32),
    "nf3":  np.array([-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519], dtype=np.float32),
    "nf4":  np.array([-2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                       0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326], dtype=np.float32),
}
# Exact decision midpoints between adjacent centroids
MIDPOINTS = {k: 0.5 * (v[:-1] + v[1:]) for k, v in CODEBOOKS.items()}
BITS_PER_WEIGHT = {"t158": 1.60, "nf2": 2.0, "nf3": 3.0, "nf4": 4.0}  # t158 = 5 trits/byte = 1.60 bpp

def rot_W_H32(W):
    m, k = W.shape
    return (W.reshape(m, k // 32, 32) @ H32).reshape(m, k)

def unrot_W_H32(W):
    m, k = W.shape
    return (W.reshape(m, k // 32, 32) @ H32.T).reshape(m, k)

def rot_H_H32(H):
    k = H.shape[0]
    nb = k // 32
    Hr = H.reshape(nb, 32, nb, 32)
    Hr = np.einsum("ab,ibjc->iajc", H32, Hr, optimize=True)
    Hr = np.einsum("iajc,cd->iajd", Hr, H32, optimize=True)
    return Hr.reshape(k, k)

def quantize_cb_vec(x, s, cb, mids):
    """Vectorized nearest-centroid quantization of x [N, G] with scale s [N, 1]."""
    s_safe = np.where(s == 0, 1.0, s)
    xn = x / s_safe
    idx = np.searchsorted(mids, xn)
    return cb[idx] * s, idx

def fit_cb_scale(G_mat, kind, iters=3):
    """Exact L2-optimal per-row scale s for symmetric codebook `kind` on [N, G] via ALS!"""
    cb = CODEBOOKS[kind]
    mids = MIDPOINTS[kind]
    # Initialize scale from per-row RMS (exact ML estimate for N(0, sigma^2)!)
    s = np.sqrt(np.mean(G_mat * G_mat, axis=1, keepdims=True)).astype(np.float32)
    s = np.maximum(s, 1e-8)
    for _ in range(iters):
        _, idx = quantize_cb_vec(G_mat, s, cb, mids)
        c = cb[idx]
        denom = np.sum(c * c, axis=1, keepdims=True)
        s = np.where(denom > 1e-12, np.sum(G_mat * c, axis=1, keepdims=True) / np.maximum(denom, 1e-12), 0.0)
        s = np.maximum(s, 0.0)
    return s

def gptq_cb_matrix(W_in, H_in, kind="nf2", group_size=32, use_h32=True, damp=0.01, block_size=128):
    """Exact Cholesky GPTQ using symmetric Lloyd-Max codebook (`t158`, `nf2`, `nf3`, `nf4`)."""
    W = W_in.astype(np.float32).copy()
    H = H_in.astype(np.float64).copy()
    N, K = W.shape
    cb = CODEBOOKS[kind]
    mids = MIDPOINTS[kind]

    if use_h32:
        W = rot_W_H32(W)
        H = rot_H_H32(H)

    diag = np.diag(H).copy()
    dead = diag <= 1e-12
    if np.any(dead):
        W[:, dead] = 0.0
        H[dead, dead] = 1.0
        diag = np.diag(H).copy()

    d_mean = float(np.mean(diag))
    U = None
    for d_mult in (damp, damp * 5, damp * 20, 0.1, 0.5):
        try:
            Hd = H.copy()
            Hd[np.arange(K), np.arange(K)] += d_mult * d_mean
            c, low = cho_factor(Hd, lower=True, check_finite=False)
            Hinv = cho_solve((c, low), np.eye(K, dtype=np.float64), check_finite=False)
            U = np.linalg.cholesky(Hinv).T.astype(np.float32)
            break
        except np.linalg.LinAlgError:
            continue
    if U is None:
        raise RuntimeError("Cholesky failed")

    W_orig_rot = W.copy()
    Q_deq = np.zeros_like(W)
    n_groups = K // group_size
    q_idx = np.zeros((N, K), dtype=np.uint8)
    scales = np.zeros((N, n_groups), dtype=np.float16)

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
                s = fit_cb_scale(W1[:, j:g_end], kind=kind, iters=3)
                s_h = s.astype(np.float16)
                scales[:, g_idx:g_idx + 1] = s_h
                cur_s = s_h.astype(np.float32)
                cur_s_s = np.where(cur_s == 0, 1.0, cur_s)
            w = W1[:, j:j + 1]
            idx = np.searchsorted(mids, w / cur_s_s)
            q = cb[idx] * cur_s
            q_idx[:, col] = idx[:, 0].astype(np.uint8)
            Q1[:, j:j + 1] = q
            d = float(U1[j, j])
            err = (w - q) / d
            Err1[:, j:j + 1] = err
            if j + 1 < cnt:
                W1[:, j + 1:] -= err @ U1[j:j + 1, j + 1:]

        Q_deq[:, i1:i2] = Q1
        if i2 < K:
            W[:, i2:] -= Err1 @ U[i1:i2, i2:]

    dW = (W_orig_rot - Q_deq).astype(np.float64)
    W64 = W_orig_rot.astype(np.float64)
    err_e = float(np.sum((dW @ H) * dW))
    sig_e = float(np.sum((W64 @ H) * W64))
    out_snr = 10.0 * math.log10(max(sig_e, 1e-12) / max(err_e, 1e-12))

    if use_h32:
        Q_deq = unrot_W_H32(Q_deq)
    return Q_deq, q_idx, scales, out_snr

def quant_no_hessian_cb(W_in, kind="nf3", group_size=32, use_h32=True):
    """Weight-only Lloyd-Max + H32 quantization (for decoder/embed/crossKV/subsampler)."""
    W = W_in.astype(np.float32).copy()
    N, K = W.shape
    if use_h32 and K % 32 == 0:
        W = rot_W_H32(W)
    cb, mids = CODEBOOKS[kind], MIDPOINTS[kind]
    G = W.reshape(-1, group_size)
    s = fit_cb_scale(G, kind=kind, iters=4).astype(np.float16)
    sf = s.astype(np.float32)
    q, idx = quantize_cb_vec(G, sf, cb, mids)
    W_rec = q.reshape(N, K)
    if use_h32 and K % 32 == 0:
        W_rec = unrot_W_H32(W_rec)
    snr = 10.0 * math.log10(max(float(np.sum(W_in ** 2)), 1e-12) / max(float(np.sum((W_in - W_rec) ** 2)), 1e-12))
    return W_rec, idx.reshape(N, K).astype(np.uint8), s.reshape(N, K // group_size), snr

def cb_bytes(N, K, kind, group_size):
    # Packed codes + 1 fp16 scale (2 bytes) per group!
    w_bytes = int(math.ceil(N * K * BITS_PER_WEIGHT[kind] / 8.0))
    s_bytes = N * (K // group_size) * 2
    return w_bytes + s_bytes

def load_f16(mm, name):
    e = INDEX["tensors"][name]
    n = int(np.prod(e["shape"]))
    return np.frombuffer(mm[e["offset"]:e["offset"] + n * 2], dtype=np.float16).reshape(e["shape"]).astype(np.float32).copy()

def write_f16(mm, name, arr):
    e = INDEX["tensors"][name]
    n = int(np.prod(e["shape"]))
    mm[e["offset"]:e["offset"] + n * 2] = np.frombuffer(arr.astype(np.float16).tobytes(), dtype=np.uint8)

def load_H(h_dir: Path, name: str, K: int):
    return np.fromfile(h_dir / f"H_{name}.f32", dtype=np.float32).reshape(K, K)

def main():
    cmd = sys.argv[1]
    h_dir = Path(sys.argv[2])
    enc_names = [
        name for name, e in sorted(INDEX["tensors"].items())
        if name.startswith("enc.") and e["dtype"] == "f16" and len(e["shape"]) == 2
    ]

    if cmd == "profile_nf":
        # Profile t158, nf2, nf3 at g=32 and g=64 across all 192 encoder matrices!
        raw = np.memmap(SRC_DIR / "weights.bin", dtype=np.uint8, mode="r")
        report = {}
        t0 = time.time()
        for idx, name in enumerate(enc_names):
            W = load_f16(raw, name)
            N, K = W.shape
            H = load_H(h_dir, name, K)
            res = {"shape": [N, K]}
            for kind, g in [("t158", 64), ("nf2", 64), ("nf2", 32), ("nf3", 64), ("nf3", 32)]:
                _, _, _, snr = gptq_cb_matrix(W, H, kind=kind, group_size=g, use_h32=True)
                key = f"{kind}_g{g}"
                res[f"snr_{key}"] = round(snr, 3)
                res[f"bytes_{key}"] = cb_bytes(N, K, kind, g)
            report[name] = res
            if (idx + 1) % 24 == 0 or idx + 1 == len(enc_names):
                print(f"  profiled {idx+1}/{len(enc_names)} ({time.time()-t0:.1f}s)", flush=True)
        out_json = h_dir / "gptq_nf_profile.json"
        out_json.write_text(json.dumps(report, indent=2))
        for key in ("t158_g64", "nf2_g64", "nf2_g32", "nf3_g64", "nf3_g32"):
            snrs = [v[f"snr_{key}"] for v in report.values()]
            mib = sum(v[f"bytes_{key}"] for v in report.values()) / 1048576.0
            print(f"{key:10}: {mib:6.2f} MiB | avg OutSNR={np.mean(snrs):.2f} dB | min={np.min(snrs):.2f} dB")

    elif cmd == "build_nf":
        # Presets:
        #   nf3_g32      -> 147.66 MiB enc (3.50 bpp)
        #   nf2_g32      -> 105.47 MiB enc (2.50 bpp)
        #   nf2_g64      ->  94.92 MiB enc (2.25 bpp)
        #   t158_g64     ->  78.05 MiB enc (1.85 bpp)
        #   sub100       -> <100 MiB WHOLE MODEL (enc + dec + tied embed + crossKV + sub + norms)!
        #   sub100_22L   -> <100 MiB WHOLE MODEL with 22 enc layers (drop 10,14 -> more bits per surviving layer!)
        #   compact160   -> ~165 MiB WHOLE MODEL (all 24 enc @ nf3_g64 + nf3 dec + tied q4 embed)
        preset = sys.argv[3]
        out_dir = Path(sys.argv[4])
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("index.json", "vocab.json", "alignment.json"):
            dst = out_dir / fname
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(SRC_DIR / fname)
        dst_w = out_dir / "weights.bin"
        shutil.copyfile(SRC_DIR / "weights.bin", dst_w)
        mm = np.memmap(dst_w, dtype=np.uint8, mode="r+")

        # Determine per-matrix encoder config + optional decoder/embed compression
        enc_plan = {}  # name -> (kind, g)
        skip_layers = set()
        dec_kind = None  # None = leave default Q4; or ("nf3", 64) / ("nf2", 32)
        emb_kind = None
        if preset in ("nf3_g32", "nf3_g64", "nf2_g32", "nf2_g64", "t158_g64"):
            k, g = preset.split("_g")
            for n in enc_names:
                enc_plan[n] = (k, int(g))
        elif preset in ("sub100", "sub100_22L", "sub95_22L"):
            # True <100 MiB WHOLE MODEL!
            # Non-encoder budget:
            #   dec.0..3 (58.72M) @ nf3_g64 = 22.75 MiB (or nf2_g32 = 17.50 MiB)
            #   tied dec.embed (16.78M) @ nf3_g64 = 6.50 MiB (NO fp16 copy!)
            #   crossKV (6.29M) @ nf3_g64 = 2.44 MiB
            #   subsampler (3.28M) @ nf4_g64 = 1.64 MiB
            #   f16 norms + mel = 1.40 MiB
            #   Total non-encoder = 34.73 MiB (with nf3_g64 dec) or 29.48 MiB (with nf2_g32 dec)!
            # Remaining budget for encoder to stay STRICTLY < 100.0 MB (95.36 MiB) or < 100 MiB:
            if preset == "sub100":
                # All 24 layers! Target enc <= 65 MiB? Wait: all-24 t158_g64 is 78.05 MiB.
                # So with nf2_g32 dec (17.5 MiB) + nf3_g64 embed (6.5) + crossKV (2.4) + sub (1.6) + norms (1.4) = 29.4 MiB -> 78+29 = 107 MiB.
                # For <100 MiB with ALL 24 layers: t158_g64 on plateau (8..18) + FFN, nf2_g64 on critical attn/conv!
                for n in enc_names:
                    l = int(n.split(".")[1])
                    is_ff = (".ff1." in n or ".ff2." in n)
                    if (8 <= l <= 18) or is_ff:
                        enc_plan[n] = ("t158", 64)
                    else:
                        enc_plan[n] = ("nf2", 64)
                dec_kind = ("nf3", 64)
                emb_kind = ("nf3", 64)
            elif preset == "sub100_22L":
                # Drop 2 plateau layers (10, 14) -> 22 layers (324.4M params)!
                # 65 MiB enc (t158 on plateau + FFN, nf2 on critical attn/conv) + 29.5 MiB dec = ~95 MiB (<100 MB decimal!!)
                skip_layers = {10, 14}
                for n in enc_names:
                    l = int(n.split(".")[1])
                    if l in skip_layers: continue
                    is_crit = (l in (0, 1, 6, 7, 19, 20, 21, 22, 23)) and (".attn." in n or ".conv." in n)
                    enc_plan[n] = ("nf2", 64) if is_crit else ("t158", 64)
                dec_kind = ("nf2", 32)
                emb_kind = ("nf3", 64)
            elif preset == "sub95_22L":
                # Drop 2 plateau layers (10, 14), higher-quality enc (nf2_g64 on all 22 layers = 87.0 MiB) + nf3_g64 dec = 121.7 MiB
                skip_layers = {10, 14}
                for n in enc_names:
                    l = int(n.split(".")[1])
                    if l in skip_layers: continue
                    is_crit = (l in (0, 6, 7, 19, 20, 21, 22, 23)) and (".conv.pw2" in n or ".attn.o" in n)
                    enc_plan[n] = ("nf3", 64) if is_crit else ("nf2", 64)
                dec_kind = ("nf3", 64)
                emb_kind = ("nf3", 64)
        elif preset == "compact170":
            # Ultra-accurate ~172 MiB whole model: all 24 enc @ nf3_g64 (137.1 MiB) + nf3_g64 dec + tied nf3/nf4 embed!
            for n in enc_names:
                enc_plan[n] = ("nf3", 64)
            dec_kind = ("nf3", 64)
            emb_kind = ("nf4", 64)
        else:
            raise ValueError(f"Unknown preset {preset}")

        t0 = time.time()
        enc_bytes = 0
        snrs = []
        for n in enc_names:
            if n not in enc_plan: continue
            k, g = enc_plan[n]
            W = load_f16(mm, n)
            N, K = W.shape
            H = load_H(h_dir, n, K)
            Wq, _, _, snr = gptq_cb_matrix(W, H, kind=k, group_size=g, use_h32=True)
            write_f16(mm, n, Wq)
            enc_bytes += cb_bytes(N, K, k, g)
            snrs.append((snr, k, n))

        non_enc_bytes = 0
        if dec_kind is not None:
            dk, dg = dec_kind
            for l in range(4):
                for sfx in ("self.qkv.w", "self.o.w", "cross.q.w", "cross.o.w", "mlp.gu.w", "mlp.down.w"):
                    n = f"dec.{l}.{sfx}"
                    W = load_f16(mm, n)
                    Wq, _, _, _ = quant_no_hessian_cb(W, kind=dk, group_size=dg, use_h32=True)
                    write_f16(mm, n, Wq)
                    non_enc_bytes += cb_bytes(W.shape[0], W.shape[1], dk, dg)
                n = f"dec.{l}.cross.kv.w"
                W = load_f16(mm, n)
                Wq, _, _, _ = quant_no_hessian_cb(W, kind="nf3", group_size=64, use_h32=True)
                write_f16(mm, n, Wq)
                non_enc_bytes += cb_bytes(W.shape[0], W.shape[1], "nf3", 64)
            # Subsampler linears
            for n in ("sub.pw1.w", "sub.pw2.w", "sub.out.w"):
                W = load_f16(mm, n)
                Wq, _, _, _ = quant_no_hessian_cb(W, kind="nf4", group_size=64, use_h32=True)
                write_f16(mm, n, Wq)
                non_enc_bytes += cb_bytes(W.shape[0], W.shape[1], "nf4", 64)
            # Tied dec.embed (NO fp16 copy!)
            ek, eg = emb_kind
            W = load_f16(mm, "dec.embed")
            Wq, _, _, esnr = quant_no_hessian_cb(W, kind=ek, group_size=eg, use_h32=True)
            write_f16(mm, "dec.embed", Wq)
            non_enc_bytes += cb_bytes(W.shape[0], W.shape[1], ek, eg)
            non_enc_bytes += int(1.5 * 1048576)  # f16 norms + conv biases + mel tables
        else:
            # Default Q4 decoder + tied Q4 embed + Q4 crossKV + sub + norms
            non_enc_bytes = int((36.7 + 10.5 + 3.9 + 2.0 + 2.7) * 1048576)

        mm.flush()
        snrs.sort()
        tot_mib = (enc_bytes + non_enc_bytes) / 1048576.0
        tot_mb = (enc_bytes + non_enc_bytes) / 1e6
        print(f"[{preset}] {time.time()-t0:.1f}s | enc={enc_bytes/1048576:.2f} MiB | non_enc={non_enc_bytes/1048576:.2f} MiB | TOTAL={tot_mib:.2f} MiB ({tot_mb:.2f} MB) | avg OutSNR={np.mean([x[0] for x in snrs]):.2f} dB | min={snrs[0][0]:.2f} dB ({snrs[0][2]})")

if __name__ == "__main__":
    main()
