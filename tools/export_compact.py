#!/usr/bin/env python3
"""Export a REAL packed compact model directory (`weights.compact.bin` + `compact.json`)
for CohereMetal's native Metal 4 packed NF3/NF2/NF4 + H32 kernels.

Every packed matrix uses exact group-64 Symmetric Lloyd-Max codebooks with Walsh-Hadamard H32
rotation and Cholesky Hessian GPTQ, calibrated by `cohere-metal calibrate` (see tools/build_compact.sh):
  - nf2_g64: 64 x 2-bit codes = 16 B (4 x uint32) + 2 B fp16 scale = 18 B / 64 w (2.25 bpp)
  - nf3_g64: 64 x 3-bit codes = 24 B (6 x uint32) + 2 B fp16 scale = 26 B / 64 w (3.25 bpp)
  - nf4_g64: 64 x 4-bit codes = 32 B (8 x uint32) + 2 B fp16 scale = 34 B / 64 w (4.25 bpp)

Layout per packed matrix (aligned to 16 B):
  codes:  uint32[N * (K/64) * wordsPerGroup]  (little-endian tightly packed per 64-weight group)
  scales: float16[N * (K/64)]
"""

import json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gptq_nf import (
    SRC_DIR, INDEX, CODEBOOKS, MIDPOINTS,
    gptq_cb_matrix, quant_no_hessian_cb, load_f16, load_H
)
from gptq_quantize import gptq_quantize_matrix

PAGE = 16384  # Apple Silicon 16 KB page alignment for bytesNoCopy mmap

def pack_q4_g32(W_f32: np.ndarray):
    """Exact Kernels.metal quantize_rows_q4 packing (uint4 codes + half2(scale, lo) per 32-weight group)."""
    N, K = W_f32.shape
    assert K % 32 == 0
    G = K // 32
    Wg = W_f32.reshape(N, G, 32).astype(np.float32)
    lo = Wg.min(axis=2)
    hi = Wg.max(axis=2)
    sc_h = ((hi - lo) / 15.0).astype(np.float16)
    lo_h = lo.astype(np.float16)
    sc_f = sc_h.astype(np.float32)
    lo_f = lo_h.astype(np.float32)
    inv = np.where(sc_f > 0, 1.0 / sc_f, 0.0)
    q = np.clip(np.rint((Wg - lo_f[..., None]) * inv[..., None]), 0.0, 15.0).astype(np.uint8)
    packed = q[..., :16] | (q[..., 16:] << 4)
    scales = np.stack([sc_h, lo_h], axis=-1)  # half2(scale, lo)
    return packed.tobytes(), scales.tobytes()

def pack_t158_g64(idx_u8: np.ndarray, scales_f16: np.ndarray):
    """Pack 64 ternary trits {0,1,2} -> {-1,0,+1} into 13 bytes (5 trits/byte = 1.625 bpw) + fp16 scale*1.2240."""
    N, K = idx_u8.shape
    assert K % 64 == 0
    g = idx_u8.reshape(-1, 64).astype(np.uint32)
    M = g.shape[0]
    out = np.zeros((M, 13), dtype=np.uint8)
    for b in range(12):
        v = g[:, b*5] + 3*g[:, b*5+1] + 9*g[:, b*5+2] + 27*g[:, b*5+3] + 81*g[:, b*5+4]
        out[:, b] = v.astype(np.uint8)
    v = g[:, 60] + 3*g[:, 61] + 9*g[:, 62] + 27*g[:, 63]
    out[:, 12] = v.astype(np.uint8)
    # Bake CB_T158 magnitude (1.2240) directly into fp16 scales so Metal uses {-s, 0, +s}!
    sc_b = (scales_f16.astype(np.float32) * 1.2240).astype(np.float16).tobytes()
    return out.tobytes(), sc_b

def pack_q3bp_g64(q_u8: np.ndarray, scales_f16: np.ndarray, mins_f16: np.ndarray):
    """Pack 3-bit affine codes [N, K] into LUT-free 2+1 bitplanes (6 uint32/group) + half2(s, m - 8*s)."""
    N, K = q_u8.shape
    assert K % 64 == 0
    g = q_u8.reshape(-1, 4, 16).astype(np.uint32)
    M = g.shape[0]
    words = np.zeros((M, 6), dtype=np.uint32)
    hi1 = np.zeros((M, 4), dtype=np.uint32)
    for qtr in range(4):
        lo = np.zeros(M, dtype=np.uint32)
        hi = np.zeros(M, dtype=np.uint32)
        for k in range(8):
            ev = g[:, qtr, 2 * k]
            od = g[:, qtr, 2 * k + 1]
            lo |= ((ev & 3) << (2 * k)) | ((od & 3) << (16 + 2 * k))
            hi |= (((ev >> 2) & 1) << k) | (((od >> 2) & 1) << (8 + k))
        words[:, qtr] = lo
        hi1[:, qtr] = hi
    words[:, 4] = hi1[:, 0] | (hi1[:, 1] << 16)
    words[:, 5] = hi1[:, 2] | (hi1[:, 3] << 16)
    s_h = scales_f16.reshape(-1).astype(np.float16)
    m_adj_h = (mins_f16.reshape(-1).astype(np.float32) - 8.0 * s_h.astype(np.float32)).astype(np.float16)
    sm = np.stack([s_h, m_adj_h], axis=-1)
    return words.tobytes(), sm.tobytes()

def pack_codes_g64(idx_u8: np.ndarray, n_bits: int) -> bytes:
    """Pack uint8 indices [N, K] (K % 64 == 0) into tightly packed uint32 words per 64-weight group."""
    N, K = idx_u8.shape
    assert K % 64 == 0
    g = idx_u8.reshape(-1, 64).astype(np.uint32)  # [M_groups, 64]
    M = g.shape[0]
    if n_bits == 2:
        # 4 uint32 words per group (16 weights per uint32)
        words = np.zeros((M, 4), dtype=np.uint32)
        for w in range(4):
            acc = np.zeros(M, dtype=np.uint32)
            for j in range(16):
                acc |= (g[:, w * 16 + j] & 3) << (2 * j)
            words[:, w] = acc
        return words.tobytes()
    elif n_bits == 3:
        # 6 uint32 words per group (192 bits = 64 * 3 bits)
        words = np.zeros((M, 6), dtype=np.uint32)
        for j in range(64):
            bit_pos = j * 3
            wi = bit_pos >> 5
            sh = bit_pos & 31
            v = g[:, j] & 7
            words[:, wi] |= (v << sh)
            if sh > 29:
                words[:, wi + 1] |= (v >> (32 - sh))
        return words.tobytes()
    elif n_bits == 4:
        # 8 uint32 words per group (8 weights per uint32)
        words = np.zeros((M, 8), dtype=np.uint32)
        for w in range(8):
            acc = np.zeros(M, dtype=np.uint32)
            for j in range(8):
                acc |= (g[:, w * 8 + j] & 15) << (4 * j)
            words[:, w] = acc
        return words.tobytes()
    else:
        raise ValueError(f"Unsupported n_bits={n_bits}")

def main():
    if len(sys.argv) < 4:
        print("Usage: export_compact.py <hessian_dir> <enc_kind: q3bp|nf3|nf2|nf4> <out_dir> [--dec q4|nf3|nf4] [--emb q4|nf4|nf3] [--skip-enc i,j,...]")
        sys.exit(1)
    if INDEX["config"]["encoder"]["dim"] != 768:
        sys.exit("compact export supports Cohere Transcribe 2.0 Nano only")
    h_dir = Path(sys.argv[1])
    enc_kind = sys.argv[2]  # q3bp, nf3, nf2, nf4
    out_dir = Path(sys.argv[3])
    dec_kind = sys.argv[sys.argv.index("--dec") + 1] if "--dec" in sys.argv else "nf3"
    dec_mid_mlp = sys.argv[sys.argv.index("--dec-mid-mlp") + 1] if "--dec-mid-mlp" in sys.argv else None
    dec_all_mlp = sys.argv[sys.argv.index("--dec-all-mlp") + 1] if "--dec-all-mlp" in sys.argv else None
    ckv_kind = sys.argv[sys.argv.index("--ckv") + 1] if "--ckv" in sys.argv else ("nf4" if dec_kind == "q4" else "nf3")
    emb_kind = sys.argv[sys.argv.index("--emb") + 1] if "--emb" in sys.argv else "nf4"
    skip_enc = set(int(x) for x in sys.argv[sys.argv.index("--skip-enc") + 1].split(",") if x) if "--skip-enc" in sys.argv else set()
    kept_layers = [l for l in range(INDEX["config"]["encoder"]["layers"]) if l not in skip_enc]
    layer_remap = {old_l: new_l for new_l, old_l in enumerate(kept_layers)}

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("vocab.json", "alignment.json"):
        dst = out_dir / fname
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copyfile(SRC_DIR / fname, dst)  # a copy, so the folder works on its own

    raw = np.memmap(SRC_DIR / "weights.bin", dtype=np.uint8, mode="r")
    buf = bytearray()
    tensors_out = {}

    def align(n=16):
        rem = len(buf) % n
        if rem:
            buf.extend(b"\x00" * (n - rem))

    def put_raw(name, arr_bytes, shape, dtype):
        align(16)
        off = len(buf)
        buf.extend(arr_bytes)
        tensors_out[name] = {"offset": off, "shape": list(shape), "dtype": dtype}

    def put_packed_raw(name, codes_b, scales_b, shape, dtype, h32=True):
        align(16)
        c_off = len(buf)
        buf.extend(codes_b)
        align(16)
        s_off = len(buf)
        buf.extend(scales_b)
        tensors_out[name] = {
            "offset": c_off,
            "scales_offset": s_off,
            "shape": list(shape),
            "dtype": dtype,
            "h32": h32,
        }

    def put_packed(name, idx_u8, scales_f16, kind, h32=True):
        n_bits = int(kind[-1])
        codes_b = pack_codes_g64(idx_u8, n_bits)
        scales_b = scales_f16.astype(np.float16).tobytes()
        put_packed_raw(name, codes_b, scales_b, idx_u8.shape, f"{kind}_g64", h32=h32)

    t0 = time.time()
    # 1. Encoder 2D matrices (surviving layers) via Hessian Cholesky GPTQ + H32
    all_enc_names = [n for n, e in sorted(INDEX["tensors"].items())
                     if n.startswith("enc.") and e["dtype"] == "f16" and len(e["shape"]) == 2]
    enc_snrs = []
    enc_start = len(buf)
    packed_cnt = 0
    for name in all_enc_names:
        parts = name.split(".")
        old_l = int(parts[1])
        if old_l not in layer_remap:
            continue
        out_name = f"enc.{layer_remap[old_l]}." + ".".join(parts[2:])
        W = load_f16(raw, name)
        H = load_H(h_dir, name, W.shape[1])
        if enc_kind == "q3bp":
            _, q_codes, sc, mn, snr = gptq_quantize_matrix(W, H, n_bits=3, group_size=64, use_h32=True)
            cb, sb = pack_q3bp_g64(q_codes, sc, mn)
            put_packed_raw(out_name, cb, sb, W.shape, "q3bp_g64", h32=True)
        elif enc_kind == "t158":
            _, idx, sc, snr = gptq_cb_matrix(W, H, kind="t158", group_size=64, use_h32=True)
            cb, sb = pack_t158_g64(idx, sc)
            put_packed_raw(out_name, cb, sb, W.shape, "t158_g64", h32=True)
        else:
            _, idx, sc, snr = gptq_cb_matrix(W, H, kind=enc_kind, group_size=64, use_h32=True)
            put_packed(out_name, idx, sc, enc_kind, h32=True)
        enc_snrs.append(snr)
        packed_cnt += 1
        if packed_cnt % 48 == 0:
            print(f"  packed {packed_cnt}/{len(kept_layers)*8} enc mats ({time.time()-t0:.1f}s)", flush=True)
    enc_bytes = len(buf) - enc_start

    # 2. All 24 decoder 2D matrices (dec.0..3) -> pre-packed Q4_g32 (exact Kernels.metal!) or NF3/NF4
    dec_start = len(buf)
    for l in range(4):
        for sfx in ("self.qkv.w", "self.o.w", "cross.q.w", "cross.o.w", "mlp.gu.w", "mlp.down.w"):
            name = f"dec.{l}.{sfx}"
            W = load_f16(raw, name)
            k_use = dec_all_mlp if (dec_all_mlp and sfx.startswith("mlp.")) else (dec_mid_mlp if (dec_mid_mlp and l in (1, 2) and sfx.startswith("mlp.")) else dec_kind)
            if k_use == "q4":
                cb, sb = pack_q4_g32(W)
                put_packed_raw(name, cb, sb, W.shape, "q4_g32", h32=False)
            else:
                _, idx, sc, _ = quant_no_hessian_cb(W, kind=k_use, group_size=64, use_h32=True)
                put_packed(name, idx, sc, k_use, h32=True)
    # Contiguous merged dec.cross.kv.w ([4*2048, 768])
    ckv_list = [load_f16(raw, f"dec.{l}.cross.kv.w") for l in range(4)]
    ckv_all = np.concatenate(ckv_list, axis=0)
    _, idx, sc, _ = quant_no_hessian_cb(ckv_all, kind=ckv_kind, group_size=64, use_h32=True)
    put_packed("dec.cross.kv.all.w", idx, sc, ckv_kind, h32=True)
    # Also pack contiguous dec.cross.kn ([4, 128] f32)
    kn_list = []
    for l in range(4):
        e = INDEX["tensors"][f"dec.{l}.cross.kn"]
        kn_list.append(np.frombuffer(raw[e["offset"]:e["offset"] + 128 * 4], dtype=np.float32).copy())
    put_raw("dec.cross.kn.all", np.concatenate(kn_list).tobytes(), [4, 128], "f32")

    # Tied dec.embed (NO fp16 copy! Used for both lm_head AND single-row token lookup!)
    W_emb = load_f16(raw, "dec.embed")
    if emb_kind == "q4":
        cb, sb = pack_q4_g32(W_emb)
        put_packed_raw("dec.embed", cb, sb, W_emb.shape, "q4_g32", h32=False)
    else:
        _, idx, sc, _ = quant_no_hessian_cb(W_emb, kind=emb_kind, group_size=64, use_h32=True)
        put_packed("dec.embed", idx, sc, emb_kind, h32=True)
    dec_bytes = len(buf) - dec_start

    # 3. Subsampler linears (nf4_g64 + H32)
    sub_start = len(buf)
    for name in ("sub.pw1.w", "sub.pw2.w", "sub.out.w"):
        W = load_f16(raw, name)
        _, idx, sc, _ = quant_no_hessian_cb(W, kind="nf4", group_size=64, use_h32=True)
        put_packed(name, idx, sc, "nf4", h32=True)

    # 4. Copy all small f32 / conv tensors verbatim (skipping align.*, dropped enc layers, and packed 2D tensors)
    skip_exact = set(all_enc_names) | {"dec.embed", "sub.pw1.w", "sub.pw2.w", "sub.out.w"}
    for l in range(4):
        for sfx in ("self.qkv.w", "self.o.w", "cross.q.w", "cross.o.w", "mlp.gu.w", "mlp.down.w", "cross.kv.w"):
            skip_exact.add(f"dec.{l}.{sfx}")
    for name, e in sorted(INDEX["tensors"].items()):
        if name in skip_exact or name.startswith("align."):
            continue
        out_name = name
        if name.startswith("enc.") and name.split(".")[1].isdigit():
            parts = name.split(".")
            old_l = int(parts[1])
            if old_l not in layer_remap:
                continue
            out_name = f"enc.{layer_remap[old_l]}." + ".".join(parts[2:])
        dt_size = 2 if e["dtype"] == "f16" else 4
        nbytes = int(np.prod(e["shape"])) * dt_size
        put_raw(out_name, bytes(raw[e["offset"]:e["offset"] + nbytes]), e["shape"], e["dtype"])
    other_bytes = len(buf) - sub_start

    # Pad to 16 KB page boundary for zero-copy Metal mmap
    align(PAGE)
    bin_path = out_dir / "weights.compact.bin"
    bin_path.write_bytes(buf)
    cfg_out = json.loads(json.dumps(INDEX["config"]))
    cfg_out["encoder"]["layers"] = len(kept_layers)
    meta = {"format": "cohere-compact-v1", "config": cfg_out, "tensors": tensors_out}
    (out_dir / "compact.json").write_text(json.dumps(meta, indent=2))
    tot_mib = len(buf) / 1048576.0
    print(f"Exported {bin_path} in {time.time()-t0:.1f}s:")
    print(f"  enc ({enc_kind}_g64): {enc_bytes/1048576:.2f} MiB (avg OutSNR={np.mean(enc_snrs):.2f} dB, min={np.min(enc_snrs):.2f} dB)")
    print(f"  dec+embed+ckv ({dec_kind}/{emb_kind}): {dec_bytes/1048576:.2f} MiB")
    print(f"  sub+norms+mel: {other_bytes/1048576:.2f} MiB")
    print(f"  TOTAL ON DISK: {tot_mib:.2f} MiB ({len(buf)/1e6:.2f} MB) vs 913.0 MB original ({913.0/(len(buf)/1e6):.2f}x smaller!)")

if __name__ == "__main__":
    main()
