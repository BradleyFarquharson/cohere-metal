// Fast Native Metal 4 packed NF2/NF3/NF4 + Walsh-Hadamard H32 kernels and tiled streaming subsampler
// for CohereMetal's ultra-compact mode (`weights.compact.bin`, 133-175 MiB on disk).
//
// Key Apple M5 Pro optimizations:
//   1. `rmsnorm_h32` + `hadamard32_inplace` rotate activations ONCE (not 12-36x redundantly per GEMM N-tile!),
//      eliminating `A_tg` completely so `gemm_nf` streams `X` straight from device/L2 into M5's `matmul2d`!
//   2. Pure 32-bit `lo24/hi24` NF3 extraction (zero 64-bit `ulong` shift emulation).
//   3. Direct constant-table lookup (faster than cross-lane `simd_shuffle` on Apple GPU!).
//   4. Single-pass `gemv_nf` with pre-Hadamard RMSNorm `inv` scaling (no fp16 overflow on dec.norm max=156).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant int C_EPI [[function_constant(0)]];
constant bool C_HAS_BIAS [[function_constant(1)]];
constant bool C_NORM [[function_constant(2)]];
constant bool C_SKIP_INV [[function_constant(3)]];
constant bool C_TRELLIS_SET [[function_constant(4)]];
constant bool C_TRELLIS = is_function_constant_defined(C_TRELLIS_SET) && C_TRELLIS_SET;

constant int CEPI_STORE = 0, CEPI_SWIGLU = 1, CEPI_GLU = 2, CEPI_SILU = 3, CEPI_RESIDUAL = 4, CEPI_FLOAT = 5, CEPI_ARGMAX = 6;

constant half CB_NF2[4] = { -1.5104h, -0.4528h, 0.4528h, 1.5104h };
constant half CB_NF3[8] = { -2.1519h, -1.3439h, -0.7560h, -0.2451h, 0.2451h, 0.7560h, 1.3439h, 2.1519h };
constant half CB_NF4[16] = { -2.7326h, -2.0690h, -1.6180h, -1.2562h, -0.9424h, -0.6568h, -0.3881h, -0.1284h,
                              0.1284h,  0.3881h,  0.6568h,  0.9424h,  1.2562h,  1.6180h,  2.0690h,  2.7326h };

inline float c_silu(float x) { return x / (1.0f + exp(-x)); }
inline float c_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float hadamard32(float v, uint lane) {
    _Pragma("unroll")
    for (int bit = 1; bit < 32; bit <<= 1) {
        float o = simd_shuffle_xor(v, bit);
        v = (lane & bit) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663689f;
}

struct CompactGemmParams { int M, N, K; float scale; };
struct CompactDecState { int pos, done, step, maxLen, eos; };
struct CompactGemvParams { int N, K, M; float scale, eps; };
struct CompactArgmaxPair { float val; int idx; };
struct CompactIndirectArgs { uint x, y, z; };

kernel void rmsnorm_h32_rows(device const float *x [[buffer(0)]],
                             device const float *w [[buffer(1)]],
                             device half *y [[buffer(2)]],
                             constant int &D [[buffer(3)]],
                             constant float &eps [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[2];
    device const float *xr = x + row * D;
    device half *yr = y + row * D;
    float ss = 0.0f;
    for (int i = int(sg) * 32 + int(lane); i < D; i += 64) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((part[0] + part[1]) / float(D) + eps);
    for (int base = int(sg) * 32; base < D; base += 64) {
        const int i = base + int(lane);
        yr[i] = half(hadamard32(xr[i] * inv * w[i], lane));
    }
}

kernel void hadamard32_inplace(device half *x [[buffer(0)]],
                               constant int &totalBlocks32 [[buffer(1)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    const int blk = int(tg) * 8 + int(sg);
    if (blk >= totalBlocks32) return;
    device half *p = x + blk * 32;
    p[lane] = half(hadamard32(float(p[lane]), lane));
}

template <int BITS>
inline void unpack_quarter_g64(device const uint *codes, half s, uint gIdx, uint qtr, threadgroup half4 *dst4) {
    if (BITS == 2) {
        const uint w = codes[gIdx * 4 + qtr];
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            const uint b = w >> (8 * j);
            dst4[j] = half4(CB_NF2[b & 3], CB_NF2[(b >> 2) & 3], CB_NF2[(b >> 4) & 3], CB_NF2[(b >> 6) & 3]) * s;
        }
    } else if (BITS == 3) {
        const uint w0 = (qtr * 3) >> 1;
        const uint base = gIdx * 6 + w0;
        const uint u0 = codes[base], u1 = codes[base + 1];
        const uint lo24 = (qtr & 1) ? ((u0 >> 16) | (u1 << 16)) : u0;
        const uint hi24 = (qtr & 1) ? (u1 >> 8) : ((u0 >> 24) | (u1 << 8));
        dst4[0] = half4(CB_NF3[lo24 & 7],         CB_NF3[(lo24 >> 3) & 7],  CB_NF3[(lo24 >> 6) & 7],  CB_NF3[(lo24 >> 9) & 7]) * s;
        dst4[1] = half4(CB_NF3[(lo24 >> 12) & 7], CB_NF3[(lo24 >> 15) & 7], CB_NF3[(lo24 >> 18) & 7], CB_NF3[(lo24 >> 21) & 7]) * s;
        dst4[2] = half4(CB_NF3[hi24 & 7],         CB_NF3[(hi24 >> 3) & 7],  CB_NF3[(hi24 >> 6) & 7],  CB_NF3[(hi24 >> 9) & 7]) * s;
        dst4[3] = half4(CB_NF3[(hi24 >> 12) & 7], CB_NF3[(hi24 >> 15) & 7], CB_NF3[(hi24 >> 18) & 7], CB_NF3[(hi24 >> 21) & 7]) * s;
    } else {
        const uint base = gIdx * 8 + qtr * 2;
        const uint u0 = codes[base], u1 = codes[base + 1];
        dst4[0] = half4(CB_NF4[u0 & 15],          CB_NF4[(u0 >> 4) & 15],  CB_NF4[(u0 >> 8) & 15],   CB_NF4[(u0 >> 12) & 15]) * s;
        dst4[1] = half4(CB_NF4[(u0 >> 16) & 15],  CB_NF4[(u0 >> 20) & 15], CB_NF4[(u0 >> 24) & 15],  CB_NF4[(u0 >> 28) & 15]) * s;
        dst4[2] = half4(CB_NF4[u1 & 15],          CB_NF4[(u1 >> 4) & 15],  CB_NF4[(u1 >> 8) & 15],   CB_NF4[(u1 >> 12) & 15]) * s;
        dst4[3] = half4(CB_NF4[(u1 >> 16) & 15],  CB_NF4[(u1 >> 20) & 15], CB_NF4[(u1 >> 24) & 15],  CB_NF4[(u1 >> 28) & 15]) * s;
    }
}

// Zero-A_tg Metal 4 Tensor-Op Packed GEMM: X is already H32-rotated!
template <int TM, int TN, int NSG, int BITS>
kernel void gemm_nf(device const half *X [[buffer(0)]],
                    device const uint *codes [[buffer(1)]],
                    device const half *scales [[buffer(2)]],
                    device const float *bias [[buffer(3)]],
                    device void *out [[buffer(4)]],
                    constant CompactGemmParams &p [[buffer(5)]],
                    threadgroup half *B_tg [[threadgroup(0)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BK = 64;
    constexpr int TPG = NSG * 32;
    constexpr int QUARTERS = TN * 4;
    const bool paired = C_EPI == CEPI_SWIGLU || C_EPI == CEPI_GLU;
    const int m0 = int(tg.y) * TM, n0 = int(tg.x) * TN;
    const int nGroups = p.K >> 6;
    const int totalN = paired ? 2 * p.N : p.N;

    threadgroup half *B2_tg = paired ? (B_tg + TN * BK) : B_tg;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)X, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B_tg, dextents<int32_t, 2>(BK, TN));
    auto tB2 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B2_tg, dextents<int32_t, 2>(BK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX0 = tX.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tB), float>();
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tB2), float>();
    if (paired) {
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i) acc2[i] = 0.0f;
    }

    for (int g = 0; g < nGroups; ++g) {
        const int k0 = g << 6;
        auto mX = tX.slice(k0, m0);

        _Pragma("unroll")
        for (int qIdx = int(tid); qIdx < QUARTERS; qIdx += TPG) {
            const uint rowLoc = uint(qIdx) >> 2;
            const uint qtr = uint(qIdx) & 3;
            const int nRow = n0 + int(rowLoc);
            threadgroup half4 *dst4 = (threadgroup half4 *)(B_tg + rowLoc * BK + qtr * 16);
            if (nRow < totalN) {
                const uint gIdx = uint(nRow) * uint(nGroups) + uint(g);
                unpack_quarter_g64<BITS>(codes, scales[gIdx], gIdx, qtr, dst4);
            } else {
                dst4[0] = 0; dst4[1] = 0; dst4[2] = 0; dst4[3] = 0;
            }
            if (paired) {
                const int nRow2 = nRow + p.N;
                threadgroup half4 *dst4_2 = (threadgroup half4 *)(B2_tg + rowLoc * BK + qtr * 16);
                if (nRow2 < totalN) {
                    const uint gIdx2 = uint(nRow2) * uint(nGroups) + uint(g);
                    unpack_quarter_g64<BITS>(codes, scales[gIdx2], gIdx2, qtr, dst4_2);
                } else {
                    dst4_2[0] = 0; dst4_2[1] = 0; dst4_2[2] = 0; dst4_2[3] = 0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mX, tB, acc);
        if (paired) op.run(mX, tB2, acc2);
        if (g + 1 < nGroups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);
    if (paired) {
        device half *Y = (device half *)out;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0], m = m0 + idx[1];
            if (!inside && (n >= p.N || m >= p.M)) continue;
            float a = acc[i], b = acc2[i];
            if (C_HAS_BIAS) { a += bias[n]; b += bias[n + p.N]; }
            Y[m * p.N + n] = half(C_EPI == CEPI_SWIGLU ? c_silu(a) * b : a * c_sigmoid(b));
        }
        return;
    }

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0], m = m0 + idx[1];
        if (!inside && (n >= p.N || m >= p.M)) continue;
        float y = acc[i];
        if (C_HAS_BIAS) y += bias[n];
        if (C_EPI == CEPI_RESIDUAL) {
            ((device float *)out)[m * p.N + n] += p.scale * y;
        } else if (C_EPI == CEPI_FLOAT) {
            ((device float *)out)[m * p.N + n] = y;
        } else {
            ((device half *)out)[m * p.N + n] = half(C_EPI == CEPI_SILU ? c_silu(y) : y);
        }
    }
}

template [[host_name("gemm_nf2_16x32_4")]] kernel void gemm_nf<16, 32, 4, 2>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf2_32x32_4")]] kernel void gemm_nf<32, 32, 4, 2>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf2_32x64_4")]] kernel void gemm_nf<32, 64, 4, 2>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf2_64x32_4")]] kernel void gemm_nf<64, 32, 4, 2>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf2_64x64_4")]] kernel void gemm_nf<64, 64, 4, 2>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf3_16x32_4")]] kernel void gemm_nf<16, 32, 4, 3>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf3_32x32_4")]] kernel void gemm_nf<32, 32, 4, 3>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf3_32x64_4")]] kernel void gemm_nf<32, 64, 4, 3>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf3_64x32_4")]] kernel void gemm_nf<64, 32, 4, 3>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf3_64x64_4")]] kernel void gemm_nf<64, 64, 4, 3>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf4_16x32_4")]] kernel void gemm_nf<16, 32, 4, 4>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf4_32x32_4")]] kernel void gemm_nf<32, 32, 4, 4>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf4_32x64_4")]] kernel void gemm_nf<32, 64, 4, 4>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf4_64x32_4")]] kernel void gemm_nf<64, 32, 4, 4>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);
template [[host_name("gemm_nf4_64x64_4")]] kernel void gemm_nf<64, 64, 4, 4>(
    device const half *, device const uint *, device const half *, device const float *, device void *, constant CompactGemmParams &, threadgroup half *, uint2, uint);

// Trellis-coded weights (tools/trellis.py), 2 or 3 bits each. A weight's value is looked up with 8 bits: its own, and
// those of the weights above it in the same column (3 rows up at 2 bits, 2 at 3 bits). They are all in the file already,
// so every row can be unpacked on its own. Above the first row there are zeros.
//   codes   per 64 weights: 4 words with the low 2 bits, 16 weights to a word; at 3 bits, 2 more words with the third bit
//   scales  one signed byte per 64 weights: log2 of the scale, in eighths
//   book    256 values
inline float trellis_scale(device const char *scales, uint g) {
    return exp2(float(scales[g]) * 0.125f);
}

template <int BITS>
inline half4x4 trellis16(device const uint *codes, constant half *book, uint g, uint qtr, uint per, uint row) {
    uchar4 b[4];  // b[m] holds the windows of weights m, m + 4, m + 8 and m + 12
    if (BITS == 2) {
        const uint at = g * 4 + qtr, up = per * 4;
        const uint w0 = codes[at];
        const uint w1 = row > 0 ? codes[at - up] : 0u;
        const uint w2 = row > 1 ? codes[at - 2 * up] : 0u;
        const uint w3 = row > 2 ? codes[at - 3 * up] : 0u;
        const uint even01 = (w0 & 0x33333333u) | ((w1 & 0x33333333u) << 2), odd01 = ((w0 >> 2) & 0x33333333u) | (w1 & 0xCCCCCCCCu);
        const uint even23 = (w2 & 0x33333333u) | ((w3 & 0x33333333u) << 2), odd23 = ((w2 >> 2) & 0x33333333u) | (w3 & 0xCCCCCCCCu);
        b[0] = as_type<uchar4>((even01 & 0x0F0F0F0Fu) | ((even23 & 0x0F0F0F0Fu) << 4));
        b[1] = as_type<uchar4>((odd01 & 0x0F0F0F0Fu) | ((odd23 & 0x0F0F0F0Fu) << 4));
        b[2] = as_type<uchar4>(((even01 >> 4) & 0x0F0F0F0Fu) | (even23 & 0xF0F0F0F0u));
        b[3] = as_type<uchar4>(((odd01 >> 4) & 0x0F0F0F0Fu) | (odd23 & 0xF0F0F0F0u));
    } else {
        const uint at = g * 6, up = per * 6, hi = 4 + (qtr >> 1), sh = (qtr & 1) * 4;
        const uint l0 = codes[at + qtr], h0 = codes[at + hi] >> sh;
        const uint l1 = row > 0 ? codes[at - up + qtr] : 0u, h1 = row > 0 ? codes[at - up + hi] >> sh : 0u;
        const uint l2 = row > 1 ? codes[at - 2 * up + qtr] : 0u;
        _Pragma("unroll")
        for (uint m = 0; m < 4; ++m)
            b[m] = as_type<uchar4>(((l0 >> (2 * m)) & 0x03030303u) | (((h0 >> m) & 0x01010101u) << 2)
                                   | (((l1 >> (2 * m)) & 0x03030303u) << 3) | (((h1 >> m) & 0x01010101u) << 5)
                                   | (((l2 >> (2 * m)) & 0x03030303u) << 6));
    }
    half4x4 v;
    _Pragma("unroll")
    for (int j = 0; j < 4; ++j) v[j] = half4(book[b[0][j]], book[b[1][j]], book[b[2][j]], book[b[3][j]]);
    return v;
}

template <int BITS>
inline float dot_trellis64(device const uint *codes, constant half *book, float s, uint g, uint per, uint row,
                           threadgroup const half4 *xg4) {
    float acc = 0.0f;
    _Pragma("unroll")
    for (uint q = 0; q < 4; ++q) {
        const half4x4 v = trellis16<BITS>(codes, book, g, q, per, row);
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) acc += dot(float4(v[j]), float4(xg4[q * 4 + j]));
    }
    return acc * s;
}

// Pure 32-bit NF dot product with direct constant-table lookup (zero ulong, zero simd_shuffle!)
template <int BITS>
inline float dot_group64_h4(device const uint *codes, float s, uint gIdx, threadgroup const half4 *xg4) {
    float acc = 0.0f;
    if (BITS == 2) {
        _Pragma("unroll")
        for (int q = 0; q < 4; ++q) {
            const uint w = codes[gIdx * 4 + q];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j) {
                const uint b = w >> (8 * j);
                float4 wv = float4(CB_NF2[b & 3], CB_NF2[(b >> 2) & 3], CB_NF2[(b >> 4) & 3], CB_NF2[(b >> 6) & 3]);
                acc += dot(wv, float4(xg4[q * 4 + j]));
            }
        }
    } else if (BITS == 3) {
        const uint base = gIdx * 6;
        const uint u0 = codes[base], u1 = codes[base + 1], u2 = codes[base + 2];
        const uint u3 = codes[base + 3], u4 = codes[base + 4], u5 = codes[base + 5];
        const uint chunks[8] = {
            u0, (u0 >> 24) | (u1 << 8), (u1 >> 16) | (u2 << 16), u2 >> 8,
            u3, (u3 >> 24) | (u4 << 8), (u4 >> 16) | (u5 << 16), u5 >> 8
        };
        _Pragma("unroll")
        for (int c = 0; c < 8; ++c) {
            const uint ch = chunks[c];
            float4 w0 = float4(CB_NF3[ch & 7], CB_NF3[(ch >> 3) & 7], CB_NF3[(ch >> 6) & 7], CB_NF3[(ch >> 9) & 7]);
            float4 w1 = float4(CB_NF3[(ch >> 12) & 7], CB_NF3[(ch >> 15) & 7], CB_NF3[(ch >> 18) & 7], CB_NF3[(ch >> 21) & 7]);
            acc += dot(w0, float4(xg4[c * 2])) + dot(w1, float4(xg4[c * 2 + 1]));
        }
    } else {
        const uint base = gIdx * 8;
        _Pragma("unroll")
        for (int q = 0; q < 8; ++q) {
            const uint w = codes[base + q];
            float4 w0 = float4(CB_NF4[w & 15], CB_NF4[(w >> 4) & 15], CB_NF4[(w >> 8) & 15], CB_NF4[(w >> 12) & 15]);
            float4 w1 = float4(CB_NF4[(w >> 16) & 15], CB_NF4[(w >> 20) & 15], CB_NF4[(w >> 24) & 15], CB_NF4[(w >> 28) & 15]);
            acc += dot(w0, float4(xg4[q * 2])) + dot(w1, float4(xg4[q * 2 + 1]));
        }
    }
    return acc * s;
}

template <int BITS, int GV_ROWS, int NSG>
kernel void gemv_nf(device const uint *codes [[buffer(0)]],
                    device const void *xin [[buffer(1)]],
                    device const half *scales [[buffer(2)]],
                    device void *out [[buffer(3)]],
                    constant CompactGemvParams &p [[buffer(4)]],
                    device const CompactDecState *st [[buffer(5)]],
                    device const float *normW [[buffer(6)]],
                    constant half *book [[buffer(7), function_constant(C_TRELLIS)]],
                    threadgroup half *x_tg [[threadgroup(0)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float ss_part[NSG];
    threadgroup CompactArgmaxPair tgArg[NSG];

    const bool paired = C_EPI == CEPI_SWIGLU;
    const int nGroups = p.K >> 6;
    const uint sub = lane >> 4;
    const uint slane = lane & 15;
    const int row0 = int(((tg * NSG + sg) * 2 + sub) * GV_ROWS);

    for (int v = 0; v < p.M; ++v) {
        if (C_NORM) {
            constexpr int PER = 1024 / (NSG * 32);
            float reg[PER];
            float ss = 0.0f;
            device const float *xv = (device const float *)xin + v * p.K;
            _Pragma("unroll")
            for (int r = 0; r < PER; ++r) {
                const int idx = (r * NSG + int(sg)) * 32 + int(lane);
                const float val = xv[idx];
                reg[r] = val;
                ss += val * val;
            }
            ss = simd_sum(ss);
            if (lane == 0) ss_part[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (lane < NSG) ? ss_part[lane] : 0.0f;
            tot = simd_sum(tot);
            const float inv = rsqrt(tot / float(p.K) + p.eps);
            _Pragma("unroll")
            for (int r = 0; r < PER; ++r) {
                const int idx = (r * NSG + int(sg)) * 32 + int(lane);
                x_tg[idx] = half(hadamard32(reg[r] * inv * normW[idx], lane));
            }
        } else {
            device const half *xv = (device const half *)xin + v * p.K;
            for (int base = int(sg) * 32; base < p.K; base += NSG * 32) {
                const int idx = base + int(lane);
                x_tg[idx] = half(hadamard32(float(xv[idx]), lane));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[GV_ROWS], acc2[GV_ROWS];
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) { acc[r] = 0.0f; acc2[r] = 0.0f; }

        for (int g = int(slane); g < nGroups; g += 16) {
            threadgroup const half4 *xg4 = (threadgroup const half4 *)(x_tg + (g << 6));
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                const int row = row0 + r;
                if (row < p.N) {
                    const uint gIdx = uint(row) * uint(nGroups) + uint(g);
                    const uint gIdx2 = uint(row + p.N) * uint(nGroups) + uint(g);
                    if (C_TRELLIS) {
                        device const char *sc = (device const char *)scales;
                        acc[r] += dot_trellis64<BITS>(codes, book, trellis_scale(sc, gIdx), gIdx, uint(nGroups), uint(row), xg4);
                        if (paired)
                            acc2[r] += dot_trellis64<BITS>(codes, book, trellis_scale(sc, gIdx2), gIdx2, uint(nGroups),
                                                           uint(row + p.N), xg4);
                    } else {
                        acc[r] += dot_group64_h4<BITS>(codes, float(scales[gIdx]), gIdx, xg4);
                        if (paired) acc2[r] += dot_group64_h4<BITS>(codes, float(scales[gIdx2]), gIdx2, xg4);
                    }
                }
            }
        }
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            _Pragma("unroll")
            for (int off = 8; off > 0; off >>= 1) {
                acc[r] += simd_shuffle_xor(acc[r], off);
                if (paired) acc2[r] += simd_shuffle_xor(acc2[r], off);
            }
        }

        if (C_EPI == CEPI_ARGMAX) {
            float myV = -INFINITY;
            int myI = 0x7FFFFFFF;
            if (slane == 0) {
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    const int row = row0 + r;
                    if (row < p.N && (acc[r] > myV || (acc[r] == myV && row < myI))) { myV = acc[r]; myI = row; }
                }
            }
            _Pragma("unroll")
            for (int off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(myV, off);
                int oi = simd_shuffle_down(myI, off);
                if (ov > myV || (ov == myV && oi < myI)) { myV = ov; myI = oi; }
            }
            if (lane == 0) tgArg[sg] = { myV, myI };
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float bv = lane < NSG ? tgArg[lane].val : -INFINITY;
                int bi = lane < NSG ? tgArg[lane].idx : 0x7FFFFFFF;
                _Pragma("unroll")
                for (int off = NSG / 2; off > 0; off >>= 1) {
                    float ov = simd_shuffle_down(bv, off);
                    int oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) ((device CompactArgmaxPair *)out)[tg] = { bv, bi };
            }
        } else if (slane == 0) {
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                const int row = row0 + r;
                if (row >= p.N) continue;
                const float y = acc[r];
                const int o = v * p.N + row;
                if (C_EPI == CEPI_SWIGLU) {
                    ((device half *)out)[o] = half(c_silu(y) * acc2[r]);
                } else if (C_EPI == CEPI_RESIDUAL) {
                    ((device float *)out)[o] += y;
                } else if (C_EPI == CEPI_FLOAT) {
                    ((device float *)out)[o] = y;
                } else {
                    ((device half *)out)[o] = half(y);
                }
            }
        }
        if (v + 1 < p.M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("gemv_nf2_r1_s4")]] kernel void gemv_nf<2, 1, 4>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf2_r1_s2")]] kernel void gemv_nf<2, 1, 2>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf2_r4_s8")]] kernel void gemv_nf<2, 4, 8>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf2_r2_s8")]] kernel void gemv_nf<2, 2, 8>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf3_r1_s2")]] kernel void gemv_nf<3, 1, 2>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf3_r1_s4")]] kernel void gemv_nf<3, 1, 4>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf3_r2_s8")]] kernel void gemv_nf<3, 2, 8>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf3_r4_s8")]] kernel void gemv_nf<3, 4, 8>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);
template [[host_name("gemv_nf4_r4_s8")]] kernel void gemv_nf<4, 4, 8>(
    device const uint *, device const void *, device const half *, device void *, constant CompactGemvParams &, device const CompactDecState *, device const float *, constant half *, threadgroup half *, uint, uint, uint, uint);

inline void write_embed_row_nf3(device const uint *codes, device const half *scales, int tokId,
                                device float *xRow, uint sg, uint lane)
{
    _Pragma("unroll")
    for (int blk = 0; blk < 4; ++blk) {
        const int b32 = int(sg) * 4 + blk;
        const int g = b32 >> 1;
        const int half64 = b32 & 1;
        const uint gIdx = uint(tokId) * 16u + uint(g);
        const float s = float(scales[gIdx]);
        const uint bitPos = (uint(half64) * 32u + lane) * 3u;
        const uint wi = bitPos >> 5, sh = bitPos & 31u;
        uint idx = (codes[gIdx * 6u + wi] >> sh) & 7u;
        if (sh > 29u) idx |= (codes[gIdx * 6u + wi + 1u] << (32u - sh)) & 7u;
        xRow[b32 * 32 + int(lane)] = hadamard32(float(CB_NF3[idx]) * s, lane);
    }
}

kernel void dec_embed_nf3(device const uint *codes [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const int *tokens [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          device const CompactDecState *st [[buffer(4)]],
                          constant int &M [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done || int(row) >= M) return;
    write_embed_row_nf3(codes, scales, tokens[st->pos - (M - 1) + int(row)], x + int(row) * 1024, sg, lane);
}

kernel void dec_next_nf3(device const CompactArgmaxPair *pairs [[buffer(0)]],
                         device int *tokens [[buffer(1)]],
                         device CompactDecState *st [[buffer(2)]],
                         constant int &numPairs [[buffer(3)]],
                         device const uint *embedCodes [[buffer(4)]],
                         device const half *embedScales [[buffer(5)]],
                         device float *x [[buffer(6)]],
                         device CompactIndirectArgs *indirectArgs [[buffer(7)]],
                         constant int &numIndirect [[buffer(8)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int nextTok, finished = 0;
    const int pos = st->pos;
    float best = -INFINITY;
    int idx = 0x7FFFFFFF;
    for (int i = int(tid); i < numPairs; i += 256) {
        const CompactArgmaxPair ap = pairs[i];
        if (ap.val > best || (ap.val == best && ap.idx < idx)) { best = ap.val; idx = ap.idx; }
    }
    _Pragma("unroll")
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = lane < 8 ? bv[lane] : -INFINITY;
        idx = lane < 8 ? bi[lane] : 0x7FFFFFFF;
        _Pragma("unroll")
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best, off);
            const int oi = simd_shuffle_down(idx, off);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) {
            tokens[pos + 1] = idx;
            nextTok = idx;
            finished = idx == st->eos || pos + 2 >= st->maxLen;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (finished) {
        if (tid == 0) st->done = 1;
        if (int(tid) < numIndirect) indirectArgs[tid] = { 0, 0, 0 };
        return;
    }
    write_embed_row_nf3(embedCodes, embedScales, nextTok, x, sg, lane);
    if (tid == 0) st->pos = pos + 1;
}

inline void write_embed_row_nf4(device const uint *codes, device const half *scales, int tokId,
                                device float *xRow, uint sg, uint lane)
{
    _Pragma("unroll")
    for (int blk = 0; blk < 4; ++blk) {
        const int b32 = int(sg) * 4 + blk;
        const int g = b32 >> 1;
        const int half64 = b32 & 1;
        const uint gIdx = uint(tokId) * 16u + uint(g);
        const float s = float(scales[gIdx]);
        const uint w = codes[gIdx * 8u + uint(half64) * 4u + (lane >> 3)];
        const uint idx = (w >> ((lane & 7) * 4)) & 15;
        xRow[b32 * 32 + int(lane)] = hadamard32(float(CB_NF4[idx]) * s, lane);
    }
}

kernel void dec_embed_nf4(device const uint *codes [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const int *tokens [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          device const CompactDecState *st [[buffer(4)]],
                          constant int &M [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done || int(row) >= M) return;
    const int tok = tokens[st->pos - (M - 1) + int(row)];
    write_embed_row_nf4(codes, scales, tok, x + int(row) * 1024, sg, lane);
}

kernel void dec_next_nf4(device const CompactArgmaxPair *pairs [[buffer(0)]],
                         device int *tokens [[buffer(1)]],
                         device CompactDecState *st [[buffer(2)]],
                         constant int &numPairs [[buffer(3)]],
                         device const uint *embedCodes [[buffer(4)]],
                         device const half *embedScales [[buffer(5)]],
                         device float *x [[buffer(6)]],
                         device CompactIndirectArgs *indirectArgs [[buffer(7)]],
                         constant int &numIndirect [[buffer(8)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int nextTok, finished = 0;
    const int pos = st->pos;
    float best = -INFINITY;
    int idx = 0x7FFFFFFF;
    for (int i = int(tid); i < numPairs; i += 256) {
        const CompactArgmaxPair ap = pairs[i];
        if (ap.val > best || (ap.val == best && ap.idx < idx)) { best = ap.val; idx = ap.idx; }
    }
    _Pragma("unroll")
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = lane < 8 ? bv[lane] : -INFINITY;
        idx = lane < 8 ? bi[lane] : 0x7FFFFFFF;
        _Pragma("unroll")
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best, off);
            const int oi = simd_shuffle_down(idx, off);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) {
            tokens[pos + 1] = idx;
            nextTok = idx;
            finished = idx == st->eos || pos + 2 >= st->maxLen;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (finished) {
        if (tid == 0) st->done = 1;
        if (int(tid) < numIndirect) indirectArgs[tid] = { 0, 0, 0 };
        return;
    }
    write_embed_row_nf4(embedCodes, embedScales, nextTok, x, sg, lane);
    if (tid == 0) st->pos = pos + 1;
}

template <int BITS>
inline void write_embed_row_tr(device const uint *codes, device const char *scales, constant half *book,
                               int tokId, device float *xRow, uint sg, uint lane)
{
    _Pragma("unroll")
    for (int blk = 0; blk < 4; ++blk) {
        const uint b32 = sg * 4 + uint(blk), g = uint(tokId) * 16u + (b32 >> 1), w = (b32 & 1) * 32 + lane;
        const half4x4 v = trellis16<BITS>(codes, book, g, w >> 4, 16, uint(tokId));
        const float s = trellis_scale(scales, g);
        xRow[b32 * 32 + lane] = hadamard32(float(v[(w >> 2) & 3][w & 3]) * s, lane);
    }
}

template <int BITS>
kernel void dec_embed_tr(device const uint *codes [[buffer(0)]],
                          device const char *scales [[buffer(1)]],
                          device const int *tokens [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          device const CompactDecState *st [[buffer(4)]],
                          constant int &M [[buffer(5)]],
                          constant half *book [[buffer(9)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done || int(row) >= M) return;
    const int tok = tokens[st->pos - (M - 1) + int(row)];
    write_embed_row_tr<BITS>(codes, scales, book, tok, x + int(row) * 1024, sg, lane);
}

template <int BITS>
kernel void dec_next_tr(device const CompactArgmaxPair *pairs [[buffer(0)]],
                         device int *tokens [[buffer(1)]],
                         device CompactDecState *st [[buffer(2)]],
                         constant int &numPairs [[buffer(3)]],
                         device const uint *embedCodes [[buffer(4)]],
                         device const char *embedScales [[buffer(5)]],
                         device float *x [[buffer(6)]],
                         device CompactIndirectArgs *indirectArgs [[buffer(7)]],
                         constant int &numIndirect [[buffer(8)]],
                         constant half *book [[buffer(9)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int nextTok, finished = 0;
    const int pos = st->pos;
    float best = -INFINITY;
    int idx = 0x7FFFFFFF;
    for (int i = int(tid); i < numPairs; i += 256) {
        const CompactArgmaxPair ap = pairs[i];
        if (ap.val > best || (ap.val == best && ap.idx < idx)) { best = ap.val; idx = ap.idx; }
    }
    _Pragma("unroll")
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = lane < 8 ? bv[lane] : -INFINITY;
        idx = lane < 8 ? bi[lane] : 0x7FFFFFFF;
        _Pragma("unroll")
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best, off);
            const int oi = simd_shuffle_down(idx, off);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) {
            tokens[pos + 1] = idx;
            nextTok = idx;
            finished = idx == st->eos || pos + 2 >= st->maxLen;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (finished) {
        if (tid == 0) st->done = 1;
        if (int(tid) < numIndirect) indirectArgs[tid] = { 0, 0, 0 };
        return;
    }
    write_embed_row_tr<BITS>(embedCodes, embedScales, book, nextTok, x, sg, lane);
    if (tid == 0) st->pos = pos + 1;
}

template [[host_name("dec_embed_tr2")]] kernel void dec_embed_tr<2>(device const uint *, device const char *, device const int *, device float *,
    device const CompactDecState *, constant int &, constant half *, uint, uint, uint);
template [[host_name("dec_next_tr2")]] kernel void dec_next_tr<2>(device const CompactArgmaxPair *, device int *, device CompactDecState *, constant int &,
    device const uint *, device const char *, device float *, device CompactIndirectArgs *, constant int &, constant half *, uint, uint, uint);
template [[host_name("dec_embed_tr3")]] kernel void dec_embed_tr<3>(device const uint *, device const char *, device const int *, device float *,
    device const CompactDecState *, constant int &, constant half *, uint, uint, uint);
template [[host_name("dec_next_tr3")]] kernel void dec_next_tr<3>(device const CompactArgmaxPair *, device int *, device CompactDecState *, constant int &,
    device const uint *, device const char *, device float *, device CompactIndirectArgs *, constant int &, constant half *, uint, uint, uint);

kernel void sub_conv0_tile(device const float *mel [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device const float *b [[buffer(2)]],
                           device half *y [[buffer(3)]],
                           constant int4 &dims [[buffer(4)]],
                           device const float2 *stats [[buffer(5)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]])
{
    const int c = int(tid), f0 = int(tg.y) * 4, tLoc = int(tg.z);
    if (tLoc >= dims.z) return;
    const int tGlob = dims.y + tLoc;
    threadgroup float patch[3][9];
    if (tid < 27) {
        const int dt = int(tid) / 9, df = int(tid) % 9;
        const int ti = 2 * tGlob + dt - 1, fi = 2 * f0 + df - 1;
        patch[dt][df] = (ti >= 0 && ti < dims.x && fi >= 0 && fi < 128)
            ? (mel[ti * 128 + fi] - stats[fi].x) * stats[fi].y : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float bc = b[c];
    float wk[9];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) wk[k] = w[k * 256 + c];
    _Pragma("unroll")
    for (int u = 0; u < 4; ++u) {
        const int f = f0 + u;
        float acc = bc;
        _Pragma("unroll")
        for (int dt = 0; dt < 3; ++dt) {
            _Pragma("unroll")
            for (int df = 0; df < 3; ++df) acc += wk[dt * 3 + df] * patch[dt][2 * u + df];
        }
        y[(tLoc * 64 + f) * 256 + c] = half(c_silu(acc));
    }
}

kernel void sub_dw_tile(device const half *x [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device const float *b [[buffer(2)]],
                        device half *y [[buffer(3)]],
                        constant int4 &dims [[buffer(4)]],
                        constant int &to_0 [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]])
{
    const int c = int(tid), f0 = int(tg.y) * 4, tLoc = int(tg.z);
    const int Ti = dims.x, ti_0 = dims.y, ToLen = dims.z, Fi = dims.w, Fo = Fi >> 1;
    if (tLoc >= ToLen || f0 >= Fo) return;
    const int tGlob = to_0 + tLoc;
    const float bc = b[c];
    float wk[9];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) wk[k] = w[k * 256 + c];
    float acc[4] = { bc, bc, bc, bc };
    _Pragma("unroll")
    for (int dt = 0; dt < 3; ++dt) {
        const int tiGlob = 2 * tGlob + dt - 1;
        if (tiGlob < 0 || tiGlob >= Ti) continue;
        const int tiLoc = tiGlob - ti_0;
        float row[9];
        _Pragma("unroll")
        for (int df = 0; df < 9; ++df) {
            const int fi = 2 * f0 + df - 1;
            row[df] = (fi >= 0 && fi < Fi) ? float(x[(tiLoc * Fi + fi) * 256 + c]) : 0.0f;
        }
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            acc[u] += wk[dt * 3 + 0] * row[2 * u + 0]
                    + wk[dt * 3 + 1] * row[2 * u + 1]
                    + wk[dt * 3 + 2] * row[2 * u + 2];
        }
    }
    _Pragma("unroll")
    for (int u = 0; u < 4; ++u) y[(tLoc * Fo + (f0 + u)) * 256 + c] = half(acc[u]);
}

// ============================================================================
// SLC-Resident Micro-Dequantization into a single reusable 12 MiB FP16 scratch
// buffer, feeding Kernels.metal's peak-throughput dynamic_extent Metal 4 GEMM!
// ============================================================================

template <int BITS>
kernel void dequant_nf_to_f16(device const uint *codes [[buffer(0)]],
                              device const half *scales [[buffer(1)]],
                              device half *out [[buffer(2)]],
                              constant int &nGroups [[buffer(3)]],
                              uint gid [[thread_position_in_grid]])
{
    const uint gIdx = gid >> 2;
    if (int(gIdx) >= nGroups) return;
    const uint qtr = gid & 3;
    const half s = scales[gIdx];
    device half4 *dst4 = (device half4 *)(out + size_t(gIdx) * 64 + qtr * 16);
    if (BITS == 2) {
        const uint w = codes[gIdx * 4 + qtr];
        dst4[0] = half4(CB_NF2[w & 3],         CB_NF2[(w >> 2) & 3],  CB_NF2[(w >> 4) & 3],  CB_NF2[(w >> 6) & 3]) * s;
        dst4[1] = half4(CB_NF2[(w >> 8) & 3],  CB_NF2[(w >> 10) & 3], CB_NF2[(w >> 12) & 3], CB_NF2[(w >> 14) & 3]) * s;
        dst4[2] = half4(CB_NF2[(w >> 16) & 3], CB_NF2[(w >> 18) & 3], CB_NF2[(w >> 20) & 3], CB_NF2[(w >> 22) & 3]) * s;
        dst4[3] = half4(CB_NF2[(w >> 24) & 3], CB_NF2[(w >> 26) & 3], CB_NF2[(w >> 28) & 3], CB_NF2[(w >> 30) & 3]) * s;
    } else if (BITS == 3) {
        const uint base = gIdx * 6 + ((qtr * 3) >> 1);
        const uint u0 = codes[base], u1 = codes[base + 1];
        const uint lo24 = (qtr & 1) ? ((u0 >> 16) | (u1 << 16)) : u0;
        const uint hi24 = (qtr & 1) ? (u1 >> 8) : ((u0 >> 24) | (u1 << 8));
        dst4[0] = half4(CB_NF3[lo24 & 7],         CB_NF3[(lo24 >> 3) & 7],  CB_NF3[(lo24 >> 6) & 7],  CB_NF3[(lo24 >> 9) & 7]) * s;
        dst4[1] = half4(CB_NF3[(lo24 >> 12) & 7], CB_NF3[(lo24 >> 15) & 7], CB_NF3[(lo24 >> 18) & 7], CB_NF3[(lo24 >> 21) & 7]) * s;
        dst4[2] = half4(CB_NF3[hi24 & 7],         CB_NF3[(hi24 >> 3) & 7],  CB_NF3[(hi24 >> 6) & 7],  CB_NF3[(hi24 >> 9) & 7]) * s;
        dst4[3] = half4(CB_NF3[(hi24 >> 12) & 7], CB_NF3[(hi24 >> 15) & 7], CB_NF3[(hi24 >> 18) & 7], CB_NF3[(hi24 >> 21) & 7]) * s;
    } else {
        const uint base = gIdx * 8 + qtr * 2;
        const uint u0 = codes[base], u1 = codes[base + 1];
        dst4[0] = half4(CB_NF4[u0 & 15],          CB_NF4[(u0 >> 4) & 15],  CB_NF4[(u0 >> 8) & 15],   CB_NF4[(u0 >> 12) & 15]) * s;
        dst4[1] = half4(CB_NF4[(u0 >> 16) & 15],  CB_NF4[(u0 >> 20) & 15], CB_NF4[(u0 >> 24) & 15],  CB_NF4[(u0 >> 28) & 15]) * s;
        dst4[2] = half4(CB_NF4[u1 & 15],          CB_NF4[(u1 >> 4) & 15],  CB_NF4[(u1 >> 8) & 15],   CB_NF4[(u1 >> 12) & 15]) * s;
        dst4[3] = half4(CB_NF4[(u1 >> 16) & 15],  CB_NF4[(u1 >> 20) & 15], CB_NF4[(u1 >> 24) & 15],  CB_NF4[(u1 >> 28) & 15]) * s;
    }
}

template [[host_name("dequant_nf2_to_f16")]] kernel void dequant_nf_to_f16<2>(
    device const uint *, device const half *, device half *, constant int &, uint);
template [[host_name("dequant_nf3_to_f16")]] kernel void dequant_nf_to_f16<3>(
    device const uint *, device const half *, device half *, constant int &, uint);
template [[host_name("dequant_nf4_to_f16")]] kernel void dequant_nf_to_f16<4>(
    device const uint *, device const half *, device half *, constant int &, uint);

// LUT-free 2+1 bitplane Q3 dequantization via IEEE-754 FP16 exponent bit-hack (0x4800 = 8.0h, step = 2^-7)
kernel void dequant_q3bp_to_f16(device const uint *codes [[buffer(0)]],
                                device const half2 *scales [[buffer(1)]],
                                device half *out [[buffer(2)]],
                                constant int &nGroups [[buffer(3)]],
                                uint gid [[thread_position_in_grid]])
{
    const uint gIdx = gid >> 2;
    if (int(gIdx) >= nGroups) return;
    const uint qtr = gid & 3;
    const uint lo2 = codes[gIdx * 6 + qtr];
    const ushort hi1 = ((device const ushort *)(codes + gIdx * 6 + 4))[qtr];
    const uint h = uint(hi1 & 0xFFu) | (uint(hi1 & 0xFF00u) << 8);
    const half2 sm = scales[gIdx];
    const half4 s4 = half4(sm.x), m4 = half4(sm.y);
    device half4 *dst4 = (device half4 *)(out + size_t(gIdx) * 64 + qtr * 16);
    _Pragma("unroll")
    for (int j = 0; j < 4; ++j) {
        const int k0 = j * 2, k1 = j * 2 + 1;
        const half2 p0 = as_type<half2>(0x48004800u | (((lo2 >> (2 * k0)) & 0x00030003u) << 7) | (((h >> k0) & 0x00010001u) << 9));
        const half2 p1 = as_type<half2>(0x48004800u | (((lo2 >> (2 * k1)) & 0x00030003u) << 7) | (((h >> k1) & 0x00010001u) << 9));
        dst4[j] = fma(half4(p0, p1), s4, m4);
    }
}

template <int BITS>
kernel void dequant_tr_to_f16(device const uint *codes [[buffer(0)]],
                              device const char *scales [[buffer(1)]],
                              device half *out [[buffer(2)]],
                              constant int2 &dims [[buffer(3)]],         // groups, groups per row
                              constant half *book [[buffer(4)]],
                              uint gid [[thread_position_in_grid]])
{
    const uint g = gid >> 2, qtr = gid & 3, per = uint(dims.y);
    if (int(g) >= dims.x) return;
    const uint row = g / per;
    half4x4 v = trellis16<BITS>(codes, book, g, qtr, per, row);
    const half s = half(trellis_scale(scales, g));
    device half4 *dst = (device half4 *)(out + size_t(g) * 64 + qtr * 16);
    _Pragma("unroll")
    for (int j = 0; j < 4; ++j) dst[j] = v[j] * s;
}

template [[host_name("dequant_tr2_to_f16")]] kernel void dequant_tr_to_f16<2>(
    device const uint *, device const char *, device half *, constant int2 &, constant half *, uint);
template [[host_name("dequant_tr3_to_f16")]] kernel void dequant_tr_to_f16<3>(
    device const uint *, device const char *, device half *, constant int2 &, constant half *, uint);

// Fused H32-unrotating micro-dequantization (1 simdgroup = 32 lanes per 64-weight group):
// Unrotates W' * H32 in registers while overlapped with matmul2d, eliminating ALL 99 h32Inplace dispatches!
kernel void dequant_q3bp_h32_to_f16(device const uint *codes [[buffer(0)]],
                                    device const half2 *scales [[buffer(1)]],
                                    device half *out [[buffer(2)]],
                                    constant int &nGroups [[buffer(3)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint gIdx = tg * 8 + sg;
    if (int(gIdx) >= nGroups) return;
    const uint qtr0 = lane >> 4;         // 0 or 1
    const uint i = lane & 15u;           // 0..15
    const uint k = i >> 1;               // 0..7
    const uint odd = i & 1u;
    const uint lo2_0 = codes[gIdx * 6 + qtr0];
    const uint lo2_1 = codes[gIdx * 6 + 2 + qtr0];
    const uint hi_w0 = codes[gIdx * 6 + 4];
    const uint hi_w1 = codes[gIdx * 6 + 5];
    const uint sh_lo = (odd ? 16u : 0u) + (k << 1);
    const uint sh_hi = (qtr0 ? 16u : 0u) + (odd ? 8u : 0u) + k;
    const uint qa = ((lo2_0 >> sh_lo) & 3u) | (((hi_w0 >> sh_hi) & 1u) << 2);
    const uint qb = ((lo2_1 >> sh_lo) & 3u) | (((hi_w1 >> sh_hi) & 1u) << 2);
    const half2 sm = scales[gIdx];
    const float s = float(sm.x), m = float(sm.y);
    const float wa = hadamard32(fma(float(qa) + 8.0f, s, m), lane);
    const float wb = hadamard32(fma(float(qb) + 8.0f, s, m), lane);
    device half *dst = out + size_t(gIdx) * 64;
    dst[lane] = half(wa);
    dst[32 + lane] = half(wb);
}

template <int BITS>
kernel void dequant_nf_h32_to_f16(device const uint *codes [[buffer(0)]],
                                  device const half *scales [[buffer(1)]],
                                  device half *out [[buffer(2)]],
                                  constant int &nGroups [[buffer(3)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint gIdx = tg * 8 + sg;
    if (int(gIdx) >= nGroups) return;
    const float s = float(scales[gIdx]);
    float wa, wb;
    if (BITS == 2) {
        const uint w0 = codes[gIdx * 4 + (lane >> 4)];
        const uint w1 = codes[gIdx * 4 + 2 + (lane >> 4)];
        const uint sh = (lane & 15u) << 1;
        wa = float(CB_NF2[(w0 >> sh) & 3u]) * s;
        wb = float(CB_NF2[(w1 >> sh) & 3u]) * s;
    } else if (BITS == 3) {
        const uint b0 = lane * 3u;
        const uint wi0 = b0 >> 5, sh0 = b0 & 31u;
        uint q0 = (codes[gIdx * 6 + wi0] >> sh0) & 7u;
        if (sh0 > 29u) q0 |= (codes[gIdx * 6 + wi0 + 1] << (32u - sh0)) & 7u;
        const uint b1 = (lane + 32u) * 3u;
        const uint wi1 = b1 >> 5, sh1 = b1 & 31u;
        uint q1 = (codes[gIdx * 6 + wi1] >> sh1) & 7u;
        if (sh1 > 29u) q1 |= (codes[gIdx * 6 + wi1 + 1] << (32u - sh1)) & 7u;
        wa = float(CB_NF3[q0]) * s;
        wb = float(CB_NF3[q1]) * s;
    } else {
        const uint w0 = codes[gIdx * 8 + (lane >> 3)];
        const uint w1 = codes[gIdx * 8 + 4 + (lane >> 3)];
        const uint sh = (lane & 7u) << 2;
        wa = float(CB_NF4[(w0 >> sh) & 15u]) * s;
        wb = float(CB_NF4[(w1 >> sh) & 15u]) * s;
    }
    device half *dst = out + size_t(gIdx) * 64;
    dst[lane] = half(hadamard32(wa, lane));
    dst[32 + lane] = half(hadamard32(wb, lane));
}

template [[host_name("dequant_nf2_h32_to_f16")]] kernel void dequant_nf_h32_to_f16<2>(
    device const uint *, device const half *, device half *, constant int &, uint, uint, uint);
template [[host_name("dequant_nf3_h32_to_f16")]] kernel void dequant_nf_h32_to_f16<3>(
    device const uint *, device const half *, device half *, constant int &, uint, uint, uint);
template [[host_name("dequant_nf4_h32_to_f16")]] kernel void dequant_nf_h32_to_f16<4>(
    device const uint *, device const half *, device half *, constant int &, uint, uint, uint);

// Tied Q4 g=32 embedding lookup (exact Kernels.metal quantize_rows_q4 layout -> ZERO fp16 embed copy!)
inline void write_embed_row_q4(device const uint *embedCodes, device const half2 *embedScales,
                               int tok, device float *dst, uint tid) {
    if (tid >= 128) return;
    const uint g = tid >> 2;
    const uint i = tid & 3;
    const half2 sm = embedScales[size_t(tok) * 32 + g];
    const float s = float(sm.x), lo = float(sm.y);
    const uint w = embedCodes[(size_t(tok) * 32 + g) * 4 + i];
    const uint b0 = w & 0xFFu, b1 = (w >> 8) & 0xFFu, b2 = (w >> 16) & 0xFFu, b3 = (w >> 24) & 0xFFu;
    device float *d0 = dst + g * 32 + i * 4;
    device float *d1 = d0 + 16;
    d0[0] = fma(float(b0 & 15u), s, lo); d0[1] = fma(float(b1 & 15u), s, lo);
    d0[2] = fma(float(b2 & 15u), s, lo); d0[3] = fma(float(b3 & 15u), s, lo);
    d1[0] = fma(float(b0 >> 4), s, lo);  d1[1] = fma(float(b1 >> 4), s, lo);
    d1[2] = fma(float(b2 >> 4), s, lo);  d1[3] = fma(float(b3 >> 4), s, lo);
}

kernel void dec_embed_q4(device const uint *embedCodes [[buffer(0)]],
                         device const half2 *embedScales [[buffer(1)]],
                         device const int *tokens [[buffer(2)]],
                         device float *x [[buffer(3)]],
                         device const CompactDecState *st [[buffer(4)]],
                         constant int &M [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]])
{
    if (st->done || int(row) >= M) return;
    write_embed_row_q4(embedCodes, embedScales, tokens[st->pos - (M - 1) + int(row)], x + row * 1024, tid);
}

kernel void dec_next_q4(device const CompactArgmaxPair *pairs [[buffer(0)]],
                        device int *tokens [[buffer(1)]],
                        device CompactDecState *st [[buffer(2)]],
                        constant int &numPairs [[buffer(3)]],
                        device const uint *embedCodes [[buffer(4)]],
                        device const half2 *embedScales [[buffer(5)]],
                        device float *x [[buffer(6)]],
                        device CompactIndirectArgs *indirectArgs [[buffer(7)]],
                        constant int &numIndirect [[buffer(8)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int nextTok, finished = 0;
    const int pos = st->pos;
    float best = -INFINITY;
    int idx = 0x7FFFFFFF;
    for (int i = int(tid); i < numPairs; i += 256) {
        const CompactArgmaxPair ap = pairs[i];
        if (ap.val > best || (ap.val == best && ap.idx < idx)) { best = ap.val; idx = ap.idx; }
    }
    _Pragma("unroll")
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = lane < 8 ? bv[lane] : -INFINITY;
        idx = lane < 8 ? bi[lane] : 0x7FFFFFFF;
        _Pragma("unroll")
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best, off);
            const int oi = simd_shuffle_down(idx, off);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) {
            tokens[pos + 1] = idx;
            nextTok = idx;
            finished = idx == st->eos || pos + 2 >= st->maxLen;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (finished) {
        if (tid == 0) st->done = 1;
        if (int(tid) < numIndirect) indirectArgs[tid] = { 0, 0, 0 };
        return;
    }
    write_embed_row_q4(embedCodes, embedScales, nextTok, x, tid);
    if (tid == 0) st->pos = pos + 1;
}

// 5-trit-per-byte 1.58-bit ternary dequantization (13 bytes + 2 bytes fp16 scale = 15 bytes / 64 weights = 1.875 bpp!)
// Exact integer div-by-3 for v in [0..242]: q = (v * 171u) >> 9.
kernel void dequant_t158_to_f16(device const uchar *codes [[buffer(0)]],
                                device const half *scales [[buffer(1)]],
                                device half *out [[buffer(2)]],
                                constant int &nGroups [[buffer(3)]],
                                uint gIdx [[thread_position_in_grid]])
{
    if (int(gIdx) >= nGroups) return;
    const half s = scales[gIdx];
    const half lut[3] = { -s, half(0.0h), s };
    device const uchar *src = codes + size_t(gIdx) * 13;
    device half *dst = out + size_t(gIdx) * 64;
    _Pragma("unroll")
    for (int b = 0; b < 12; ++b) {
        uint v = src[b];
        uint q;
        q = (v * 171u) >> 9; dst[b * 5 + 0] = lut[v - q * 3u]; v = q;
        q = (v * 171u) >> 9; dst[b * 5 + 1] = lut[v - q * 3u]; v = q;
        q = (v * 171u) >> 9; dst[b * 5 + 2] = lut[v - q * 3u]; v = q;
        q = (v * 171u) >> 9; dst[b * 5 + 3] = lut[v - q * 3u]; v = q;
        dst[b * 5 + 4] = lut[v];
    }
    uint v = src[12];
    uint q;
    q = (v * 171u) >> 9; dst[60] = lut[v - q * 3u]; v = q;
    q = (v * 171u) >> 9; dst[61] = lut[v - q * 3u]; v = q;
    q = (v * 171u) >> 9; dst[62] = lut[v - q * 3u]; v = q;
    dst[63] = lut[v];
}

// Uncertainty-gating argmax + top-2 margin recorder with tied Q4 embedding lookup (for CompactEngine --beam)
kernel void dec_next_margin_q4(device const float *logits [[buffer(0)]],
                               device int *tokens [[buffer(1)]],
                               device CompactDecState *st [[buffer(2)]],
                               constant int &vocab [[buffer(3)]],
                               device const uint *embedCodes [[buffer(4)]],
                               device const half2 *embedScales [[buffer(5)]],
                               device float *x [[buffer(6)]],
                               device CompactIndirectArgs *indirectArgs [[buffer(7)]],
                               constant int &numIndirect [[buffer(8)]],
                               device float *margins [[buffer(9)]],
                               device const uchar *isWord [[buffer(10)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float b1v[8], b2v[8];
    threadgroup int b1i[8];
    threadgroup int nextTok, finished = 0;
    const int pos = st->pos;
    float top1 = -INFINITY, top2 = -INFINITY;
    int idx1 = 0x7FFFFFFF;
    for (int i = int(tid); i < vocab; i += 256) {
        const float v = logits[i];
        if (v > top1 || (v == top1 && i < idx1)) {
            top2 = top1;
            top1 = v;
            idx1 = i;
        } else if (v > top2) {
            top2 = v;
        }
    }
    _Pragma("unroll")
    for (int off = 16; off > 0; off >>= 1) {
        const float o1 = simd_shuffle_down(top1, off);
        const float o2 = simd_shuffle_down(top2, off);
        const int oi = simd_shuffle_down(idx1, off);
        if (o1 > top1 || (o1 == top1 && oi < idx1)) {
            top2 = max(top1, o2);
            top1 = o1;
            idx1 = oi;
        } else {
            top2 = max(top2, o1);
        }
    }
    if (lane == 0) { b1v[sg] = top1; b2v[sg] = top2; b1i[sg] = idx1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        top1 = lane < 8 ? b1v[lane] : -INFINITY;
        top2 = lane < 8 ? b2v[lane] : -INFINITY;
        idx1 = lane < 8 ? b1i[lane] : 0x7FFFFFFF;
        _Pragma("unroll")
        for (int off = 4; off > 0; off >>= 1) {
            const float o1 = simd_shuffle_down(top1, off);
            const float o2 = simd_shuffle_down(top2, off);
            const int oi = simd_shuffle_down(idx1, off);
            if (o1 > top1 || (o1 == top1 && oi < idx1)) {
                top2 = max(top1, o2);
                top1 = o1;
                idx1 = oi;
            } else {
                top2 = max(top2, o1);
            }
        }
        if (lane == 0) {
            tokens[pos + 1] = idx1;
            margins[pos + 1] = isWord[idx1] ? (top1 - top2) : 100.0f;
            nextTok = idx1;
            finished = idx1 == st->eos || pos + 2 >= st->maxLen;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (finished) {
        if (tid == 0) st->done = 1;
        if (int(tid) < numIndirect) indirectArgs[tid] = { 0, 0, 0 };
        return;
    }
    write_embed_row_q4(embedCodes, embedScales, nextTok, x, tid);
    if (tid == 0) st->pos = pos + 1;
}
