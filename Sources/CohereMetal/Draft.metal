// Checking a guessed transcript (CompactEngine+Draft.swift). Each round feeds the decoder a run of guessed tokens at
// once, keeps the ones it would have written itself, corrects the first it wouldn't, and lines the guess up again.
// The GPU goes from round to round by itself, so rounds can be queued ahead like ordinary decoder steps.
//
// The matrices are read in the 4-bit layout the one-token kernels use (see gemv_q4 in Kernels.metal), so checking needs
// no other copy of the weights. The matrix units read 4-bit weights natively, two to a byte in order, while that layout
// keeps weight j in a byte's low half and j + 16 in its high half. So the input is reordered to match, not the weights.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant int EPI [[function_constant(0)]];     // as in Kernels.metal
constant bool NORMED [[function_constant(1)]];
constant int EPI_STORE = 0, EPI_SWIGLU = 1, EPI_RESIDUAL = 4;

struct DecState { int pos, done, promptLen, maxLen, eos, pad[3]; };  // as in Kernels.metal

// Reorders each group of 32 inputs for draft_gemm and adds the group up (the weights' offsets need only that sum).
// With NORMED the input is the float residual stream, RMS-normalised on the way. One threadgroup of 4 simdgroups per row.
kernel void draft_input(device const void *in [[buffer(0)]],
                        device const float *norm [[buffer(1)]],
                        device half *out [[buffer(2)]],
                        device float *sums [[buffer(3)]],
                        constant int &K [[buffer(4)]],
                        constant float &eps [[buffer(5)]],
                        device const DecState *st [[buffer(6)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]])
{
    if (st->done) return;
    threadgroup float part[8];
    const int G = K / 32;
    device const float *xf = (device const float *)in + row * K;
    device const half *xh = (device const half *)in + row * K;
    float r = 1;
    if (NORMED) {
        float ss = 0;
        for (int g = sg; g < G; g += nsg) { const float v = xf[g * 32 + lane]; ss += v * v; }
        part[sg] = simd_sum(ss);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0;
        for (uint i = 0; i < nsg; ++i) ss += part[i];
        r = rsqrt(ss / K + eps);
    }
    const uint to = lane < 16 ? 2 * lane : 2 * lane - 31;
    for (int g = sg; g < G; g += nsg) {
        const half v = NORMED ? half(xf[g * 32 + lane] * norm[g * 32 + lane] * r) : xh[g * 32 + lane];
        out[row * K + g * 32 + to] = v;
        const float s = simd_sum(float(v));
        if (lane == 0) sums[row * G + g] = s;
    }
}

struct DraftGemm { int N, K; };

// Y[16 rows, 32 columns] of X W^T per threadgroup. A group of 32 weights has its own scale and offset, so each group is
// one small multiply. The decoder's matrices are narrow: sharing K out among the simdgroups keeps the GPU full.
template <int NSG>
kernel void draft_gemm(device const half *X [[buffer(0)]],
                       device const uchar *W [[buffer(1)]],
                       device const half2 *scales [[buffer(2)]],
                       device const float *sums [[buffer(3)]],
                       device void *out [[buffer(4)]],
                       constant DraftGemm &p [[buffer(5)]],
                       device const DecState *st [[buffer(6)]],
                       threadgroup float *parts [[threadgroup(0)]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint2 tg [[threadgroup_position_in_grid]])
{
    if (st->done) return;
    constexpr int TM = 16, TN = 32;
    typedef dextents<int32_t, 2> Dims;
    const bool paired = EPI == EPI_SWIGLU;  // the gate's N rows of weights, then the up projection's
    const int m0 = tg.y * TM, n0 = tg.x * TN, G = p.K / 32, share = G / NSG;
    auto tX = tensor<device half, Dims, tensor_inline>((device half *)X, Dims(p.K, m0 + TM));
    auto tW = tensor<device uint4b_format, Dims, tensor_inline>((device uchar *)W, Dims(p.K, paired ? 2 * p.N : p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 32, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto x0 = tX.template slice<32, TM>(0, m0);
    auto w0 = tW.template slice<32, TN>(0, n0);
    auto a = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
    auto b = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
    _Pragma("unroll")
    for (uint16_t i = 0; i < a.get_capacity(); ++i) { a[i] = 0; b[i] = 0; }
    for (int g = sg * share; g < int(sg + 1) * share; ++g) {
        auto x = tX.template slice<32, TM>(g * 32, m0);
        auto y = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
        auto w = tW.template slice<32, TN>(g * 32, n0);
        op.run(x, w, y);
        _Pragma("unroll")
        for (uint16_t i = 0; i < a.get_capacity(); ++i) {
            auto at = a.get_multidimensional_index(i);  // (n, m) within the tile
            const float2 s = float2(scales[(n0 + at[0]) * G + g]);
            a[i] += y[i] * s.x + s.y * sums[(m0 + at[1]) * G + g];
        }
        if (paired) {
            auto w2 = tW.template slice<32, TN>(g * 32, n0 + p.N);
            op.run(x, w2, y);
            _Pragma("unroll")
            for (uint16_t i = 0; i < b.get_capacity(); ++i) {
                auto at = b.get_multidimensional_index(i);
                const float2 s = float2(scales[(n0 + p.N + at[0]) * G + g]);
                b[i] += y[i] * s.x + s.y * sums[(m0 + at[1]) * G + g];
            }
        }
    }
    threadgroup float *parts2 = parts + (NSG - 1) * TM * TN;
    if (sg != 0) {
        _Pragma("unroll")
        for (uint16_t i = 0; i < a.get_capacity(); ++i) {
            if (!a.is_valid_element(i)) continue;
            auto at = a.get_multidimensional_index(i);
            const int slot = ((sg - 1) * TM + at[1]) * TN + at[0];
            parts[slot] = a[i];
            if (paired) parts2[slot] = b[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    _Pragma("unroll")
    for (uint16_t i = 0; i < a.get_capacity(); ++i) {
        if (!a.is_valid_element(i)) continue;
        auto at = a.get_multidimensional_index(i);
        float y = a[i], y2 = b[i];
        _Pragma("unroll")
        for (int s = 0; s < NSG - 1; ++s) {
            const int slot = (s * TM + at[1]) * TN + at[0];
            y += parts[slot];
            if (paired) y2 += parts2[slot];
        }
        const int to = (m0 + at[1]) * p.N + n0 + at[0];
        if (paired) ((device half *)out)[to] = half(y / (1.0f + exp(-y)) * y2);
        else if (EPI == EPI_STORE) ((device half *)out)[to] = half(y);
        else if (EPI == EPI_RESIDUAL) ((device float *)out)[to] += y;
        else ((device float *)out)[to] = y;
    }
}
template [[host_name("draft_gemm_4")]] kernel void draft_gemm<4>(device const half *, device const uchar *, device const half2 *,
    device const float *, device void *, constant DraftGemm &, device const DecState *, threadgroup float *, uint, uint2);
template [[host_name("draft_gemm_8")]] kernel void draft_gemm<8>(device const half *, device const uchar *, device const half2 *,
    device const float *, device void *, constant DraftGemm &, device const DecState *, threadgroup float *, uint, uint2);

// Checking and ordinary steps round differently: over 4,455 tokens of LibriSpeech the lead of the best token over the
// second best differed by 0.027 at most. When a lead is smaller than this, an ordinary step could have gone the other way.
constant float CLOSE_CALL = 0.05f;

struct Choice { int token; float margin; };  // the decoder's best token, and its lead over the second best

// One threadgroup of 256 per row. Ties go to the lower ID, as in dec_next.
kernel void draft_choices(device const float *scores [[buffer(0)]],
                          device Choice *choices [[buffer(1)]],
                          constant int &vocab [[buffer(2)]],
                          device const DecState *st [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float tops[8], seconds[8];
    threadgroup int ids[8];
    float best = -INFINITY, second = -INFINITY;
    int id = vocab;
    for (int i = tid; i < vocab; i += 256) {
        const float v = scores[row * vocab + i];
        if (v > best) { second = best; best = v; id = i; } else { second = max(second, v); }
    }
    const float top = simd_max(best);
    const int first = simd_min(best == top ? id : vocab);
    const float next = simd_max(id == first ? second : best);
    if (lane == 0) { tops[sg] = top; ids[sg] = first; seconds[sg] = next; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const float v = lane < 8 ? tops[lane] : -INFINITY;
    const float all = simd_max(v);
    const int winner = simd_min(lane < 8 && v == all ? ids[lane] : vocab);
    const float runner = simd_max(lane < 8 && ids[lane] == winner ? seconds[lane] : v);
    if (lane == 0) choices[row] = { winner, all - runner };
}

// `known` is the position of the last token the decoder has settled; `cursor` is where the guess carries on after it.
// done: 1 finished, 2 given up: the guess was no good or ran out, there was no room for another round, or a call was too
// close to trust. Ordinary steps then start over. They can't take over halfway: what the decoder remembers of the checked
// tokens is rounded differently, which would tip a close call later on.
struct Round { int rows, known, cursor, length, last, offered, empty, rounds, accepted; float margin; };

// Lay out the next round: the settled tokens still to feed, then as much of the guess as fits.
inline void offer(device Round *r, device DecState *st, device int *tokens, device const int *guess, int from)
{
    const int room = from + r->rows - 1 - r->known;
    r->offered = clamp(min(r->length - r->cursor, r->last - r->known - 1), 0, room);
    r->empty = r->offered > 0 ? 0 : r->empty + 1;
    if (from + r->rows > st->maxLen || r->length == 0 || r->empty > 2) { st->done = 2; return; }
    for (int i = 0; i < room; ++i) tokens[r->known + 1 + i] = i < r->offered ? guess[r->cursor + i] : st->eos;
    st->pos = from + r->rows - 1;
}

kernel void draft_start(device Round *r [[buffer(0)]],
                        device DecState *st [[buffer(1)]],
                        device int *tokens [[buffer(2)]],
                        device const int *guess [[buffer(3)]])
{
    offer(r, st, tokens, guess, 0);
}

kernel void draft_accept(device Round *r [[buffer(0)]],
                         device DecState *st [[buffer(1)]],
                         device int *tokens [[buffer(2)]],
                         device const int *guess [[buffer(3)]],
                         device const Choice *choices [[buffer(4)]],
                         device packed_uint3 *grids [[buffer(5)]])
{
    if (st->done) return;
    device const Choice *c = choices + (r->known - (st->pos - r->rows + 1));  // what follows the last settled token
    int n = 0;
    float margin = min(r->margin, c[0].margin);
    while (n < r->offered && c[n].token == tokens[r->known + 1 + n]) { ++n; margin = min(margin, c[n].margin); }
    const int fix = c[n].token;
    r->margin = margin;
    r->accepted += n;
    r->rounds += 1;
    if (margin < CLOSE_CALL) {
        st->done = 2;
        for (int i = 0; i < 7; ++i) grids[i] = packed_uint3(0);
        return;
    }
    r->known += n + 1;
    tokens[r->known] = fix;
    if (fix == st->eos || r->known >= r->last) {
        st->done = 1;
        st->pos = r->known - 1;
        for (int i = 0; i < 7; ++i) grids[i] = packed_uint3(0);
        return;
    }
    int at = r->cursor + n;
    if (n < r->offered) {
        if (at + 1 < r->length && guess[at + 1] == fix) at += 2;                    // the guess had a token too many
        else if (n == 0 && at > 0 && guess[at - 1] == fix) at += 0;                 // it had missed one just before: already lined up
        else at += 1;                                                               // it had this one wrong
    } else if (at < r->length && guess[at] == fix) {
        at += 1;
    }
    r->cursor = at;
    if (r->rounds >= 4 && r->accepted < 2 * r->rounds) r->length = 0;  // a round costs 2.5 ordinary steps: not worth it
    offer(r, st, tokens, guess, r->known);
    if (st->done) for (int i = 0; i < 7; ++i) grids[i] = packed_uint3(0);
}
