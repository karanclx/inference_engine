#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// A SIMD group owns eight queries. Each lane holds two adjacent elements
// of an 8x8 Apple matrix fragment. Lanes differing by bits 0 and 3 share
// a row (see MLX steel/gemm/mma.h for the Apple fragment layout).
template <uint D>
inline simdgroup_half8x8 load_queries(device const half* src, uint start, uint length,
                                   uint channel, uint row, uint col) {
    simdgroup_half8x8 tile;
    if (start + 8 <= length) {
        simdgroup_load(tile, src + start * D + channel, D);
    } else {
        // Partial final tile. Never read across a head or into the next batch.
        for (uint i = 0; i < 2; ++i) {
            uint pos = start + row;
            uint dim = channel + col + i;
            tile.thread_elements()[i] = pos < length ? src[pos * D + dim] : half(0);
        }
    }
    return tile;
}

template <uint D>
inline void attention(device const half* q, device const half* k, device const half* v,
                      device const bool* mask, device half* out,
                      uint nq, uint nk, uint length, uint total, uint masked, uint window,
                      uint2 tile, uint lane, uint tid, threadgroup half* buf) {
    uint row = (lane / 2) % 4 + (lane / 16) * 4;
    uint col = (lane % 2) * 2 + ((lane / 8) % 2) * 4;
    uint batch = tile.y / nq, head = tile.y % nq;
    uint kv = tile.y / (nq / nk);
    uint first = tile.x * 64 + (tid / 32) * 8, query = first + row, prefix = total - length;
    q += tile.y * length * D;
    k += kv * total * D;
    v += kv * total * D;
    simdgroup_half8x8 queries[D / 8];
    simdgroup_float8x8 acc[D / 8];
    #pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        queries[d] = load_queries<D>(q, first, length, d * 8, row, col);
        acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float peak = -INFINITY, sum = 0;
    // Eight SIMD groups share 32 K/V pairs. All threads, including tail
    // queries, must execute the same barriers before reusing the buffer.
    uint end = min(total, prefix + tile.x * 64 + 64);
    // Skip keys too old even for the first query in this threadgroup.
    uint begin = prefix + tile.x * 64 + 1;
    begin = begin > window ? begin - window : 0;
    for (uint base = begin; base < end; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = tid; t < 32 * D / 4; t += 256) {
            uint i = base * D / 4 + t;
            reinterpret_cast<threadgroup half4*>(buf)[t] = i < total * D / 4 ?
                reinterpret_cast<device const half4*>(k)[i] : half4(0);
            reinterpret_cast<threadgroup half4*>(buf + 32 * D)[t] = i < total * D / 4 ?
                reinterpret_cast<device const half4*>(v)[i] : half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scores[4][2];
        float next = peak;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint start = base + j * 8;
            auto dot = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_half8x8 keys;
                simdgroup_load(keys, buf + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(dot, queries[d], keys, dot);
            }
            for (uint i = 0; i < 2; ++i) {
                uint pos = start + col + i;
                bool valid = pos < end && pos <= prefix + query && pos + window > prefix + query &&
                             (!masked || !mask[batch * total + pos]);
                float s = valid ? dot.thread_elements()[i] * rsqrt(float(D)) : -INFINITY;
                scores[j][i] = s;
                next = max(next, s);
            }
        }
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        // A fully masked tile has no mass. Avoid subtracting two infinities.
        float origin = next == -INFINITY ? 0.0f : next;
        float correction = exp(peak - origin);
        peak = next;
        // Rescale both the denominator and the weighted values to the new peak.
        float mass = 0;
        simdgroup_half8x8 probs[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            for (uint i = 0; i < 2; ++i) {
                float p = exp(scores[j][i] - origin);
                mass += p;
                probs[j].thread_elements()[i] = half(p);
            }
        }
        mass += simd_shuffle_xor(mass, 1);
        mass += simd_shuffle_xor(mass, 8);
        sum = sum * correction + mass;
        #pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            for (uint i = 0; i < 2; ++i)
                acc[d].thread_elements()[i] *= correction;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_half8x8 values;
                simdgroup_load(values, buf + (32 + j * 8) * D + d * 8, D);
                simdgroup_multiply_accumulate(acc[d], probs[j], values, acc[d]);
            }
        }
    }
    if (query < length) {
        uint dest = ((batch * length + query) * nq + head) * D;
        #pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            for (uint i = 0; i < 2; ++i)
                out[dest + d * 8 + col + i] = half(acc[d].thread_elements()[i] / max(sum, 1.0f));
    }
}

#define PREFILL(D) \
kernel void prefill##D(device const half* q, device const half* k, device const half* v, \
                       device const bool* mask, device half* out, constant uint& nq, \
                       constant uint& nk, constant uint& length, constant uint& total, \
                       constant uint& masked, constant uint& window, uint2 tile [[threadgroup_position_in_grid]], \
                       uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half buf[64 * D]; \
    attention<D>(q, k, v, mask, out, nq, nk, length, total, masked, window, tile, tid % 32, tid, buf); \
}

PREFILL(64)
PREFILL(128)
