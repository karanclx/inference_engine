#include <metal_stdlib>
using namespace metal;

// Each SIMD lane handles two channels for width 64 or four for width 128.
#ifdef WIDE_HEAD
using accum_t = float4;
using narrow_t = half4;
constant float score_scale = 0.08838834764831845f;
#else
using accum_t = float2;
using narrow_t = half2;
constant float score_scale = 0.125f;
#endif
#ifdef HALF_STORAGE
using storage_t = narrow_t;
#else
using storage_t = accum_t;
#endif

#ifdef INT8_KV
#ifdef WIDE_HEAD
using kv_t = char4;
#else
using kv_t = char2;
#endif
#define SCALE_ARG device const float* scales [[buffer(4)]],
// One SIMD group owns one token, K or V, and KV head.
kernel void store_int8(device const storage_t* pairs [[buffer(0)]],
                       device const long* slots [[buffer(1)]],
                       device kv_t* codes [[buffer(2)]],
                       device float* scales [[buffer(3)]],
                       device const uint* meta [[buffer(4)]],
                       uint index [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint vectors = 2 * meta[1];
    ulong dst = ulong(slots[index / vectors]) * vectors + index % vectors;
    accum_t x = accum_t(pairs[ulong(index) * 32 + lane]);
    accum_t mag = abs(x);
    float peak = max(mag.x, mag.y);
#ifdef WIDE_HEAD
    peak = max(peak, max(mag.z, mag.w));
#endif
    float scale = max(simd_max(peak) / 127.0f, 1e-30f);
    if (lane == 0) scales[dst] = scale;
    codes[dst * 32 + lane] = kv_t(clamp(rint(x / scale), -127.0f, 127.0f));
}
#else
using kv_t = storage_t;
#define SCALE_ARG
#endif

inline accum_t read_kv(device const kv_t* kv, device const float* scales, ulong index) {
#ifdef INT8_KV
    return accum_t(kv[index]) * scales[index / 32];
#else
    return accum_t(kv[index]);
#endif
}

// Metadata header: query heads, KV heads, page size, query width, row stride, window (0 = full).
// Each row: committed end including new keys, valid queries, physical page IDs.
struct Accumulator {
    float peak;
    float mass;
    accum_t weighted;
};

inline Accumulator attend(device const kv_t* kv, device const float* scales,
                          device const uint* row,
                          accum_t query, uint head, uint kv_heads, uint page_size,
                          uint end, uint lane, uint first, uint stride) {
    Accumulator a = {-MAXFLOAT, 0.0f, accum_t(0.0f)};
    for (uint t = first; t < end; t += stride) {
        uint page = row[2 + t / page_size];
        ulong slot = ulong(page) * page_size + t % page_size;
        // KV storage is [page, token, key_or_value, kv_head, channel].
        ulong base = (slot * 2 * kv_heads + head) * 32 + lane;
        float score = simd_sum(dot(query, read_kv(kv, scales, base))) * score_scale;
        float peak = max(a.peak, score);
        float scale = exp(a.peak - peak);
        float w = exp(score - peak);
        a.mass = a.mass * scale + w;
        a.weighted = a.weighted * scale + w * read_kv(kv, scales, base + kv_heads * 32);
        a.peak = peak;
    }
    return a;
}

kernel void causal_prefill(device const storage_t* q [[buffer(0)]],
                           device const kv_t* kv [[buffer(1)]],
                           device const uint* meta [[buffer(2)]],
                           device storage_t* out [[buffer(3)]],
                           SCALE_ARG
                           uint index [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
#ifndef INT8_KV
    device const float* scales = nullptr;
#endif
    uint heads = meta[0], width = meta[3];
    uint b = index / (heads * width), h = index % heads, t = index / heads % width;
    device const uint* row = meta + 6 + b * meta[4];
    ulong dst = ulong(index) * 32 + lane;
    if (t < width - row[1]) {
        out[dst] = storage_t(0.0f);
        return;
    }
    // Eight four-lane teams each stream one residue class of key positions.
    // This shortens the dependent online reduction for longer prompts.
    uint team = lane / 4, col = lane % 4;
    uint end = row[0] - (width - 1 - t);
    uint head = h / (heads / meta[1]);
    ulong src = ((ulong(b) * heads + h) * width + t) * 32 + col;
    accum_t query[8], acc[8];
    for (uint i = 0; i < 8; ++i) {
        query[i] = accum_t(q[src + 4 * i]);
        acc[i] = 0.0f;
    }
    float peak = -MAXFLOAT, mass = 0.0f;
    uint start = meta[5] && end > meta[5] ? end - meta[5] : 0;
    for (uint tile = start; tile < end; tile += 8) {
        uint key = min(tile + team, end - 1);
        uint page = row[2 + key / meta[2]];
        ulong slot = ulong(page) * meta[2] + key % meta[2];
        ulong base = (slot * 2 * meta[1] + head) * 32 + col;
        float score = 0;
        for (uint i = 0; i < 8; ++i) score += dot(query[i], read_kv(kv, scales, base + 4 * i));
        score += simd_shuffle_xor(score, 1);
        score += simd_shuffle_xor(score, 2);
        score = tile + team < end ? score * score_scale : -MAXFLOAT;
        float next = max(peak, score);
        float scale = exp(peak - next);
        float w = tile + team < end ? exp(score - next) : 0.0f;
        mass = mass * scale + w;
        for (uint i = 0; i < 8; ++i)
            acc[i] = acc[i] * scale + w * read_kv(kv, scales, base + meta[1] * 32 + 4 * i);
        peak = next;
    }
    float scale = exp(peak - simd_max(peak));
    mass *= scale;
    for (uint i = 0; i < 8; ++i) acc[i] *= scale;
    for (ushort mask = 4; mask <= 16; mask *= 2) {
        mass += simd_shuffle_xor(mass, mask);
        for (uint i = 0; i < 8; ++i) acc[i] += simd_shuffle_xor(acc[i], mask);
    }
    out[dst] = storage_t(acc[team] / mass);
}

kernel void paged_decode(device const storage_t* q [[buffer(0)]],
                         device const kv_t* kv [[buffer(1)]],
                         device const uint* meta [[buffer(2)]],
                         device storage_t* out [[buffer(3)]],
                         SCALE_ARG
                         uint index [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint part [[simdgroup_index_in_threadgroup]]) {
#ifndef INT8_KV
    device const float* scales = nullptr;
#endif
    // Eight SIMD groups per query head, with one interleaved partition each.
    threadgroup float2 stats[8];
    threadgroup accum_t sums[256];
    device const uint* row = meta + 6 + (index / meta[0]) * meta[4];
    uint head = index % meta[0] / (meta[0] / meta[1]);
    ulong pos = ulong(index) * 32 + lane;
    uint start = meta[5] && row[0] > meta[5] ? row[0] - meta[5] : 0;
    Accumulator a = attend(kv, scales, row, accum_t(q[pos]), head, meta[1], meta[2],
                           row[0], lane, start + part, 8);
    if (lane == 0) stats[part] = float2(a.peak, a.mass);
    sums[part * 32 + lane] = a.weighted;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;

    // Rebase all partition sums to the global maximum before normalizing.
    uint n = min(8u, row[0] - start);
    float peak = stats[0].x;
    for (uint i = 1; i < n; ++i) peak = max(peak, stats[i].x);
    accum_t weighted = 0.0f;
    float mass = 0.0f;
    for (uint i = 0; i < n; ++i) {
        float scale = exp(stats[i].x - peak);
        weighted += scale * sums[i * 32 + lane];
        mass += scale * stats[i].y;
    }
    out[pos] = storage_t(weighted / mass);
}
