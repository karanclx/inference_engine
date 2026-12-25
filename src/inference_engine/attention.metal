#include <metal_stdlib>
using namespace metal;

// Narrow only device storage. Dot products and online reductions stay FP32.
#ifdef HALF_STORAGE
using pair_t = half2;
#else
using pair_t = float2;
#endif

// FP32 accumulation for heads of width 64. Each lane writes two adjacent output channels.
// Metadata header: query heads, KV heads, page size, query width, row stride.
// Each row: committed end including new keys, valid queries, physical page IDs.
struct Accumulator {
    float peak;
    float mass;
    float2 weighted;
};

inline Accumulator attend(device const pair_t* kv, device const uint* row,
                          float2 query, uint head, uint kv_heads, uint page_size,
                          uint end, uint lane, uint first, uint stride) {
    Accumulator a = {-MAXFLOAT, 0.0f, float2(0.0f)};
    for (uint t = first; t < end; t += stride) {
        uint page = row[2 + t / page_size];
        ulong slot = ulong(page) * page_size + t % page_size;
        // KV storage is [page, token, key_or_value, kv_head, channel].
        ulong base = (slot * 2 * kv_heads + head) * 32 + lane;
        float score = simd_sum(dot(query, float2(kv[base]))) * 0.125f;
        float peak = max(a.peak, score);
        float scale = exp(a.peak - peak);
        float w = exp(score - peak);
        a.mass = a.mass * scale + w;
        a.weighted = a.weighted * scale + w * float2(kv[base + kv_heads * 32]);
        a.peak = peak;
    }
    return a;
}

kernel void causal_prefill(device const pair_t* q [[buffer(0)]],
                           device const pair_t* kv [[buffer(1)]],
                           device const uint* meta [[buffer(2)]],
                           device pair_t* out [[buffer(3)]],
                           uint index [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint heads = meta[0], width = meta[3];
    uint b = index / (heads * width), h = index % heads, t = index / heads % width;
    device const uint* row = meta + 5 + b * meta[4];
    ulong dst = ulong(index) * 32 + lane;
    if (t < width - row[1]) {
        out[dst] = pair_t(0.0f);
        return;
    }
    // Eight four-lane teams each stream one residue class of key positions.
    // This shortens the dependent online reduction for longer prompts.
    uint team = lane / 4, col = lane % 4;
    uint end = row[0] - (width - 1 - t);
    uint head = h / (heads / meta[1]);
    ulong src = ((ulong(b) * heads + h) * width + t) * 32 + col;
    float2 query[8], acc[8];
    for (uint i = 0; i < 8; ++i) {
        query[i] = float2(q[src + 4 * i]);
        acc[i] = 0.0f;
    }
    float peak = -MAXFLOAT, mass = 0.0f;
    for (uint tile = 0; tile < end; tile += 8) {
        uint key = min(tile + team, end - 1);
        uint page = row[2 + key / meta[2]];
        ulong slot = ulong(page) * meta[2] + key % meta[2];
        ulong base = (slot * 2 * meta[1] + head) * 32 + col;
        float score = 0;
        for (uint i = 0; i < 8; ++i) score += dot(query[i], float2(kv[base + 4 * i]));
        score += simd_shuffle_xor(score, 1);
        score += simd_shuffle_xor(score, 2);
        score = tile + team < end ? score * 0.125f : -MAXFLOAT;
        float next = max(peak, score);
        float scale = exp(peak - next);
        float w = tile + team < end ? exp(score - next) : 0.0f;
        mass = mass * scale + w;
        for (uint i = 0; i < 8; ++i)
            acc[i] = acc[i] * scale + w * float2(kv[base + meta[1] * 32 + 4 * i]);
        peak = next;
    }
    float scale = exp(peak - simd_max(peak));
    mass *= scale;
    for (uint i = 0; i < 8; ++i) acc[i] *= scale;
    for (ushort mask = 4; mask <= 16; mask *= 2) {
        mass += simd_shuffle_xor(mass, mask);
        for (uint i = 0; i < 8; ++i) acc[i] += simd_shuffle_xor(acc[i], mask);
    }
    out[dst] = pair_t(acc[team] / mass);
}

kernel void paged_decode(device const pair_t* q [[buffer(0)]],
                         device const pair_t* kv [[buffer(1)]],
                         device const uint* meta [[buffer(2)]],
                         device pair_t* out [[buffer(3)]],
                         uint index [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint part [[simdgroup_index_in_threadgroup]]) {
    // Eight SIMD groups per query head, with one interleaved partition each.
    threadgroup float2 stats[8];
    threadgroup float2 sums[256];
    device const uint* row = meta + 5 + (index / meta[0]) * meta[4];
    uint head = index % meta[0] / (meta[0] / meta[1]);
    ulong pos = ulong(index) * 32 + lane;
    Accumulator a = attend(kv, row, float2(q[pos]), head, meta[1], meta[2], row[0], lane, part, 8);
    if (lane == 0) stats[part] = float2(a.peak, a.mass);
    sums[part * 32 + lane] = a.weighted;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;

    // Rebase all partition sums to the global maximum before normalizing.
    uint n = min(8u, row[0]);
    float peak = stats[0].x;
    for (uint i = 1; i < n; ++i) peak = max(peak, stats[i].x);
    float2 weighted = 0.0f;
    float mass = 0.0f;
    for (uint i = 0; i < n; ++i) {
        float scale = exp(stats[i].x - peak);
        weighted += scale * sums[i * 32 + lane];
        mass += scale * stats[i].y;
    }
    out[pos] = pair_t(weighted / mass);
}
