#include <metal_stdlib>
using namespace metal;

// One SIMD group reduces a row. Keep the sum and inverse RMS in FP32.
kernel void rms(device const half4* x, device const half4* gain, device half4* y,
                constant uint& width, constant float& eps,
                uint row [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_threadgroup]]) {
    uint start = row * (width / 4);
    float sum = 0;
    for (uint i = lane; i < width / 4; i += 32) {
        float4 v = float4(x[start + i]);
        sum += dot(v, v);
    }
    float inv = rsqrt(simd_sum(sum) / float(width) + eps);
    for (uint i = lane; i < width / 4; i += 32)
        y[start + i] = half4(float4(x[start + i]) * inv) * gain[i];
}

kernel void swiglu(device const half4* gate, device const half4* up, device half4* y,
                   uint i [[thread_position_in_grid]]) {
    float4 g = float4(gate[i]);
    y[i] = half4(g / (1.0f + exp(-g))) * up[i];
}

// Each token stores [gate | up] in a single projection output.
kernel void packed_swiglu(device const half4* pair, device half4* y,
                          constant uint& width, uint i [[thread_position_in_grid]]) {
    uint gate = i + (i / width) * width;
    float4 g = float4(pair[gate]);
    y[i] = half4(g / (1.0f + exp(-g))) * pair[gate + width];
}

// One group per token and head. Q and K have different head counts.
// Read projection order [B,T,H,D], write attention order [B,H,T,D].
kernel void qk_rope(device const half* q, device const half* k,
                    device const half* cosine, device const half* sine,
                    device const half* qgain, device const half* kgain,
                    device half* qo, device half* ko,
                    constant uint& nq, constant uint& nk, constant uint& length,
                    constant uint& dim, constant uint& shared, constant uint& norm,
                    constant float& eps, constant uint& packed,
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]]) {
    uint token = row / (nq + nk), head = row % (nq + nk);
    bool query = head < nq;
    uint count = query ? nq : nk;
    if (!query) head -= nq;
    uint t = token % length, split = dim / 2;
    uint stride = packed ? nq + 2 * nk : count;
    uint offset = packed && !query ? nq : 0;
    auto x = (query ? q : k) + (token * stride + offset + head) * dim;
    auto y = (query ? qo : ko) + ((token / length * count + head) * length + t) * dim;
    auto gain = query ? qgain : kgain;
    float inv = 1;
    if (norm) {
        float sum = 0;
        for (uint i = lane; i < dim; i += 32) {
            float v = float(x[i]);
            sum += v * v;
        }
        inv = rsqrt(simd_sum(sum) / float(dim) + eps);
    }
    for (uint i = lane; i < split; i += 32) {
        uint j = (shared ? t : token) * split + i;
        half a = x[i], b = x[i + split];
        if (norm) {
            a = half(float(a) * inv) * gain[i];
            b = half(float(b) * inv) * gain[i + split];
        }
        y[i] = a * cosine[j] - b * sine[j];
        y[i + split] = b * cosine[j] + a * sine[j];
    }
}
