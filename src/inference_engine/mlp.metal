#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Preserve the packed decoder's FP16 rounding points after FP32 reductions.
inline half activate(float gate, float up) {
    float g = float(half(gate));
    return half(g / (1.0f + exp(-g))) * half(up);
}

// Each SIMD group owns one output channel. Reuse both weight vectors
// across R independent decode rows without expanding the input batch.
template <ushort R>
inline void gate_mv(device const half4* x, device const half4* w, device half* y,
                    uint k, uint n, uint c, uint lane) {
    float g[R] = {}, u[R] = {};
    for (uint i = lane; i < k; i += 32) {
        float4 a = float4(w[c*k+i]), b = float4(w[(c+n)*k+i]);
        for (ushort r = 0; r < R; ++r) {
            float4 v = float4(x[r*k+i]);
            g[r] += dot(v, a);
            u[r] += dot(v, b);
        }
    }
    for (ushort r = 0; r < R; ++r) {
        float gate = simd_sum(g[r]), up = simd_sum(u[r]);
        if (!lane) y[r*n+c] = activate(gate, up);
    }
}

template <ushort R>
inline void down_mv(device const half4* x, device const half4* w, device const half* residual,
                    device half* y, uint k, uint n, uint c, uint lane) {
    float a[R] = {};
    for (uint i = lane; i < k; i += 32) {
        float4 weight = float4(w[c*k+i]);
        for (ushort r = 0; r < R; ++r)
            a[r] += dot(float4(x[r*k+i]), weight);
    }
    for (ushort r = 0; r < R; ++r) {
        float value = simd_sum(a[r]);
        if (!lane) y[r*n+c] = half(value) + residual[r*n+c];
    }
}

#define ROWS(R) \
kernel void gate##R(device const half4* x, device const half4* w, device half* y, \
                    constant uint& k, constant uint& n, uint tid [[thread_position_in_grid]]) { \
    gate_mv<R>(x, w, y, k/4, n, tid/32, tid%32); \
} \
kernel void down##R(device const half4* x, device const half4* w, device const half* residual, \
                    device half* y, constant uint& k, constant uint& n, uint tid [[thread_position_in_grid]]) { \
    down_mv<R>(x, w, residual, y, k/4, n, tid/32, tid%32); \
}
ROWS(1)
ROWS(2)
ROWS(3)
ROWS(4)
ROWS(5)
ROWS(6)
ROWS(7)
ROWS(8)

// One SIMD group accumulates a 32 x 16 tile of each projection.
kernel void gate_tile(device const half* x, device const half* w, device half* y,
                      constant uint& k, constant uint& n,
                      uint2 pos [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.y * 32, col = (pos.x * 2 + simd) * 16;
    simdgroup_float8x8 acc[4][4];
    for (ushort i = 0; i < 4; ++i)
        for (ushort j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint t = 0; t < k; t += 8) {
        simdgroup_half8x8 a[4], b[4];
        for (ushort i = 0; i < 4; ++i) {
            simdgroup_load(a[i], x + (row + 8*i)*k + t, k);
            simdgroup_load(b[i], w + (col + (i%2)*8 + (i/2)*n)*k + t, k, ulong2(0), true);
        }
        for (ushort i = 0; i < 4; ++i)
            for (ushort j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup float data[2048];
    threadgroup float* out = data + simd*1024;
    for (ushort i = 0; i < 4; ++i)
        for (ushort j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out + i*8*32 + j*8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 512; i += 32) {
        uint off = (i/16)*32 + i%16;
        y[(row+i/16)*n + col+i%16] = activate(out[off], out[off+16]);
    }
}

// Materialize the skip connection and normalized MLP input in one dispatch.
// Round the residual to half before computing the RMS, matching eager add.
kernel void residual_rms(device const half4* x, device const half4* update,
                         device const half4* gain, device half4* residual,
                         device half4* hidden, constant uint& width, constant float& eps,
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint base = row * (width / 4);
    float sum = 0;
    for (uint i = lane; i < width / 4; i += 32) {
        half4 v = x[base+i] + update[base+i];
        residual[base+i] = v;
        sum += dot(float4(v), float4(v));
    }
    float inv = rsqrt(simd_sum(sum) / float(width) + eps);
    for (uint i = lane; i < width / 4; i += 32)
        hidden[base+i] = half4(float4(residual[base+i]) * inv) * gain[i];
}
