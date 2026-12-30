#include <metal_stdlib>
using namespace metal;

// Low nibble first. Each SIMD group reduces two channels. For gate/up
// these are matching channels in opposite halves of the packed matrix.
// For down they are adjacent output channels sharing the same input.
template <uint Rows, bool Gate>
inline void project(device const half4* x, device const uint* weights,
                    device const half2* meta, device const half* skip,
                    device half* out, uint k, uint n, uint id) {
    uint lane = id % 32;
    uint base = (id / 32) * (Gate ? 1 : 2);
    uint stride = Gate ? 2 * n : n;
    float acc[Rows][2] = {};
    for (uint word = lane; word < k / 8; word += 32) {
        float4 a[Rows], b[Rows];
        for (uint r = 0; r < Rows; ++r) {
            uint i = r * (k / 4) + 2 * word;
            a[r] = float4(x[i]);
            b[r] = float4(x[i+1]);
        }
        for (uint j = 0; j < 2; ++j) {
            uint channel = base + j * (Gate ? n : 1);
            uint bits = weights[channel * (k / 8) + word];
            half2 affine = meta[(word / 4) * stride + channel];
            uint4 codes = uint4(bits) >> uint4(0, 4, 8, 12);
            float4 lo = float4(codes & 15u) - 8.0f;
            float4 hi = float4((codes >> 16) & 15u) - 8.0f;
            lo = clamp(lo * float(affine.x) + float(affine.y), -65504.0f, 65504.0f);
            hi = clamp(hi * float(affine.x) + float(affine.y), -65504.0f, 65504.0f);
            for (uint r = 0; r < Rows; ++r)
                acc[r][j] += dot(a[r], lo) + dot(b[r], hi);
        }
    }
    for (uint r = 0; r < Rows; ++r) {
        half first = half(simd_sum(acc[r][0]));
        half second = half(simd_sum(acc[r][1]));
        if (lane == 0) {
            uint offset = r * n + base;
            if (Gate) {
                float g = float(first);
                out[offset] = half(g / (1.0f + exp(-g))) * second;
            } else {
                out[offset] = first + skip[offset];
                out[offset+1] = second + skip[offset+1];
            }
        }
    }
}

#define MLP(R) \
kernel void gate##R(device const half4* x, device const uint* w, device const half2* meta, \
                    device half* out, constant uint& k, constant uint& n, \
                    uint id [[thread_position_in_grid]]) { \
    project<R, true>(x, w, meta, nullptr, out, k, n, id); \
} \
kernel void down##R(device const half4* x, device const uint* w, device const half2* meta, \
                    device const half* skip, device half* out, constant uint& k, constant uint& n, \
                    uint id [[thread_position_in_grid]]) { \
    project<R, false>(x, w, meta, skip, out, k, n, id); \
}
MLP(1)
MLP(2)
MLP(3)
MLP(4)
MLP(5)
MLP(6)
MLP(7)
MLP(8)
