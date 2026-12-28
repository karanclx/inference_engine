#include <metal_stdlib>
using namespace metal;

// One SIMD group computes two output channels. Each lane reads eight
// consecutive low-nibble-first codes. Four lanes share an affine group.
template <uint Rows>
inline void project(device const half4* x, device const uint* packed,
                    device const half2* metadata, device half* out,
                    uint width, uint outputs, uint simd, uint lane) {
    uint base = simd * 2;
    float acc[Rows][2] = {};
    for (uint word = lane; word < width / 8; word += 32) {
        float4 a[Rows], b[Rows];
        for (uint r = 0; r < Rows; ++r) {
            uint i = r * (width / 4) + 2 * word;
            a[r] = float4(x[i]);
            b[r] = float4(x[i + 1]);
        }
        for (uint j = 0; j < 2; ++j) {
            uint col = base + j;
            uint bits = packed[col * (width / 8) + word];
            half2 params = metadata[(word / 4) * outputs + col];
            uint4 codes = uint4(bits) >> uint4(0, 4, 8, 12);
            float4 lo = float4(codes & 15u) - 8.0f;
            float4 hi = float4((codes >> 16) & 15u) - 8.0f;
            lo = clamp(lo * float(params.x) + float(params.y), -65504.0f, 65504.0f);
            hi = clamp(hi * float(params.x) + float(params.y), -65504.0f, 65504.0f);
            for (uint r = 0; r < Rows; ++r)
                acc[r][j] += dot(a[r], lo) + dot(b[r], hi);
        }
    }
    for (uint r = 0; r < Rows; ++r) {
        for (uint j = 0; j < 2; ++j) {
            float value = simd_sum(acc[r][j]);
            if (lane == 0) out[r * outputs + base + j] = half(value);
        }
    }
}

#define DECODE(R) \
kernel void decode##R(device const half4* x, device const uint* packed, \
                      device const half2* metadata, device half* out, \
                      constant uint& width, constant uint& outputs, \
                      uint id [[thread_position_in_grid]]) { \
    project<R>(x, packed, metadata, out, width, outputs, id / 32, id % 32); \
}

DECODE(2)
DECODE(3)
DECODE(4)
DECODE(5)
DECODE(6)
DECODE(7)
DECODE(8)
