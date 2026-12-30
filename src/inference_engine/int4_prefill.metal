#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Each word holds eight adjacent input channels, low nibble first.
inline half4 unpack4(uint word, half2 affine) {
    uint4 codes = (uint4(word) >> uint4(0, 4, 8, 12)) & 15u;
    float4 weights = (float4(codes) - 8.0f) * float(affine.x) + float(affine.y);
    return half4(clamp(weights, -65504.0f, 65504.0f));
}

// Materialize one projection for the vendor GEMM. Grid = (K/8, N).
kernel void unpack_int4(device const uint* packed [[buffer(0)]],
                        device const half2* meta [[buffer(1)]],
                        device half4* out [[buffer(2)]],
                        uint2 id [[thread_position_in_grid]],
                        uint2 grid [[threads_per_grid]]) {
    uint offset = id.y * grid.x + id.x;
    uint word = packed[offset];
    half2 affine = meta[(id.x / 4) * grid.y + id.y];
    out[2 * offset] = unpack4(word, affine);
    out[2 * offset + 1] = unpack4(word >> 16, affine);
}

// One 128-thread group computes a 32x32 output tile. Each of its four
// SIMD groups accumulates a 16x16 quadrant using 8x8 matrix products.
// The gate tile pairs 16 gate channels with their 16 up channels.
// Keep both halves in the same threadgroup until the activation is done.
enum Epilogue { Linear, Gate, Down };

template <Epilogue Mode>
inline void tile_project(device const half* x, device const uint* packed,
                         device const half2* meta, device half* out,
                         device const half* skip, uint k, uint2 tile, uint2 grid,
                         uint tid, uint simd, threadgroup half* weights,
                         threadgroup float* result) {
    uint n = grid.x * 32;
    uint row = (simd / 2) * 16;
    uint col = (simd % 2) * 16;
    uint channel = tile.x * 32 + tid / 4;
    if (Mode == Gate)
        channel = tile.x * 16 + (tid / 4) % 16 + (tid / 64) * (n / 2);
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint base = 0; base < k; base += 32) {
        uint word = packed[channel * (k / 8) + base / 8 + tid % 4];
        half2 affine = meta[(base / 32) * n + channel];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4* w = reinterpret_cast<threadgroup half4*>(weights);
        w[2 * tid] = unpack4(word, affine);
        w[2 * tid + 1] = unpack4(word >> 16, affine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < 32; t += 8) {
            simdgroup_half8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a[i], x + (tile.y * 32 + row + i * 8) * k + base + t, k);
                simdgroup_load(b[i], weights + (col + i * 8) * 32 + t, 32, ulong2(0), true);
            }
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], result + (row + i * 8) * 32 + col + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (Mode == Gate) {
        for (uint i = tid; i < 512; i += 128) {
            uint offset = (i / 16) * 32 + i % 16;
            float g = float(half(result[offset]));
            half up = half(result[offset + 16]);
            out[(tile.y * 32 + i / 16) * (n / 2) + tile.x * 16 + i % 16]
                = half(g / (1.0f + exp(-g))) * up;
        }
    } else {
        for (uint i = tid; i < 1024; i += 128) {
            uint index = (tile.y * 32 + i / 32) * n + tile.x * 32 + i % 32;
            half value = half(result[i]);
            out[index] = Mode == Down ? value + skip[index] : value;
        }
    }
}

kernel void tiled_int4(device const half* x, device const uint* packed,
                       device const half2* meta, device half* out,
                       constant uint& k, uint2 tile [[threadgroup_position_in_grid]],
                       uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half weights[1024];
    threadgroup float result[1024];
    tile_project<Linear>(x, packed, meta, out, nullptr, k, tile, grid, tid, simd, weights, result);
}

kernel void tiled_gate(device const half* x, device const uint* packed,
                       device const half2* meta, device half* out,
                       constant uint& k, uint2 tile [[threadgroup_position_in_grid]],
                       uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half weights[1024];
    threadgroup float result[1024];
    tile_project<Gate>(x, packed, meta, out, nullptr, k, tile, grid, tid, simd, weights, result);
}

kernel void tiled_down(device const half* x, device const uint* packed,
                       device const half2* meta, device const half* skip, device half* out,
                       constant uint& k, uint2 tile [[threadgroup_position_in_grid]],
                       uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half weights[1024];
    threadgroup float result[1024];
    tile_project<Down>(x, packed, meta, out, skip, k, tile, grid, tid, simd, weights, result);
}
