#include <metal_stdlib>
using namespace metal;

// One SIMD group per (token, selected expert, intermediate channel).
// Only read the chosen expert's rows. Do not gather whole weight matrices.
kernel void expert_gate_up(device const half4* x, device const long* ids,
                           device const half4* weights, device half* hidden,
                           constant uint& h, constant uint& width, constant uint& k,
                           uint2 pos [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint assignment = pos.y, expert = uint(ids[assignment]);
    uint row = (expert * 2 * width + pos.x) * (h / 4);
    float g = 0, u = 0;
    for (uint i = lane; i < h / 4; i += 32) {
        float4 input = float4(x[(assignment / k) * (h / 4) + i]);
        g += dot(input, float4(weights[row + i]));
        u += dot(input, float4(weights[row + width * (h / 4) + i]));
    }
    float gate = float(half(simd_sum(g)));
    half up = half(simd_sum(u));
    if (lane == 0)
        hidden[assignment * width + pos.x] = half(gate / (1.0f + exp(-gate))) * up;
}

// One group per output element. Combine selected projections in FP32.
kernel void expert_down(device const half4* hidden, device const long* ids,
                        device const float* probs, device const half4* weights,
                        device half* output, constant uint& h, constant uint& width,
                        constant uint& k, uint2 pos [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    float result = 0;
    for (uint j = 0; j < k; ++j) {
        uint assignment = pos.y * k + j;
        uint row = (uint(ids[assignment]) * h + pos.x) * (width / 4);
        float acc = 0;
        for (uint i = lane; i < width / 4; i += 32)
            acc += dot(float4(hidden[assignment * (width / 4) + i]), float4(weights[row + i]));
        result += probs[assignment] * float(half(simd_sum(acc)));
    }
    if (lane == 0) output[pos.y * h + pos.x] = half(result);
}
