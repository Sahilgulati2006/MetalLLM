#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// SiLU: silu(x) = x * sigmoid(x)
// Element-wise operation, one thread per element
// ═══════════════════════════════════════════════════════════════
kernel void silu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float x = input[id];
    float sigmoid_x = 1.0f / (1.0f + exp(-x));
    output[id] = x * sigmoid_x;
}

// ═══════════════════════════════════════════════════════════════
// SiLU + Element-wise Multiply (fused gate operation)
// Used in LLaMA MLP: output = silu(gate) * up
// Fusing saves a kernel launch and memory round-trip
// ═══════════════════════════════════════════════════════════════
kernel void silu_multiply(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    float x = gate[id];
    float sigmoid_x = 1.0f / (1.0f + exp(-x));
    output[id] = (x * sigmoid_x) * up[id];
}