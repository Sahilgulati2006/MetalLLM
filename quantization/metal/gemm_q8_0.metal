#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// Quantized GEMM: C = A (F32) × B (Q8_0)
//
// Q8_0 block format (32 elements in 34 bytes):
//   - 2 bytes: fp16 scale
//   - 32 bytes: 32 x int8 values
//   Dequantized: value = scale * int8_value
// ═══════════════════════════════════════════════════════════════
kernel void gemm_q8_0(
    device const float* A [[buffer(0)]],
    device const uint8_t* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) return;

    uint blocks_per_col = K / 32;
    float sum = 0.0f;

    for (uint block_idx = 0; block_idx < blocks_per_col; block_idx++) {
        uint block_offset = (block_idx * N + col) * 34;

        // Read scale (fp16 -> float)
        uint16_t scale_bits = uint16_t(B[block_offset]) | (uint16_t(B[block_offset + 1]) << 8);
        uint32_t sign = (uint32_t(scale_bits) & 0x8000u) << 16;
        uint32_t exp = (scale_bits >> 10) & 0x1F;
        uint32_t mant = scale_bits & 0x3FF;
        uint32_t f32_bits;
        if (exp == 0) f32_bits = sign;
        else if (exp == 31) f32_bits = sign | 0x7F800000u | (mant << 13);
        else f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float scale = as_type<float>(f32_bits);

        // Read 32 int8 values
        device const int8_t* values = (device const int8_t*)(B + block_offset + 2);
        uint k_base = block_idx * 32;

        for (uint i = 0; i < 32; i++) {
            sum += A[row * K + k_base + i] * (scale * float(values[i]));
        }
    }

    C[row * N + col] = sum;
}