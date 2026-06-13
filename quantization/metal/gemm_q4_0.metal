#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// Quantized GEMM: C = A (F32) × B (Q4_0)
//
// A: [M, K] in float32 (activations)
// B: [K, N] in Q4_0 format (weights, stored as blocks)
// C: [M, N] in float32 (output)
//
// Q4_0 block format (32 elements in 18 bytes):
//   - 2 bytes: fp16 scale (delta)
//   - 16 bytes: 32 x 4-bit values packed into pairs
//   Dequantized: value = scale * (nibble - 8)
//
// Weight layout: B is [K, N], stored in Q4_0 blocks along K dimension
// Each column of B has K/32 blocks
// ═══════════════════════════════════════════════════════════════
kernel void gemm_q4_0(
    device const float* A [[buffer(0)]],       // [M, K] float32
    device const uint8_t* B [[buffer(1)]],     // [K, N] in Q4_0 blocks (column-major blocks)
    device float* C [[buffer(2)]],             // [M, N] float32
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) return;

    // Number of Q4_0 blocks per column of B
    uint blocks_per_col = K / 32;

    float sum = 0.0f;

    for (uint block_idx = 0; block_idx < blocks_per_col; block_idx++) {
        // Find this block in B
        // B layout: blocks are stored [block_idx * N + col] (one block per K-chunk per column)
        uint block_offset = (block_idx * N + col) * 18;  // 18 bytes per block

        // Read scale (fp16)
        uint16_t scale_bits = uint16_t(B[block_offset]) | (uint16_t(B[block_offset + 1]) << 8);

        // Convert fp16 to float
        uint32_t sign = (uint32_t(scale_bits) & 0x8000u) << 16;
        uint32_t exp = (scale_bits >> 10) & 0x1F;
        uint32_t mant = scale_bits & 0x3FF;
        uint32_t f32_bits;
        if (exp == 0) {
            f32_bits = sign;
        } else if (exp == 31) {
            f32_bits = sign | 0x7F800000u | (mant << 13);
        } else {
            f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
        float scale = as_type<float>(f32_bits);

        // Read 16 bytes of packed nibbles (32 x 4-bit values)
        device const uint8_t* nibbles = B + block_offset + 2;

        uint k_base = block_idx * 32;

        for (uint i = 0; i < 16; i++) {
            uint8_t packed = nibbles[i];
            float v0 = scale * (float(packed & 0x0F) - 8.0f);
            float v1 = scale * (float((packed >> 4) & 0x0F) - 8.0f);

            sum += A[row * K + k_base + i * 2]     * v0;
            sum += A[row * K + k_base + i * 2 + 1] * v1;
        }
    }

    C[row * N + col] = sum;
}