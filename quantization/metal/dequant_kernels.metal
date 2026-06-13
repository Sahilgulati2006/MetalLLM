#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// Standalone dequantization kernels (for benchmarking/testing)
// ═══════════════════════════════════════════════════════════════

// Dequantize Q4_0 buffer to F32
kernel void dequantize_q4_0(
    device const uint8_t* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& num_blocks [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= num_blocks) return;

    uint block_offset = id * 18;
    uint out_offset = id * 32;

    // Read scale
    uint16_t scale_bits = uint16_t(input[block_offset]) | (uint16_t(input[block_offset + 1]) << 8);
    uint32_t sign = (uint32_t(scale_bits) & 0x8000u) << 16;
    uint32_t exp = (scale_bits >> 10) & 0x1F;
    uint32_t mant = scale_bits & 0x3FF;
    uint32_t f32_bits;
    if (exp == 0) f32_bits = sign;
    else if (exp == 31) f32_bits = sign | 0x7F800000u | (mant << 13);
    else f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float scale = as_type<float>(f32_bits);

    device const uint8_t* nibbles = input + block_offset + 2;

    for (uint i = 0; i < 16; i++) {
        uint8_t packed = nibbles[i];
        output[out_offset + i * 2]     = scale * (float(packed & 0x0F) - 8.0f);
        output[out_offset + i * 2 + 1] = scale * (float((packed >> 4) & 0x0F) - 8.0f);
    }
}

// Dequantize Q8_0 buffer to F32
kernel void dequantize_q8_0(
    device const uint8_t* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& num_blocks [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= num_blocks) return;

    uint block_offset = id * 34;
    uint out_offset = id * 32;

    uint16_t scale_bits = uint16_t(input[block_offset]) | (uint16_t(input[block_offset + 1]) << 8);
    uint32_t sign = (uint32_t(scale_bits) & 0x8000u) << 16;
    uint32_t exp = (scale_bits >> 10) & 0x1F;
    uint32_t mant = scale_bits & 0x3FF;
    uint32_t f32_bits;
    if (exp == 0) f32_bits = sign;
    else if (exp == 31) f32_bits = sign | 0x7F800000u | (mant << 13);
    else f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float scale = as_type<float>(f32_bits);

    device const int8_t* values = (device const int8_t*)(input + block_offset + 2);

    for (uint i = 0; i < 32; i++) {
        output[out_offset + i] = scale * float(values[i]);
    }
}

// Convert F16 buffer to F32
kernel void convert_f16_to_f32(
    device const uint16_t* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    uint16_t h = input[id];
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) f = sign;
    else if (exp == 31) f = sign | 0x7F800000u | (mant << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    output[id] = as_type<float>(f);
}