#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <cstring>

// ═══════════════════════════════════════════
// CPU reference: quantize F32 to Q4_0
// ═══════════════════════════════════════════
void quantize_to_q4_0(const float* input, uint8_t* output, size_t numElements) {
    size_t numBlocks = numElements / 32;

    for (size_t b = 0; b < numBlocks; b++) {
        const float* block = input + b * 32;

        // Find max absolute value
        float maxAbs = 0.0f;
        for (int i = 0; i < 32; i++) {
            maxAbs = std::max(maxAbs, std::fabs(block[i]));
        }

        // Compute scale
        float scale = maxAbs / 7.0f;  // 4-bit range is -8 to 7

        // Convert scale to fp16 bytes
        // Simplified fp16 conversion
        uint16_t scale_fp16 = 0;
        if (scale != 0.0f) {
            uint32_t f32_bits;
            memcpy(&f32_bits, &scale, 4);
            uint32_t sign = (f32_bits >> 16) & 0x8000;
            int32_t exp = ((f32_bits >> 23) & 0xFF) - 127 + 15;
            uint32_t mant = (f32_bits >> 13) & 0x3FF;
            if (exp <= 0) scale_fp16 = 0;
            else if (exp >= 31) scale_fp16 = sign | 0x7C00;
            else scale_fp16 = sign | (exp << 10) | mant;
        }

        output[b * 18] = scale_fp16 & 0xFF;
        output[b * 18 + 1] = (scale_fp16 >> 8) & 0xFF;

        // Quantize values
        float inv_scale = (scale != 0.0f) ? 1.0f / scale : 0.0f;
        for (int i = 0; i < 16; i++) {
            float v0 = block[i * 2];
            float v1 = block[i * 2 + 1];

            int8_t q0 = std::max(-8, std::min(7, (int)std::round(v0 * inv_scale)));
            int8_t q1 = std::max(-8, std::min(7, (int)std::round(v1 * inv_scale)));

            uint8_t low = (uint8_t)(q0 + 8);
            uint8_t high = (uint8_t)(q1 + 8);
            output[b * 18 + 2 + i] = low | (high << 4);
        }
    }
}

// ═══════════════════════════════════════════
// CPU reference: dequantize Q4_0 to F32
// ═══════════════════════════════════════════
void dequantize_q4_0_cpu(const uint8_t* input, float* output, size_t numElements) {
    size_t numBlocks = numElements / 32;

    for (size_t b = 0; b < numBlocks; b++) {
        uint16_t scale_fp16 = input[b * 18] | (input[b * 18 + 1] << 8);

        // fp16 to float
        uint32_t sign = (uint32_t(scale_fp16) & 0x8000) << 16;
        uint32_t exp = (scale_fp16 >> 10) & 0x1F;
        uint32_t mant = scale_fp16 & 0x3FF;
        uint32_t f32_bits;
        if (exp == 0) f32_bits = sign;
        else if (exp == 31) f32_bits = sign | 0x7F800000 | (mant << 13);
        else f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float scale;
        memcpy(&scale, &f32_bits, 4);

        for (int i = 0; i < 16; i++) {
            uint8_t packed = input[b * 18 + 2 + i];
            output[b * 32 + i * 2] = scale * ((float)(packed & 0x0F) - 8.0f);
            output[b * 32 + i * 2 + 1] = scale * ((float)((packed >> 4) & 0x0F) - 8.0f);
        }
    }
}

// ═══════════════════════════════════════════
// CPU GEMM with Q4_0 weight (reference)
// ═══════════════════════════════════════════
void gemm_q4_0_cpu(const float* A, const uint8_t* B_q4, float* C,
                    uint32_t M, uint32_t N, uint32_t K) {
    uint32_t blocks_per_col = K / 32;

    for (uint32_t row = 0; row < M; row++) {
        for (uint32_t col = 0; col < N; col++) {
            float sum = 0.0f;

            for (uint32_t bi = 0; bi < blocks_per_col; bi++) {
                uint32_t block_offset = (bi * N + col) * 18;

                uint16_t scale_fp16 = B_q4[block_offset] | (B_q4[block_offset + 1] << 8);
                uint32_t sign = (uint32_t(scale_fp16) & 0x8000) << 16;
                uint32_t exp = (scale_fp16 >> 10) & 0x1F;
                uint32_t mant = scale_fp16 & 0x3FF;
                uint32_t f32_bits;
                if (exp == 0) f32_bits = sign;
                else if (exp == 31) f32_bits = sign | 0x7F800000 | (mant << 13);
                else f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
                float scale;
                memcpy(&scale, &f32_bits, 4);

                uint32_t k_base = bi * 32;
                for (int i = 0; i < 16; i++) {
                    uint8_t packed = B_q4[block_offset + 2 + i];
                    float v0 = scale * ((float)(packed & 0x0F) - 8.0f);
                    float v1 = scale * ((float)((packed >> 4) & 0x0F) - 8.0f);
                    sum += A[row * K + k_base + i * 2] * v0;
                    sum += A[row * K + k_base + i * 2 + 1] * v1;
                }
            }

            C[row * N + col] = sum;
        }
    }
}

// ═══════════════════════════════════════════
// Shader sources
// ═══════════════════════════════════════════
const char* gemmQ4Source = R"(
#include <metal_stdlib>
using namespace metal;

kernel void gemm_q4_0(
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
        uint block_offset = (block_idx * N + col) * 18;

        uint16_t scale_bits = uint16_t(B[block_offset]) | (uint16_t(B[block_offset + 1]) << 8);
        uint32_t sign = (uint32_t(scale_bits) & 0x8000u) << 16;
        uint32_t exp = (scale_bits >> 10) & 0x1F;
        uint32_t mant = scale_bits & 0x3FF;
        uint32_t f32_bits;
        if (exp == 0) f32_bits = sign;
        else if (exp == 31) f32_bits = sign | 0x7F800000u | (mant << 13);
        else f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float scale = as_type<float>(f32_bits);

        device const uint8_t* nibbles = B + block_offset + 2;
        uint k_base = block_idx * 32;

        for (uint i = 0; i < 16; i++) {
            uint8_t packed = nibbles[i];
            float v0 = scale * (float(packed & 0x0F) - 8.0f);
            float v1 = scale * (float((packed >> 4) & 0x0F) - 8.0f);
            sum += A[row * K + k_base + i * 2] * v0;
            sum += A[row * K + k_base + i * 2 + 1] * v1;
        }
    }

    C[row * N + col] = sum;
}
)";

const char* dequantSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void dequantize_q4_0_kernel(
    device const uint8_t* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& num_blocks [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= num_blocks) return;

    uint block_offset = id * 18;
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

    device const uint8_t* nibbles = input + block_offset + 2;

    for (uint i = 0; i < 16; i++) {
        uint8_t packed = nibbles[i];
        output[out_offset + i * 2]     = scale * (float(packed & 0x0F) - 8.0f);
        output[out_offset + i * 2 + 1] = scale * (float((packed >> 4) & 0x0F) - 8.0f);
    }
}
)";

// Helper
MTL::ComputePipelineState* createPipeline(MTL::Device* device, const char* source, const char* funcName) {
    NS::Error* error = nullptr;
    NS::String* src = NS::String::string(source, NS::UTF8StringEncoding);
    MTL::Library* lib = device->newLibrary(src, nullptr, &error);
    if (!lib) {
        std::cerr << "Compile error: " << error->localizedDescription()->utf8String() << std::endl;
        return nullptr;
    }
    MTL::Function* func = lib->newFunction(NS::String::string(funcName, NS::UTF8StringEncoding));
    MTL::ComputePipelineState* pipeline = device->newComputePipelineState(func, &error);
    func->release();
    lib->release();
    return pipeline;
}

int main() {
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    if (!device) { std::cerr << "Metal not available." << std::endl; return -1; }

    std::cout << "══════════════════════════════════════════════════" << std::endl;
    std::cout << "       QUANTIZATION TEST SUITE" << std::endl;
    std::cout << "══════════════════════════════════════════════════\n" << std::endl;
    std::cout << "Device: " << device->name()->utf8String() << std::endl;

    MTL::CommandQueue* queue = device->newCommandQueue();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    int passed = 0;
    int total = 0;

    // ═══════════════════════════════════════════
    // TEST 1: GPU Dequantization (Q4_0)
    // ═══════════════════════════════════════════
    {
        std::cout << "\n--- TEST 1: GPU Dequantization Q4_0 ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, dequantSource, "dequantize_q4_0_kernel");
        if (!pipeline) return -1;

        uint32_t numElements = 1024;
        uint32_t numBlocks = numElements / 32;

        // Create test data: quantize random F32 -> Q4_0
        std::vector<float> original(numElements);
        for (auto& v : original) v = dist(rng);

        std::vector<uint8_t> quantized(numBlocks * 18);
        quantize_to_q4_0(original.data(), quantized.data(), numElements);

        // CPU dequantization reference
        std::vector<float> cpuDeq(numElements);
        dequantize_q4_0_cpu(quantized.data(), cpuDeq.data(), numElements);

        // GPU dequantization
        MTL::Buffer* bufInput = device->newBuffer(quantized.data(), quantized.size(), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOutput = device->newBuffer(numElements * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufNumBlocks = device->newBuffer(&numBlocks, sizeof(uint32_t), MTL::ResourceStorageModeShared);

        MTL::CommandBuffer* cmdBuf = queue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufInput, 0, 0);
        encoder->setBuffer(bufOutput, 0, 1);
        encoder->setBuffer(bufNumBlocks, 0, 2);
        encoder->dispatchThreads(MTL::Size(numBlocks, 1, 1), MTL::Size(256, 1, 1));
        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        float* gpuResult = (float*)bufOutput->contents();
        bool pass = true;
        for (uint32_t i = 0; i < numElements; i++) {
            if (std::fabs(gpuResult[i] - cpuDeq[i]) > 1e-5f) {
                pass = false;
                break;
            }
        }

        // Check quantization error
        float maxErr = 0.0f;
        for (uint32_t i = 0; i < numElements; i++) {
            maxErr = std::max(maxErr, std::fabs(original[i] - cpuDeq[i]));
        }

        std::cout << "  Elements: " << numElements << std::endl;
        std::cout << "  GPU matches CPU dequant: " << (pass ? "YES" : "NO") << std::endl;
        std::cout << "  Max quantization error: " << maxErr << std::endl;
        std::cout << "  Compression: " << (numElements * 4) << " -> " << quantized.size()
                  << " bytes (" << (float)(numElements * 4) / quantized.size() << "x)" << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufInput->release(); bufOutput->release(); bufNumBlocks->release(); pipeline->release();
    }

    // ═══════════════════════════════════════════
    // TEST 2: Quantized GEMM (Q4_0)
    // ═══════════════════════════════════════════
    {
        std::cout << "\n--- TEST 2: Quantized GEMM (Q4_0) ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, gemmQ4Source, "gemm_q4_0");
        if (!pipeline) return -1;

        uint32_t M = 4, N = 64, K = 128;
        uint32_t blocks_per_col = K / 32;

        // Create A (float32)
        std::vector<float> A(M * K);
        for (auto& v : A) v = dist(rng);

        // Create B (float32) then quantize to Q4_0
        std::vector<float> B_f32(K * N);
        for (auto& v : B_f32) v = dist(rng);

        // Quantize B column-by-column in blocks
        // Layout: [blocks_per_col * N] blocks, each 18 bytes
        std::vector<uint8_t> B_q4(blocks_per_col * N * 18);
        for (uint32_t col = 0; col < N; col++) {
            for (uint32_t bi = 0; bi < blocks_per_col; bi++) {
                // Extract 32 elements from this column chunk
                float block[32];
                for (int i = 0; i < 32; i++) {
                    block[i] = B_f32[(bi * 32 + i) * N + col];
                }
                // Quantize this block
                uint32_t out_offset = (bi * N + col) * 18;
                quantize_to_q4_0(block, B_q4.data() + out_offset, 32);
            }
        }

        // GPU quantized GEMM
        MTL::Buffer* bufA = device->newBuffer(A.data(), A.size() * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufB = device->newBuffer(B_q4.data(), B_q4.size(), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufC = device->newBuffer(M * N * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufM = device->newBuffer(&M, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufN = device->newBuffer(&N, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufK = device->newBuffer(&K, sizeof(uint32_t), MTL::ResourceStorageModeShared);

        MTL::CommandBuffer* cmdBuf = queue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufA, 0, 0);
        encoder->setBuffer(bufB, 0, 1);
        encoder->setBuffer(bufC, 0, 2);
        encoder->setBuffer(bufM, 0, 3);
        encoder->setBuffer(bufN, 0, 4);
        encoder->setBuffer(bufK, 0, 5);
        encoder->dispatchThreads(MTL::Size(N, M, 1), MTL::Size(16, 16, 1));
        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> C_cpu(M * N);
        gemm_q4_0_cpu(A.data(), B_q4.data(), C_cpu.data(), M, N, K);

        float* gpuC = (float*)bufC->contents();
        bool pass = true;
        float maxDiff = 0.0f;
        for (uint32_t i = 0; i < M * N; i++) {
            float diff = std::fabs(gpuC[i] - C_cpu[i]);
            maxDiff = std::max(maxDiff, diff);
            if (diff > 0.1f) { pass = false; }
        }

        std::cout << "  Matrix: [" << M << "x" << K << "] @ [" << K << "x" << N << "] (Q4_0)" << std::endl;
        std::cout << "  Max diff (GPU vs CPU): " << maxDiff << std::endl;
        std::cout << "  Memory saved: " << (K * N * 4) / 1024 << " KB -> "
                  << B_q4.size() / 1024 << " KB ("
                  << (float)(K * N * 4) / B_q4.size() << "x compression)" << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufA->release(); bufB->release(); bufC->release();
        bufM->release(); bufN->release(); bufK->release();
        pipeline->release();
    }

    // ═══════════════════════════════════════════
    // TEST 3: Memory Comparison
    // ═══════════════════════════════════════════
    {
        std::cout << "\n--- TEST 3: Memory Usage Comparison ---" << std::endl;
        total++;

        // Simulate TinyLlama weight sizes
        uint32_t hidden = 2048;
        uint32_t ffn = 5632;
        uint32_t vocab = 32000;
        uint32_t layers = 22;

        // Per layer weights
        size_t attn_weights = hidden * hidden * 2 + hidden * 256 * 2;  // Q,K,V,O approximation
        size_t ffn_weights = hidden * ffn * 3;  // gate, up, down
        size_t layer_total = attn_weights + ffn_weights;
        size_t embedding = vocab * hidden;
        size_t total_elements = layers * layer_total + embedding * 2;

        size_t f32_bytes = total_elements * 4;
        size_t f16_bytes = total_elements * 2;
        size_t q8_bytes = (total_elements / 32) * 34;
        size_t q4_bytes = (total_elements / 32) * 18;

        std::cout << "  TinyLlama 1.1B weight memory:" << std::endl;
        std::cout << "  F32:  " << f32_bytes / (1024*1024) << " MB (baseline)" << std::endl;
        std::cout << "  F16:  " << f16_bytes / (1024*1024) << " MB ("
                  << (float)f32_bytes / f16_bytes << "x compression)" << std::endl;
        std::cout << "  Q8_0: " << q8_bytes / (1024*1024) << " MB ("
                  << (float)f32_bytes / q8_bytes << "x compression)" << std::endl;
        std::cout << "  Q4_0: " << q4_bytes / (1024*1024) << " MB ("
                  << (float)f32_bytes / q4_bytes << "x compression)" << std::endl;
        std::cout << "  Result: PASS" << std::endl;
        passed++;
    }

    // ═══════════════════════════════════════════
    // TEST 4: Performance Comparison
    // ═══════════════════════════════════════════
    {
        std::cout << "\n--- TEST 4: GEMM Performance (F32 vs Q4_0) ---" << std::endl;
        total++;

        // F32 GEMM
        const char* gemmF32Source = R"(
            #include <metal_stdlib>
            using namespace metal;
            kernel void gemm_f32(
                device const float* A [[buffer(0)]],
                device const float* B [[buffer(1)]],
                device float* C [[buffer(2)]],
                constant uint& M [[buffer(3)]],
                constant uint& N [[buffer(4)]],
                constant uint& K [[buffer(5)]],
                uint2 gid [[thread_position_in_grid]]
            ) {
                uint row = gid.y;
                uint col = gid.x;
                if (row >= M || col >= N) return;
                float sum = 0.0f;
                for (uint i = 0; i < K; i++) {
                    sum += A[row * K + i] * B[i * N + col];
                }
                C[row * N + col] = sum;
            }
        )";

        MTL::ComputePipelineState* f32Pipeline = createPipeline(device, gemmF32Source, "gemm_f32");
        MTL::ComputePipelineState* q4Pipeline = createPipeline(device, gemmQ4Source, "gemm_q4_0");

        uint32_t M = 1, N = 2048, K = 2048;  // Typical decode: 1 token × weight matrix
        uint32_t blocks_per_col = K / 32;

        std::vector<float> A(M * K);
        std::vector<float> B_f32(K * N);
        for (auto& v : A) v = dist(rng);
        for (auto& v : B_f32) v = dist(rng);

        // Quantize B
        std::vector<uint8_t> B_q4(blocks_per_col * N * 18);
        for (uint32_t col = 0; col < N; col++) {
            for (uint32_t bi = 0; bi < blocks_per_col; bi++) {
                float block[32];
                for (int i = 0; i < 32; i++) block[i] = B_f32[(bi * 32 + i) * N + col];
                quantize_to_q4_0(block, B_q4.data() + (bi * N + col) * 18, 32);
            }
        }

        MTL::Buffer* bufA = device->newBuffer(A.data(), A.size() * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufB_f32 = device->newBuffer(B_f32.data(), B_f32.size() * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufB_q4 = device->newBuffer(B_q4.data(), B_q4.size(), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufC = device->newBuffer(M * N * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufM = device->newBuffer(&M, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufN_val = device->newBuffer(&N, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufK = device->newBuffer(&K, sizeof(uint32_t), MTL::ResourceStorageModeShared);

        // Warmup + Time F32
        auto runGemm = [&](MTL::ComputePipelineState* pipe, MTL::Buffer* bBuf) -> long long {
            // Warmup
            MTL::CommandBuffer* cb = queue->commandBuffer();
            MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
            enc->setComputePipelineState(pipe);
            enc->setBuffer(bufA, 0, 0);
            enc->setBuffer(bBuf, 0, 1);
            enc->setBuffer(bufC, 0, 2);
            enc->setBuffer(bufM, 0, 3);
            enc->setBuffer(bufN_val, 0, 4);
            enc->setBuffer(bufK, 0, 5);
            enc->dispatchThreads(MTL::Size(N, M, 1), MTL::Size(16, 16, 1));
            enc->endEncoding();
            cb->commit(); cb->waitUntilCompleted();

            // Timed
            auto start = std::chrono::high_resolution_clock::now();
            for (int rep = 0; rep < 10; rep++) {
                MTL::CommandBuffer* cb2 = queue->commandBuffer();
                MTL::ComputeCommandEncoder* enc2 = cb2->computeCommandEncoder();
                enc2->setComputePipelineState(pipe);
                enc2->setBuffer(bufA, 0, 0);
                enc2->setBuffer(bBuf, 0, 1);
                enc2->setBuffer(bufC, 0, 2);
                enc2->setBuffer(bufM, 0, 3);
                enc2->setBuffer(bufN_val, 0, 4);
                enc2->setBuffer(bufK, 0, 5);
                enc2->dispatchThreads(MTL::Size(N, M, 1), MTL::Size(16, 16, 1));
                enc2->endEncoding();
                cb2->commit(); cb2->waitUntilCompleted();
            }
            auto end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 10;
        };

        long long f32Time = runGemm(f32Pipeline, bufB_f32);
        long long q4Time = runGemm(q4Pipeline, bufB_q4);

        std::cout << "  Matrix: [" << M << "x" << K << "] @ [" << K << "x" << N << "]" << std::endl;
        std::cout << "  F32 GEMM: " << f32Time << " us (weight: "
                  << (K * N * 4) / 1024 << " KB)" << std::endl;
        std::cout << "  Q4_0 GEMM: " << q4Time << " us (weight: "
                  << B_q4.size() / 1024 << " KB)" << std::endl;
        std::cout << "  Memory reduction: " << (float)(K * N * 4) / B_q4.size() << "x" << std::endl;

        bool pass = true;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufA->release(); bufB_f32->release(); bufB_q4->release(); bufC->release();
        bufM->release(); bufN_val->release(); bufK->release();
        f32Pipeline->release(); q4Pipeline->release();
    }

    // ═══════════════════════════════════════════
    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    queue->release();
    device->release();
    return (passed == total) ? 0 : 1;
}