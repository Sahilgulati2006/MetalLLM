#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>

// ═══════════════════════════════════════════
// CPU Reference: Single-Head Causal Attention
// ═══════════════════════════════════════════
void attention_cpu(
    const float* Q, const float* K, const float* V, float* output,
    uint32_t seq_len, uint32_t head_dim, float scale
) {
    // For each query position
    for (uint32_t q_pos = 0; q_pos < seq_len; q_pos++) {
        // Step 1: Compute scores
        std::vector<float> scores(seq_len, -INFINITY);
        for (uint32_t k_pos = 0; k_pos <= q_pos; k_pos++) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < head_dim; d++) {
                dot += Q[q_pos * head_dim + d] * K[k_pos * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        }

        // Step 2: Softmax over valid positions
        float max_score = -INFINITY;
        for (uint32_t i = 0; i <= q_pos; i++) {
            max_score = std::max(max_score, scores[i]);
        }

        float sum_exp = 0.0f;
        for (uint32_t i = 0; i <= q_pos; i++) {
            scores[i] = std::exp(scores[i] - max_score);
            sum_exp += scores[i];
        }
        for (uint32_t i = 0; i <= q_pos; i++) {
            scores[i] /= sum_exp;
        }

        // Step 3: Weighted sum of V
        for (uint32_t d = 0; d < head_dim; d++) {
            float weighted_sum = 0.0f;
            for (uint32_t k_pos = 0; k_pos <= q_pos; k_pos++) {
                weighted_sum += scores[k_pos] * V[k_pos * head_dim + d];
            }
            output[q_pos * head_dim + d] = weighted_sum;
        }
    }
}

// ═══════════════════════════════════════════
// CPU Reference: Multi-Head Causal Attention
// ═══════════════════════════════════════════
void attention_multi_head_cpu(
    const float* Q, const float* K, const float* V, float* output,
    uint32_t num_heads, uint32_t seq_len, uint32_t head_dim, float scale
) {
    uint32_t head_size = seq_len * head_dim;
    for (uint32_t h = 0; h < num_heads; h++) {
        attention_cpu(
            Q + h * head_size,
            K + h * head_size,
            V + h * head_size,
            output + h * head_size,
            seq_len, head_dim, scale
        );
    }
}

// ═══════════════════════════════════════════
// Verification
// ═══════════════════════════════════════════
bool verify(const float* gpu, const float* cpu, uint32_t size, float tol = 1e-3f) {
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < size; i++) {
        float diff = std::fabs(gpu[i] - cpu[i]);
        if (diff > tol) {
            if (mismatches < 5) {
                std::cerr << "  MISMATCH at " << i << ": GPU=" << gpu[i]
                          << " CPU=" << cpu[i] << " diff=" << diff << std::endl;
            }
            mismatches++;
        }
    }
    if (mismatches > 0) {
        std::cerr << "  Total mismatches: " << mismatches << "/" << size << std::endl;
    }
    return mismatches == 0;
}

// ═══════════════════════════════════════════
// Shader Source
// ═══════════════════════════════════════════
const char* attentionShader = R"(
#include <metal_stdlib>
using namespace metal;

kernel void attention_single_head(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint q_pos = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    threadgroup float scores[4096];
    threadgroup float shared[256];

    for (uint k_pos = local_id; k_pos < seq_len; k_pos += threads_per_group) {
        if (k_pos <= q_pos) {
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += Q[q_pos * head_dim + d] * K[k_pos * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        } else {
            scores[k_pos] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        local_max = max(local_max, scores[i]);
    }
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] = max(shared[local_id], shared[local_id + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_score = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        float val = exp(scores[i] - max_score);
        scores[i] = val;
        local_sum += val;
    }
    shared[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] += shared[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        scores[i] /= sum_exp;
    }
    for (uint i = local_id; i < seq_len; i += threads_per_group) {
        if (i > q_pos) scores[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= q_pos; k_pos++) {
            weighted_sum += scores[k_pos] * V[k_pos * head_dim + d];
        }
        output[q_pos * head_dim + d] = weighted_sum;
    }
}

kernel void attention_multi_head(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint head = tgid.z;
    uint q_pos = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    uint head_offset = head * seq_len * head_dim;

    threadgroup float scores[4096];
    threadgroup float shared[256];

    for (uint k_pos = local_id; k_pos < seq_len; k_pos += threads_per_group) {
        if (k_pos <= q_pos) {
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += Q[head_offset + q_pos * head_dim + d] *
                       K[head_offset + k_pos * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        } else {
            scores[k_pos] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        local_max = max(local_max, scores[i]);
    }
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] = max(shared[local_id], shared[local_id + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_score = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        float val = exp(scores[i] - max_score);
        scores[i] = val;
        local_sum += val;
    }
    shared[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] += shared[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        scores[i] /= sum_exp;
    }
    for (uint i = local_id; i < seq_len; i += threads_per_group) {
        if (i > q_pos) scores[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= q_pos; k_pos++) {
            weighted_sum += scores[k_pos] * V[head_offset + k_pos * head_dim + d];
        }
        output[head_offset + q_pos * head_dim + d] = weighted_sum;
    }
}
)";

// ═══════════════════════════════════════════
// Helper: Create pipeline
// ═══════════════════════════════════════════
MTL::ComputePipelineState* createPipeline(MTL::Device* device, const char* source, const char* funcName) {
    NS::Error* error = nullptr;
    NS::String* src = NS::String::string(source, NS::UTF8StringEncoding);
    MTL::Library* lib = device->newLibrary(src, nullptr, &error);
    if (!lib) {
        std::cerr << "Compile error: " << error->localizedDescription()->utf8String() << std::endl;
        return nullptr;
    }
    MTL::Function* func = lib->newFunction(NS::String::string(funcName, NS::UTF8StringEncoding));
    if (!func) {
        std::cerr << "Function not found: " << funcName << std::endl;
        lib->release();
        return nullptr;
    }
    MTL::ComputePipelineState* pipeline = device->newComputePipelineState(func, &error);
    func->release();
    lib->release();
    return pipeline;
}

// ═══════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════
int main() {
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "Metal not available." << std::endl;
        return -1;
    }
    std::cout << "Device: " << device->name()->utf8String() << std::endl;
    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "         ATTENTION KERNEL TEST SUITE" << std::endl;
    std::cout << "══════════════════════════════════════════════════\n" << std::endl;

    MTL::CommandQueue* commandQueue = device->newCommandQueue();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    int passed = 0;
    int total = 0;

    // ═══════════════════════════════════════════
    // TEST 1: Single-Head Attention (small)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 1: Single-Head Attention (seq=16, dim=64) ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, attentionShader, "attention_single_head");
        if (!pipeline) return -1;

        uint32_t seq_len = 16;
        uint32_t head_dim = 64;
        float scale = 1.0f / std::sqrt((float)head_dim);
        uint32_t dataSize = seq_len * head_dim;

        // Allocate
        MTL::Buffer* bufQ = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufK = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufV = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOut = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufSeqLen = device->newBuffer(&seq_len, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufHeadDim = device->newBuffer(&head_dim, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufScale = device->newBuffer(&scale, sizeof(float), MTL::ResourceStorageModeShared);

        // Fill with random data
        float* Q = (float*)bufQ->contents();
        float* K = (float*)bufK->contents();
        float* V = (float*)bufV->contents();
        for (uint32_t i = 0; i < dataSize; i++) {
            Q[i] = dist(rng);
            K[i] = dist(rng);
            V[i] = dist(rng);
        }

        // GPU execution
        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufQ, 0, 0);
        encoder->setBuffer(bufK, 0, 1);
        encoder->setBuffer(bufV, 0, 2);
        encoder->setBuffer(bufOut, 0, 3);
        encoder->setBuffer(bufSeqLen, 0, 4);
        encoder->setBuffer(bufHeadDim, 0, 5);
        encoder->setBuffer(bufScale, 0, 6);

        // Dispatch: one threadgroup per query position
        MTL::Size gridSize = MTL::Size(256, seq_len, 1);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> cpuOut(dataSize);
        attention_cpu(Q, K, V, cpuOut.data(), seq_len, head_dim, scale);

        // Verify
        float* gpuOut = (float*)bufOut->contents();
        bool pass = verify(gpuOut, cpuOut.data(), dataSize);
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufQ->release(); bufK->release(); bufV->release(); bufOut->release();
        bufSeqLen->release(); bufHeadDim->release(); bufScale->release();
        pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 2: Single-Head Attention (longer sequence)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 2: Single-Head Attention (seq=128, dim=64) ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, attentionShader, "attention_single_head");
        if (!pipeline) return -1;

        uint32_t seq_len = 128;
        uint32_t head_dim = 64;
        float scale = 1.0f / std::sqrt((float)head_dim);
        uint32_t dataSize = seq_len * head_dim;

        MTL::Buffer* bufQ = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufK = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufV = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOut = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufSeqLen = device->newBuffer(&seq_len, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufHeadDim = device->newBuffer(&head_dim, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufScale = device->newBuffer(&scale, sizeof(float), MTL::ResourceStorageModeShared);

        float* Q = (float*)bufQ->contents();
        float* K = (float*)bufK->contents();
        float* V = (float*)bufV->contents();
        for (uint32_t i = 0; i < dataSize; i++) {
            Q[i] = dist(rng);
            K[i] = dist(rng);
            V[i] = dist(rng);
        }

        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufQ, 0, 0);
        encoder->setBuffer(bufK, 0, 1);
        encoder->setBuffer(bufV, 0, 2);
        encoder->setBuffer(bufOut, 0, 3);
        encoder->setBuffer(bufSeqLen, 0, 4);
        encoder->setBuffer(bufHeadDim, 0, 5);
        encoder->setBuffer(bufScale, 0, 6);

        MTL::Size gridSize = MTL::Size(256, seq_len, 1);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        std::vector<float> cpuOut(dataSize);
        attention_cpu(Q, K, V, cpuOut.data(), seq_len, head_dim, scale);

        float* gpuOut = (float*)bufOut->contents();
        bool pass = verify(gpuOut, cpuOut.data(), dataSize);
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufQ->release(); bufK->release(); bufV->release(); bufOut->release();
        bufSeqLen->release(); bufHeadDim->release(); bufScale->release();
        pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 3: Multi-Head Attention
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 3: Multi-Head Attention (heads=8, seq=64, dim=64) ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, attentionShader, "attention_multi_head");
        if (!pipeline) return -1;

        uint32_t num_heads = 8;
        uint32_t seq_len = 64;
        uint32_t head_dim = 64;
        float scale = 1.0f / std::sqrt((float)head_dim);
        uint32_t totalSize = num_heads * seq_len * head_dim;

        MTL::Buffer* bufQ = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufK = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufV = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOut = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufSeqLen = device->newBuffer(&seq_len, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufHeadDim = device->newBuffer(&head_dim, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufScale = device->newBuffer(&scale, sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufNumHeads = device->newBuffer(&num_heads, sizeof(uint32_t), MTL::ResourceStorageModeShared);

        float* Q = (float*)bufQ->contents();
        float* K = (float*)bufK->contents();
        float* V = (float*)bufV->contents();
        for (uint32_t i = 0; i < totalSize; i++) {
            Q[i] = dist(rng);
            K[i] = dist(rng);
            V[i] = dist(rng);
        }

        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufQ, 0, 0);
        encoder->setBuffer(bufK, 0, 1);
        encoder->setBuffer(bufV, 0, 2);
        encoder->setBuffer(bufOut, 0, 3);
        encoder->setBuffer(bufSeqLen, 0, 4);
        encoder->setBuffer(bufHeadDim, 0, 5);
        encoder->setBuffer(bufScale, 0, 6);
        encoder->setBuffer(bufNumHeads, 0, 7);

        // Dispatch: grid is (256, seq_len, num_heads)
        MTL::Size gridSize = MTL::Size(256, seq_len, num_heads);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> cpuOut(totalSize);
        attention_multi_head_cpu(Q, K, V, cpuOut.data(), num_heads, seq_len, head_dim, scale);

        float* gpuOut = (float*)bufOut->contents();
        bool pass = verify(gpuOut, cpuOut.data(), totalSize);
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufQ->release(); bufK->release(); bufV->release(); bufOut->release();
        bufSeqLen->release(); bufHeadDim->release(); bufScale->release();
        bufNumHeads->release(); pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 4: Causal Mask Verification
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 4: Causal Mask Verification ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, attentionShader, "attention_single_head");
        if (!pipeline) return -1;

        // Small size so we can inspect
        uint32_t seq_len = 4;
        uint32_t head_dim = 4;
        float scale = 1.0f / std::sqrt((float)head_dim);
        uint32_t dataSize = seq_len * head_dim;

        MTL::Buffer* bufQ = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufK = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufV = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOut = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufSeqLen = device->newBuffer(&seq_len, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufHeadDim = device->newBuffer(&head_dim, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufScale = device->newBuffer(&scale, sizeof(float), MTL::ResourceStorageModeShared);

        // Use identity-like K so attention patterns are clear
        float* Q = (float*)bufQ->contents();
        float* K = (float*)bufK->contents();
        float* V = (float*)bufV->contents();

        // Q: all ones (uniform queries)
        for (uint32_t i = 0; i < dataSize; i++) Q[i] = 1.0f;
        // K: all ones (all keys match equally)
        for (uint32_t i = 0; i < dataSize; i++) K[i] = 1.0f;
        // V: each position has a unique value pattern
        for (uint32_t pos = 0; pos < seq_len; pos++) {
            for (uint32_t d = 0; d < head_dim; d++) {
                V[pos * head_dim + d] = (float)(pos + 1);  // V[0]=1, V[1]=2, V[2]=3, V[3]=4
            }
        }

        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufQ, 0, 0);
        encoder->setBuffer(bufK, 0, 1);
        encoder->setBuffer(bufV, 0, 2);
        encoder->setBuffer(bufOut, 0, 3);
        encoder->setBuffer(bufSeqLen, 0, 4);
        encoder->setBuffer(bufHeadDim, 0, 5);
        encoder->setBuffer(bufScale, 0, 6);

        MTL::Size gridSize = MTL::Size(256, seq_len, 1);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // Verify causal behavior:
        // Position 0: can only see V[0]=1, so output should be ~1.0
        // Position 1: sees V[0]=1, V[1]=2, uniform attention -> avg = 1.5
        // Position 2: sees V[0..2], uniform -> avg = 2.0
        // Position 3: sees all, uniform -> avg = 2.5
        float* gpuOut = (float*)bufOut->contents();
        float expected[] = {1.0f, 1.5f, 2.0f, 2.5f};
        bool pass = true;

        std::cout << "  Expected causal pattern (uniform Q,K -> equal attention):" << std::endl;
        for (uint32_t pos = 0; pos < seq_len; pos++) {
            float val = gpuOut[pos * head_dim];  // all dims should be same
            std::cout << "    Position " << pos << ": output=" << val
                      << " expected=" << expected[pos];
            float diff = std::fabs(val - expected[pos]);
            if (diff > 0.01f) {
                std::cout << " FAIL";
                pass = false;
            } else {
                std::cout << " OK";
            }
            std::cout << std::endl;
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufQ->release(); bufK->release(); bufV->release(); bufOut->release();
        bufSeqLen->release(); bufHeadDim->release(); bufScale->release();
        pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 5: Performance Benchmark
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 5: Attention Performance Benchmark ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, attentionShader, "attention_multi_head");
        if (!pipeline) return -1;

        struct BenchCase {
            uint32_t num_heads, seq_len, head_dim;
            const char* label;
        };

        BenchCase cases[] = {
            {8, 64, 64, "8 heads, seq=64, dim=64 (small)"},
            {8, 128, 64, "8 heads, seq=128, dim=64 (medium)"},
            {32, 256, 128, "32 heads, seq=256, dim=128 (LLaMA-like)"},
        };

        bool allPass = true;

        for (auto& bc : cases) {
            uint32_t totalSize = bc.num_heads * bc.seq_len * bc.head_dim;
            float scale = 1.0f / std::sqrt((float)bc.head_dim);

            MTL::Buffer* bufQ = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufK = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufV = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufOut = device->newBuffer(totalSize * sizeof(float), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufSeqLen = device->newBuffer(&bc.seq_len, sizeof(uint32_t), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufHeadDim = device->newBuffer(&bc.head_dim, sizeof(uint32_t), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufScale = device->newBuffer(&scale, sizeof(float), MTL::ResourceStorageModeShared);
            MTL::Buffer* bufNumHeads = device->newBuffer(&bc.num_heads, sizeof(uint32_t), MTL::ResourceStorageModeShared);

            float* Q = (float*)bufQ->contents();
            float* K = (float*)bufK->contents();
            float* V = (float*)bufV->contents();
            for (uint32_t i = 0; i < totalSize; i++) {
                Q[i] = dist(rng);
                K[i] = dist(rng);
                V[i] = dist(rng);
            }

            // Warmup
            {
                MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
                MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
                encoder->setComputePipelineState(pipeline);
                encoder->setBuffer(bufQ, 0, 0);
                encoder->setBuffer(bufK, 0, 1);
                encoder->setBuffer(bufV, 0, 2);
                encoder->setBuffer(bufOut, 0, 3);
                encoder->setBuffer(bufSeqLen, 0, 4);
                encoder->setBuffer(bufHeadDim, 0, 5);
                encoder->setBuffer(bufScale, 0, 6);
                encoder->setBuffer(bufNumHeads, 0, 7);
                MTL::Size gridSize = MTL::Size(256, bc.seq_len, bc.num_heads);
                MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
                encoder->dispatchThreads(gridSize, threadgroupSize);
                encoder->endEncoding();
                cmdBuf->commit();
                cmdBuf->waitUntilCompleted();
            }

            // Timed run
            auto start = std::chrono::high_resolution_clock::now();
            {
                MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
                MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
                encoder->setComputePipelineState(pipeline);
                encoder->setBuffer(bufQ, 0, 0);
                encoder->setBuffer(bufK, 0, 1);
                encoder->setBuffer(bufV, 0, 2);
                encoder->setBuffer(bufOut, 0, 3);
                encoder->setBuffer(bufSeqLen, 0, 4);
                encoder->setBuffer(bufHeadDim, 0, 5);
                encoder->setBuffer(bufScale, 0, 6);
                encoder->setBuffer(bufNumHeads, 0, 7);
                MTL::Size gridSize = MTL::Size(256, bc.seq_len, bc.num_heads);
                MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
                encoder->dispatchThreads(gridSize, threadgroupSize);
                encoder->endEncoding();
                cmdBuf->commit();
                cmdBuf->waitUntilCompleted();
            }
            auto end = std::chrono::high_resolution_clock::now();
            long long gpuTime = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

            // CPU timing
            std::vector<float> cpuOut(totalSize);
            auto cpuStart = std::chrono::high_resolution_clock::now();
            attention_multi_head_cpu(Q, K, V, cpuOut.data(), bc.num_heads, bc.seq_len, bc.head_dim, scale);
            auto cpuEnd = std::chrono::high_resolution_clock::now();
            long long cpuTime = std::chrono::duration_cast<std::chrono::microseconds>(cpuEnd - cpuStart).count();

            // Correctness check
            float* gpuOut = (float*)bufOut->contents();
            bool correct = verify(gpuOut, cpuOut.data(), totalSize, 1e-2f);
            if (!correct) allPass = false;

            std::cout << "  " << bc.label << std::endl;
            std::cout << "    GPU: " << gpuTime << " us | CPU: " << cpuTime << " us"
                      << " | Speedup: " << (float)cpuTime / gpuTime << "x"
                      << " | " << (correct ? "PASS" : "FAIL") << std::endl;

            bufQ->release(); bufK->release(); bufV->release(); bufOut->release();
            bufSeqLen->release(); bufHeadDim->release(); bufScale->release();
            bufNumHeads->release();
        }

        std::cout << "  Overall: " << (allPass ? "PASS" : "FAIL") << std::endl;
        if (allPass) passed++;

        pipeline->release();
    }

    // ═══════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════
    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    commandQueue->release();
    device->release();

    return (passed == total) ? 0 : 1;
}