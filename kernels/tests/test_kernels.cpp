#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cassert>

// ═══════════════════════════════════════════
// CPU Reference Implementations
// ═══════════════════════════════════════════

void rmsnorm_cpu(const float* input, const float* weight, float* output,
                 uint32_t rows, uint32_t hidden_dim, float epsilon) {
    for (uint32_t row = 0; row < rows; row++) {
        float sum_sq = 0.0f;
        for (uint32_t i = 0; i < hidden_dim; i++) {
            float val = input[row * hidden_dim + i];
            sum_sq += val * val;
        }
        float rms = std::sqrt(sum_sq / hidden_dim + epsilon);
        for (uint32_t i = 0; i < hidden_dim; i++) {
            output[row * hidden_dim + i] = (input[row * hidden_dim + i] / rms) * weight[i];
        }
    }
}

void silu_cpu(const float* input, float* output, uint32_t size) {
    for (uint32_t i = 0; i < size; i++) {
        float x = input[i];
        float sigmoid_x = 1.0f / (1.0f + std::exp(-x));
        output[i] = x * sigmoid_x;
    }
}

void silu_multiply_cpu(const float* gate, const float* up, float* output, uint32_t size) {
    for (uint32_t i = 0; i < size; i++) {
        float x = gate[i];
        float sigmoid_x = 1.0f / (1.0f + std::exp(-x));
        output[i] = (x * sigmoid_x) * up[i];
    }
}

void softmax_cpu(const float* input, float* output, uint32_t rows, uint32_t cols) {
    for (uint32_t row = 0; row < rows; row++) {
        float max_val = -INFINITY;
        for (uint32_t i = 0; i < cols; i++) {
            max_val = std::max(max_val, input[row * cols + i]);
        }
        float sum = 0.0f;
        for (uint32_t i = 0; i < cols; i++) {
            output[row * cols + i] = std::exp(input[row * cols + i] - max_val);
            sum += output[row * cols + i];
        }
        for (uint32_t i = 0; i < cols; i++) {
            output[row * cols + i] /= sum;
        }
    }
}

// ═══════════════════════════════════════════
// Verification helper
// ═══════════════════════════════════════════
bool verify(const float* gpu, const float* cpu, uint32_t size, float tol = 1e-4f) {
    for (uint32_t i = 0; i < size; i++) {
        float diff = std::fabs(gpu[i] - cpu[i]);
        if (diff > tol) {
            std::cerr << "  MISMATCH at " << i << ": GPU=" << gpu[i]
                      << " CPU=" << cpu[i] << " diff=" << diff << std::endl;
            return false;
        }
    }
    return true;
}

// ═══════════════════════════════════════════
// Shader Sources
// ═══════════════════════════════════════════

const char* rmsnormShader = R"(
#include <metal_stdlib>
using namespace metal;

kernel void rmsnorm(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& hidden_dim [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    threadgroup float shared_sum[256];

    float partial_sum = 0.0f;
    for (uint i = local_id; i < hidden_dim; i += threads_per_group) {
        float val = input[row * hidden_dim + i];
        partial_sum += val * val;
    }
    shared_sum[local_id] = partial_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_sum[local_id] += shared_sum[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float rms = sqrt(shared_sum[0] / float(hidden_dim) + epsilon);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i < hidden_dim; i += threads_per_group) {
        float val = input[row * hidden_dim + i];
        output[row * hidden_dim + i] = (val / rms) * weight[i];
    }
}
)";

const char* siluShader = R"(
#include <metal_stdlib>
using namespace metal;

kernel void silu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float x = input[id];
    float sigmoid_x = 1.0f / (1.0f + exp(-x));
    output[id] = x * sigmoid_x;
}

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
)";

const char* softmaxShader = R"(
#include <metal_stdlib>
using namespace metal;

kernel void softmax(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    threadgroup float shared_data[256];

    float local_max = -INFINITY;
    for (uint i = local_id; i < cols; i += threads_per_group) {
        float val = input[row * cols + i];
        local_max = max(local_max, val);
    }
    shared_data[local_id] = local_max;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_data[local_id] = max(shared_data[local_id], shared_data[local_id + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float row_max = shared_data[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = local_id; i < cols; i += threads_per_group) {
        float val = exp(input[row * cols + i] - row_max);
        output[row * cols + i] = val;
        local_sum += val;
    }
    shared_data[local_id] = local_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_data[local_id] += shared_data[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float row_sum = shared_data[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i < cols; i += threads_per_group) {
        output[row * cols + i] /= row_sum;
    }
}
)";

// ═══════════════════════════════════════════
// Helper: Compile shader and get pipeline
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
    std::cout << "\n══════════════════════════════════════════" << std::endl;
    std::cout << "     TRANSFORMER KERNEL TEST SUITE" << std::endl;
    std::cout << "══════════════════════════════════════════\n" << std::endl;

    MTL::CommandQueue* commandQueue = device->newCommandQueue();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    int passed = 0;
    int total = 0;

    // ═══════════════════════════════════════════
    // TEST 1: RMSNorm
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST: RMSNorm ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, rmsnormShader, "rmsnorm");
        if (!pipeline) return -1;

        uint32_t rows = 4;
        uint32_t hidden_dim = 512;
        float epsilon = 1e-5f;
        uint32_t dataSize = rows * hidden_dim;

        // Allocate buffers
        MTL::Buffer* bufInput = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufWeight = device->newBuffer(hidden_dim * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOutput = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufDim = device->newBuffer(&hidden_dim, sizeof(uint32_t), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufEps = device->newBuffer(&epsilon, sizeof(float), MTL::ResourceStorageModeShared);

        // Fill data
        float* input = (float*)bufInput->contents();
        float* weight = (float*)bufWeight->contents();
        for (uint32_t i = 0; i < dataSize; i++) input[i] = dist(rng);
        for (uint32_t i = 0; i < hidden_dim; i++) weight[i] = dist(rng) * 0.5f + 1.0f;

        // GPU execution
        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufInput, 0, 0);
        encoder->setBuffer(bufWeight, 0, 1);
        encoder->setBuffer(bufOutput, 0, 2);
        encoder->setBuffer(bufDim, 0, 3);
        encoder->setBuffer(bufEps, 0, 4);

        // Dispatch: one threadgroup per row, 256 threads per group
        MTL::Size gridSize = MTL::Size(256, rows, 1);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> cpuOutput(dataSize);
        rmsnorm_cpu(input, weight, cpuOutput.data(), rows, hidden_dim, epsilon);

        // Verify
        float* gpuOutput = (float*)bufOutput->contents();
        bool pass = verify(gpuOutput, cpuOutput.data(), dataSize);
        std::cout << "  Rows: " << rows << ", Hidden: " << hidden_dim << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufInput->release(); bufWeight->release(); bufOutput->release();
        bufDim->release(); bufEps->release(); pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 2: SiLU
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST: SiLU ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, siluShader, "silu");
        if (!pipeline) return -1;

        uint32_t size = 4096;

        MTL::Buffer* bufInput = device->newBuffer(size * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOutput = device->newBuffer(size * sizeof(float), MTL::ResourceStorageModeShared);

        float* input = (float*)bufInput->contents();
        for (uint32_t i = 0; i < size; i++) input[i] = dist(rng);

        // GPU
        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufInput, 0, 0);
        encoder->setBuffer(bufOutput, 0, 1);

        MTL::Size gridSize = MTL::Size(size, 1, 1);
        NS::UInteger tgSize = pipeline->maxTotalThreadsPerThreadgroup();
        if (tgSize > size) tgSize = size;
        MTL::Size threadgroupSize = MTL::Size(tgSize, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> cpuOutput(size);
        silu_cpu(input, cpuOutput.data(), size);

        // Verify
        float* gpuOutput = (float*)bufOutput->contents();
        bool pass = verify(gpuOutput, cpuOutput.data(), size);
        std::cout << "  Size: " << size << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;

        // Print a few sample values
        std::cout << "  Samples: silu(-2.0)=" << gpuOutput[0]
                  << " silu(0.0)=" << gpuOutput[size/2]
                  << " silu(2.0)=" << gpuOutput[size-1] << std::endl;
        if (pass) passed++;

        bufInput->release(); bufOutput->release(); pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 3: SiLU Multiply (Fused Gate)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST: SiLU Multiply (Fused) ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, siluShader, "silu_multiply");
        if (!pipeline) return -1;

        uint32_t size = 4096;

        MTL::Buffer* bufGate = device->newBuffer(size * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufUp = device->newBuffer(size * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOutput = device->newBuffer(size * sizeof(float), MTL::ResourceStorageModeShared);

        float* gate = (float*)bufGate->contents();
        float* up = (float*)bufUp->contents();
        for (uint32_t i = 0; i < size; i++) {
            gate[i] = dist(rng);
            up[i] = dist(rng);
        }

        // GPU
        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufGate, 0, 0);
        encoder->setBuffer(bufUp, 0, 1);
        encoder->setBuffer(bufOutput, 0, 2);

        MTL::Size gridSize = MTL::Size(size, 1, 1);
        NS::UInteger tgSize = pipeline->maxTotalThreadsPerThreadgroup();
        if (tgSize > size) tgSize = size;
        MTL::Size threadgroupSize = MTL::Size(tgSize, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> cpuOutput(size);
        silu_multiply_cpu(gate, up, cpuOutput.data(), size);

        // Verify
        float* gpuOutput = (float*)bufOutput->contents();
        bool pass = verify(gpuOutput, cpuOutput.data(), size);
        std::cout << "  Size: " << size << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        bufGate->release(); bufUp->release(); bufOutput->release(); pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 4: Softmax
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST: Softmax ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, softmaxShader, "softmax");
        if (!pipeline) return -1;

        uint32_t rows = 8;
        uint32_t cols = 512;
        uint32_t dataSize = rows * cols;

        MTL::Buffer* bufInput = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOutput = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufCols = device->newBuffer(&cols, sizeof(uint32_t), MTL::ResourceStorageModeShared);

        float* input = (float*)bufInput->contents();
        for (uint32_t i = 0; i < dataSize; i++) input[i] = dist(rng);

        // GPU
        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufInput, 0, 0);
        encoder->setBuffer(bufOutput, 0, 1);
        encoder->setBuffer(bufCols, 0, 2);

        MTL::Size gridSize = MTL::Size(256, rows, 1);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // CPU reference
        std::vector<float> cpuOutput(dataSize);
        softmax_cpu(input, cpuOutput.data(), rows, cols);

        // Verify
        float* gpuOutput = (float*)bufOutput->contents();
        bool pass = verify(gpuOutput, cpuOutput.data(), dataSize, 1e-3f);

        // Extra check: each row should sum to 1.0
        bool sumCheck = true;
        for (uint32_t row = 0; row < rows; row++) {
            float rowSum = 0.0f;
            for (uint32_t col = 0; col < cols; col++) {
                rowSum += gpuOutput[row * cols + col];
            }
            if (std::fabs(rowSum - 1.0f) > 1e-3f) {
                std::cerr << "  Row " << row << " sum = " << rowSum << " (expected 1.0)" << std::endl;
                sumCheck = false;
            }
        }

        std::cout << "  Rows: " << rows << ", Cols: " << cols << std::endl;
        std::cout << "  Numerical match: " << (pass ? "PASS" : "FAIL") << std::endl;
        std::cout << "  Row sums = 1.0:  " << (sumCheck ? "PASS" : "FAIL") << std::endl;
        std::cout << "  Result: " << ((pass && sumCheck) ? "PASS" : "FAIL") << std::endl;
        if (pass && sumCheck) passed++;

        bufInput->release(); bufOutput->release(); bufCols->release(); pipeline->release();
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 5: Softmax Numerical Stability
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST: Softmax (Large Values - Stability) ---" << std::endl;
        total++;

        MTL::ComputePipelineState* pipeline = createPipeline(device, softmaxShader, "softmax");
        if (!pipeline) return -1;

        uint32_t rows = 2;
        uint32_t cols = 256;
        uint32_t dataSize = rows * cols;

        MTL::Buffer* bufInput = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufOutput = device->newBuffer(dataSize * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufCols = device->newBuffer(&cols, sizeof(uint32_t), MTL::ResourceStorageModeShared);

        // Use large values that would overflow without max subtraction
        float* input = (float*)bufInput->contents();
        for (uint32_t i = 0; i < dataSize; i++) input[i] = dist(rng) * 50.0f;  // values up to 100

        // GPU
        MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        encoder->setBuffer(bufInput, 0, 0);
        encoder->setBuffer(bufOutput, 0, 1);
        encoder->setBuffer(bufCols, 0, 2);

        MTL::Size gridSize = MTL::Size(256, rows, 1);
        MTL::Size threadgroupSize = MTL::Size(256, 1, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);

        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();

        // Check no NaN or Inf
        float* gpuOutput = (float*)bufOutput->contents();
        bool stable = true;
        for (uint32_t i = 0; i < dataSize; i++) {
            if (std::isnan(gpuOutput[i]) || std::isinf(gpuOutput[i])) {
                std::cerr << "  NaN/Inf at index " << i << std::endl;
                stable = false;
                break;
            }
        }

        // CPU reference
        std::vector<float> cpuOutput(dataSize);
        softmax_cpu(input, cpuOutput.data(), rows, cols);
        bool match = verify(gpuOutput, cpuOutput.data(), dataSize, 1e-3f);

        std::cout << "  Input range: [-100, 100]" << std::endl;
        std::cout << "  No NaN/Inf: " << (stable ? "PASS" : "FAIL") << std::endl;
        std::cout << "  Matches CPU: " << (match ? "PASS" : "FAIL") << std::endl;
        std::cout << "  Result: " << ((stable && match) ? "PASS" : "FAIL") << std::endl;
        if (stable && match) passed++;

        bufInput->release(); bufOutput->release(); bufCols->release(); pipeline->release();
    }

    // ═══════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════
    std::cout << "\n══════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════" << std::endl;

    commandQueue->release();
    device->release();

    return (passed == total) ? 0 : 1;
}