#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>

// ═══════════════════════════════════════════
// CPU reference implementation
// ═══════════════════════════════════════════
void gemm_cpu(const float* A, const float* B, float* C, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t row = 0; row < M; row++) {
        for (uint32_t col = 0; col < N; col++) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < K; i++) {
                sum += A[row * K + i] * B[i * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

// ═══════════════════════════════════════════
// Check correctness (allow small floating point error)
// ═══════════════════════════════════════════
bool verify(const float* gpu_result, const float* cpu_result, uint32_t size, float tolerance = 1e-3f) {
    for (uint32_t i = 0; i < size; i++) {
        float diff = std::fabs(gpu_result[i] - cpu_result[i]);
        if (diff > tolerance) {
            std::cerr << "Mismatch at index " << i
                      << ": GPU=" << gpu_result[i]
                      << " CPU=" << cpu_result[i]
                      << " diff=" << diff << std::endl;
            return false;
        }
    }
    return true;
}

// ═══════════════════════════════════════════
// Shader source (embedded)
// ═══════════════════════════════════════════
const char* shaderSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void gemm_naive(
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

constant uint TILE_SIZE = 16;

kernel void gemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float As[TILE_SIZE][TILE_SIZE];
    threadgroup float Bs[TILE_SIZE][TILE_SIZE];

    uint row = tgid.y * TILE_SIZE + tid.y;
    uint col = tgid.x * TILE_SIZE + tid.x;

    float sum = 0.0f;
    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (uint t = 0; t < numTiles; t++) {
        uint aCol = t * TILE_SIZE + tid.x;
        if (row < M && aCol < K) {
            As[tid.y][tid.x] = A[row * K + aCol];
        } else {
            As[tid.y][tid.x] = 0.0f;
        }

        uint bRow = t * TILE_SIZE + tid.y;
        if (bRow < K && col < N) {
            Bs[tid.y][tid.x] = B[bRow * N + col];
        } else {
            Bs[tid.y][tid.x] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE_SIZE; i++) {
            sum += As[tid.y][i] * Bs[i][tid.x];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
)";

// ═══════════════════════════════════════════
// Run a GEMM kernel and return execution time in microseconds
// ═══════════════════════════════════════════
long long run_gemm_kernel(
    MTL::Device* device,
    MTL::CommandQueue* commandQueue,
    MTL::ComputePipelineState* pipeline,
    MTL::Buffer* bufA,
    MTL::Buffer* bufB,
    MTL::Buffer* bufC,
    uint32_t M, uint32_t N, uint32_t K,
    bool tiled
) {
    // Dimension buffers
    MTL::Buffer* bufM = device->newBuffer(&M, sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* bufN = device->newBuffer(&N, sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* bufK = device->newBuffer(&K, sizeof(uint32_t), MTL::ResourceStorageModeShared);

    auto start = std::chrono::high_resolution_clock::now();

    MTL::CommandBuffer* cmdBuf = commandQueue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(bufA, 0, 0);
    encoder->setBuffer(bufB, 0, 1);
    encoder->setBuffer(bufC, 0, 2);
    encoder->setBuffer(bufM, 0, 3);
    encoder->setBuffer(bufN, 0, 4);
    encoder->setBuffer(bufK, 0, 5);

    if (tiled) {
        // Tiled: dispatch with explicit threadgroup size of TILE_SIZE x TILE_SIZE
        MTL::Size gridSize = MTL::Size((N + 15) / 16 * 16, (M + 15) / 16 * 16, 1);
        MTL::Size threadgroupSize = MTL::Size(16, 16, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);
    } else {
        // Naive: each thread computes one element
        MTL::Size gridSize = MTL::Size(N, M, 1);
        MTL::Size threadgroupSize = MTL::Size(16, 16, 1);
        encoder->dispatchThreads(gridSize, threadgroupSize);
    }

    encoder->endEncoding();
    cmdBuf->commit();
    cmdBuf->waitUntilCompleted();

    auto end = std::chrono::high_resolution_clock::now();

    bufM->release();
    bufN->release();
    bufK->release();

    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

// ═══════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════
int main() {
    // Get device
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "Metal not available." << std::endl;
        return -1;
    }
    std::cout << "Device: " << device->name()->utf8String() << std::endl;

    // Compile shaders
    NS::Error* error = nullptr;
    NS::String* source = NS::String::string(shaderSource, NS::UTF8StringEncoding);
    MTL::Library* library = device->newLibrary(source, nullptr, &error);
    if (!library) {
        std::cerr << "Shader compile error: "
                  << error->localizedDescription()->utf8String() << std::endl;
        return -1;
    }

    // Create pipelines for both kernels
    MTL::Function* naiveFunc = library->newFunction(
        NS::String::string("gemm_naive", NS::UTF8StringEncoding));
    MTL::Function* tiledFunc = library->newFunction(
        NS::String::string("gemm_tiled", NS::UTF8StringEncoding));

    MTL::ComputePipelineState* naivePipeline = device->newComputePipelineState(naiveFunc, &error);
    MTL::ComputePipelineState* tiledPipeline = device->newComputePipelineState(tiledFunc, &error);

    if (!naivePipeline || !tiledPipeline) {
        std::cerr << "Failed to create pipeline." << std::endl;
        return -1;
    }

    MTL::CommandQueue* commandQueue = device->newCommandQueue();

    // ═══════════════════════════════════════════
    // Test multiple matrix sizes
    // ═══════════════════════════════════════════
    struct TestCase {
        uint32_t M, N, K;
        const char* label;
    };

    TestCase tests[] = {
        {128, 128, 128, "128x128x128 (small)"},
        {512, 512, 512, "512x512x512 (medium)"},
        {1024, 1024, 1024, "1024x1024x1024 (large)"},
    };

    std::cout << "\n══════════════════════════════════════════════════════" << std::endl;
    std::cout << "          GEMM BENCHMARK: GPU Naive vs Tiled vs CPU" << std::endl;
    std::cout << "══════════════════════════════════════════════════════\n" << std::endl;

    // Random number generator
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& test : tests) {
        uint32_t M = test.M, N = test.N, K = test.K;
        uint32_t sizeA = M * K;
        uint32_t sizeB = K * N;
        uint32_t sizeC = M * N;

        // Allocate GPU buffers
        MTL::Buffer* bufA = device->newBuffer(sizeA * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufB = device->newBuffer(sizeB * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufC_naive = device->newBuffer(sizeC * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bufC_tiled = device->newBuffer(sizeC * sizeof(float), MTL::ResourceStorageModeShared);

        // Fill with random data
        float* A = (float*)bufA->contents();
        float* B = (float*)bufB->contents();
        for (uint32_t i = 0; i < sizeA; i++) A[i] = dist(rng);
        for (uint32_t i = 0; i < sizeB; i++) B[i] = dist(rng);

        // CPU reference
        std::vector<float> C_cpu(sizeC);
        auto cpuStart = std::chrono::high_resolution_clock::now();
        gemm_cpu(A, B, C_cpu.data(), M, N, K);
        auto cpuEnd = std::chrono::high_resolution_clock::now();
        long long cpuTime = std::chrono::duration_cast<std::chrono::microseconds>(cpuEnd - cpuStart).count();

        // GPU naive
        long long naiveTime = run_gemm_kernel(device, commandQueue, naivePipeline,
                                              bufA, bufB, bufC_naive, M, N, K, false);

        // GPU tiled
        long long tiledTime = run_gemm_kernel(device, commandQueue, tiledPipeline,
                                              bufA, bufB, bufC_tiled, M, N, K, true);

        // Verify correctness
        float* naiveResult = (float*)bufC_naive->contents();
        float* tiledResult = (float*)bufC_tiled->contents();
        bool naiveCorrect = verify(naiveResult, C_cpu.data(), sizeC);
        bool tiledCorrect = verify(tiledResult, C_cpu.data(), sizeC);

        // GFLOPS calculation: 2*M*N*K operations for matrix multiply
        double gflops = (2.0 * M * N * K) / 1e9;
        double naiveGflops = gflops / (naiveTime / 1e6);
        double tiledGflops = gflops / (tiledTime / 1e6);
        double cpuGflops = gflops / (cpuTime / 1e6);

        // Report
        std::cout << "--- " << test.label << " ---" << std::endl;
        std::cout << "  CPU:        " << cpuTime << " μs"
                  << "  (" << cpuGflops << " GFLOPS)"
                  << "  [reference]" << std::endl;
        std::cout << "  GPU Naive:  " << naiveTime << " μs"
                  << "  (" << naiveGflops << " GFLOPS)"
                  << "  " << (naiveCorrect ? "PASS" : "FAIL")
                  << "  speedup: " << (float)cpuTime / naiveTime << "x" << std::endl;
        std::cout << "  GPU Tiled:  " << tiledTime << " μs"
                  << "  (" << tiledGflops << " GFLOPS)"
                  << "  " << (tiledCorrect ? "PASS" : "FAIL")
                  << "  speedup: " << (float)cpuTime / tiledTime << "x" << std::endl;
        std::cout << "  Tiled vs Naive: " << (float)naiveTime / tiledTime << "x faster" << std::endl;
        std::cout << std::endl;

        bufA->release();
        bufB->release();
        bufC_naive->release();
        bufC_tiled->release();
    }

    // Cleanup
    naivePipeline->release();
    tiledPipeline->release();
    naiveFunc->release();
    tiledFunc->release();
    library->release();
    commandQueue->release();
    device->release();

    std::cout << "All GEMM tests complete." << std::endl;
    return 0;
}