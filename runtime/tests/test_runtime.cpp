#include "metal_llm/runtime.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <random>

int main() {
    std::cout << "══════════════════════════════════════════════════" << std::endl;
    std::cout << "         MetalLLM RUNTIME TEST SUITE" << std::endl;
    std::cout << "══════════════════════════════════════════════════\n" << std::endl;

    int passed = 0;
    int total = 0;

    // ═══════════════════════════════════════════
    // Create Runtime (this initializes everything)
    // ═══════════════════════════════════════════
    metal_llm::Runtime runtime;
    std::cout << "Runtime initialized on: " << runtime.deviceName() << std::endl;
    std::cout << std::endl;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // ═══════════════════════════════════════════
    // TEST 1: Vector Add through Runtime
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 1: Runtime Vector Add ---" << std::endl;
        total++;

        uint32_t count = 4096;
        size_t size = count * sizeof(float);

        // Allocate through buffer pool
        MTL::Buffer* a = runtime.allocBuffer(size);
        MTL::Buffer* b = runtime.allocBuffer(size);
        MTL::Buffer* result = runtime.allocBuffer(size);

        float* aPtr = (float*)a->contents();
        float* bPtr = (float*)b->contents();
        for (uint32_t i = 0; i < count; i++) {
            aPtr[i] = (float)i;
            bPtr[i] = (float)(i * 2);
        }

        // Run through runtime (no Metal API calls here!)
        runtime.vectorAdd(a, b, result, count);

        // Verify
        float* rPtr = (float*)result->contents();
        bool pass = true;
        for (uint32_t i = 0; i < count; i++) {
            if (std::fabs(rPtr[i] - (aPtr[i] + bPtr[i])) > 1e-5f) {
                pass = false;
                break;
            }
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        // Return to pool (not freed — reusable!)
        runtime.freeBuffer(a);
        runtime.freeBuffer(b);
        runtime.freeBuffer(result);
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 2: SiLU through Runtime
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 2: Runtime SiLU ---" << std::endl;
        total++;

        uint32_t count = 2048;
        size_t size = count * sizeof(float);

        MTL::Buffer* input = runtime.allocBuffer(size);
        MTL::Buffer* output = runtime.allocBuffer(size);

        float* inPtr = (float*)input->contents();
        for (uint32_t i = 0; i < count; i++) {
            inPtr[i] = dist(rng);
        }

        runtime.silu(input, output, count);

        float* outPtr = (float*)output->contents();
        bool pass = true;
        for (uint32_t i = 0; i < count; i++) {
            float x = inPtr[i];
            float expected = x / (1.0f + std::exp(-x));
            if (std::fabs(outPtr[i] - expected) > 1e-4f) {
                pass = false;
                break;
            }
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        runtime.freeBuffer(input);
        runtime.freeBuffer(output);
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 3: GEMM through Runtime
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 3: Runtime GEMM ---" << std::endl;
        total++;

        uint32_t M = 64, N = 64, K = 64;

        MTL::Buffer* A = runtime.allocBuffer(M * K * sizeof(float));
        MTL::Buffer* B = runtime.allocBuffer(K * N * sizeof(float));
        MTL::Buffer* C = runtime.allocBuffer(M * N * sizeof(float));

        float* aPtr = (float*)A->contents();
        float* bPtr = (float*)B->contents();
        for (uint32_t i = 0; i < M * K; i++) aPtr[i] = dist(rng);
        for (uint32_t i = 0; i < K * N; i++) bPtr[i] = dist(rng);

        runtime.gemm(A, B, C, M, N, K);

        // CPU check
        float* cPtr = (float*)C->contents();
        bool pass = true;
        for (uint32_t row = 0; row < M && pass; row++) {
            for (uint32_t col = 0; col < N && pass; col++) {
                float expected = 0.0f;
                for (uint32_t i = 0; i < K; i++) {
                    expected += aPtr[row * K + i] * bPtr[i * N + col];
                }
                if (std::fabs(cPtr[row * N + col] - expected) > 1e-2f) {
                    pass = false;
                }
            }
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        runtime.freeBuffer(A);
        runtime.freeBuffer(B);
        runtime.freeBuffer(C);
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 4: RMSNorm through Runtime
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 4: Runtime RMSNorm ---" << std::endl;
        total++;

        uint32_t rows = 2;
        uint32_t hidden_dim = 256;
        float epsilon = 1e-5f;
        uint32_t dataSize = rows * hidden_dim;

        MTL::Buffer* input = runtime.allocBuffer(dataSize * sizeof(float));
        MTL::Buffer* weight = runtime.allocBuffer(hidden_dim * sizeof(float));
        MTL::Buffer* output = runtime.allocBuffer(dataSize * sizeof(float));

        float* inPtr = (float*)input->contents();
        float* wPtr = (float*)weight->contents();
        for (uint32_t i = 0; i < dataSize; i++) inPtr[i] = dist(rng);
        for (uint32_t i = 0; i < hidden_dim; i++) wPtr[i] = dist(rng) * 0.5f + 1.0f;

        runtime.rmsnorm(input, weight, output, rows, hidden_dim, epsilon);

        // CPU check
        float* outPtr = (float*)output->contents();
        bool pass = true;
        for (uint32_t row = 0; row < rows && pass; row++) {
            float sum_sq = 0.0f;
            for (uint32_t i = 0; i < hidden_dim; i++) {
                float val = inPtr[row * hidden_dim + i];
                sum_sq += val * val;
            }
            float rms = std::sqrt(sum_sq / hidden_dim + epsilon);
            for (uint32_t i = 0; i < hidden_dim; i++) {
                float expected = (inPtr[row * hidden_dim + i] / rms) * wPtr[i];
                if (std::fabs(outPtr[row * hidden_dim + i] - expected) > 1e-3f) {
                    pass = false;
                    break;
                }
            }
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        runtime.freeBuffer(input);
        runtime.freeBuffer(weight);
        runtime.freeBuffer(output);
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 5: Softmax through Runtime
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 5: Runtime Softmax ---" << std::endl;
        total++;

        uint32_t rows = 4;
        uint32_t cols = 256;
        uint32_t dataSize = rows * cols;

        MTL::Buffer* input = runtime.allocBuffer(dataSize * sizeof(float));
        MTL::Buffer* output = runtime.allocBuffer(dataSize * sizeof(float));

        float* inPtr = (float*)input->contents();
        for (uint32_t i = 0; i < dataSize; i++) inPtr[i] = dist(rng);

        runtime.softmax(input, output, rows, cols);

        // Check each row sums to 1.0
        float* outPtr = (float*)output->contents();
        bool pass = true;
        for (uint32_t row = 0; row < rows; row++) {
            float rowSum = 0.0f;
            for (uint32_t col = 0; col < cols; col++) {
                rowSum += outPtr[row * cols + col];
            }
            if (std::fabs(rowSum - 1.0f) > 1e-3f) {
                std::cerr << "  Row " << row << " sum = " << rowSum << std::endl;
                pass = false;
            }
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        runtime.freeBuffer(input);
        runtime.freeBuffer(output);
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 6: Attention through Runtime
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 6: Runtime Attention ---" << std::endl;
        total++;

        uint32_t num_heads = 4;
        uint32_t seq_len = 32;
        uint32_t head_dim = 64;
        uint32_t totalSize = num_heads * seq_len * head_dim;

        MTL::Buffer* Q = runtime.allocBuffer(totalSize * sizeof(float));
        MTL::Buffer* K = runtime.allocBuffer(totalSize * sizeof(float));
        MTL::Buffer* V = runtime.allocBuffer(totalSize * sizeof(float));
        MTL::Buffer* output = runtime.allocBuffer(totalSize * sizeof(float));

        float* qPtr = (float*)Q->contents();
        float* kPtr = (float*)K->contents();
        float* vPtr = (float*)V->contents();
        for (uint32_t i = 0; i < totalSize; i++) {
            qPtr[i] = dist(rng);
            kPtr[i] = dist(rng);
            vPtr[i] = dist(rng);
        }

        runtime.attention(Q, K, V, output, num_heads, seq_len, head_dim);

        // Spot check: output should not be NaN or zero
        float* outPtr = (float*)output->contents();
        bool pass = true;
        for (uint32_t i = 0; i < totalSize; i++) {
            if (std::isnan(outPtr[i]) || std::isinf(outPtr[i])) {
                pass = false;
                break;
            }
        }
        // Also verify not all zeros
        float sum = 0.0f;
        for (uint32_t i = 0; i < 100; i++) sum += std::fabs(outPtr[i]);
        if (sum < 1e-6f) pass = false;

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        runtime.freeBuffer(Q);
        runtime.freeBuffer(K);
        runtime.freeBuffer(V);
        runtime.freeBuffer(output);
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 7: Buffer Pool Reuse
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 7: Buffer Pool Reuse ---" << std::endl;
        total++;

        // Allocate and free several buffers, then check reuse
        size_t size = 4096 * sizeof(float);

        MTL::Buffer* b1 = runtime.allocBuffer(size);
        MTL::Buffer* b2 = runtime.allocBuffer(size);
        runtime.freeBuffer(b1);
        runtime.freeBuffer(b2);

        // These should come from pool (reuse)
        MTL::Buffer* b3 = runtime.allocBuffer(size);
        MTL::Buffer* b4 = runtime.allocBuffer(size);
        runtime.freeBuffer(b3);
        runtime.freeBuffer(b4);

        float reuseRate = runtime.bufferPool().reuseRate();
        bool pass = reuseRate > 0.0f;

        std::cout << "  Buffer reuse rate: " << reuseRate << "%" << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 8: Custom Kernel Registration
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 8: Custom Kernel Registration ---" << std::endl;
        total++;

        const char* customSource = R"(
            #include <metal_stdlib>
            using namespace metal;
            kernel void scale_by_two(
                device const float* input [[buffer(0)]],
                device float* output [[buffer(1)]],
                uint id [[thread_position_in_grid]]
            ) {
                output[id] = input[id] * 2.0f;
            }
        )";

        runtime.registerKernel("scale_by_two", customSource);

        uint32_t count = 1024;
        MTL::Buffer* input = runtime.allocBuffer(count * sizeof(float));
        MTL::Buffer* output = runtime.allocBuffer(count * sizeof(float));

        float* inPtr = (float*)input->contents();
        for (uint32_t i = 0; i < count; i++) inPtr[i] = (float)i;

        runtime.run1D("scale_by_two", {input, output}, count);

        float* outPtr = (float*)output->contents();
        bool pass = true;
        for (uint32_t i = 0; i < count; i++) {
            if (std::fabs(outPtr[i] - inPtr[i] * 2.0f) > 1e-5f) {
                pass = false;
                break;
            }
        }

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;

        runtime.freeBuffer(input);
        runtime.freeBuffer(output);
    }

    // ═══════════════════════════════════════════
    // Print stats and summary
    // ═══════════════════════════════════════════
    runtime.printStats();

    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    return (passed == total) ? 0 : 1;
}