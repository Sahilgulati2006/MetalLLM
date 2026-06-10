#pragma once

#include "device.h"
#include "buffer_pool.h"
#include "kernel_dispatcher.h"
#include <chrono>
#include <functional>

namespace metal_llm {

// The main Runtime class - single entry point for all GPU operations.
// Application code interacts with this, never directly with Metal.
class Runtime {
public:
    Runtime(size_t poolSize = 512 * 1024 * 1024)
        : m_device(),
          m_bufferPool(m_device.raw(), poolSize),
          m_dispatcher(m_device.raw()) {
        registerBuiltinKernels();
    }

    ~Runtime() = default;

    // No copy
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    // ─── Device Info ───
    std::string deviceName() const { return m_device.name(); }

    // ─── Buffer Management ───
    MTL::Buffer* allocBuffer(size_t size) {
        return m_bufferPool.acquire(size);
    }

    MTL::Buffer* allocBuffer(const void* data, size_t size) {
        MTL::Buffer* buf = m_bufferPool.acquire(size);
        memcpy(buf->contents(), data, size);
        return buf;
    }

    void freeBuffer(MTL::Buffer* buffer) {
        m_bufferPool.release(buffer);
    }

    // ─── Kernel Registration ───
    void registerKernel(const std::string& name, const char* source) {
        m_dispatcher.registerKernel(name, source);
    }

    void registerKernels(const std::vector<std::string>& names, const char* source) {
        m_dispatcher.registerKernels(names, source);
    }

    bool hasKernel(const std::string& name) const {
        return m_dispatcher.hasKernel(name);
    }

    // ─── High-Level Operations ───

    // Run a 1D kernel synchronously
    void run1D(const std::string& kernel, const std::vector<MTL::Buffer*>& buffers, uint32_t threads) {
        MTL::CommandBuffer* cmdBuf = m_device.newCommandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        m_dispatcher.dispatch1D(encoder, kernel, buffers, threads);
        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // Run a 2D kernel synchronously
    void run2D(const std::string& kernel, const std::vector<MTL::Buffer*>& buffers,
               uint32_t gridX, uint32_t gridY, uint32_t tgX = 16, uint32_t tgY = 16) {
        MTL::CommandBuffer* cmdBuf = m_device.newCommandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        m_dispatcher.dispatch2D(encoder, kernel, buffers, gridX, gridY, tgX, tgY);
        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // Run a 3D kernel synchronously
    void run3D(const std::string& kernel, const std::vector<MTL::Buffer*>& buffers,
               uint32_t gridX, uint32_t gridY, uint32_t gridZ,
               uint32_t tgX = 256, uint32_t tgY = 1, uint32_t tgZ = 1) {
        MTL::CommandBuffer* cmdBuf = m_device.newCommandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        m_dispatcher.dispatch3D(encoder, kernel, buffers, gridX, gridY, gridZ, tgX, tgY, tgZ);
        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // Run a custom encoded command (for complex multi-kernel operations)
    void runCustom(std::function<void(MTL::ComputeCommandEncoder*)> encodeFunc) {
        MTL::CommandBuffer* cmdBuf = m_device.newCommandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
        encodeFunc(encoder);
        encoder->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // Run with timing (returns microseconds)
    long long runTimed(std::function<void()> operation) {
        auto start = std::chrono::high_resolution_clock::now();
        operation();
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    }

    // ─── High-Level Math Ops ───

    // Vector addition: result = a + b
    void vectorAdd(MTL::Buffer* a, MTL::Buffer* b, MTL::Buffer* result, uint32_t count) {
        run1D("vector_add", {a, b, result}, count);
    }

    // SiLU activation: output = silu(input)
    void silu(MTL::Buffer* input, MTL::Buffer* output, uint32_t count) {
        run1D("silu", {input, output}, count);
    }

    // SiLU multiply (gated): output = silu(gate) * up
    void siluMultiply(MTL::Buffer* gate, MTL::Buffer* up, MTL::Buffer* output, uint32_t count) {
        run1D("silu_multiply", {gate, up, output}, count);
    }

    // GEMM: C = A * B (tiled)
    void gemm(MTL::Buffer* A, MTL::Buffer* B, MTL::Buffer* C,
              uint32_t M, uint32_t N, uint32_t K) {
        MTL::Buffer* bufM = allocBuffer(&M, sizeof(uint32_t));
        MTL::Buffer* bufN = allocBuffer(&N, sizeof(uint32_t));
        MTL::Buffer* bufK = allocBuffer(&K, sizeof(uint32_t));

        run2D("gemm_tiled", {A, B, C, bufM, bufN, bufK},
              ((N + 15) / 16) * 16, ((M + 15) / 16) * 16, 16, 16);

        freeBuffer(bufM);
        freeBuffer(bufN);
        freeBuffer(bufK);
    }

    // RMSNorm: output = rmsnorm(input, weight)
    void rmsnorm(MTL::Buffer* input, MTL::Buffer* weight, MTL::Buffer* output,
                 uint32_t rows, uint32_t hidden_dim, float epsilon = 1e-5f) {
        MTL::Buffer* bufDim = allocBuffer(&hidden_dim, sizeof(uint32_t));
        MTL::Buffer* bufEps = allocBuffer(&epsilon, sizeof(float));

        run2D("rmsnorm", {input, weight, output, bufDim, bufEps},
              256, rows, 256, 1);

        freeBuffer(bufDim);
        freeBuffer(bufEps);
    }

    // Softmax: output = softmax(input) per row
    void softmax(MTL::Buffer* input, MTL::Buffer* output, uint32_t rows, uint32_t cols) {
        MTL::Buffer* bufCols = allocBuffer(&cols, sizeof(uint32_t));

        run2D("softmax", {input, output, bufCols},
              256, rows, 256, 1);

        freeBuffer(bufCols);
    }

    // Multi-head attention
    void attention(MTL::Buffer* Q, MTL::Buffer* K, MTL::Buffer* V, MTL::Buffer* output,
                   uint32_t num_heads, uint32_t seq_len, uint32_t head_dim) {
        float scale = 1.0f / std::sqrt((float)head_dim);
        MTL::Buffer* bufSeqLen = allocBuffer(&seq_len, sizeof(uint32_t));
        MTL::Buffer* bufHeadDim = allocBuffer(&head_dim, sizeof(uint32_t));
        MTL::Buffer* bufScale = allocBuffer(&scale, sizeof(float));
        MTL::Buffer* bufNumHeads = allocBuffer(&num_heads, sizeof(uint32_t));

        run3D("attention_multi_head",
              {Q, K, V, output, bufSeqLen, bufHeadDim, bufScale, bufNumHeads},
              256, seq_len, num_heads,
              256, 1, 1);

        freeBuffer(bufSeqLen);
        freeBuffer(bufHeadDim);
        freeBuffer(bufScale);
        freeBuffer(bufNumHeads);
    }

    // ─── Stats ───
    void printStats() const {
        std::cout << "\n=== MetalLLM Runtime Stats ===" << std::endl;
        std::cout << "Device: " << m_device.name() << std::endl;
        std::cout << "Max buffer: " << m_device.maxBufferLength() / (1024*1024) << " MB" << std::endl;
        m_bufferPool.printStats();
        std::cout << "Registered kernels: ";
        for (const auto& k : m_dispatcher.listKernels()) {
            std::cout << k << " ";
        }
        std::cout << std::endl;
    }

    // ─── Access to internals (for advanced usage) ───
    Device& device() { return m_device; }
    BufferPool& bufferPool() { return m_bufferPool; }
    KernelDispatcher& dispatcher() { return m_dispatcher; }

private:
    void registerBuiltinKernels();

    Device m_device;
    BufferPool m_bufferPool;
    KernelDispatcher m_dispatcher;
};

} // namespace metal_llm