#pragma once

#include "gguf_types.h"
#include <Metal/Metal.hpp>
#include <string>
#include <unordered_map>

namespace metal_llm {

// Memory-maps a GGUF file and provides access to tensor data
// without copying the entire file into memory.
class TensorLoader {
public:
    TensorLoader(MTL::Device* device);
    ~TensorLoader();

    // No copy
    TensorLoader(const TensorLoader&) = delete;
    TensorLoader& operator=(const TensorLoader&) = delete;

    // Load a GGUF file (mmap-based)
    void load(const std::string& filepath, const GGUFFile& ggufInfo);

    // Get raw pointer to tensor data (in mmap'd region)
    const void* getTensorData(const std::string& name) const;

    // Get tensor data size in bytes
    size_t getTensorSize(const std::string& name) const;

    // Load a tensor into a Metal buffer (copies from mmap to GPU buffer)
    MTL::Buffer* loadTensorToGPU(const std::string& name) const;

    // Load a tensor and dequantize to F32 Metal buffer
    MTL::Buffer* loadTensorAsFloat(const std::string& name) const;

    // Check if a tensor exists
    bool hasTensor(const std::string& name) const;

    // Get info about a loaded tensor
    const TensorInfo& getTensorInfo(const std::string& name) const;

    // Stats
    size_t mappedFileSize() const { return m_fileSize; }
    bool isLoaded() const { return m_data != nullptr; }

private:
    MTL::Device* m_device;

    // mmap state
    void* m_data = nullptr;
    size_t m_fileSize = 0;
    int m_fd = -1;

    // GGUF info (from parser)
    GGUFFile m_ggufInfo;

    // Helper: dequantize Q8_0 block to float
    static void dequantize_q8_0(const void* src, float* dst, size_t numElements);
    // Helper: dequantize Q4_0 block to float
    static void dequantize_q4_0(const void* src, float* dst, size_t numElements);
    // Helper: dequantize Q6_K block to float
    static void dequantize_q6_k(const void* src, float* dst, size_t numElements);
    // Helper: convert F16 to F32
    static void convert_f16_to_f32(const void* src, float* dst, size_t numElements);
};

} // namespace metal_llm