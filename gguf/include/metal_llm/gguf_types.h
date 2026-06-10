#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace metal_llm {

// GGUF magic number
constexpr uint32_t GGUF_MAGIC = 0x46554747; // "GGUF" as little-endian uint32
// GGUF tensor data types
enum class GGMLType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    COUNT
};

// GGUF metadata value types
enum class GGUFValueType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

// Bytes per element for each type (for block-quantized types, this is per block)
inline size_t ggml_type_size(GGMLType type) {
    switch (type) {
        case GGMLType::F32: return 4;
        case GGMLType::F16: return 2;
        case GGMLType::Q4_0: return 18;   // block size 32: 16 bytes data + 2 bytes scale
        case GGMLType::Q4_1: return 20;
        case GGMLType::Q5_0: return 22;
        case GGMLType::Q5_1: return 24;
        case GGMLType::Q8_0: return 34;   // block size 32: 32 bytes data + 2 bytes scale
        case GGMLType::Q8_1: return 36;
        case GGMLType::Q2_K: return 84;
        case GGMLType::Q3_K: return 110;
        case GGMLType::Q4_K: return 144;
        case GGMLType::Q5_K: return 176;
        case GGMLType::Q6_K: return 210;
        case GGMLType::I8: return 1;
        case GGMLType::I16: return 2;
        case GGMLType::I32: return 4;
        case GGMLType::I64: return 8;
        case GGMLType::F64: return 8;
        default: return 0;
    }
}

// Block size for quantized types
inline size_t ggml_block_size(GGMLType type) {
    switch (type) {
        case GGMLType::F32: return 1;
        case GGMLType::F16: return 1;
        case GGMLType::Q4_0: return 32;
        case GGMLType::Q4_1: return 32;
        case GGMLType::Q5_0: return 32;
        case GGMLType::Q5_1: return 32;
        case GGMLType::Q8_0: return 32;
        case GGMLType::Q8_1: return 32;
        case GGMLType::Q2_K: return 256;
        case GGMLType::Q3_K: return 256;
        case GGMLType::Q4_K: return 256;
        case GGMLType::Q5_K: return 256;
        case GGMLType::Q6_K: return 256;
        case GGMLType::I8: return 1;
        case GGMLType::I16: return 1;
        case GGMLType::I32: return 1;
        case GGMLType::I64: return 1;
        case GGMLType::F64: return 1;
        default: return 0;
    }
}

inline const char* ggml_type_name(GGMLType type) {
    switch (type) {
        case GGMLType::F32: return "F32";
        case GGMLType::F16: return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q8_1: return "Q8_1";
        case GGMLType::Q2_K: return "Q2_K";
        case GGMLType::Q3_K: return "Q3_K";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        case GGMLType::I8: return "I8";
        case GGMLType::I16: return "I16";
        case GGMLType::I32: return "I32";
        default: return "UNKNOWN";
    }
}

// Tensor metadata
struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape;
    GGMLType type;
    uint64_t offset;     // offset into data section

    uint64_t numElements() const {
        uint64_t n = 1;
        for (auto dim : shape) n *= dim;
        return n;
    }

    size_t byteSize() const {
        uint64_t elements = numElements();
        size_t blockSize = ggml_block_size(type);
        size_t typeSize = ggml_type_size(type);
        return (elements / blockSize) * typeSize;
    }
};

// Metadata value (simplified - stores as string for easy access)
struct MetadataValue {
    GGUFValueType type;
    // Store common types
    std::string stringVal;
    uint64_t uintVal = 0;
    int64_t intVal = 0;
    double floatVal = 0.0;
    bool boolVal = false;
    std::vector<MetadataValue> arrayVal;
};

// Complete parsed GGUF file info
struct GGUFFile {
    uint32_t version;
    uint64_t tensorCount;
    uint64_t metadataCount;

    std::unordered_map<std::string, MetadataValue> metadata;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensorIndex;  // name -> index in tensors

    // Data section info
    size_t dataOffset;   // where tensor data begins in file

    // Convenience accessors
    std::string getString(const std::string& key, const std::string& defaultVal = "") const {
        auto it = metadata.find(key);
        if (it == metadata.end()) return defaultVal;
        return it->second.stringVal;
    }

    uint64_t getUint(const std::string& key, uint64_t defaultVal = 0) const {
        auto it = metadata.find(key);
        if (it == metadata.end()) return defaultVal;
        return it->second.uintVal;
    }

    double getFloat(const std::string& key, double defaultVal = 0.0) const {
        auto it = metadata.find(key);
        if (it == metadata.end()) return defaultVal;
        return it->second.floatVal;
    }

    const TensorInfo* getTensor(const std::string& name) const {
        auto it = tensorIndex.find(name);
        if (it == tensorIndex.end()) return nullptr;
        return &tensors[it->second];
    }
};

} // namespace metal_llm