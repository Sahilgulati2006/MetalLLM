#pragma once

#include <Metal/Metal.hpp>
#include <cstdint>
#include <string>

namespace metal_llm {

// Quantization formats supported
enum class QuantFormat {
    F32,
    F16,
    Q8_0,
    Q4_0
};

inline const char* quantFormatName(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return "F32";
        case QuantFormat::F16: return "F16";
        case QuantFormat::Q8_0: return "Q8_0";
        case QuantFormat::Q4_0: return "Q4_0";
        default: return "UNKNOWN";
    }
}

inline size_t quantBytesPerElement(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return 4;
        case QuantFormat::F16: return 2;
        case QuantFormat::Q8_0: return 34.0 / 32.0 * 1;  // ~1.0625 bytes per element
        case QuantFormat::Q4_0: return 18.0 / 32.0 * 1;  // ~0.5625 bytes per element
        default: return 4;
    }
}

// Block sizes
inline uint32_t quantBlockSize(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return 1;
        case QuantFormat::F16: return 1;
        case QuantFormat::Q8_0: return 32;
        case QuantFormat::Q4_0: return 32;
        default: return 1;
    }
}

// Bytes per block
inline uint32_t quantBytesPerBlock(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return 4;
        case QuantFormat::F16: return 2;
        case QuantFormat::Q8_0: return 34;   // 2 (scale fp16) + 32 (int8 values)
        case QuantFormat::Q4_0: return 18;   // 2 (scale fp16) + 16 (packed nibbles)
        default: return 4;
    }
}

} // namespace metal_llm