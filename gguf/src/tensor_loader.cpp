#include "metal_llm/tensor_loader.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <cmath>

namespace metal_llm {

TensorLoader::TensorLoader(MTL::Device* device) : m_device(device) {}

TensorLoader::~TensorLoader() {
    if (m_data) {
        munmap(m_data, m_fileSize);
        m_data = nullptr;
    }
    if (m_fd >= 0) {
        close(m_fd);
        m_fd = -1;
    }
}

void TensorLoader::load(const std::string& filepath, const GGUFFile& ggufInfo) {
    m_ggufInfo = ggufInfo;

    // Open file
    m_fd = open(filepath.c_str(), O_RDONLY);
    if (m_fd < 0) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }

    // Get file size
    struct stat st;
    if (fstat(m_fd, &st) < 0) {
        close(m_fd);
        m_fd = -1;
        throw std::runtime_error("Failed to stat file: " + filepath);
    }
    m_fileSize = st.st_size;

    // Memory map the file
    m_data = mmap(nullptr, m_fileSize, PROT_READ, MAP_PRIVATE, m_fd, 0);
    if (m_data == MAP_FAILED) {
        m_data = nullptr;
        close(m_fd);
        m_fd = -1;
        throw std::runtime_error("Failed to mmap file: " + filepath);
    }

    // Advise the kernel for sequential access
    madvise(m_data, m_fileSize, MADV_SEQUENTIAL);
}

const void* TensorLoader::getTensorData(const std::string& name) const {
    if (!m_data) throw std::runtime_error("No file loaded");

    auto it = m_ggufInfo.tensorIndex.find(name);
    if (it == m_ggufInfo.tensorIndex.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }

    const TensorInfo& info = m_ggufInfo.tensors[it->second];
    size_t absoluteOffset = m_ggufInfo.dataOffset + info.offset;

    return static_cast<const uint8_t*>(m_data) + absoluteOffset;
}

size_t TensorLoader::getTensorSize(const std::string& name) const {
    auto it = m_ggufInfo.tensorIndex.find(name);
    if (it == m_ggufInfo.tensorIndex.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    return m_ggufInfo.tensors[it->second].byteSize();
}

bool TensorLoader::hasTensor(const std::string& name) const {
    return m_ggufInfo.tensorIndex.find(name) != m_ggufInfo.tensorIndex.end();
}

const TensorInfo& TensorLoader::getTensorInfo(const std::string& name) const {
    auto it = m_ggufInfo.tensorIndex.find(name);
    if (it == m_ggufInfo.tensorIndex.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    return m_ggufInfo.tensors[it->second];
}

MTL::Buffer* TensorLoader::loadTensorToGPU(const std::string& name) const {
    const void* data = getTensorData(name);
    size_t size = getTensorSize(name);

    MTL::Buffer* buffer = m_device->newBuffer(size, MTL::ResourceStorageModeShared);
    if (!buffer) {
        throw std::runtime_error("Failed to allocate GPU buffer for tensor: " + name);
    }

    memcpy(buffer->contents(), data, size);
    return buffer;
}

MTL::Buffer* TensorLoader::loadTensorAsFloat(const std::string& name) const {
    const TensorInfo& info = getTensorInfo(name);
    const void* data = getTensorData(name);
    uint64_t numElements = info.numElements();

    // Allocate F32 buffer
    size_t floatSize = numElements * sizeof(float);
    MTL::Buffer* buffer = m_device->newBuffer(floatSize, MTL::ResourceStorageModeShared);
    if (!buffer) {
        throw std::runtime_error("Failed to allocate GPU buffer for tensor: " + name);
    }

    float* dst = (float*)buffer->contents();

    switch (info.type) {
        case GGMLType::F32:
            memcpy(dst, data, floatSize);
            break;
        case GGMLType::F16:
            convert_f16_to_f32(data, dst, numElements);
            break;
        case GGMLType::Q8_0:
            dequantize_q8_0(data, dst, numElements);
            break;
        case GGMLType::Q4_0:
            dequantize_q4_0(data, dst, numElements);
            break;
        case GGMLType::Q6_K:
            dequantize_q6_k(data, dst, numElements);
            break;
        default:
            buffer->release();
            throw std::runtime_error(
                "Unsupported tensor type for float conversion: " +
                std::string(ggml_type_name(info.type)) + " (tensor: " + name + ")"
            );
    }

    return buffer;
}

// ─── Dequantization Implementations ───

void TensorLoader::convert_f16_to_f32(const void* src, float* dst, size_t numElements) {
    const uint16_t* f16 = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < numElements; i++) {
        // IEEE 754 half-precision to single-precision conversion
        uint16_t h = f16[i];
        uint32_t sign = (h & 0x8000) << 16;
        uint32_t exponent = (h >> 10) & 0x1F;
        uint32_t mantissa = h & 0x3FF;

        uint32_t f;
        if (exponent == 0) {
            if (mantissa == 0) {
                f = sign; // zero
            } else {
                // subnormal
                exponent = 1;
                while (!(mantissa & 0x400)) {
                    mantissa <<= 1;
                    exponent--;
                }
                mantissa &= 0x3FF;
                f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
            }
        } else if (exponent == 31) {
            f = sign | 0x7F800000 | (mantissa << 13); // inf/nan
        } else {
            f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }

        memcpy(&dst[i], &f, sizeof(float));
    }
}

void TensorLoader::dequantize_q8_0(const void* src, float* dst, size_t numElements) {
    // Q8_0 format: blocks of 32 elements
    // Each block: 1 fp16 scale + 32 int8 values
    // Dequantized value = scale * int8_value

    const uint8_t* bytes = static_cast<const uint8_t*>(src);
    size_t numBlocks = numElements / 32;

    for (size_t block = 0; block < numBlocks; block++) {
        // Read scale (fp16)
        uint16_t scaleF16;
        memcpy(&scaleF16, bytes, 2);
        bytes += 2;

        // Convert scale to float
        float scale;
        convert_f16_to_f32(&scaleF16, &scale, 1);

        // Read 32 int8 values
        const int8_t* values = reinterpret_cast<const int8_t*>(bytes);
        bytes += 32;

        // Dequantize
        for (int i = 0; i < 32; i++) {
            dst[block * 32 + i] = scale * values[i];
        }
    }
}

void TensorLoader::dequantize_q4_0(const void* src, float* dst, size_t numElements) {
    // Q4_0 format: blocks of 32 elements
    // Each block: 1 fp16 scale + 16 bytes (32 4-bit values packed)
    // Dequantized value = scale * (int4_value - 8)

    const uint8_t* bytes = static_cast<const uint8_t*>(src);
    size_t numBlocks = numElements / 32;

    for (size_t block = 0; block < numBlocks; block++) {
        // Read scale (fp16)
        uint16_t scaleF16;
        memcpy(&scaleF16, bytes, 2);
        bytes += 2;

        float scale;
        convert_f16_to_f32(&scaleF16, &scale, 1);

        // Read 16 bytes = 32 nibbles
        for (int i = 0; i < 16; i++) {
            uint8_t packed = bytes[i];
            int8_t low = (packed & 0x0F) - 8;
            int8_t high = ((packed >> 4) & 0x0F) - 8;

            dst[block * 32 + i * 2] = scale * low;
            dst[block * 32 + i * 2 + 1] = scale * high;
        }
        bytes += 16;
    }
}

void TensorLoader::dequantize_q6_k(const void* src, float* dst, size_t numElements) {
    // Q6_K format: blocks of 256 elements
    // Block layout (210 bytes total):
    //   ql[128]    - lower 4 bits of 6-bit quants
    //   qh[64]     - upper 2 bits of 6-bit quants
    //   scales[16] - int8 scale values per group of 16
    //   d[2]       - fp16 super-block scale

    const uint8_t* bytes = static_cast<const uint8_t*>(src);
    size_t numBlocks = numElements / 256;

    for (size_t block = 0; block < numBlocks; block++) {
        const uint8_t* ql = bytes;
        const uint8_t* qh = bytes + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bytes + 192);

        // Read super-block scale (fp16 at offset 208)
        uint16_t d_fp16;
        memcpy(&d_fp16, bytes + 208, 2);
        float d;
        convert_f16_to_f32(&d_fp16, &d, 1);

        float* y = dst + block * 256;

        for (int n = 0; n < 256; n += 128) {
            int is = n / 16;
            for (int l = 0; l < 32; l++) {
                int8_t q1 = (int8_t)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;

                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
        }

        bytes += 210;  // advance to next block
    }
}
} // namespace metal_llm