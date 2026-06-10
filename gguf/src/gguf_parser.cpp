#include "metal_llm/gguf_parser.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstring>

namespace metal_llm {

// Binary reader helper
class BinaryReader {
public:
    BinaryReader(const std::string& filepath) {
        m_file.open(filepath, std::ios::binary);
        if (!m_file.is_open()) {
            throw std::runtime_error("Failed to open file: " + filepath);
        }
        // Get file size
        m_file.seekg(0, std::ios::end);
        m_fileSize = m_file.tellg();
        m_file.seekg(0, std::ios::beg);
    }

    template<typename T>
    T read() {
        T value;
        m_file.read(reinterpret_cast<char*>(&value), sizeof(T));
        if (!m_file) throw std::runtime_error("Unexpected end of file");
        return value;
    }

    std::string readString() {
        uint64_t len = read<uint64_t>();
        if (len > 1024 * 1024) throw std::runtime_error("String too long: " + std::to_string(len));
        std::string str(len, '\0');
        m_file.read(&str[0], len);
        if (!m_file) throw std::runtime_error("Unexpected end of file reading string");
        return str;
    }

    void skip(size_t bytes) {
        m_file.seekg(bytes, std::ios::cur);
    }

    size_t tell() {
        return m_file.tellg();
    }

    size_t fileSize() const { return m_fileSize; }

private:
    std::ifstream m_file;
    size_t m_fileSize;
};

// Read a metadata value based on its type
static MetadataValue readValue(BinaryReader& reader, GGUFValueType type) {
    MetadataValue val;
    val.type = type;

    switch (type) {
        case GGUFValueType::UINT8:
            val.uintVal = reader.read<uint8_t>();
            break;
        case GGUFValueType::INT8:
            val.intVal = reader.read<int8_t>();
            break;
        case GGUFValueType::UINT16:
            val.uintVal = reader.read<uint16_t>();
            break;
        case GGUFValueType::INT16:
            val.intVal = reader.read<int16_t>();
            break;
        case GGUFValueType::UINT32:
            val.uintVal = reader.read<uint32_t>();
            break;
        case GGUFValueType::INT32:
            val.intVal = reader.read<int32_t>();
            break;
        case GGUFValueType::UINT64:
            val.uintVal = reader.read<uint64_t>();
            break;
        case GGUFValueType::INT64:
            val.intVal = reader.read<int64_t>();
            break;
        case GGUFValueType::FLOAT32:
            val.floatVal = reader.read<float>();
            break;
        case GGUFValueType::FLOAT64:
            val.floatVal = reader.read<double>();
            break;
        case GGUFValueType::BOOL:
            val.boolVal = reader.read<uint8_t>() != 0;
            break;
        case GGUFValueType::STRING:
            val.stringVal = reader.readString();
            break;
        case GGUFValueType::ARRAY: {
            GGUFValueType elemType = static_cast<GGUFValueType>(reader.read<uint32_t>());
            uint64_t count = reader.read<uint64_t>();
            val.arrayVal.resize(count);
            for (uint64_t i = 0; i < count; i++) {
                val.arrayVal[i] = readValue(reader, elemType);
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown metadata value type: " + std::to_string((uint32_t)type));
    }

    return val;
}

GGUFFile GGUFParser::parse(const std::string& filepath) {
    BinaryReader reader(filepath);
    GGUFFile file;

    // ─── Read header ───
    uint32_t magic = reader.read<uint32_t>();
    if (magic != GGUF_MAGIC) {
        throw std::runtime_error("Not a GGUF file (invalid magic number)");
    }

    file.version = reader.read<uint32_t>();
    if (file.version < 2 || file.version > 3) {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(file.version));
    }

    file.tensorCount = reader.read<uint64_t>();
    file.metadataCount = reader.read<uint64_t>();

    // ─── Read metadata key-value pairs ───
    for (uint64_t i = 0; i < file.metadataCount; i++) {
        std::string key = reader.readString();
        GGUFValueType valueType = static_cast<GGUFValueType>(reader.read<uint32_t>());
        MetadataValue value = readValue(reader, valueType);
        file.metadata[key] = value;
    }

    // ─── Read tensor infos ───
    file.tensors.resize(file.tensorCount);
    for (uint64_t i = 0; i < file.tensorCount; i++) {
        TensorInfo& tensor = file.tensors[i];

        tensor.name = reader.readString();
        uint32_t numDims = reader.read<uint32_t>();
        tensor.shape.resize(numDims);
        for (uint32_t d = 0; d < numDims; d++) {
            tensor.shape[d] = reader.read<uint64_t>();
        }
        tensor.type = static_cast<GGMLType>(reader.read<uint32_t>());
        tensor.offset = reader.read<uint64_t>();

        file.tensorIndex[tensor.name] = i;
    }

    // ─── Calculate data section offset ───
    // Data is aligned to 32 bytes after the header
    size_t currentPos = reader.tell();
    size_t alignment = 32;
    file.dataOffset = ((currentPos + alignment - 1) / alignment) * alignment;

    return file;
}

void GGUFParser::printSummary(const GGUFFile& file) {
    std::cout << "\n=== GGUF File Summary ===" << std::endl;
    std::cout << "Version: " << file.version << std::endl;
    std::cout << "Tensors: " << file.tensorCount << std::endl;
    std::cout << "Metadata entries: " << file.metadataCount << std::endl;
    std::cout << "Data offset: " << file.dataOffset << " bytes" << std::endl;

    // Print key metadata
    std::cout << "\n--- Model Metadata ---" << std::endl;
    std::vector<std::string> interestingKeys = {
        "general.architecture",
        "general.name",
        "general.file_type",
        "llama.context_length",
        "llama.embedding_length",
        "llama.block_count",
        "llama.attention.head_count",
        "llama.attention.head_count_kv",
        "llama.feed_forward_length",
        "llama.rope.freq_base",
    };

    for (const auto& key : interestingKeys) {
        auto it = file.metadata.find(key);
        if (it != file.metadata.end()) {
            std::cout << "  " << key << ": ";
            switch (it->second.type) {
                case GGUFValueType::STRING:
                    std::cout << it->second.stringVal;
                    break;
                case GGUFValueType::UINT32:
                case GGUFValueType::UINT64:
                    std::cout << it->second.uintVal;
                    break;
                case GGUFValueType::INT32:
                case GGUFValueType::INT64:
                    std::cout << it->second.intVal;
                    break;
                case GGUFValueType::FLOAT32:
                case GGUFValueType::FLOAT64:
                    std::cout << it->second.floatVal;
                    break;
                case GGUFValueType::BOOL:
                    std::cout << (it->second.boolVal ? "true" : "false");
                    break;
                default:
                    std::cout << "(complex type)";
                    break;
            }
            std::cout << std::endl;
        }
    }

    // Print tensor summary
    std::cout << "\n--- Tensors (first 20) ---" << std::endl;
    size_t totalBytes = 0;
    for (size_t i = 0; i < file.tensors.size() && i < 20; i++) {
        const auto& t = file.tensors[i];
        std::cout << "  " << t.name << " | ";
        std::cout << ggml_type_name(t.type) << " | [";
        for (size_t d = 0; d < t.shape.size(); d++) {
            if (d > 0) std::cout << ", ";
            std::cout << t.shape[d];
        }
        std::cout << "] | " << t.byteSize() / 1024 << " KB" << std::endl;
        totalBytes += t.byteSize();
    }
    if (file.tensors.size() > 20) {
        std::cout << "  ... and " << (file.tensors.size() - 20) << " more tensors" << std::endl;
        for (size_t i = 20; i < file.tensors.size(); i++) {
            totalBytes += file.tensors[i].byteSize();
        }
    }
    std::cout << "\n  Total tensor data: " << totalBytes / (1024 * 1024) << " MB" << std::endl;
}

} // namespace metal_llm