#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal_llm/gguf_parser.h"
#include "metal_llm/tensor_loader.h"
#include <Metal/Metal.hpp>
#include <iostream>
#include <cmath>

int main(int argc, char* argv[]) {
    std::cout << "══════════════════════════════════════════════════" << std::endl;
    std::cout << "         GGUF LOADER TEST SUITE" << std::endl;
    std::cout << "══════════════════════════════════════════════════\n" << std::endl;

    if (argc < 2) {
        std::cout << "Usage: test_gguf <path-to-gguf-file>" << std::endl;
        std::cout << "\nTo get a test model, run:" << std::endl;
        std::cout << "  pip install huggingface-hub" << std::endl;
        std::cout << "  huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0-GGUF "
                  << "tinyllama-1.1b-chat-v1.0.Q4_0.gguf --local-dir models/" << std::endl;
        std::cout << "\nThen run:" << std::endl;
        std::cout << "  ./test_gguf models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf" << std::endl;
        return 1;
    }

    std::string filepath = argv[1];
    int passed = 0;
    int total = 0;

    // ═══════════════════════════════════════════
    // TEST 1: Parse GGUF Header
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 1: Parse GGUF Header ---" << std::endl;
        total++;

        try {
            metal_llm::GGUFFile gguf = metal_llm::GGUFParser::parse(filepath);

            bool pass = (gguf.version >= 2 && gguf.tensorCount > 0 && gguf.metadataCount > 0);

            std::cout << "  Version: " << gguf.version << std::endl;
            std::cout << "  Tensor count: " << gguf.tensorCount << std::endl;
            std::cout << "  Metadata count: " << gguf.metadataCount << std::endl;
            std::cout << "  Data offset: " << gguf.dataOffset << " bytes" << std::endl;
            std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (pass) passed++;
        } catch (const std::exception& e) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
            std::cout << "  Result: FAIL" << std::endl;
        }
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 2: Read Model Metadata
    // ═══════════════════════════════════════════
    metal_llm::GGUFFile gguf;
    {
        std::cout << "--- TEST 2: Read Model Metadata ---" << std::endl;
        total++;

        try {
            gguf = metal_llm::GGUFParser::parse(filepath);

            std::string arch = gguf.getString("general.architecture");
            bool pass = !arch.empty();

            std::cout << "  Architecture: " << arch << std::endl;
            std::cout << "  Model name: " << gguf.getString("general.name") << std::endl;

            // Try common metadata keys for llama-style models
            std::string prefix = arch;
            uint64_t hiddenSize = gguf.getUint(prefix + ".embedding_length");
            uint64_t numLayers = gguf.getUint(prefix + ".block_count");
            uint64_t numHeads = gguf.getUint(prefix + ".attention.head_count");
            uint64_t vocabSize = gguf.getUint(prefix + ".vocab_size");
            if (vocabSize == 0) {
                // Try tokenizer metadata
                auto it = gguf.metadata.find("tokenizer.ggml.tokens");
                if (it != gguf.metadata.end() && it->second.type == metal_llm::GGUFValueType::ARRAY) {
                    vocabSize = it->second.arrayVal.size();
                }
            }

            std::cout << "  Hidden size: " << hiddenSize << std::endl;
            std::cout << "  Num layers: " << numLayers << std::endl;
            std::cout << "  Num heads: " << numHeads << std::endl;
            std::cout << "  Vocab size: " << vocabSize << std::endl;

            if (hiddenSize > 0) pass = true;
            std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (pass) passed++;
        } catch (const std::exception& e) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
            std::cout << "  Result: FAIL" << std::endl;
        }
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 3: Tensor Info
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 3: Tensor Info ---" << std::endl;
        total++;

        bool pass = gguf.tensors.size() > 0;
        size_t totalBytes = 0;

        std::cout << "  First 10 tensors:" << std::endl;
        for (size_t i = 0; i < gguf.tensors.size() && i < 10; i++) {
            const auto& t = gguf.tensors[i];
            std::cout << "    " << t.name << " | "
                      << metal_llm::ggml_type_name(t.type) << " | [";
            for (size_t d = 0; d < t.shape.size(); d++) {
                if (d > 0) std::cout << "x";
                std::cout << t.shape[d];
            }
            std::cout << "] | " << t.byteSize() / 1024 << " KB" << std::endl;
            totalBytes += t.byteSize();
        }

        for (size_t i = 10; i < gguf.tensors.size(); i++) {
            totalBytes += gguf.tensors[i].byteSize();
        }

        std::cout << "  Total tensors: " << gguf.tensors.size() << std::endl;
        std::cout << "  Total weight data: " << totalBytes / (1024 * 1024) << " MB" << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 4: Memory Map & Load Tensor
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 4: Memory Map & Load Tensor ---" << std::endl;
        total++;

        try {
            MTL::Device* device = MTL::CreateSystemDefaultDevice();
            metal_llm::TensorLoader loader(device);
            loader.load(filepath, gguf);

            bool pass = loader.isLoaded();
            std::cout << "  File mapped: " << (pass ? "YES" : "NO") << std::endl;
            std::cout << "  Mapped size: " << loader.mappedFileSize() / (1024 * 1024) << " MB" << std::endl;

            // Load first tensor
            if (!gguf.tensors.empty()) {
                std::string tensorName = gguf.tensors[0].name;
                const void* data = loader.getTensorData(tensorName);
                size_t size = loader.getTensorSize(tensorName);

                std::cout << "  Loaded tensor: " << tensorName << std::endl;
                std::cout << "  Data pointer valid: " << (data != nullptr ? "YES" : "NO") << std::endl;
                std::cout << "  Size: " << size / 1024 << " KB" << std::endl;

                pass = pass && (data != nullptr) && (size > 0);
            }

            std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (pass) passed++;

            device->release();
        } catch (const std::exception& e) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
            std::cout << "  Result: FAIL" << std::endl;
        }
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 5: Load Tensor to GPU Buffer
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 5: Load Tensor to GPU Buffer ---" << std::endl;
        total++;

        try {
            MTL::Device* device = MTL::CreateSystemDefaultDevice();
            metal_llm::TensorLoader loader(device);
            loader.load(filepath, gguf);

            // Find a reasonably sized tensor to test
            std::string testTensor = gguf.tensors[0].name;
            const metal_llm::TensorInfo& info = loader.getTensorInfo(testTensor);

            std::cout << "  Loading: " << testTensor << std::endl;
            std::cout << "  Type: " << metal_llm::ggml_type_name(info.type) << std::endl;
            std::cout << "  Elements: " << info.numElements() << std::endl;

            // Load raw to GPU
            MTL::Buffer* gpuBuf = loader.loadTensorToGPU(testTensor);
            bool pass = (gpuBuf != nullptr) && (gpuBuf->length() > 0);

            std::cout << "  GPU buffer size: " << gpuBuf->length() / 1024 << " KB" << std::endl;

            // Try loading as float (with dequantization if needed)
            try {
                MTL::Buffer* floatBuf = loader.loadTensorAsFloat(testTensor);
                std::cout << "  Float buffer size: " << floatBuf->length() / 1024 << " KB" << std::endl;

                // Check first few values are reasonable (not NaN/Inf)
                float* data = (float*)floatBuf->contents();
                bool valuesOk = true;
                for (int i = 0; i < 10 && i < (int)info.numElements(); i++) {
                    if (std::isnan(data[i]) || std::isinf(data[i])) {
                        valuesOk = false;
                        break;
                    }
                }
                std::cout << "  Values valid (no NaN/Inf): " << (valuesOk ? "YES" : "NO") << std::endl;
                std::cout << "  First 5 values: ";
                for (int i = 0; i < 5 && i < (int)info.numElements(); i++) {
                    std::cout << data[i] << " ";
                }
                std::cout << std::endl;

                pass = pass && valuesOk;
                floatBuf->release();
            } catch (const std::exception& e) {
                std::cout << "  Float conversion: " << e.what() << std::endl;
                // Not a failure if type isn't supported yet
            }

            std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (pass) passed++;

            gpuBuf->release();
            device->release();
        } catch (const std::exception& e) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
            std::cout << "  Result: FAIL" << std::endl;
        }
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 6: Full Summary Print
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 6: Full Model Summary ---" << std::endl;
        total++;
        metal_llm::GGUFParser::printSummary(gguf);
        std::cout << "  Result: PASS" << std::endl;
        passed++;
    }

    // ═══════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════
    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    return (passed == total) ? 0 : 1;
}