#pragma once

#include "metal_llm/runtime.h"
#include "metal_llm/model_config.h"
#include "metal_llm/gguf_parser.h"
#include "metal_llm/tensor_loader.h"
#include <vector>
#include <string>

namespace metal_llm {

// Holds all GPU buffers for one transformer layer's weights
struct LayerWeights {
    MTL::Buffer* attn_norm;     // [hidden_size]
    MTL::Buffer* attn_q;        // [hidden_size, hidden_size]
    MTL::Buffer* attn_k;        // [hidden_size, kv_dim]
    MTL::Buffer* attn_v;        // [hidden_size, kv_dim]
    MTL::Buffer* attn_output;   // [hidden_size, hidden_size]
    MTL::Buffer* ffn_norm;      // [hidden_size]
    MTL::Buffer* ffn_gate;      // [hidden_size, intermediate_size]
    MTL::Buffer* ffn_up;        // [hidden_size, intermediate_size]
    MTL::Buffer* ffn_down;      // [intermediate_size, hidden_size]
};

// Holds all model weights on GPU
struct ModelWeights {
    MTL::Buffer* token_embedding;   // [vocab_size, hidden_size]
    MTL::Buffer* output_norm;       // [hidden_size]
    MTL::Buffer* output_weight;     // [hidden_size, vocab_size]
    std::vector<LayerWeights> layers;
};

// The main transformer inference class
class Transformer {
public:
    Transformer(Runtime& runtime);
    ~Transformer();

    // Load model from GGUF file
    void loadModel(const std::string& ggufPath);

    // Run forward pass: token_ids -> logits
    // Returns logits for the LAST token position (for generation)
    std::vector<float> forward(const std::vector<uint32_t>& tokenIds);

    // Get model config
    const ModelConfig& config() const { return m_config; }

    // Check if model is loaded
    bool isLoaded() const { return m_loaded; }

private:
    Runtime& m_runtime;
    ModelConfig m_config;
    ModelWeights m_weights;
    bool m_loaded = false;

    // Register transformer-specific kernels
    void registerKernels();

    // Forward pass stages
    void embedding(const std::vector<uint32_t>& tokenIds, MTL::Buffer* output);
    void applyRoPE(MTL::Buffer* q, MTL::Buffer* k, uint32_t seq_len, uint32_t startPos);
    void gqaAttention(MTL::Buffer* q, MTL::Buffer* k, MTL::Buffer* v,
                      MTL::Buffer* output, uint32_t seq_len);

    // Helper: matrix multiply (handles the shapes)
    void matmul(MTL::Buffer* input, MTL::Buffer* weight, MTL::Buffer* output,
                uint32_t M, uint32_t N, uint32_t K);
};

} // namespace metal_llm