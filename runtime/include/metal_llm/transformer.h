#pragma once

#include "metal_llm/runtime.h"
#include "metal_llm/model_config.h"
#include "metal_llm/gguf_parser.h"
#include "metal_llm/tensor_loader.h"
#include "metal_llm/kv_cache.h"
#include <vector>
#include <string>
#include <functional>

namespace metal_llm {

struct LayerWeights {
    MTL::Buffer* attn_norm;
    MTL::Buffer* attn_q;
    MTL::Buffer* attn_k;
    MTL::Buffer* attn_v;
    MTL::Buffer* attn_output;
    MTL::Buffer* ffn_norm;
    MTL::Buffer* ffn_gate;
    MTL::Buffer* ffn_up;
    MTL::Buffer* ffn_down;
};

struct ModelWeights {
    MTL::Buffer* token_embedding;
    MTL::Buffer* output_norm;
    MTL::Buffer* output_weight;
    std::vector<LayerWeights> layers;
};

// Sampling parameters
struct SamplingParams {
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.9f;
    uint32_t max_tokens = 128;
    uint32_t stop_token = 2;  // EOS token for LLaMA
};

class Transformer {
public:
    Transformer(Runtime& runtime);
    ~Transformer();

    // Load model from GGUF file
    void loadModel(const std::string& ggufPath);

    // Prefill: process entire prompt, fill KV cache
    // Returns logits for the last token
    std::vector<float> prefill(const std::vector<uint32_t>& tokenIds);

    // Decode: process ONE new token using KV cache
    // Returns logits for the next position
    std::vector<float> decode(uint32_t tokenId);

    // Full forward pass (no cache - original behavior)
    std::vector<float> forward(const std::vector<uint32_t>& tokenIds);

    // Generate: prefill + decode loop
    std::vector<uint32_t> generate(const std::vector<uint32_t>& promptTokens,
                                    const SamplingParams& params = SamplingParams());

    // Reset KV cache (call before new generation)
    void resetCache() { m_kvCache.reset(); }

    // Accessors
    const ModelConfig& config() const { return m_config; }
    bool isLoaded() const { return m_loaded; }
    const KVCache& kvCache() const { return m_kvCache; }

private:
    Runtime& m_runtime;
    ModelConfig m_config;
    ModelWeights m_weights;
    KVCache m_kvCache;
    bool m_loaded = false;

    void registerKernels();

    // Core operations
    void embedding(const std::vector<uint32_t>& tokenIds, MTL::Buffer* output);
    void embeddingSingle(uint32_t tokenId, MTL::Buffer* output);
    void applyRoPE(MTL::Buffer* q, MTL::Buffer* k, uint32_t seq_len, uint32_t startPos);
    void gqaAttention(MTL::Buffer* q, MTL::Buffer* k, MTL::Buffer* v,
                      MTL::Buffer* output, uint32_t seq_len);
    void gqaAttentionCached(MTL::Buffer* q, MTL::Buffer* k_cache, MTL::Buffer* v_cache,
                            MTL::Buffer* output, uint32_t q_len, uint32_t kv_len);
    void matmul(MTL::Buffer* input, MTL::Buffer* weight, MTL::Buffer* output,
                uint32_t M, uint32_t N, uint32_t K);

    // Sampling
    uint32_t sampleToken(const std::vector<float>& logits, const SamplingParams& params);
};

} // namespace metal_llm