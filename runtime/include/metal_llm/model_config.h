#pragma once

#include "metal_llm/gguf_types.h"
#include <string>
#include <cstdint>

namespace metal_llm {

struct ModelConfig {
    std::string architecture;
    std::string name;

    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;  // FFN size
    uint32_t num_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t context_length = 0;
    float rope_freq_base = 10000.0f;
    float rms_norm_eps = 1e-5f;

    // Derived
    uint32_t kv_head_dim() const { return head_dim; }
    uint32_t q_heads_per_kv() const { return num_attention_heads / num_kv_heads; }

    // Construct from GGUF metadata
    static ModelConfig fromGGUF(const GGUFFile& gguf) {
        ModelConfig cfg;

        cfg.architecture = gguf.getString("general.architecture");
        cfg.name = gguf.getString("general.name");

        std::string prefix = cfg.architecture;

        cfg.hidden_size = gguf.getUint(prefix + ".embedding_length");
        cfg.num_layers = gguf.getUint(prefix + ".block_count");
        cfg.num_attention_heads = gguf.getUint(prefix + ".attention.head_count");
        cfg.num_kv_heads = gguf.getUint(prefix + ".attention.head_count_kv");
        cfg.intermediate_size = gguf.getUint(prefix + ".feed_forward_length");
        cfg.context_length = gguf.getUint(prefix + ".context_length");

        double ropeBase = gguf.getFloat(prefix + ".rope.freq_base");
        if (ropeBase > 0) cfg.rope_freq_base = (float)ropeBase;

        double eps = gguf.getFloat(prefix + ".attention.layer_norm_rms_epsilon");
        if (eps > 0) cfg.rms_norm_eps = (float)eps;

        // Derive head_dim
        if (cfg.num_attention_heads > 0) {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }

        // Vocab size from tokenizer
        auto it = gguf.metadata.find("tokenizer.ggml.tokens");
        if (it != gguf.metadata.end() && it->second.type == GGUFValueType::ARRAY) {
            cfg.vocab_size = it->second.arrayVal.size();
        }
        if (cfg.vocab_size == 0) {
            cfg.vocab_size = gguf.getUint(prefix + ".vocab_size");
        }

        // If KV heads not specified, default to same as Q heads
        if (cfg.num_kv_heads == 0) {
            cfg.num_kv_heads = cfg.num_attention_heads;
        }

        return cfg;
    }

    void print() const {
        std::cout << "Model Config: " << name << std::endl;
        std::cout << "  Architecture: " << architecture << std::endl;
        std::cout << "  Vocab size: " << vocab_size << std::endl;
        std::cout << "  Hidden size: " << hidden_size << std::endl;
        std::cout << "  Intermediate (FFN): " << intermediate_size << std::endl;
        std::cout << "  Layers: " << num_layers << std::endl;
        std::cout << "  Q Heads: " << num_attention_heads << std::endl;
        std::cout << "  KV Heads: " << num_kv_heads << std::endl;
        std::cout << "  Head dim: " << head_dim << std::endl;
        std::cout << "  Context length: " << context_length << std::endl;
        std::cout << "  RoPE base: " << rope_freq_base << std::endl;
        std::cout << "  GQA ratio: " << q_heads_per_kv() << " Q per KV" << std::endl;
    }
};

} // namespace metal_llm