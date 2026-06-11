#pragma once

#include <Metal/Metal.hpp>
#include <vector>
#include <cstdint>
#include <iostream>

namespace metal_llm {

// KV Cache for one transformer layer
struct LayerCache {
    MTL::Buffer* k_cache;  // [max_seq_len, num_kv_heads, head_dim]
    MTL::Buffer* v_cache;  // [max_seq_len, num_kv_heads, head_dim]
};

// Manages KV caches for all layers
class KVCache {
public:
    KVCache() = default;
    KVCache(KVCache&& other) noexcept;
    KVCache& operator=(KVCache&& other) noexcept;
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    ~KVCache();

    // Initialize cache for a model
    void initialize(
        MTL::Device* device,
        uint32_t numLayers,
        uint32_t maxSeqLen,
        uint32_t numKVHeads,
        uint32_t headDim
    );

    // Get current sequence position (how many tokens are cached)
    uint32_t currentPos() const { return m_currentPos; }

    // Get cache buffers for a layer
    MTL::Buffer* getKeyCache(uint32_t layer) const { return m_layers[layer].k_cache; }
    MTL::Buffer* getValueCache(uint32_t layer) const { return m_layers[layer].v_cache; }

    // Append new K,V values at the current position for a given layer
    // k_new: [num_new_tokens, num_kv_heads, head_dim]
    // v_new: [num_new_tokens, num_kv_heads, head_dim]
    void append(uint32_t layer, const float* k_new, const float* v_new, uint32_t numNewTokens);

    // Advance position counter (call after appending to ALL layers)
    void advancePos(uint32_t numTokens) { m_currentPos += numTokens; }

    // Reset cache (for new generation)
    void reset() { m_currentPos = 0; }

    // Stats
    uint32_t maxSeqLen() const { return m_maxSeqLen; }
    uint32_t numLayers() const { return m_numLayers; }
    size_t totalCacheBytes() const;

    void printStats() const {
        std::cout << "KV Cache Stats:" << std::endl;
        std::cout << "  Layers: " << m_numLayers << std::endl;
        std::cout << "  Max seq len: " << m_maxSeqLen << std::endl;
        std::cout << "  KV Heads: " << m_numKVHeads << std::endl;
        std::cout << "  Head dim: " << m_headDim << std::endl;
        std::cout << "  Current pos: " << m_currentPos << std::endl;
        std::cout << "  Cache memory: " << totalCacheBytes() / (1024 * 1024) << " MB" << std::endl;
    }

private:
    std::vector<LayerCache> m_layers;
    uint32_t m_numLayers = 0;
    uint32_t m_maxSeqLen = 0;
    uint32_t m_numKVHeads = 0;
    uint32_t m_headDim = 0;
    uint32_t m_currentPos = 0;
    bool m_initialized = false;
};

} // namespace metal_llm