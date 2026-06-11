#include "metal_llm/kv_cache.h"
#include <cstring>
#include <stdexcept>

namespace metal_llm {

KVCache::~KVCache() {
    for (auto& layer : m_layers) {
        if (layer.k_cache) layer.k_cache->release();
        if (layer.v_cache) layer.v_cache->release();
    }
}

KVCache::KVCache(KVCache&& other) noexcept {
    m_layers = std::move(other.m_layers);
    m_numLayers = other.m_numLayers;
    m_maxSeqLen = other.m_maxSeqLen;
    m_numKVHeads = other.m_numKVHeads;
    m_headDim = other.m_headDim;
    m_currentPos = other.m_currentPos;
    m_initialized = other.m_initialized;

    other.m_numLayers = 0;
    other.m_maxSeqLen = 0;
    other.m_numKVHeads = 0;
    other.m_headDim = 0;
    other.m_currentPos = 0;
    other.m_initialized = false;
}

KVCache& KVCache::operator=(KVCache&& other) noexcept {
    if (this != &other) {
        for (auto& layer : m_layers) {
            if (layer.k_cache) layer.k_cache->release();
            if (layer.v_cache) layer.v_cache->release();
        }

        m_layers = std::move(other.m_layers);
        m_numLayers = other.m_numLayers;
        m_maxSeqLen = other.m_maxSeqLen;
        m_numKVHeads = other.m_numKVHeads;
        m_headDim = other.m_headDim;
        m_currentPos = other.m_currentPos;
        m_initialized = other.m_initialized;

        other.m_numLayers = 0;
        other.m_maxSeqLen = 0;
        other.m_numKVHeads = 0;
        other.m_headDim = 0;
        other.m_currentPos = 0;
        other.m_initialized = false;
    }
    return *this;
}

void KVCache::initialize(
    MTL::Device* device,
    uint32_t numLayers,
    uint32_t maxSeqLen,
    uint32_t numKVHeads,
    uint32_t headDim
) {
    m_numLayers = numLayers;
    m_maxSeqLen = maxSeqLen;
    m_numKVHeads = numKVHeads;
    m_headDim = headDim;
    m_currentPos = 0;

    size_t cacheSize = maxSeqLen * numKVHeads * headDim * sizeof(float);

    m_layers.resize(numLayers);
    for (uint32_t i = 0; i < numLayers; i++) {
        m_layers[i].k_cache = device->newBuffer(cacheSize, MTL::ResourceStorageModeShared);
        m_layers[i].v_cache = device->newBuffer(cacheSize, MTL::ResourceStorageModeShared);

        if (!m_layers[i].k_cache || !m_layers[i].v_cache) {
            throw std::runtime_error("Failed to allocate KV cache for layer " + std::to_string(i));
        }

        // Zero out
        memset(m_layers[i].k_cache->contents(), 0, cacheSize);
        memset(m_layers[i].v_cache->contents(), 0, cacheSize);
    }

    m_initialized = true;
}

void KVCache::append(uint32_t layer, const float* k_new, const float* v_new, uint32_t numNewTokens) {
    if (!m_initialized) {
        throw std::runtime_error("KV cache not initialized");
    }
    if (m_currentPos + numNewTokens > m_maxSeqLen) {
        throw std::runtime_error("KV cache overflow: trying to write pos " +
            std::to_string(m_currentPos + numNewTokens) + " but max is " +
            std::to_string(m_maxSeqLen));
    }

    size_t rowSize = m_numKVHeads * m_headDim * sizeof(float);
    size_t offset = m_currentPos * m_numKVHeads * m_headDim * sizeof(float);
    size_t copySize = numNewTokens * rowSize;

    float* kDst = (float*)m_layers[layer].k_cache->contents();
    float* vDst = (float*)m_layers[layer].v_cache->contents();

    memcpy((uint8_t*)kDst + offset, k_new, copySize);
    memcpy((uint8_t*)vDst + offset, v_new, copySize);
}

size_t KVCache::totalCacheBytes() const {
    // 2 (K+V) * numLayers * maxSeqLen * numKVHeads * headDim * sizeof(float)
    return 2 * m_numLayers * m_maxSeqLen * m_numKVHeads * m_headDim * sizeof(float);
}

} // namespace metal_llm