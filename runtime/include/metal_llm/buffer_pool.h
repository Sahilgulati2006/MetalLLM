#pragma once

#include <Metal/Metal.hpp>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <iostream>

namespace metal_llm {

// A buffer pool that reuses GPU buffers to avoid constant allocation/deallocation.
// Buffers are bucketed by size (rounded up to nearest power of 2).
class BufferPool {
public:
    BufferPool(MTL::Device* device, size_t maxPoolSize = 512 * 1024 * 1024)
        : m_device(device), m_maxPoolSize(maxPoolSize), m_currentPoolSize(0) {}

    ~BufferPool() {
        clear();
    }

    // No copy
    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    // Acquire a buffer of at least `size` bytes.
    // Returns a buffer from the pool if available, otherwise allocates new.
    MTL::Buffer* acquire(size_t size) {
        std::lock_guard<std::mutex> lock(m_mutex);

        size_t bucketSize = nextPowerOf2(size);

        auto it = m_pool.find(bucketSize);
        if (it != m_pool.end() && !it->second.empty()) {
            MTL::Buffer* buffer = it->second.back();
            it->second.pop_back();
            m_currentPoolSize -= bucketSize;
            m_acquiredCount++;
            m_reuseCount++;
            return buffer;
        }

        // Allocate new buffer
        MTL::Buffer* buffer = m_device->newBuffer(bucketSize, MTL::ResourceStorageModeShared);
        if (!buffer) {
            throw std::runtime_error("Failed to allocate Metal buffer of size " + std::to_string(bucketSize));
        }
        m_acquiredCount++;
        m_allocCount++;
        m_totalAllocated += bucketSize;
        return buffer;
    }

    // Return a buffer to the pool for reuse.
    // If pool is full, the buffer is released immediately.
    void release(MTL::Buffer* buffer) {
        if (!buffer) return;

        std::lock_guard<std::mutex> lock(m_mutex);

        size_t bufferSize = buffer->length();

        if (m_currentPoolSize + bufferSize > m_maxPoolSize) {
            // Pool is full, just free it
            buffer->release();
            return;
        }

        m_pool[bufferSize].push_back(buffer);
        m_currentPoolSize += bufferSize;
    }

    // Free all pooled buffers
    void clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (auto& [size, buffers] : m_pool) {
            for (auto* buf : buffers) {
                buf->release();
            }
        }
        m_pool.clear();
        m_currentPoolSize = 0;
    }

    // Stats
    size_t pooledBytes() const { return m_currentPoolSize; }
    size_t pooledCount() const {
        size_t count = 0;
        for (auto& [size, buffers] : m_pool) {
            count += buffers.size();
        }
        return count;
    }
    size_t totalAllocated() const { return m_totalAllocated; }
    size_t allocCount() const { return m_allocCount; }
    size_t reuseCount() const { return m_reuseCount; }
    size_t acquiredCount() const { return m_acquiredCount; }

    float reuseRate() const {
        if (m_acquiredCount == 0) return 0.0f;
        return (float)m_reuseCount / (float)m_acquiredCount * 100.0f;
    }

    void printStats() const {
        std::cout << "BufferPool Stats:" << std::endl;
        std::cout << "  Pooled: " << pooledCount() << " buffers (" 
                  << pooledBytes() / 1024 << " KB)" << std::endl;
        std::cout << "  Total acquired: " << m_acquiredCount << std::endl;
        std::cout << "  Fresh allocations: " << m_allocCount << std::endl;
        std::cout << "  Reused: " << m_reuseCount << std::endl;
        std::cout << "  Reuse rate: " << reuseRate() << "%" << std::endl;
        std::cout << "  Total allocated: " << m_totalAllocated / (1024*1024) << " MB" << std::endl;
    }

private:
    static size_t nextPowerOf2(size_t n) {
        if (n == 0) return 1;
        n--;
        n |= n >> 1;
        n |= n >> 2;
        n |= n >> 4;
        n |= n >> 8;
        n |= n >> 16;
        n |= n >> 32;
        return n + 1;
    }

    MTL::Device* m_device;
    size_t m_maxPoolSize;
    size_t m_currentPoolSize;

    // Pool: bucket size -> available buffers
    std::unordered_map<size_t, std::vector<MTL::Buffer*>> m_pool;
    std::mutex m_mutex;

    // Stats
    size_t m_totalAllocated = 0;
    size_t m_allocCount = 0;
    size_t m_reuseCount = 0;
    size_t m_acquiredCount = 0;
};

} // namespace metal_llm