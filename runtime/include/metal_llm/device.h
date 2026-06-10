#pragma once


#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <string>
#include <iostream>

namespace metal_llm {

class Device {
public:
    Device() {
        m_device = MTL::CreateSystemDefaultDevice();
        if (!m_device) {
            throw std::runtime_error("Metal is not supported on this device.");
        }
        m_commandQueue = m_device->newCommandQueue();
        if (!m_commandQueue) {
            throw std::runtime_error("Failed to create command queue.");
        }
    }

    ~Device() {
        if (m_commandQueue) m_commandQueue->release();
        if (m_device) m_device->release();
    }

    // No copy
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // Move
    Device(Device&& other) noexcept
        : m_device(other.m_device), m_commandQueue(other.m_commandQueue) {
        other.m_device = nullptr;
        other.m_commandQueue = nullptr;
    }

    MTL::Device* raw() const { return m_device; }
    MTL::CommandQueue* queue() const { return m_commandQueue; }

    std::string name() const {
        return m_device->name()->utf8String();
    }

    size_t maxBufferLength() const {
        return m_device->maxBufferLength();
    }

    size_t recommendedMaxWorkingSetSize() const {
        return m_device->recommendedMaxWorkingSetSize();
    }

    // Create a new command buffer from the queue
    MTL::CommandBuffer* newCommandBuffer() const {
        return m_commandQueue->commandBuffer();
    }

    // Create a buffer with shared storage (CPU + GPU accessible)
    MTL::Buffer* newBuffer(size_t size) const {
        return m_device->newBuffer(size, MTL::ResourceStorageModeShared);
    }

    // Create a buffer with initial data
    MTL::Buffer* newBuffer(const void* data, size_t size) const {
        return m_device->newBuffer(data, size, MTL::ResourceStorageModeShared);
    }

private:
    MTL::Device* m_device = nullptr;
    MTL::CommandQueue* m_commandQueue = nullptr;
};

} // namespace metal_llm