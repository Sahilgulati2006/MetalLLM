#pragma once

#include <Metal/Metal.hpp>
#include <string>
#include <unordered_map>
#include <stdexcept>
#include <iostream>

namespace metal_llm {

// Manages shader compilation and pipeline state objects.
// Provides a clean interface to dispatch kernels without touching Metal directly.
class KernelDispatcher {
public:
    KernelDispatcher(MTL::Device* device) : m_device(device) {}

    ~KernelDispatcher() {
        for (auto& [name, pipeline] : m_pipelines) {
            pipeline->release();
        }
        for (auto& [name, library] : m_libraries) {
            library->release();
        }
    }

    // No copy
    KernelDispatcher(const KernelDispatcher&) = delete;
    KernelDispatcher& operator=(const KernelDispatcher&) = delete;

    // Register a kernel from source code string
    void registerKernel(const std::string& name, const char* source) {
        NS::Error* error = nullptr;
        NS::String* src = NS::String::string(source, NS::UTF8StringEncoding);
        MTL::Library* library = m_device->newLibrary(src, nullptr, &error);
        if (!library) {
            std::string errMsg = "Failed to compile kernel '" + name + "': ";
            if (error) errMsg += error->localizedDescription()->utf8String();
            throw std::runtime_error(errMsg);
        }

        MTL::Function* function = library->newFunction(
            NS::String::string(name.c_str(), NS::UTF8StringEncoding));
        if (!function) {
            library->release();
            throw std::runtime_error("Function '" + name + "' not found in shader source.");
        }

        MTL::ComputePipelineState* pipeline = m_device->newComputePipelineState(function, &error);
        function->release();

        if (!pipeline) {
            library->release();
            std::string errMsg = "Failed to create pipeline for '" + name + "': ";
            if (error) errMsg += error->localizedDescription()->utf8String();
            throw std::runtime_error(errMsg);
        }

        m_libraries[name] = library;
        m_pipelines[name] = pipeline;
    }

    // Register multiple kernels from a single source (shared library)
    void registerKernels(const std::vector<std::string>& names, const char* source) {
        NS::Error* error = nullptr;
        NS::String* src = NS::String::string(source, NS::UTF8StringEncoding);
        MTL::Library* library = m_device->newLibrary(src, nullptr, &error);
        if (!library) {
            std::string errMsg = "Failed to compile shader library: ";
            if (error) errMsg += error->localizedDescription()->utf8String();
            throw std::runtime_error(errMsg);
        }

        for (const auto& name : names) {
            MTL::Function* function = library->newFunction(
                NS::String::string(name.c_str(), NS::UTF8StringEncoding));
            if (!function) {
                throw std::runtime_error("Function '" + name + "' not found in shader source.");
            }

            MTL::ComputePipelineState* pipeline = m_device->newComputePipelineState(function, &error);
            function->release();

            if (!pipeline) {
                std::string errMsg = "Failed to create pipeline for '" + name + "': ";
                if (error) errMsg += error->localizedDescription()->utf8String();
                throw std::runtime_error(errMsg);
            }

            m_pipelines[name] = pipeline;
        }

        // Store library under first name (just for lifecycle management)
        m_libraries[names[0] + "_lib"] = library;
    }

    // Get a pipeline by name
    MTL::ComputePipelineState* getPipeline(const std::string& name) const {
        auto it = m_pipelines.find(name);
        if (it == m_pipelines.end()) {
            throw std::runtime_error("Kernel '" + name + "' not registered.");
        }
        return it->second;
    }

    // Check if a kernel is registered
    bool hasKernel(const std::string& name) const {
        return m_pipelines.find(name) != m_pipelines.end();
    }

    // Get max threadgroup size for a kernel
    NS::UInteger maxThreadsPerThreadgroup(const std::string& name) const {
        return getPipeline(name)->maxTotalThreadsPerThreadgroup();
    }

    // Encode and dispatch a 1D kernel
    void dispatch1D(
        MTL::ComputeCommandEncoder* encoder,
        const std::string& kernelName,
        const std::vector<MTL::Buffer*>& buffers,
        uint32_t totalThreads
    ) {
        MTL::ComputePipelineState* pipeline = getPipeline(kernelName);
        encoder->setComputePipelineState(pipeline);

        for (uint32_t i = 0; i < buffers.size(); i++) {
            encoder->setBuffer(buffers[i], 0, i);
        }

        NS::UInteger threadGroupSize = pipeline->maxTotalThreadsPerThreadgroup();
        if (threadGroupSize > totalThreads) threadGroupSize = totalThreads;

        MTL::Size gridSize = MTL::Size(totalThreads, 1, 1);
        MTL::Size tgSize = MTL::Size(threadGroupSize, 1, 1);
        encoder->dispatchThreads(gridSize, tgSize);
    }

    // Encode and dispatch a 2D kernel (e.g., GEMM)
    void dispatch2D(
        MTL::ComputeCommandEncoder* encoder,
        const std::string& kernelName,
        const std::vector<MTL::Buffer*>& buffers,
        uint32_t gridX, uint32_t gridY,
        uint32_t tgX = 16, uint32_t tgY = 16
    ) {
        MTL::ComputePipelineState* pipeline = getPipeline(kernelName);
        encoder->setComputePipelineState(pipeline);

        for (uint32_t i = 0; i < buffers.size(); i++) {
            encoder->setBuffer(buffers[i], 0, i);
        }

        MTL::Size gridSize = MTL::Size(gridX, gridY, 1);
        MTL::Size tgSize = MTL::Size(tgX, tgY, 1);
        encoder->dispatchThreads(gridSize, tgSize);
    }

    // Encode and dispatch a 3D kernel (e.g., multi-head attention)
    void dispatch3D(
        MTL::ComputeCommandEncoder* encoder,
        const std::string& kernelName,
        const std::vector<MTL::Buffer*>& buffers,
        uint32_t gridX, uint32_t gridY, uint32_t gridZ,
        uint32_t tgX = 256, uint32_t tgY = 1, uint32_t tgZ = 1
    ) {
        MTL::ComputePipelineState* pipeline = getPipeline(kernelName);
        encoder->setComputePipelineState(pipeline);

        for (uint32_t i = 0; i < buffers.size(); i++) {
            encoder->setBuffer(buffers[i], 0, i);
        }

        MTL::Size gridSize = MTL::Size(gridX, gridY, gridZ);
        MTL::Size tgSize = MTL::Size(tgX, tgY, tgZ);
        encoder->dispatchThreads(gridSize, tgSize);
    }

    // List registered kernels
    std::vector<std::string> listKernels() const {
        std::vector<std::string> names;
        for (auto& [name, _] : m_pipelines) {
            names.push_back(name);
        }
        return names;
    }

private:
    MTL::Device* m_device;
    std::unordered_map<std::string, MTL::ComputePipelineState*> m_pipelines;
    std::unordered_map<std::string, MTL::Library*> m_libraries;
};

} // namespace metal_llm