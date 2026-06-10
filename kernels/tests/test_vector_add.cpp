#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <iostream>
#include <vector>
#include <cassert>
#include <chrono>

int main() {
    // ═══════════════════════════════════════════
    // STEP 1: Get the GPU device
    // ═══════════════════════════════════════════
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "Metal is not supported on this device." << std::endl;
        return -1;
    }
    std::cout << "Device: " << device->name()->utf8String() << std::endl;

    // ═══════════════════════════════════════════
    // STEP 2: Load the shader and create pipeline
    // ═══════════════════════════════════════════
    NS::Error* error = nullptr;

    // Load the .metal source file
    NS::String* source = NS::String::string(
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void vector_add(\n"
        "    device const float* a [[buffer(0)]],\n"
        "    device const float* b [[buffer(1)]],\n"
        "    device float* result [[buffer(2)]],\n"
        "    uint id [[thread_position_in_grid]]\n"
        ") {\n"
        "    result[id] = a[id] + b[id];\n"
        "}\n",
        NS::UTF8StringEncoding
    );

    MTL::Library* library = device->newLibrary(source, nullptr, &error);
    if (!library) {
        std::cerr << "Failed to compile shader: " 
                  << error->localizedDescription()->utf8String() << std::endl;
        return -1;
    }

    MTL::Function* function = library->newFunction(
        NS::String::string("vector_add", NS::UTF8StringEncoding)
    );
    
    MTL::ComputePipelineState* pipeline = device->newComputePipelineState(function, &error);
    if (!pipeline) {
        std::cerr << "Failed to create pipeline." << std::endl;
        return -1;
    }

    // ═══════════════════════════════════════════
    // STEP 3: Prepare data
    // ═══════════════════════════════════════════
    const uint32_t arrayLength = 1 << 20; // 1M elements
    const uint32_t bufferSize = arrayLength * sizeof(float);

    MTL::Buffer* bufferA = device->newBuffer(bufferSize, MTL::ResourceStorageModeShared);
    MTL::Buffer* bufferB = device->newBuffer(bufferSize, MTL::ResourceStorageModeShared);
    MTL::Buffer* bufferResult = device->newBuffer(bufferSize, MTL::ResourceStorageModeShared);

    // Fill input buffers
    float* a = (float*)bufferA->contents();
    float* b = (float*)bufferB->contents();
    for (uint32_t i = 0; i < arrayLength; i++) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i * 2);
    }

    // ═══════════════════════════════════════════
    // STEP 4: Create command queue and encode
    // ═══════════════════════════════════════════
    MTL::CommandQueue* commandQueue = device->newCommandQueue();

    auto gpuStart = std::chrono::high_resolution_clock::now();

    MTL::CommandBuffer* commandBuffer = commandQueue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = commandBuffer->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(bufferA, 0, 0);       // buffer(0)
    encoder->setBuffer(bufferB, 0, 1);       // buffer(1)
    encoder->setBuffer(bufferResult, 0, 2);  // buffer(2)

    // Calculate thread dispatch sizes
    MTL::Size gridSize = MTL::Size(arrayLength, 1, 1);
    
    NS::UInteger threadGroupSize = pipeline->maxTotalThreadsPerThreadgroup();
    if (threadGroupSize > arrayLength) threadGroupSize = arrayLength;
    MTL::Size threadgroupSize = MTL::Size(threadGroupSize, 1, 1);

    encoder->dispatchThreads(gridSize, threadgroupSize);
    encoder->endEncoding();

    commandBuffer->commit();
    commandBuffer->waitUntilCompleted();

    auto gpuEnd = std::chrono::high_resolution_clock::now();

    // ═══════════════════════════════════════════
    // STEP 5: Verify results
    // ═══════════════════════════════════════════
    float* result = (float*)bufferResult->contents();
    
    bool correct = true;
    for (uint32_t i = 0; i < arrayLength; i++) {
        float expected = a[i] + b[i];
        if (result[i] != expected) {
            std::cerr << "Mismatch at " << i << ": " 
                      << result[i] << " != " << expected << std::endl;
            correct = false;
            break;
        }
    }

    // ═══════════════════════════════════════════
    // STEP 6: CPU benchmark for comparison
    // ═══════════════════════════════════════════
    std::vector<float> cpuResult(arrayLength);
    
    auto cpuStart = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < arrayLength; i++) {
        cpuResult[i] = a[i] + b[i];
    }
    auto cpuEnd = std::chrono::high_resolution_clock::now();

    // ═══════════════════════════════════════════
    // STEP 7: Report results
    // ═══════════════════════════════════════════
    auto gpuTime = std::chrono::duration_cast<std::chrono::microseconds>(gpuEnd - gpuStart).count();
    auto cpuTime = std::chrono::duration_cast<std::chrono::microseconds>(cpuEnd - cpuStart).count();

    std::cout << "\n=== Vector Addition Benchmark ===" << std::endl;
    std::cout << "Array size: " << arrayLength << " elements" << std::endl;
    std::cout << "Correctness: " << (correct ? "PASS" : "FAIL") << std::endl;
    std::cout << "GPU time: " << gpuTime << " μs" << std::endl;
    std::cout << "CPU time: " << cpuTime << " μs" << std::endl;
    std::cout << "Speedup: " << (float)cpuTime / gpuTime << "x" << std::endl;

    // Cleanup
    bufferA->release();
    bufferB->release();
    bufferResult->release();
    pipeline->release();
    function->release();
    library->release();
    commandQueue->release();
    device->release();

    return correct ? 0 : 1;
}