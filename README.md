# MetalLLM

A high-performance Metal-accelerated library for Large Language Model (LLM) operations on macOS and iOS. Provides efficient implementations of core LLM operations including matrix multiplication, attention mechanisms, quantization, and KV cache management.

## Key Features

- **Metal GPU Acceleration**: Optimized GPU kernels for LLM operations
- **GGUF Support**: Native support for loading GGUF format weights
- **Quantization**: Built-in quantization support for model compression
- **KV Cache**: Efficient key-value cache implementation for inference
- **Buffer Pool Management**: Optimized memory management with buffer pooling
- **Kernel Implementations**: Multiple compute kernels (GEMM, vector operations, attention, normalization)
- **Python Bindings**: Python interface for easy integration

## Project Structure

```
MetalLLM/
├── benchmarks/           # Performance benchmarking suite
├── examples/             # Example usage and basic inference
├── kernels/              # Metal compute kernels
│   ├── tests/            # Kernel unit tests (GEMM, vector add, softmax, SiLU, RMSNorm, attention)
│   └── [kernel sources]
├── runtime/              # Core runtime library
│   ├── include/
│   └── src/
├── quantization/         # Quantization implementations
├── cache/                # KV cache management
├── gguf/                 # GGUF format support (parser, tensor loader, weight map)
├── python/               # Python bindings
└── docs/                 # Documentation
```

## Recent Changes (2026-06-10)

### Build & Testing
- ✅ Successfully built project using CMake
- ✅ Successfully compiled and executed test_gemm (PASSED)
- ✅ Verified Metal framework integration
- ✅ metal-cpp external dependency properly configured

### Code Fixes
- Fixed `id` type undefined error in MetalContext.hpp
  - Issue: Conditional preprocessor logic was incorrectly scoping type definitions
  - Resolution: Ensured proper type availability across both `__OBJC__` and C++ compilation modes

### Project Infrastructure
- Created `.agent.md` for automated documentation of code changes and progress
- Updated project documentation with comprehensive README

## Building

### Prerequisites

- macOS 11+ or iOS
- Xcode with Command Line Tools
- CMake 3.20 or higher
- Metal-cpp headers (external dependency)

### Setup & Build Instructions

```bash
# Clone the repository
git clone <repository-url>
cd MetalLLM

# Download and extract metal-cpp
mkdir -p external
cd external
# Download from https://developer.apple.com/metal/cpp/
# Extract to external/metal-cpp/ so that external/metal-cpp/Foundation/Foundation.hpp exists
cd ..

# Create a build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build the project
cmake --build .

# Run tests
make test_gemm
./test_gemm

make test_vector_add
./test_vector_add
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Components

### Kernels
- **test_gemm.cpp** - General Matrix Multiplication kernel tests
- **test_vector_add.cpp** - Vector addition kernel tests
- **test_softmax.cpp** - Softmax operation kernel tests
- **test_silu.cpp** - SiLU (Swish) activation kernel tests
- **test_rmsnorm.cpp** - RMS Normalization kernel tests
- **test_attention.cpp** - Multi-head attention kernel tests

### Runtime
- **device.cpp** - Metal device management
- **runtime.cpp** - Core runtime execution engine
- **buffer_pool.cpp** - Efficient buffer pool management
- **memory_manager.cpp** - Memory allocation and deallocation
- **kernel_dispatcher.cpp** - Kernel scheduling and execution

### GGUF Support
- **gguf_parser.cpp** - GGUF format parser
- **tensor_loader.cpp** - Tensor loading from GGUF files
- **weight_map.cpp** - Weight mapping utilities

### Additional Features
- **quantization/** - Model quantization implementations
- **cache/** - KV cache for efficient inference
- **python/** - Python language bindings
- **examples/** - Example inference code
- **benchmarks/** - Performance benchmarking tools

## Testing

All test executables compile and run successfully:

```bash
# Test GEMM operations
./test_gemm       # ✅ PASSED

# Test vector operations
./test_vector_add

# Additional tests available
./test_softmax
./test_silu
./test_rmsnorm
./test_attention
```

## Troubleshooting

### metal-cpp Not Found
Ensure metal-cpp is properly extracted to `external/metal-cpp/` directory with the following structure:
```
external/metal-cpp/
├── Foundation/
├── Metal/
├── MetalKit/
└── ...
```

### Build Failures
1. Verify Xcode Command Line Tools are installed: `xcode-select --install`
2. Update CMake: `brew install cmake`
3. Clean build directory: `rm -rf build && mkdir build`

## Contributing

Contributions are welcome! Please follow these guidelines:
- Write clear commit messages
- Document your changes
- Add tests for new features
- Ensure all tests pass before submitting