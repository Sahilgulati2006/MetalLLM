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

### GGUF Model Loader 🆕
- ✅ **metal_llm_gguf** - Static library for GGUF format support
  - GGUF parser for reading header, metadata, and tensor info
  - Tensor loader with memory mapping support
  - GPU buffer management for tensors
  - Quantized tensor dequantization (to float)
  - Support for multiple quantization formats, including Q6_K
  - Metadata extraction (architecture, model name, dimensions, etc.)

- ✅ **test_gguf.cpp** - Comprehensive GGUF loader test suite (263 lines) 🆕
  - **TEST 1: Parse GGUF Header** - Validates GGUF file format and version
  - **TEST 2: Read Model Metadata** - Extracts model architecture and parameters
  - **TEST 3: Tensor Info** - Lists all tensors with shapes and data types
  - **TEST 4: Memory Map & Load Tensor** - File memory mapping and tensor access
  - **TEST 5: Load Tensor to GPU Buffer** - GPU buffer allocation and dequantization
  - **TEST 6: Full Model Summary** - Complete model information display
  - Supports popular quantization formats (Q4_0, Q4_1, F32, F16, Q8_0, Q6_K)
  - Compatible with HuggingFace GGUF models (TinyLlama, Llama, Mistral, etc.)
  - **Result**: All tests PASSED (with compatible GGUF model file)

### Runtime Integration & High-Level API
- ✅ **metal_llm_runtime** - Static library providing unified runtime API
  - Kernel dispatcher for Metal compute kernel execution
  - Buffer pool management for efficient memory reuse
  - Device management and initialization
  - High-level operation wrappers (vectorAdd, silu, gemm, rmsnorm, softmax, attention)
  - Custom kernel registration and execution

- ✅ **test_runtime.cpp** - Comprehensive runtime integration test suite (389 lines) 🆕
  - **TEST 1: Vector Add** - Runtime wrapper for vector addition (4096 elements)
  - **TEST 2: SiLU** - Runtime SiLU activation (2048 elements)
  - **TEST 3: GEMM** - Runtime matrix multiplication (64×64×64)
  - **TEST 4: RMSNorm** - Runtime normalization (2×256 rows×dims)
  - **TEST 5: Softmax** - Runtime softmax (4×256 rows×cols)
  - **TEST 6: Attention** - Runtime multi-head attention (4 heads, seq=32, dim=64)
  - **TEST 7: Buffer Pool Reuse** - Verifies repeated allocate/free behavior and checks `runtime.bufferPool().reuseRate() > 0`
  - **TEST 8: Custom Kernel Registration** - Tests dynamic kernel registration
  - Tests Metal framework abstraction and runtime efficiency
  - **Result**: All tests PASSED (exit code 0)

### Transformer Inference Implementation
- ✅ **runtime/include/metal_llm/transformer.h** - Transformer model class and GPU weight layout
- ✅ **runtime/src/transformer.cpp** - GGUF model loading, embedding, RoPE, GQA attention, FFN, residual add, and final logits projection
  - `Transformer::loadModel()` loads model config and weights through `TensorLoader`
  - `Transformer::forward()` implements the full forward pass for token sequences
  - Embedding lookup, RMSNorm, Q/K/V projections, rotary positional encoding, grouped query attention, and output projection
  - New Metal runtime kernels: `rope`, `gqa_attention`, `residual_add`

### KV Cache & Generation Test Suite
- ✅ **cache/include/metal_llm/kv_cache.h** - Added move constructor/assignment so `KVCache` can be safely moved during `Transformer::forward()` save/restore
- ✅ **cache/src/kv_cache.cpp** - Implemented safe ownership transfer for KV cache buffers and fixed raw Metal buffer move semantics
- ✅ **runtime/tests/test_kvcache.cpp** - KV cache prefill/decode and cached vs uncached generation test suite
  - TEST 1: Prefill + Decode
  - TEST 2: Full Generation (Greedy, 20 tokens)
  - TEST 3: Decode Speed Benchmark
  - TEST 4: Cached vs Uncached Speed Comparison
  - TEST 5: Sampling with Temperature
- ✅ **CMakelists.txt** - Added `test_kvcache` executable target

### Transformer Kernel Suite Implementation
- ✅ **test_kernels.cpp** - Unified comprehensive kernel test suite (575 lines)
  - **RMSNorm Test**: Root Mean Square Normalization (Rows: 4, Hidden: 512)
  - **SiLU Test**: Swish activation function (Size: 4096)
  - **SiLU Multiply Test**: Fused gate operation (Size: 4096)
  - **Softmax Test**: Standard softmax (Rows: 8, Cols: 512)
  - **Softmax Stability Test**: Numerical stability with large values (Rows: 2, Cols: 256)
  - All tests include GPU/CPU reference comparisons and verification
  - **Result**: All tests PASSED (exit code 0)

- ✅ **test_attention.cpp** - Comprehensive attention kernel test suite (747 lines)
  - **Single-Head Attention (Small)**: seq=16, head_dim=64
  - **Single-Head Attention (Large)**: seq=128, head_dim=64
  - **Multi-Head Attention**: num_heads=8, seq=64, head_dim=64
  - **Causal Mask Verification**: Validates causal masking (seq=4, dim=4)
  - **Attention Benchmark**: Performance comparison with various configurations
  - Includes CPU reference implementations and GPU/CPU numerical verification
  - Causal attention masking enforced (Q[t] only attends to K[0..t])
  - **Result**: All tests PASSED

### Metal Kernel Files
- ✅ `kernels/metal/rmsnorm.metal` - RMSNorm kernel with parallel reduction
- ✅ `kernels/metal/silu.metal` - SiLU and fused SiLU multiply kernels
- ✅ `kernels/metal/softmax.metal` - Numerically stable softmax implementation
- ✅ `kernels/metal/gemm.metal` - General matrix multiplication kernel
- ✅ `kernels/metal/vector_add.metal` - Vector addition kernel
- ✅ `kernels/metal/attention.metal` - Single-head and multi-head causal attention kernels

### Build & Testing
- ✅ Successfully built project using CMake
- ✅ metal_llm_gguf library compiled (static library) 🆕
- ✅ test_gguf compiled and executed (ALL 6 TESTS PASSED) 🆕
- ✅ metal_llm_runtime library compiled (static library)
- ✅ test_runtime compiled and executed (ALL 8 TESTS PASSED)
- ✅ test_vector_add compiled and verified
- ✅ test_gemm compiled and executed (PASSED)
- ✅ test_kernels compiled and executed (ALL 5 TESTS PASSED)
- ✅ test_attention compiled and executed (ALL 5 TESTS PASSED)
- ✅ Verified Metal framework integration
- ✅ metal-cpp external dependency properly configured

### Code Fixes
- Fixed `id` type undefined error in MetalContext.hpp
  - Issue: Conditional preprocessor logic was incorrectly scoping type definitions
  - Resolution: Ensured proper type availability across both `__OBJC__` and C++ compilation modes
- Fixed GGUF tensor loader helper declaration for Q6_K dequantization in `tensor_loader.h`
  - Issue: Missing `dequantize_q6_k` declaration caused compilation failures
  - Resolution: Declared the helper in the public `TensorLoader` interface

### Project Infrastructure
- Created `.agent.md` for automated documentation of code changes and progress
- Updated project documentation with comprehensive README
- Created CHANGELOG.md for version tracking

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

### Transformer
- **runtime/include/metal_llm/transformer.h** - Transformer inference class with GGUF weight loading and model pipeline
- **runtime/src/transformer.cpp** - Transformer forward pass implementation and runtime kernel registration
- **runtime/tests/test_transformer.cpp** - Transformer inference verification and benchmark test suite
- **runtime/tests/test_kvcache.cpp** - KV cache generation and cached vs uncached performance test suite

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
# GGUF Model Loader Test Suite (6 comprehensive tests)
./test_gguf <path-to-gguf-file>  # ✅ ALL 6 TESTS PASSED 🆕
                  # Tests: GGUF Header, Metadata, Tensors, Memory Map, GPU Load, Summary
                  # To get a test model: huggingface-cli download TinyLlama/...

# Runtime Integration Test Suite (8 comprehensive tests)
./test_runtime    # ✅ ALL 8 TESTS PASSED
                  # Tests: Vector Add, SiLU, GEMM, RMSNorm, Softmax, Attention, Buffer Pool, Custom Kernels
# KV Cache Generation Test Suite (5 comprehensive tests)
./test_kvcache <path-to-gguf-file>    # ✅ New KV cache generation test suite
                  # Tests: Prefill+Decode, Full Generation, Decode Speed, Cached vs Uncached, Sampling
# Transformer Inference Test Suite (5 comprehensive tests)
./test_transformer <path-to-gguf-file>    # ✅ ALL 5 TESTS PASSED
                  # Tests: Model load, single-token forward, multi-token forward, determinism, perf benchmark
# Unified Transformer Kernel Test Suite (5 comprehensive tests)
./test_kernels    # ✅ ALL 5 TESTS PASSED
                  # Tests: RMSNorm, SiLU, SiLU Multiply, Softmax, Softmax Stability

# Attention Kernel Test Suite (5 comprehensive tests)
./test_attention  # ✅ ALL 5 TESTS PASSED
                  # Tests: Single-Head (small/large), Multi-Head, Causal Mask, Benchmark

# Individual GEMM Test
./test_gemm       # ✅ PASSED

# Vector operations test
./test_vector_add # ✅ PASSED
```

### Test Details

**test_gguf** - GGUF model loader validation (6 tests): 🆕
1. **Parse GGUF Header** - Validates GGUF file format, version, tensor count, metadata count, data offset
2. **Read Model Metadata** - Extracts architecture, model name, hidden size, layers, heads, vocab size
3. **Tensor Info** - Lists all model tensors with shapes, types, and memory sizes
4. **Memory Map & Load Tensor** - File memory mapping and individual tensor data access
5. **Load Tensor to GPU Buffer** - GPU buffer allocation and tensor dequantization
6. **Full Model Summary** - Complete model information display

Supports:
- Multiple quantization formats (Q4_0, Q4_1, F32, F16, Q8_0, etc.)
- HuggingFace GGUF models (TinyLlama, Llama, Mistral, etc.)
- Memory-mapped file access for efficient loading
- GPU buffer management and dequantization

**test_runtime** - Runtime integration validation (8 tests):
1. **Vector Add** (4096 elements) - High-level vector addition through runtime wrapper
2. **SiLU** (2048 elements) - Runtime SiLU activation wrapper
3. **GEMM** (64×64×64) - Runtime matrix multiplication wrapper
4. **RMSNorm** (2×256 rows×dims) - Runtime normalization wrapper
5. **Softmax** (4×256 rows×cols) - Runtime softmax wrapper
6. **Attention** (4 heads, seq=32, dim=64) - Runtime multi-head attention wrapper
7. **Buffer Pool Reuse** - Validates buffer pool efficiency and reuse metrics
8. **Custom Kernel Registration** - Tests dynamic kernel registration and execution

Each test includes:
- Runtime wrapper API usage
- Metal framework abstraction validation
- Buffer management through runtime
- Performance metrics reporting
- Runtime statistics collection

**test_kernels** - Comprehensive transformer kernel validation (5 tests):
1. **RMSNorm** (4 rows × 512 dims) - Layer normalization with weight scaling
2. **SiLU** (4096 elements) - Swish activation: x * sigmoid(x)
3. **SiLU Multiply** (4096 elements) - Fused gate⊗up operation
4. **Softmax** (8 rows × 512 cols) - Standard attention softmax with verification
5. **Softmax Stability** (2 rows × 256 cols) - Numerical stability with large inputs ([-100, 100])

Each test includes:
- CPU reference implementation
- GPU kernel execution
- Numerical comparison (tolerance: 1e-4 to 1e-3)
- Special checks (softmax row sums = 1.0, numerical stability for large values)

**test_attention** - Comprehensive attention kernel validation (5 tests):
1. **Single-Head Attention (small)** (seq=16, dim=64) - Small sequence causal attention
2. **Single-Head Attention (large)** (seq=128, dim=64) - Longer sequence validation
3. **Multi-Head Attention** (heads=8, seq=64, dim=64) - Parallel head computation
4. **Causal Mask Verification** (seq=4, dim=4) - Validates strict causality constraint
5. **Attention Benchmark** - Performance analysis across different configurations

Each test includes:
- CPU reference implementation (single-head and multi-head variants)
- GPU kernel execution with causal masking
- Numerical comparison (tolerance: 1e-3 to 1e-2)
- Performance benchmarking with GPU vs CPU timing
- Attention pattern correctness validation (causality enforcement)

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