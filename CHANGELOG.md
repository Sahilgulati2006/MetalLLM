# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added - Runtime Integration Layer 🆕
- **metal_llm_runtime** - Static C++ library providing high-level runtime API
  - Kernel dispatcher for Metal compute kernel management
  - Buffer pool for efficient GPU memory reuse
  - Device initialization and management
  - High-level operation wrappers:
    - `vectorAdd(A, B, C, count)` - Vector addition
    - `silu(input, output, size)` - SiLU activation
    - `gemm(A, B, C, M, N, K)` - Matrix multiplication
    - `rmsnorm(input, weight, output, rows, hidden_dim, epsilon)` - RMS normalization
    - `softmax(input, output, rows, cols)` - Softmax operation
    - `attention(Q, K, V, output, heads, seq_len, head_dim)` - Multi-head attention
    - `registerKernel(name, source)` - Dynamic kernel registration
    - `run1D(kernel_name, buffers, count)` - Generic kernel execution
  - Statistics collection and reporting
  - Abstraction layer hiding Metal API complexity

- **runtime/include/metal_llm/** - Public header files
  - `runtime.h` - Main runtime interface
  - `device.h` - Device management
  - `kernel_dispatcher.h` - Kernel execution
  - `buffer_pool.h` - Buffer management

- **test_runtime.cpp** - Comprehensive runtime integration test suite (389 lines)
  - Tests all high-level runtime API wrappers
  - Validates buffer pool reuse and memory efficiency
  - Tests custom kernel registration and execution
  - Includes runtime statistics output
  - All 8 tests verify proper abstraction and GPU execution
  - **Result**: ALL 8 TESTS PASSED

### Added - Attention Kernel Suite
- **test_attention.cpp** - Comprehensive unified test suite for attention operations (747 lines)
  - Single-head causal attention kernel test (seq=16, seq=128)
  - Multi-head causal attention kernel test (heads=8, seq=64, dim=64)
  - Causal mask verification (seq=4, dim=4)
  - Attention benchmark with timing analysis (GPU vs CPU)
  - All tests include CPU reference implementations and numerical verification
  - Tolerance settings: 1e-3 to 1e-2 for floating-point comparison
  - Enforces strict causality: Q[t] only attends to K[0..t]

- **attention.metal** - Causal attention kernel implementations
  - `attention_single_head`: Single-head causal attention with parallel reduction
  - `attention_multi_head`: Multi-head causal attention supporting multiple attention heads
  - Threadgroup-based parallel computation for maximum and sum reductions
  - Supports sequence lengths up to 4096 (threadgroup shared memory limit)
  - Scale factor: 1.0 / sqrt(head_dim) applied to scores

- **CMakeLists.txt Updates**
  - Added test_attention build target with Metal framework linking
  - Configured -fno-objc-arc compilation flag
  - Proper thread group size configuration for attention kernels

### Added - Transformer Kernel Suite
- **test_kernels.cpp** - Comprehensive unified test suite for transformer operations (575 lines)
  - RMSNorm kernel test with parallel reduction (4x512 inputs)
  - SiLU activation kernel test (4096 elements)
  - SiLU multiply (fused gate⊗up) kernel test
  - Softmax kernel test with row sum verification (8x512 inputs)
  - Softmax numerical stability test with large values [-100, 100] (2x256 inputs)
  - All tests include GPU execution, CPU reference implementations, and numerical verification
  - Tolerance settings: RMSNorm/SiLU/Softmax = 1e-4, Softmax large values = 1e-3

- **Metal Shader Files** (kernels/metal/)
  - `rmsnorm.metal` - RMSNorm kernel with 256-thread parallel reduction
  - `silu.metal` - SiLU and fused SiLU multiply kernels
  - `softmax.metal` - Numerically stable softmax with row-wise operations
  - `gemm.metal` - General matrix multiplication kernel
  - `vector_add.metal` - Vector addition kernel
  - `attention.metal` - Single-head and multi-head causal attention kernels

- **CMakeLists.txt Updates**
  - Added test_kernels build target with Metal framework linking
  - Configured -fno-objc-arc compilation flag for proper memory management
  - Thread group size configuration for shader execution (256 threads)

- **Documentation Agent** (`.agent.md`) for automated change tracking
- **Comprehensive README** with project overview, components, and build instructions
- **Changelog file** for version tracking

### Verified - Kernel Execution ✅
- test_runtime execution: **ALL 8 TESTS PASSED** (exit code 0) 🆕
  - Runtime API wrappers all functional
  - Buffer pool reuse working efficiently
  - Custom kernel registration and execution validated
  - Metal framework abstraction layer verified
- test_kernels execution: **ALL 5 TESTS PASSED** (exit code 0)
- test_attention execution: **ALL 5 TESTS PASSED** (exit code 0)
- GPU/CPU numerical matching across all transformer operations
- Causal attention masking correctness verified
- Softmax stability preserved with max-subtraction technique
- RMSNorm parallel reduction correctness verified
- SiLU activation computation accuracy confirmed
- Multi-head attention parallel computation validated
- Metal framework integration fully functional

### Fixed
- **MetalContext.hpp** - Resolved `id` type undefined error
  - Problem: Conditional preprocessor logic was scoping type definitions to `#else` block only, causing undefined type when `__OBJC__` was defined
  - Solution: Ensured proper type availability across both Objective-C++ and standard C++ compilation modes
  - Impact: Allows proper compilation in mixed Objective-C++/C++ environments

## Project Status

### Current Phase: Runtime Integration Complete ✨
- [x] Build system setup (CMake)
- [x] Metal framework integration
- [x] Vector addition kernel (tested)
- [x] GEMM (matrix multiplication) kernel (tested)
- [x] **RMSNorm kernel** (tested & verified)
- [x] **SiLU activation kernel** (tested & verified)
- [x] **Softmax kernel** (tested & verified, stability confirmed)
- [x] **Attention kernels** (tested & verified, both single-head and multi-head)
- [x] **Runtime integration layer** (tested & verified) 🆕
  - Kernel dispatcher
  - Buffer pool management
  - High-level API wrappers
  - Custom kernel registration
- [x] Test infrastructure (CMake test targets)
- [x] CPU reference implementations
- [x] GPU/CPU numerical verification
- [x] Performance benchmarking infrastructure
- [x] Runtime device management
- [x] Memory management infrastructure
- [x] GGUF format support
- [ ] Quantization kernel implementations
- [ ] KV cache optimization
- [ ] Python bindings finalization
- [ ] Performance optimization & benchmarking
- [ ] Comprehensive documentation

### Test Coverage
- **Runtime Integration**: 8/8 tests passing (100%) 🆕
  - Vector Add: PASS
  - SiLU: PASS
  - GEMM: PASS
  - RMSNorm: PASS
  - Softmax: PASS
  - Attention: PASS
  - Buffer Pool Reuse: PASS
  - Custom Kernel Registration: PASS
- **Attention Kernels**: 5/5 tests passing (100%)
  - Single-Head Attention (seq=16): PASS
  - Single-Head Attention (seq=128): PASS
  - Multi-Head Attention (heads=8): PASS
  - Causal Mask Verification: PASS
  - Attention Benchmark: PASS
- **Transformation Kernels**: 5/5 tests passing (100%)
  - RMSNorm: PASS
  - SiLU: PASS
  - SiLU Multiply: PASS
  - Softmax: PASS
  - Softmax Stability: PASS
- **Linear Operations**: 2/2 tests passing (100%)
  - Vector Add: PASS
  - GEMM: PASS

**Total Test Coverage**: 20/20 tests passing (100%)

### Known Issues
None currently reported

### Dependencies
- Metal framework (macOS/iOS)
- Foundation framework
- MetalKit framework
- metal-cpp headers (external)
- CMake 3.20+
