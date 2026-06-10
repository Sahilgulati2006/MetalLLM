# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added - Transformer Kernel Suite 🆕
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
  - `attention.metal` - Multi-head attention kernels

- **CMakeLists.txt Updates**
  - Added test_kernels build target with Metal framework linking
  - Configured -fno-objc-arc compilation flag for proper memory management
  - Thread group size configuration for shader execution (256 threads)

- **Documentation Agent** (`.agent.md`) for automated change tracking
- **Comprehensive README** with project overview, components, and build instructions
- **Changelog file** for version tracking

### Verified - Kernel Execution ✅
- test_kernels execution: **ALL 5 TESTS PASSED** (exit code 0)
- GPU/CPU numerical matching across all transformer operations
- Softmax stability preserved with max-subtraction technique
- RMSNorm parallel reduction correctness verified
- SiLU activation computation accuracy confirmed
- Metal framework integration fully functional

### Fixed
- **MetalContext.hpp** - Resolved `id` type undefined error
  - Problem: Conditional preprocessor logic was scoping type definitions to `#else` block only, causing undefined type when `__OBJC__` was defined
  - Solution: Ensured proper type availability across both Objective-C++ and standard C++ compilation modes
  - Impact: Allows proper compilation in mixed Objective-C++/C++ environments

## Project Status

### Current Phase: Transformer Kernels Implementation ✨
- [x] Build system setup (CMake)
- [x] Metal framework integration
- [x] Vector addition kernel (tested)
- [x] GEMM (matrix multiplication) kernel (tested)
- [x] **RMSNorm kernel** (tested & verified)
- [x] **SiLU activation kernel** (tested & verified)
- [x] **Softmax kernel** (tested & verified, stability confirmed)
- [x] **Attention kernels** (basic structure in place)
- [x] Test infrastructure (CMake test targets)
- [x] CPU reference implementations
- [x] GPU/CPU numerical verification
- [x] Runtime device management
- [x] Memory management infrastructure
- [x] GGUF format support
- [ ] Quantization kernel implementations
- [ ] KV cache optimization
- [ ] Python bindings finalization
- [ ] Performance optimization & benchmarking
- [ ] Comprehensive documentation

### Test Coverage
- **Transformation Kernels**: 5/5 tests passing (100%)
  - RMSNorm: PASS
  - SiLU: PASS
  - SiLU Multiply: PASS
  - Softmax: PASS
  - Softmax Stability: PASS
- **Linear Operations**: 2/2 tests passing (100%)
  - Vector Add: PASS
  - GEMM: PASS

### Known Issues
None currently reported

### Dependencies
- Metal framework (macOS/iOS)
- Foundation framework
- MetalKit framework
- metal-cpp headers (external)
- CMake 3.20+
