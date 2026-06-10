# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Documentation Agent configuration (`.agent.md`) for automated change tracking
- Comprehensive README with project overview, components, and build instructions
- Changelog file for version tracking

### Fixed
- **MetalContext.hpp** - Resolved `id` type undefined error
  - Problem: Conditional preprocessor logic was scoping type definitions to `#else` block only, causing undefined type when `__OBJC__` was defined
  - Solution: Ensured proper type availability across both Objective-C++ and standard C++ compilation modes
  - Impact: Allows proper compilation in mixed Objective-C++/C++ environments

### Verified
- ✅ Build system successfully configured with CMake 3.20+
- ✅ Metal framework integration working
- ✅ metal-cpp external dependency properly linked
- ✅ test_gemm execution passed (successful completion with exit code 0)
- ✅ Kernel dispatcher compiling without errors

## Project Status

### Current Phase: Foundation & Core Infrastructure
- [x] Build system setup (CMake)
- [x] Metal framework integration
- [x] Basic kernel implementations (GEMM, vector operations, etc.)
- [x] Runtime device management
- [x] Memory management infrastructure
- [x] GGUF format support
- [x] Test infrastructure
- [ ] Python bindings finalization
- [ ] Performance optimization
- [ ] Comprehensive documentation

### Known Issues
None currently reported

### Dependencies
- Metal framework (macOS/iOS)
- Foundation framework
- MetalKit framework
- metal-cpp headers (external)
- CMake 3.20+
