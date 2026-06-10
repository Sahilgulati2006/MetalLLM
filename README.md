# MetalLLM

A Metal-accelerated library for Large Language Model (LLM) operations.

## Project Structure

```
MetalLLM/
├── benchmarks/       # Performance benchmarks
├── docs/             # Documentation
├── examples/         # Example usage
├── kernels/          # Metal shader kernels
└── runtime/          # Core runtime library
    ├── include/      # Header files
    │   ├── MetalBuffer.hpp
    │   ├── MetalCommandQueue.hpp
    │   ├── MetalContext.hpp
    │   └── MetalKernel.hpp
    └── src/          # Source files
        ├── MetalBuffer.mm
        ├── MetalCommandQueue.mm
        ├── MetalContext.mm
        └── MetalKernel.mm
```

## Recent Changes (2026-06-10)

- Created `MetalCommandQueue.mm` (empty implementation file) in `/MetalLLM/runtime/src/`
- Updated `MetalContext.hpp` to include proper singleton pattern with deleted copy operations and destructor
- Added `.agent.md` for automated documentation of code changes and progress
- Initialized project structure with basic MetalLLM framework

## Building

### Prerequisites

- macOS with Xcode Command Line Tools
- CMake 3.24 or higher

### Build Instructions

```bash
# Clone the repository
git clone <repository-url>
cd MetalLLM

# Create a build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build the project
cmake --build .
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.