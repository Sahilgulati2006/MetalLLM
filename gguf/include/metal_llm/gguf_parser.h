#pragma once

#include "gguf_types.h"
#include <string>
#include <memory>

namespace metal_llm {

class GGUFParser {
public:
    // Parse a GGUF file and return its metadata + tensor info.
    // Does NOT load tensor data - just reads the header.
    static GGUFFile parse(const std::string& filepath);

    // Print summary of a parsed GGUF file
    static void printSummary(const GGUFFile& file);
};

} // namespace metal_llm