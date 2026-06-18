#pragma once

#include "metal_llm/gguf_types.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

namespace metal_llm {

enum class TokenType : int {
    NORMAL = 1,
    UNKNOWN = 2,
    CONTROL = 3,
    USER_DEFINED = 4,
    UNUSED = 5,
    BYTE = 6
};

class Tokenizer {
public:
    Tokenizer() = default;

    // Load vocabulary from GGUF metadata
    void loadFromGGUF(const GGUFFile& gguf);

    // Encode text to token IDs
    std::vector<uint32_t> encode(const std::string& text, bool addBOS = true) const;

    // Decode token IDs to text
    std::string decode(const std::vector<uint32_t>& tokens) const;

    // Decode a single token
    std::string decodeToken(uint32_t token) const;

    // Vocabulary info
    uint32_t vocabSize() const { return m_vocabSize; }
    uint32_t bosToken() const { return m_bosToken; }
    uint32_t eosToken() const { return m_eosToken; }
    uint32_t unkToken() const { return m_unkToken; }

    bool isLoaded() const { return m_loaded; }

private:
    // Vocabulary
    std::vector<std::string> m_tokens;       // id -> string
    std::vector<float> m_scores;             // id -> merge score
    std::vector<TokenType> m_tokenTypes;     // id -> type

    // Lookup maps
    std::unordered_map<std::string, uint32_t> m_tokenToId;  // string -> id

    // Special tokens
    uint32_t m_bosToken = 1;
    uint32_t m_eosToken = 2;
    uint32_t m_unkToken = 0;
    uint32_t m_vocabSize = 0;

    bool m_loaded = false;

    // BPE encoding helpers
    std::vector<uint32_t> bpeEncode(const std::string& text) const;
    int findBestMerge(const std::vector<std::string>& pieces) const;

    // Byte-level fallback
    std::string byteToPiece(uint8_t byte) const;
    int pieceToByteValue(const std::string& piece) const;
};

} // namespace metal_llm