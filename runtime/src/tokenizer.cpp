#include "metal_llm/tokenizer.h"
#include <iostream>
#include <algorithm>
#include <sstream>
#include <cstring>
#include <cassert>

namespace metal_llm {

void Tokenizer::loadFromGGUF(const GGUFFile& gguf) {
    // Get tokens array
    auto tokensIt = gguf.metadata.find("tokenizer.ggml.tokens");
    if (tokensIt == gguf.metadata.end()) {
        throw std::runtime_error("No tokenizer vocabulary found in GGUF");
    }

    const auto& tokensArray = tokensIt->second.arrayVal;
    m_vocabSize = tokensArray.size();
    m_tokens.resize(m_vocabSize);
    m_tokenToId.reserve(m_vocabSize);

    for (uint32_t i = 0; i < m_vocabSize; i++) {
        m_tokens[i] = tokensArray[i].stringVal;
        m_tokenToId[m_tokens[i]] = i;
    }

    // Get scores
    auto scoresIt = gguf.metadata.find("tokenizer.ggml.scores");
    if (scoresIt != gguf.metadata.end()) {
        const auto& scoresArray = scoresIt->second.arrayVal;
        m_scores.resize(m_vocabSize);
        for (uint32_t i = 0; i < m_vocabSize && i < scoresArray.size(); i++) {
            m_scores[i] = (float)scoresArray[i].floatVal;
        }
    }

    // Get token types
    auto typesIt = gguf.metadata.find("tokenizer.ggml.token_type");
    if (typesIt != gguf.metadata.end()) {
        const auto& typesArray = typesIt->second.arrayVal;
        m_tokenTypes.resize(m_vocabSize);
        for (uint32_t i = 0; i < m_vocabSize && i < typesArray.size(); i++) {
            m_tokenTypes[i] = static_cast<TokenType>(typesArray[i].intVal);
        }
    }

    // Find special tokens
    auto bosIt = gguf.metadata.find("tokenizer.ggml.bos_token_id");
    if (bosIt != gguf.metadata.end()) m_bosToken = (uint32_t)bosIt->second.uintVal;

    auto eosIt = gguf.metadata.find("tokenizer.ggml.eos_token_id");
    if (eosIt != gguf.metadata.end()) m_eosToken = (uint32_t)eosIt->second.uintVal;

    auto unkIt = gguf.metadata.find("tokenizer.ggml.unknown_token_id");
    if (unkIt != gguf.metadata.end()) m_unkToken = (uint32_t)unkIt->second.uintVal;

    m_loaded = true;

    std::cout << "Tokenizer loaded: " << m_vocabSize << " tokens" << std::endl;
    std::cout << "  BOS: " << m_bosToken << " ('" << m_tokens[m_bosToken] << "')" << std::endl;
    std::cout << "  EOS: " << m_eosToken << " ('" << m_tokens[m_eosToken] << "')" << std::endl;
}

// ═══════════════════════════════════════════
// DECODE: Token IDs → Text
// ═══════════════════════════════════════════
std::string Tokenizer::decodeToken(uint32_t token) const {
    if (token >= m_vocabSize) return "";

    // Skip special tokens
    if (!m_tokenTypes.empty() && token < m_tokenTypes.size()) {
        if (m_tokenTypes[token] == TokenType::CONTROL) return "";
    }
    if (token == m_bosToken || token == m_eosToken) return "";

    std::string piece = m_tokens[token];

    // Handle byte tokens: <0xHH>
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        int byteVal = pieceToByteValue(piece);
        if (byteVal >= 0) {
            return std::string(1, (char)byteVal);
        }
    }

    // Replace SentencePiece space marker with actual space
    std::string result;
    for (size_t i = 0; i < piece.size(); ) {
        // Check for UTF-8 encoded '▁' (U+2581) which is 0xE2 0x96 0x81
        if (i + 2 < piece.size() &&
            (uint8_t)piece[i] == 0xE2 &&
            (uint8_t)piece[i+1] == 0x96 &&
            (uint8_t)piece[i+2] == 0x81) {
            result += ' ';
            i += 3;
        } else {
            result += piece[i];
            i++;
        }
    }

    return result;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string result;
    for (uint32_t token : tokens) {
        result += decodeToken(token);
    }

    // Trim leading space if present
    if (!result.empty() && result[0] == ' ') {
        result = result.substr(1);
    }

    return result;
}

// ═══════════════════════════════════════════
// ENCODE: Text → Token IDs (BPE)
// ═══════════════════════════════════════════
std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool addBOS) const {
    std::vector<uint32_t> tokens;

    if (addBOS) {
        tokens.push_back(m_bosToken);
    }

    if (text.empty()) return tokens;

    // Prepend space (SentencePiece convention)
    std::string processedText = " " + text;

    // BPE encode
    std::vector<uint32_t> encoded = bpeEncode(processedText);
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());

    return tokens;
}

std::vector<uint32_t> Tokenizer::bpeEncode(const std::string& text) const {
    // Start with individual UTF-8 characters / bytes as initial pieces
    std::vector<std::string> pieces;

    for (size_t i = 0; i < text.size(); ) {
        // Determine UTF-8 character length
        uint8_t byte = (uint8_t)text[i];
        int charLen = 1;
        if ((byte & 0xE0) == 0xC0) charLen = 2;
        else if ((byte & 0xF0) == 0xE0) charLen = 3;
        else if ((byte & 0xF8) == 0xF0) charLen = 4;

        // Check if this character (with SentencePiece space prefix handling) exists in vocab
        std::string ch = text.substr(i, charLen);

        // Try to convert space to SentencePiece marker
        if (ch == " ") {
            // SentencePiece uses ▁ (U+2581) for space, encoded as 0xE2 0x96 0x81
            ch = "\xe2\x96\x81";
        }

        // Check if this piece exists in vocabulary
        if (m_tokenToId.find(ch) != m_tokenToId.end()) {
            pieces.push_back(ch);
        } else {
            // Fall back to byte-level tokens
            for (int b = 0; b < charLen; b++) {
                pieces.push_back(byteToPiece((uint8_t)text[i + b]));
            }
        }

        i += charLen;
    }

    // Iteratively merge the best pair
    while (pieces.size() > 1) {
        int bestIdx = findBestMerge(pieces);
        if (bestIdx < 0) break;  // No more merges possible

        // Merge pieces[bestIdx] and pieces[bestIdx+1]
        std::string merged = pieces[bestIdx] + pieces[bestIdx + 1];
        pieces[bestIdx] = merged;
        pieces.erase(pieces.begin() + bestIdx + 1);
    }

    // Convert pieces to token IDs
    std::vector<uint32_t> tokens;
    for (const auto& piece : pieces) {
        auto it = m_tokenToId.find(piece);
        if (it != m_tokenToId.end()) {
            tokens.push_back(it->second);
        } else {
            // Unknown token
            tokens.push_back(m_unkToken);
        }
    }

    return tokens;
}

int Tokenizer::findBestMerge(const std::vector<std::string>& pieces) const {
    // Find the adjacent pair whose merged result has the highest score in vocab
    float bestScore = -1e30f;
    int bestIdx = -1;

    for (size_t i = 0; i + 1 < pieces.size(); i++) {
        std::string merged = pieces[i] + pieces[i + 1];
        auto it = m_tokenToId.find(merged);
        if (it != m_tokenToId.end()) {
            uint32_t tokenId = it->second;
            float score = (tokenId < m_scores.size()) ? m_scores[tokenId] : 0.0f;
            if (score > bestScore) {
                bestScore = score;
                bestIdx = (int)i;
            }
        }
    }

    return bestIdx;
}

std::string Tokenizer::byteToPiece(uint8_t byte) const {
    // Format: <0xHH>
    char buf[7];
    snprintf(buf, sizeof(buf), "<0x%02X>", byte);
    return std::string(buf);
}

int Tokenizer::pieceToByteValue(const std::string& piece) const {
    // Parse <0xHH> format
    if (piece.size() != 6) return -1;
    if (piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' || piece[5] != '>') return -1;

    char hex[3] = {piece[3], piece[4], '\0'};
    return (int)strtol(hex, nullptr, 16);
}

} // namespace metal_llm