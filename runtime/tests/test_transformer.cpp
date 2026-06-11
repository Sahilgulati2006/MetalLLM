#include "metal_llm/transformer.h"
#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

// Simple argmax
uint32_t argmax(const std::vector<float>& v) {
    return std::distance(v.begin(), std::max_element(v.begin(), v.end()));
}

// Simple top-k
std::vector<std::pair<uint32_t, float>> topK(const std::vector<float>& logits, int k) {
    std::vector<uint32_t> indices(logits.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
        [&logits](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });

    std::vector<std::pair<uint32_t, float>> result;
    for (int i = 0; i < k; i++) {
        result.push_back({indices[i], logits[indices[i]]});
    }
    return result;
}

int main(int argc, char* argv[]) {
    std::cout << "══════════════════════════════════════════════════" << std::endl;
    std::cout << "     TRANSFORMER FORWARD PASS TEST" << std::endl;
    std::cout << "══════════════════════════════════════════════════\n" << std::endl;

    if (argc < 2) {
        std::cout << "Usage: test_transformer <path-to-gguf-file>" << std::endl;
        std::cout << "  ./test_transformer ../models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf" << std::endl;
        return 1;
    }

    std::string modelPath = argv[1];
    int passed = 0;
    int total = 0;

    // ═══════════════════════════════════════════
    // TEST 1: Load Model
    // ═══════════════════════════════════════════
    metal_llm::Runtime runtime;
    metal_llm::Transformer transformer(runtime);

    {
        std::cout << "--- TEST 1: Load Model ---" << std::endl;
        total++;

        auto start = std::chrono::high_resolution_clock::now();
        try {
            transformer.loadModel(modelPath);
            auto end = std::chrono::high_resolution_clock::now();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

            bool pass = transformer.isLoaded();
            std::cout << "  Load time: " << ms << " ms" << std::endl;
            std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
            if (pass) passed++;
        } catch (const std::exception& e) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
            std::cout << "  Result: FAIL" << std::endl;
            return 1;
        }
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 2: Forward Pass (Single Token)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 2: Forward Pass (Single Token) ---" << std::endl;
        total++;

        // Token 1 = <s> (BOS token for LLaMA tokenizer)
        std::vector<uint32_t> tokens = {1};

        auto start = std::chrono::high_resolution_clock::now();
        std::vector<float> logits = transformer.forward(tokens);
        auto end = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        bool pass = true;

        // Check logits are valid
        if (logits.size() != transformer.config().vocab_size) {
            std::cerr << "  Wrong logits size: " << logits.size() << std::endl;
            pass = false;
        }

        // Check no NaN/Inf
        bool hasNaN = false;
        for (size_t i = 0; i < logits.size(); i++) {
            if (std::isnan(logits[i]) || std::isinf(logits[i])) {
                hasNaN = true;
                break;
            }
        }
        if (hasNaN) {
            std::cerr << "  Logits contain NaN/Inf!" << std::endl;
            pass = false;
        }

        // Check logits are not all the same
        float minVal = *std::min_element(logits.begin(), logits.end());
        float maxVal = *std::max_element(logits.begin(), logits.end());
        if (maxVal - minVal < 0.01f) {
            std::cerr << "  Logits have no variance (all same value)" << std::endl;
            pass = false;
        }

        std::cout << "  Logits size: " << logits.size() << std::endl;
        std::cout << "  Logit range: [" << minVal << ", " << maxVal << "]" << std::endl;
        std::cout << "  Forward time: " << ms << " ms" << std::endl;
        std::cout << "  No NaN/Inf: " << (!hasNaN ? "YES" : "NO") << std::endl;

        // Show top predictions
        auto top = topK(logits, 5);
        std::cout << "  Top 5 token IDs: ";
        for (auto& [id, score] : top) {
            std::cout << id << "(" << score << ") ";
        }
        std::cout << std::endl;

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 3: Forward Pass (Multiple Tokens)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 3: Forward Pass (Multiple Tokens) ---" << std::endl;
        total++;

        // "Hello" in LLaMA tokenizer is approximately: [1, 15043]
        // Using BOS + a common token
        std::vector<uint32_t> tokens = {1, 15043};

        auto start = std::chrono::high_resolution_clock::now();
        std::vector<float> logits = transformer.forward(tokens);
        auto end = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        bool pass = (logits.size() == transformer.config().vocab_size);

        bool hasNaN = false;
        for (auto v : logits) {
            if (std::isnan(v) || std::isinf(v)) { hasNaN = true; break; }
        }
        pass = pass && !hasNaN;

        float minVal = *std::min_element(logits.begin(), logits.end());
        float maxVal = *std::max_element(logits.begin(), logits.end());
        pass = pass && (maxVal - minVal > 0.01f);

        std::cout << "  Input tokens: [1, 15043] (BOS + 'Hello')" << std::endl;
        std::cout << "  Logit range: [" << minVal << ", " << maxVal << "]" << std::endl;
        std::cout << "  Forward time: " << ms << " ms" << std::endl;

        auto top = topK(logits, 5);
        std::cout << "  Top 5 next tokens: ";
        for (auto& [id, score] : top) {
            std::cout << id << "(" << score << ") ";
        }
        std::cout << std::endl;

        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 4: Consistency Check
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 4: Determinism Check ---" << std::endl;
        total++;

        std::vector<uint32_t> tokens = {1, 306};  // BOS + "I"

        std::vector<float> logits1 = transformer.forward(tokens);
        std::vector<float> logits2 = transformer.forward(tokens);

        bool pass = true;
        for (size_t i = 0; i < logits1.size(); i++) {
            if (std::fabs(logits1[i] - logits2[i]) > 1e-5f) {
                pass = false;
                break;
            }
        }

        std::cout << "  Same input produces same output: " << (pass ? "YES" : "NO") << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 5: Performance Benchmark
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 5: Performance Benchmark ---" << std::endl;
        total++;

        std::vector<uint32_t> tokens = {1, 15043, 29892, 920, 526};  // ~5 tokens

        // Warmup
        transformer.forward(tokens);

        // Timed runs
        int numRuns = 3;
        long long totalMs = 0;
        for (int i = 0; i < numRuns; i++) {
            auto start = std::chrono::high_resolution_clock::now();
            transformer.forward(tokens);
            auto end = std::chrono::high_resolution_clock::now();
            totalMs += std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        }

        float avgMs = (float)totalMs / numRuns;
        std::cout << "  Input length: " << tokens.size() << " tokens" << std::endl;
        std::cout << "  Avg forward pass: " << avgMs << " ms" << std::endl;
        std::cout << "  Tokens/sec (prefill): " << (tokens.size() * 1000.0f / avgMs) << std::endl;
        std::cout << "  Result: PASS" << std::endl;
        passed++;
    }

    // ═══════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════
    runtime.printStats();

    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    return (passed == total) ? 0 : 1;
}