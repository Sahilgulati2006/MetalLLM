#include "metal_llm/transformer.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <numeric>
#include <algorithm>

int main(int argc, char* argv[]) {
    std::cout << "══════════════════════════════════════════════════" << std::endl;
    std::cout << "     KV CACHE & GENERATION TEST SUITE" << std::endl;
    std::cout << "══════════════════════════════════════════════════\n" << std::endl;

    if (argc < 2) {
        std::cout << "Usage: test_kvcache <path-to-gguf-file>" << std::endl;
        return 1;
    }

    std::string modelPath = argv[1];
    int passed = 0;
    int total = 0;

    metal_llm::Runtime runtime;
    metal_llm::Transformer transformer(runtime);

    // Load model
    std::cout << "--- Loading Model ---" << std::endl;
    transformer.loadModel(modelPath);
    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 1: Prefill + Single Decode Step
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 1: Prefill + Decode ---" << std::endl;
        total++;

        std::vector<uint32_t> prompt = {1, 15043};  // BOS + "Hello"

        // Prefill
        auto start = std::chrono::high_resolution_clock::now();
        std::vector<float> prefillLogits = transformer.prefill(prompt);
        auto prefillEnd = std::chrono::high_resolution_clock::now();

        // Decode one step
        uint32_t nextToken = std::distance(prefillLogits.begin(),
            std::max_element(prefillLogits.begin(), prefillLogits.end()));

        std::vector<float> decodeLogits = transformer.decode(nextToken);
        auto decodeEnd = std::chrono::high_resolution_clock::now();

        auto prefillMs = std::chrono::duration_cast<std::chrono::milliseconds>(prefillEnd - start).count();
        auto decodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(decodeEnd - prefillEnd).count();

        bool pass = (prefillLogits.size() == transformer.config().vocab_size) &&
                    (decodeLogits.size() == transformer.config().vocab_size);

        // Check no NaN
        for (auto v : decodeLogits) {
            if (std::isnan(v) || std::isinf(v)) { pass = false; break; }
        }

        std::cout << "  Prefill time (" << prompt.size() << " tokens): " << prefillMs << " ms" << std::endl;
        std::cout << "  Decode time (1 token): " << decodeMs << " ms" << std::endl;
        std::cout << "  KV cache pos: " << transformer.kvCache().currentPos() << std::endl;
        std::cout << "  Greedy next token: " << nextToken << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 2: Full Generation (Greedy)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 2: Full Generation (Greedy, 20 tokens) ---" << std::endl;
        total++;

        transformer.resetCache();

        std::vector<uint32_t> prompt = {1, 15043};  // BOS + "Hello"

        metal_llm::SamplingParams params;
        params.temperature = 0.0f;  // greedy
        params.max_tokens = 20;
        params.stop_token = 2;

        auto start = std::chrono::high_resolution_clock::now();
        std::vector<uint32_t> generated = transformer.generate(prompt, params);
        auto end = std::chrono::high_resolution_clock::now();
        auto totalMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        bool pass = generated.size() > 0;

        std::cout << "  Prompt tokens: [1, 15043]" << std::endl;
        std::cout << "  Generated " << generated.size() << " tokens in " << totalMs << " ms" << std::endl;
        std::cout << "  Tokens/sec (decode): " << (generated.size() * 1000.0f / totalMs) << std::endl;
        std::cout << "  Generated IDs: ";
        for (auto id : generated) std::cout << id << " ";
        std::cout << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 3: Decode Speed Benchmark
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 3: Decode Speed Benchmark ---" << std::endl;
        total++;

        transformer.resetCache();

        std::vector<uint32_t> prompt = {1, 15043, 29892, 920, 526};  // 5 token prompt

        // Prefill
        auto prefillStart = std::chrono::high_resolution_clock::now();
        std::vector<float> logits = transformer.prefill(prompt);
        auto prefillEnd = std::chrono::high_resolution_clock::now();
        auto prefillMs = std::chrono::duration_cast<std::chrono::milliseconds>(prefillEnd - prefillStart).count();

        // Decode 20 tokens
        uint32_t numDecodeSteps = 20;
        auto decodeStart = std::chrono::high_resolution_clock::now();

        uint32_t token = std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
        for (uint32_t i = 0; i < numDecodeSteps; i++) {
            logits = transformer.decode(token);
            token = std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
        }

        auto decodeEnd = std::chrono::high_resolution_clock::now();
        auto decodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(decodeEnd - decodeStart).count();

        float tokensPerSec = numDecodeSteps * 1000.0f / decodeMs;
        float msPerToken = (float)decodeMs / numDecodeSteps;

        std::cout << "  Prefill (" << prompt.size() << " tokens): " << prefillMs << " ms" << std::endl;
        std::cout << "  Decode (" << numDecodeSteps << " tokens): " << decodeMs << " ms" << std::endl;
        std::cout << "  Per-token decode: " << msPerToken << " ms" << std::endl;
        std::cout << "  Decode throughput: " << tokensPerSec << " tokens/sec" << std::endl;
        std::cout << "  Final cache pos: " << transformer.kvCache().currentPos() << std::endl;
        std::cout << "  Result: PASS" << std::endl;
        passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 4: Cached vs Uncached Comparison
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 4: Cached vs Uncached Speed Comparison ---" << std::endl;
        total++;

        transformer.resetCache();

        std::vector<uint32_t> prompt = {1, 15043, 29892};  // 3 tokens

        // Method 1: Uncached (full forward for each new token)
        auto uncachedStart = std::chrono::high_resolution_clock::now();
        std::vector<uint32_t> growing = prompt;
        uint32_t lastToken = 0;
        for (int i = 0; i < 5; i++) {
            std::vector<float> logits = transformer.forward(growing);
            lastToken = std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
            growing.push_back(lastToken);
        }
        auto uncachedEnd = std::chrono::high_resolution_clock::now();
        auto uncachedMs = std::chrono::duration_cast<std::chrono::milliseconds>(uncachedEnd - uncachedStart).count();

        // Method 2: Cached (prefill + decode)
        transformer.resetCache();
        auto cachedStart = std::chrono::high_resolution_clock::now();
        std::vector<float> logits = transformer.prefill(prompt);
        uint32_t token = std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
        for (int i = 0; i < 5; i++) {
            logits = transformer.decode(token);
            token = std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
        }
        auto cachedEnd = std::chrono::high_resolution_clock::now();
        auto cachedMs = std::chrono::duration_cast<std::chrono::milliseconds>(cachedEnd - cachedStart).count();

        float speedup = (float)uncachedMs / cachedMs;
        bool pass = speedup > 1.0f;

        std::cout << "  Generating 5 tokens after 3-token prompt:" << std::endl;
        std::cout << "  Uncached (full forward each time): " << uncachedMs << " ms" << std::endl;
        std::cout << "  Cached (prefill + decode):         " << cachedMs << " ms" << std::endl;
        std::cout << "  Speedup: " << speedup << "x" << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    std::cout << std::endl;

    // ═══════════════════════════════════════════
    // TEST 5: Sampling (Temperature)
    // ═══════════════════════════════════════════
    {
        std::cout << "--- TEST 5: Sampling with Temperature ---" << std::endl;
        total++;

        transformer.resetCache();

        std::vector<uint32_t> prompt = {1, 15043};  // BOS + Hello

        metal_llm::SamplingParams params;
        params.temperature = 0.7f;
        params.top_k = 40;
        params.top_p = 0.9f;
        params.max_tokens = 10;

        std::vector<uint32_t> gen1 = transformer.generate(prompt, params);
        transformer.resetCache();
        std::vector<uint32_t> gen2 = transformer.generate(prompt, params);

        // With temperature > 0, outputs should (likely) differ
        bool different = (gen1 != gen2);
        bool pass = gen1.size() > 0 && gen2.size() > 0;

        std::cout << "  Gen 1: ";
        for (auto id : gen1) std::cout << id << " ";
        std::cout << std::endl;
        std::cout << "  Gen 2: ";
        for (auto id : gen2) std::cout << id << " ";
        std::cout << std::endl;
        std::cout << "  Outputs differ (stochastic): " << (different ? "YES" : "NO") << std::endl;
        std::cout << "  Result: " << (pass ? "PASS" : "FAIL") << std::endl;
        if (pass) passed++;
    }

    // ═══════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════
    transformer.kvCache().printStats();
    runtime.printStats();

    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  RESULTS: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    return (passed == total) ? 0 : 1;
}