#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include "metal_llm/runtime.h"
#include "metal_llm/transformer.h"
#include <chrono>
#include <sstream>

namespace py = pybind11;

// Wrapper class for Python
class PyModel {
public:
    PyModel(const std::string& modelPath) : m_runtime(), m_transformer(m_runtime) {
        m_transformer.loadModel(modelPath);
    }

    // Get model config as dict
    py::dict config() const {
        py::dict d;
        const auto& cfg = m_transformer.config();
        d["architecture"] = cfg.architecture;
        d["name"] = cfg.name;
        d["vocab_size"] = cfg.vocab_size;
        d["hidden_size"] = cfg.hidden_size;
        d["intermediate_size"] = cfg.intermediate_size;
        d["num_layers"] = cfg.num_layers;
        d["num_attention_heads"] = cfg.num_attention_heads;
        d["num_kv_heads"] = cfg.num_kv_heads;
        d["head_dim"] = cfg.head_dim;
        d["context_length"] = cfg.context_length;
        d["rope_freq_base"] = cfg.rope_freq_base;
        return d;
    }

    // Forward pass (returns logits)
    std::vector<float> forward(const std::vector<uint32_t>& tokens) {
        return m_transformer.forward(tokens);
    }

    // Prefill (returns logits, fills KV cache)
    std::vector<float> prefill(const std::vector<uint32_t>& tokens) {
        return m_transformer.prefill(tokens);
    }

    // Decode single token (uses KV cache)
    std::vector<float> decode(uint32_t token) {
        return m_transformer.decode(token);
    }

    // Generate tokens
    std::vector<uint32_t> generate(
        const std::vector<uint32_t>& prompt,
        uint32_t max_tokens = 128,
        float temperature = 0.8f,
        int top_k = 40,
        float top_p = 0.9f,
        uint32_t stop_token = 2
    ) {
        metal_llm::SamplingParams params;
        params.max_tokens = max_tokens;
        params.temperature = temperature;
        params.top_k = top_k;
        params.top_p = top_p;
        params.stop_token = stop_token;

        return m_transformer.generate(prompt, params);
    }

    // Reset KV cache
    void reset() {
        m_transformer.resetCache();
    }

    // Benchmark
    py::dict benchmark(const std::vector<uint32_t>& tokens, int num_runs = 5) {
        py::dict results;

        // Prefill benchmark
        std::vector<long long> prefillTimes;
        for (int i = 0; i < num_runs; i++) {
            m_transformer.resetCache();
            auto start = std::chrono::high_resolution_clock::now();
            m_transformer.prefill(tokens);
            auto end = std::chrono::high_resolution_clock::now();
            prefillTimes.push_back(
                std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
        }

        // Decode benchmark
        m_transformer.resetCache();
        m_transformer.prefill(tokens);
        std::vector<long long> decodeTimes;
        std::vector<float> logits;
        uint32_t token = 1;
        for (int i = 0; i < num_runs; i++) {
            auto start = std::chrono::high_resolution_clock::now();
            logits = m_transformer.decode(token);
            auto end = std::chrono::high_resolution_clock::now();
            decodeTimes.push_back(
                std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
            // Use argmax for next token
            token = std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
        }

        // Calculate stats
        long long prefillAvg = 0;
        for (auto t : prefillTimes) prefillAvg += t;
        prefillAvg /= num_runs;

        long long decodeAvg = 0;
        for (auto t : decodeTimes) decodeAvg += t;
        decodeAvg /= num_runs;

        results["prefill_ms"] = prefillAvg;
        results["decode_ms"] = decodeAvg;
        results["prefill_tokens_per_sec"] = tokens.size() * 1000.0 / prefillAvg;
        results["decode_tokens_per_sec"] = 1000.0 / decodeAvg;
        results["num_runs"] = num_runs;
        results["prompt_length"] = (int)tokens.size();

        m_transformer.resetCache();
        return results;
    }

    // Device info
    std::string device_name() const {
        return m_runtime.deviceName();
    }

    // Cache info
    py::dict cache_info() const {
        py::dict d;
        const auto& cache = m_transformer.kvCache();
        d["current_pos"] = cache.currentPos();
        d["max_seq_len"] = cache.maxSeqLen();
        d["num_layers"] = cache.numLayers();
        d["cache_bytes"] = cache.totalCacheBytes();
        d["cache_mb"] = cache.totalCacheBytes() / (1024.0 * 1024.0);
        return d;
    }

private:
    metal_llm::Runtime m_runtime;
    metal_llm::Transformer m_transformer;
};

PYBIND11_MODULE(_metal_llm, m) {
    m.doc() = "MetalLLM: Apple Silicon LLM Inference Framework";

    py::class_<PyModel>(m, "Model")
        .def(py::init<const std::string&>(), py::arg("model_path"),
             "Load a GGUF model from disk")
        .def("config", &PyModel::config,
             "Get model configuration as dictionary")
        .def("forward", &PyModel::forward, py::arg("tokens"),
             "Run forward pass, returns logits for last token")
        .def("prefill", &PyModel::prefill, py::arg("tokens"),
             "Process prompt tokens, fill KV cache, return logits")
        .def("decode", &PyModel::decode, py::arg("token"),
             "Decode single token using KV cache, return logits")
        .def("generate", &PyModel::generate,
             py::arg("prompt"),
             py::arg("max_tokens") = 128,
             py::arg("temperature") = 0.8f,
             py::arg("top_k") = 40,
             py::arg("top_p") = 0.9f,
             py::arg("stop_token") = 2,
             "Generate tokens autoregressively from prompt")
        .def("reset", &PyModel::reset,
             "Reset KV cache for new generation")
        .def("benchmark", &PyModel::benchmark,
             py::arg("tokens"), py::arg("num_runs") = 5,
             "Benchmark prefill and decode performance")
        .def("device_name", &PyModel::device_name,
             "Get GPU device name")
        .def("cache_info", &PyModel::cache_info,
             "Get KV cache status");

    m.def("version", []() { return "0.1.0"; }, "Get MetalLLM version");
}