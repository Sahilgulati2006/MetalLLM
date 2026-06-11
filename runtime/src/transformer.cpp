#include "metal_llm/transformer.h"
#include <cmath>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>

namespace metal_llm {

// ═══════════════════════════════════════════
// Kernel Sources
// ═══════════════════════════════════════════

static const char* kRoPESource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void rope(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& num_kv_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& freq_base [[buffer(6)]],
    constant uint& start_pos [[buffer(7)]],
    uint id [[thread_position_in_grid]]
) {
    uint half_dim = head_dim / 2;
    uint total_q_pairs = seq_len * num_heads * half_dim;
    uint total_k_pairs = seq_len * num_kv_heads * half_dim;

    if (id < total_q_pairs) {
        uint pair_idx = id % half_dim;
        uint head = (id / half_dim) % num_heads;
        uint pos = id / (half_dim * num_heads);

        float freq = 1.0f / pow(freq_base, float(2 * pair_idx) / float(head_dim));
        float angle = float(pos + start_pos) * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        uint base_idx = pos * num_heads * head_dim + head * head_dim + pair_idx * 2;
        float x0 = q[base_idx];
        float x1 = q[base_idx + 1];
        q[base_idx]     = x0 * cos_val - x1 * sin_val;
        q[base_idx + 1] = x0 * sin_val + x1 * cos_val;
    }

    if (id < total_k_pairs) {
        uint pair_idx = id % half_dim;
        uint head = (id / half_dim) % num_kv_heads;
        uint pos = id / (half_dim * num_kv_heads);

        float freq = 1.0f / pow(freq_base, float(2 * pair_idx) / float(head_dim));
        float angle = float(pos + start_pos) * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        uint base_idx = pos * num_kv_heads * head_dim + head * head_dim + pair_idx * 2;
        float x0 = k[base_idx];
        float x1 = k[base_idx + 1];
        k[base_idx]     = x0 * cos_val - x1 * sin_val;
        k[base_idx + 1] = x0 * sin_val + x1 * cos_val;
    }
}
)";

static const char* kGQAAttentionSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void gqa_attention(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& num_kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_head = tgid.z;
    uint q_pos = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    uint kv_head = q_head / (num_heads / num_kv_heads);

    threadgroup float scores[4096];
    threadgroup float shared[256];

    for (uint k_pos = local_id; k_pos < seq_len; k_pos += threads_per_group) {
        if (k_pos <= q_pos) {
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += Q[q_pos * num_heads * head_dim + q_head * head_dim + d] *
                       K[k_pos * num_kv_heads * head_dim + kv_head * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        } else {
            scores[k_pos] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group)
        local_max = max(local_max, scores[i]);
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride)
            shared[local_id] = max(shared[local_id], shared[local_id + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_score = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        float val = exp(scores[i] - max_score);
        scores[i] = val;
        local_sum += val;
    }
    shared[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride)
            shared[local_id] += shared[local_id + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i <= q_pos; i += threads_per_group)
        scores[i] /= sum_exp;
    for (uint i = local_id; i < seq_len; i += threads_per_group)
        if (i > q_pos) scores[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= q_pos; k_pos++)
            weighted_sum += scores[k_pos] *
                           V[k_pos * num_kv_heads * head_dim + kv_head * head_dim + d];
        output[q_pos * num_heads * head_dim + q_head * head_dim + d] = weighted_sum;
    }
}
)";

// Cached attention: Q has q_len tokens, K/V cache has kv_len tokens
// Used in decode mode where q_len=1 and kv_len=all cached positions
static const char* kGQAAttentionCachedSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void gqa_attention_cached(
    device const float* Q [[buffer(0)]],       // [q_len, num_heads, head_dim]
    device const float* K [[buffer(1)]],       // [kv_len, num_kv_heads, head_dim]
    device const float* V [[buffer(2)]],       // [kv_len, num_kv_heads, head_dim]
    device float* output [[buffer(3)]],        // [q_len, num_heads, head_dim]
    constant uint& q_len [[buffer(4)]],
    constant uint& kv_len [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_head = tgid.z;
    uint q_pos = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    uint kv_head = q_head / (num_heads / num_kv_heads);

    // In cached decode, q_pos is relative within q_len
    // The actual position in the sequence is (kv_len - q_len + q_pos)
    uint actual_pos = kv_len - q_len + q_pos;

    threadgroup float scores[4096];
    threadgroup float shared[256];

    // Compute scores against all kv_len positions (causal: only up to actual_pos)
    for (uint k_pos = local_id; k_pos < kv_len; k_pos += threads_per_group) {
        if (k_pos <= actual_pos) {
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += Q[q_pos * num_heads * head_dim + q_head * head_dim + d] *
                       K[k_pos * num_kv_heads * head_dim + kv_head * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        } else {
            scores[k_pos] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax
    float local_max = -INFINITY;
    for (uint i = local_id; i <= actual_pos; i += threads_per_group)
        local_max = max(local_max, scores[i]);
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride)
            shared[local_id] = max(shared[local_id], shared[local_id + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_score = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = local_id; i <= actual_pos; i += threads_per_group) {
        float val = exp(scores[i] - max_score);
        scores[i] = val;
        local_sum += val;
    }
    shared[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride)
            shared[local_id] += shared[local_id + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i <= actual_pos; i += threads_per_group)
        scores[i] /= sum_exp;
    for (uint i = local_id; i < kv_len; i += threads_per_group)
        if (i > actual_pos) scores[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted sum of V
    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= actual_pos; k_pos++)
            weighted_sum += scores[k_pos] *
                           V[k_pos * num_kv_heads * head_dim + kv_head * head_dim + d];
        output[q_pos * num_heads * head_dim + q_head * head_dim + d] = weighted_sum;
    }
}
)";

static const char* kResidualAddSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void residual_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    output[id] = a[id] + b[id];
}
)";

// ═══════════════════════════════════════════
// Transformer Implementation
// ═══════════════════════════════════════════

Transformer::Transformer(Runtime& runtime) : m_runtime(runtime) {
    registerKernels();
}

Transformer::~Transformer() {
    if (!m_loaded) return;
    if (m_weights.token_embedding) m_runtime.freeBuffer(m_weights.token_embedding);
    if (m_weights.output_norm) m_runtime.freeBuffer(m_weights.output_norm);
    if (m_weights.output_weight) m_runtime.freeBuffer(m_weights.output_weight);
    for (auto& layer : m_weights.layers) {
        m_runtime.freeBuffer(layer.attn_norm);
        m_runtime.freeBuffer(layer.attn_q);
        m_runtime.freeBuffer(layer.attn_k);
        m_runtime.freeBuffer(layer.attn_v);
        m_runtime.freeBuffer(layer.attn_output);
        m_runtime.freeBuffer(layer.ffn_norm);
        m_runtime.freeBuffer(layer.ffn_gate);
        m_runtime.freeBuffer(layer.ffn_up);
        m_runtime.freeBuffer(layer.ffn_down);
    }
}

void Transformer::registerKernels() {
    if (!m_runtime.hasKernel("rope"))
        m_runtime.registerKernel("rope", kRoPESource);
    if (!m_runtime.hasKernel("gqa_attention"))
        m_runtime.registerKernel("gqa_attention", kGQAAttentionSource);
    if (!m_runtime.hasKernel("gqa_attention_cached"))
        m_runtime.registerKernel("gqa_attention_cached", kGQAAttentionCachedSource);
    if (!m_runtime.hasKernel("residual_add"))
        m_runtime.registerKernel("residual_add", kResidualAddSource);
}

void Transformer::loadModel(const std::string& ggufPath) {
    std::cout << "Loading model from: " << ggufPath << std::endl;

    GGUFFile gguf = GGUFParser::parse(ggufPath);
    m_config = ModelConfig::fromGGUF(gguf);
    m_config.print();

    TensorLoader loader(m_runtime.device().raw());
    loader.load(ggufPath, gguf);

    std::cout << "\nLoading weights to GPU..." << std::endl;

    m_weights.token_embedding = loader.loadTensorAsFloat("token_embd.weight");
    std::cout << "  token_embd.weight loaded" << std::endl;

    m_weights.output_norm = loader.loadTensorAsFloat("output_norm.weight");
    std::cout << "  output_norm.weight loaded" << std::endl;

    m_weights.output_weight = loader.loadTensorAsFloat("output.weight");
    std::cout << "  output.weight loaded" << std::endl;

    m_weights.layers.resize(m_config.num_layers);
    for (uint32_t i = 0; i < m_config.num_layers; i++) {
        std::string prefix = "blk." + std::to_string(i) + ".";
        LayerWeights& lw = m_weights.layers[i];

        lw.attn_norm = loader.loadTensorAsFloat(prefix + "attn_norm.weight");
        lw.attn_q = loader.loadTensorAsFloat(prefix + "attn_q.weight");
        lw.attn_k = loader.loadTensorAsFloat(prefix + "attn_k.weight");
        lw.attn_v = loader.loadTensorAsFloat(prefix + "attn_v.weight");
        lw.attn_output = loader.loadTensorAsFloat(prefix + "attn_output.weight");
        lw.ffn_norm = loader.loadTensorAsFloat(prefix + "ffn_norm.weight");
        lw.ffn_gate = loader.loadTensorAsFloat(prefix + "ffn_gate.weight");
        lw.ffn_up = loader.loadTensorAsFloat(prefix + "ffn_up.weight");
        lw.ffn_down = loader.loadTensorAsFloat(prefix + "ffn_down.weight");

        if ((i + 1) % 5 == 0 || i == m_config.num_layers - 1)
            std::cout << "  Loaded layer " << i + 1 << "/" << m_config.num_layers << std::endl;
    }

    // Initialize KV cache
    m_kvCache.initialize(
        m_runtime.device().raw(),
        m_config.num_layers,
        m_config.context_length,
        m_config.num_kv_heads,
        m_config.head_dim
    );
    std::cout << "  KV cache allocated: " << m_kvCache.totalCacheBytes() / (1024*1024) << " MB" << std::endl;

    m_loaded = true;
    std::cout << "Model loaded successfully!" << std::endl;
}

// ─── Embedding ───
void Transformer::embedding(const std::vector<uint32_t>& tokenIds, MTL::Buffer* output) {
    uint32_t seq_len = tokenIds.size();
    uint32_t hidden = m_config.hidden_size;
    float* embData = (float*)m_weights.token_embedding->contents();
    float* outData = (float*)output->contents();
    for (uint32_t t = 0; t < seq_len; t++) {
        memcpy(outData + t * hidden, embData + tokenIds[t] * hidden, hidden * sizeof(float));
    }
}

void Transformer::embeddingSingle(uint32_t tokenId, MTL::Buffer* output) {
    uint32_t hidden = m_config.hidden_size;
    float* embData = (float*)m_weights.token_embedding->contents();
    float* outData = (float*)output->contents();
    memcpy(outData, embData + tokenId * hidden, hidden * sizeof(float));
}

// ─── MatMul ───
void Transformer::matmul(MTL::Buffer* input, MTL::Buffer* weight, MTL::Buffer* output,
                         uint32_t M, uint32_t N, uint32_t K) {
    m_runtime.gemm(input, weight, output, M, N, K);
}

// ─── RoPE ───
void Transformer::applyRoPE(MTL::Buffer* q, MTL::Buffer* k, uint32_t seq_len, uint32_t startPos) {
    uint32_t num_heads = m_config.num_attention_heads;
    uint32_t num_kv_heads = m_config.num_kv_heads;
    uint32_t head_dim = m_config.head_dim;
    float freq_base = m_config.rope_freq_base;

    MTL::Buffer* bufSeqLen = m_runtime.allocBuffer(&seq_len, sizeof(uint32_t));
    MTL::Buffer* bufNumHeads = m_runtime.allocBuffer(&num_heads, sizeof(uint32_t));
    MTL::Buffer* bufNumKVHeads = m_runtime.allocBuffer(&num_kv_heads, sizeof(uint32_t));
    MTL::Buffer* bufHeadDim = m_runtime.allocBuffer(&head_dim, sizeof(uint32_t));
    MTL::Buffer* bufFreqBase = m_runtime.allocBuffer(&freq_base, sizeof(float));
    MTL::Buffer* bufStartPos = m_runtime.allocBuffer(&startPos, sizeof(uint32_t));

    uint32_t totalPairs = seq_len * std::max(num_heads, num_kv_heads) * (head_dim / 2);
    m_runtime.run1D("rope",
        {q, k, bufSeqLen, bufNumHeads, bufNumKVHeads, bufHeadDim, bufFreqBase, bufStartPos},
        totalPairs);

    m_runtime.freeBuffer(bufSeqLen);
    m_runtime.freeBuffer(bufNumHeads);
    m_runtime.freeBuffer(bufNumKVHeads);
    m_runtime.freeBuffer(bufHeadDim);
    m_runtime.freeBuffer(bufFreqBase);
    m_runtime.freeBuffer(bufStartPos);
}

// ─── GQA Attention (no cache) ───
void Transformer::gqaAttention(MTL::Buffer* q, MTL::Buffer* k, MTL::Buffer* v,
                                MTL::Buffer* output, uint32_t seq_len) {
    uint32_t num_heads = m_config.num_attention_heads;
    uint32_t num_kv_heads = m_config.num_kv_heads;
    uint32_t head_dim = m_config.head_dim;
    float scale = 1.0f / std::sqrt((float)head_dim);

    MTL::Buffer* bufSeqLen = m_runtime.allocBuffer(&seq_len, sizeof(uint32_t));
    MTL::Buffer* bufNumHeads = m_runtime.allocBuffer(&num_heads, sizeof(uint32_t));
    MTL::Buffer* bufNumKVHeads = m_runtime.allocBuffer(&num_kv_heads, sizeof(uint32_t));
    MTL::Buffer* bufHeadDim = m_runtime.allocBuffer(&head_dim, sizeof(uint32_t));
    MTL::Buffer* bufScale = m_runtime.allocBuffer(&scale, sizeof(float));

    m_runtime.run3D("gqa_attention",
        {q, k, v, output, bufSeqLen, bufNumHeads, bufNumKVHeads, bufHeadDim, bufScale},
        256, seq_len, num_heads, 256, 1, 1);

    m_runtime.freeBuffer(bufSeqLen);
    m_runtime.freeBuffer(bufNumHeads);
    m_runtime.freeBuffer(bufNumKVHeads);
    m_runtime.freeBuffer(bufHeadDim);
    m_runtime.freeBuffer(bufScale);
}

// ─── GQA Attention with KV Cache ───
void Transformer::gqaAttentionCached(MTL::Buffer* q, MTL::Buffer* k_cache, MTL::Buffer* v_cache,
                                      MTL::Buffer* output, uint32_t q_len, uint32_t kv_len) {
    uint32_t num_heads = m_config.num_attention_heads;
    uint32_t num_kv_heads = m_config.num_kv_heads;
    uint32_t head_dim = m_config.head_dim;
    float scale = 1.0f / std::sqrt((float)head_dim);

    MTL::Buffer* bufQLen = m_runtime.allocBuffer(&q_len, sizeof(uint32_t));
    MTL::Buffer* bufKVLen = m_runtime.allocBuffer(&kv_len, sizeof(uint32_t));
    MTL::Buffer* bufNumHeads = m_runtime.allocBuffer(&num_heads, sizeof(uint32_t));
    MTL::Buffer* bufNumKVHeads = m_runtime.allocBuffer(&num_kv_heads, sizeof(uint32_t));
    MTL::Buffer* bufHeadDim = m_runtime.allocBuffer(&head_dim, sizeof(uint32_t));
    MTL::Buffer* bufScale = m_runtime.allocBuffer(&scale, sizeof(float));

    m_runtime.run3D("gqa_attention_cached",
        {q, k_cache, v_cache, output, bufQLen, bufKVLen, bufNumHeads, bufNumKVHeads, bufHeadDim, bufScale},
        256, q_len, num_heads, 256, 1, 1);

    m_runtime.freeBuffer(bufQLen);
    m_runtime.freeBuffer(bufKVLen);
    m_runtime.freeBuffer(bufNumHeads);
    m_runtime.freeBuffer(bufNumKVHeads);
    m_runtime.freeBuffer(bufHeadDim);
    m_runtime.freeBuffer(bufScale);
}

// ═══════════════════════════════════════════
// PREFILL: Process entire prompt, fill KV cache
// ═══════════════════════════════════════════
std::vector<float> Transformer::prefill(const std::vector<uint32_t>& tokenIds) {
    m_kvCache.reset();

    uint32_t seq_len = tokenIds.size();
    uint32_t hidden = m_config.hidden_size;
    uint32_t intermediate = m_config.intermediate_size;
    uint32_t num_heads = m_config.num_attention_heads;
    uint32_t num_kv_heads = m_config.num_kv_heads;
    uint32_t head_dim = m_config.head_dim;
    uint32_t kv_dim = num_kv_heads * head_dim;

    size_t hiddenSize = seq_len * hidden * sizeof(float);
    size_t qSize = seq_len * num_heads * head_dim * sizeof(float);
    size_t kvSize = seq_len * kv_dim * sizeof(float);
    size_t ffnSize = seq_len * intermediate * sizeof(float);

    MTL::Buffer* hidden_state = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* residual = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* norm_out = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* q_buf = m_runtime.allocBuffer(qSize);
    MTL::Buffer* k_buf = m_runtime.allocBuffer(kvSize);
    MTL::Buffer* v_buf = m_runtime.allocBuffer(kvSize);
    MTL::Buffer* attn_out = m_runtime.allocBuffer(qSize);
    MTL::Buffer* proj_out = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* gate_buf = m_runtime.allocBuffer(ffnSize);
    MTL::Buffer* up_buf = m_runtime.allocBuffer(ffnSize);
    MTL::Buffer* ffn_out = m_runtime.allocBuffer(ffnSize);
    MTL::Buffer* down_out = m_runtime.allocBuffer(hiddenSize);

    embedding(tokenIds, hidden_state);

    for (uint32_t layer = 0; layer < m_config.num_layers; layer++) {
        LayerWeights& lw = m_weights.layers[layer];

        memcpy(residual->contents(), hidden_state->contents(), hiddenSize);

        // Attention
        m_runtime.rmsnorm(hidden_state, lw.attn_norm, norm_out, seq_len, hidden, m_config.rms_norm_eps);
        matmul(norm_out, lw.attn_q, q_buf, seq_len, num_heads * head_dim, hidden);
        matmul(norm_out, lw.attn_k, k_buf, seq_len, kv_dim, hidden);
        matmul(norm_out, lw.attn_v, v_buf, seq_len, kv_dim, hidden);

        applyRoPE(q_buf, k_buf, seq_len, 0);

        // Cache K and V for this layer
        m_kvCache.append(layer, (float*)k_buf->contents(), (float*)v_buf->contents(), seq_len);

        // Attention using full sequence
        gqaAttention(q_buf, k_buf, v_buf, attn_out, seq_len);

        matmul(attn_out, lw.attn_output, proj_out, seq_len, hidden, hidden);
        m_runtime.run1D("residual_add", {residual, proj_out, hidden_state}, seq_len * hidden);

        // FFN
        memcpy(residual->contents(), hidden_state->contents(), hiddenSize);
        m_runtime.rmsnorm(hidden_state, lw.ffn_norm, norm_out, seq_len, hidden, m_config.rms_norm_eps);
        matmul(norm_out, lw.ffn_gate, gate_buf, seq_len, intermediate, hidden);
        matmul(norm_out, lw.ffn_up, up_buf, seq_len, intermediate, hidden);
        m_runtime.siluMultiply(gate_buf, up_buf, ffn_out, seq_len * intermediate);
        matmul(ffn_out, lw.ffn_down, down_out, seq_len, hidden, intermediate);
        m_runtime.run1D("residual_add", {residual, down_out, hidden_state}, seq_len * hidden);
    }

    // Advance cache position
    m_kvCache.advancePos(seq_len);

    // Final norm + output projection (last token only)
    m_runtime.rmsnorm(hidden_state, m_weights.output_norm, norm_out, seq_len, hidden, m_config.rms_norm_eps);

    size_t lastOffset = (seq_len - 1) * hidden * sizeof(float);
    MTL::Buffer* lastHidden = m_runtime.allocBuffer(hidden * sizeof(float));
    memcpy(lastHidden->contents(), (uint8_t*)norm_out->contents() + lastOffset, hidden * sizeof(float));

    MTL::Buffer* logitsBuf = m_runtime.allocBuffer(m_config.vocab_size * sizeof(float));
    matmul(lastHidden, m_weights.output_weight, logitsBuf, 1, m_config.vocab_size, hidden);

    std::vector<float> logits(m_config.vocab_size);
    memcpy(logits.data(), logitsBuf->contents(), m_config.vocab_size * sizeof(float));

    // Cleanup
    m_runtime.freeBuffer(hidden_state); m_runtime.freeBuffer(residual);
    m_runtime.freeBuffer(norm_out); m_runtime.freeBuffer(q_buf);
    m_runtime.freeBuffer(k_buf); m_runtime.freeBuffer(v_buf);
    m_runtime.freeBuffer(attn_out); m_runtime.freeBuffer(proj_out);
    m_runtime.freeBuffer(gate_buf); m_runtime.freeBuffer(up_buf);
    m_runtime.freeBuffer(ffn_out); m_runtime.freeBuffer(down_out);
    m_runtime.freeBuffer(lastHidden); m_runtime.freeBuffer(logitsBuf);

    return logits;
}

// ═══════════════════════════════════════════
// DECODE: Process single token using KV cache
// ═══════════════════════════════════════════
std::vector<float> Transformer::decode(uint32_t tokenId) {
    uint32_t hidden = m_config.hidden_size;
    uint32_t intermediate = m_config.intermediate_size;
    uint32_t num_heads = m_config.num_attention_heads;
    uint32_t num_kv_heads = m_config.num_kv_heads;
    uint32_t head_dim = m_config.head_dim;
    uint32_t kv_dim = num_kv_heads * head_dim;
    uint32_t currentPos = m_kvCache.currentPos();

    // Single token buffers
    size_t hiddenSize = hidden * sizeof(float);
    size_t qSize = num_heads * head_dim * sizeof(float);
    size_t kvSize = kv_dim * sizeof(float);
    size_t ffnSize = intermediate * sizeof(float);

    MTL::Buffer* hidden_state = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* residual = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* norm_out = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* q_buf = m_runtime.allocBuffer(qSize);
    MTL::Buffer* k_buf = m_runtime.allocBuffer(kvSize);
    MTL::Buffer* v_buf = m_runtime.allocBuffer(kvSize);
    MTL::Buffer* attn_out = m_runtime.allocBuffer(qSize);
    MTL::Buffer* proj_out = m_runtime.allocBuffer(hiddenSize);
    MTL::Buffer* gate_buf = m_runtime.allocBuffer(ffnSize);
    MTL::Buffer* up_buf = m_runtime.allocBuffer(ffnSize);
    MTL::Buffer* ffn_out = m_runtime.allocBuffer(ffnSize);
    MTL::Buffer* down_out = m_runtime.allocBuffer(hiddenSize);

    embeddingSingle(tokenId, hidden_state);

    for (uint32_t layer = 0; layer < m_config.num_layers; layer++) {
        LayerWeights& lw = m_weights.layers[layer];

        memcpy(residual->contents(), hidden_state->contents(), hiddenSize);

        // Attention (seq_len = 1)
        m_runtime.rmsnorm(hidden_state, lw.attn_norm, norm_out, 1, hidden, m_config.rms_norm_eps);
        matmul(norm_out, lw.attn_q, q_buf, 1, num_heads * head_dim, hidden);
        matmul(norm_out, lw.attn_k, k_buf, 1, kv_dim, hidden);
        matmul(norm_out, lw.attn_v, v_buf, 1, kv_dim, hidden);

        applyRoPE(q_buf, k_buf, 1, currentPos);

        // Append new K,V to cache
        m_kvCache.append(layer, (float*)k_buf->contents(), (float*)v_buf->contents(), 1);

        // Attend using cached K,V (kv_len = currentPos + 1)
        uint32_t kv_len = currentPos + 1;
        gqaAttentionCached(q_buf, m_kvCache.getKeyCache(layer), m_kvCache.getValueCache(layer),
                           attn_out, 1, kv_len);

        matmul(attn_out, lw.attn_output, proj_out, 1, hidden, hidden);
        m_runtime.run1D("residual_add", {residual, proj_out, hidden_state}, hidden);

        // FFN
        memcpy(residual->contents(), hidden_state->contents(), hiddenSize);
        m_runtime.rmsnorm(hidden_state, lw.ffn_norm, norm_out, 1, hidden, m_config.rms_norm_eps);
        matmul(norm_out, lw.ffn_gate, gate_buf, 1, intermediate, hidden);
        matmul(norm_out, lw.ffn_up, up_buf, 1, intermediate, hidden);
        m_runtime.siluMultiply(gate_buf, up_buf, ffn_out, intermediate);
        matmul(ffn_out, lw.ffn_down, down_out, 1, hidden, intermediate);
        m_runtime.run1D("residual_add", {residual, down_out, hidden_state}, hidden);
    }

    // Advance cache
    m_kvCache.advancePos(1);

    // Final norm + output
    m_runtime.rmsnorm(hidden_state, m_weights.output_norm, norm_out, 1, hidden, m_config.rms_norm_eps);

    MTL::Buffer* logitsBuf = m_runtime.allocBuffer(m_config.vocab_size * sizeof(float));
    matmul(norm_out, m_weights.output_weight, logitsBuf, 1, m_config.vocab_size, hidden);

    std::vector<float> logits(m_config.vocab_size);
    memcpy(logits.data(), logitsBuf->contents(), m_config.vocab_size * sizeof(float));

    // Cleanup
    m_runtime.freeBuffer(hidden_state); m_runtime.freeBuffer(residual);
    m_runtime.freeBuffer(norm_out); m_runtime.freeBuffer(q_buf);
    m_runtime.freeBuffer(k_buf); m_runtime.freeBuffer(v_buf);
    m_runtime.freeBuffer(attn_out); m_runtime.freeBuffer(proj_out);
    m_runtime.freeBuffer(gate_buf); m_runtime.freeBuffer(up_buf);
    m_runtime.freeBuffer(ffn_out); m_runtime.freeBuffer(down_out);
    m_runtime.freeBuffer(logitsBuf);

    return logits;
}

// ─── Original forward (no cache) ───
std::vector<float> Transformer::forward(const std::vector<uint32_t>& tokenIds) {
    // Just use prefill without advancing generation state
    KVCache savedCache = std::move(m_kvCache);
    m_kvCache = KVCache();
    m_kvCache.initialize(m_runtime.device().raw(), m_config.num_layers,
                         m_config.context_length, m_config.num_kv_heads, m_config.head_dim);

    std::vector<float> logits = prefill(tokenIds);

    m_kvCache = std::move(savedCache);
    return logits;
}

// ═══════════════════════════════════════════
// SAMPLING
// ═══════════════════════════════════════════
uint32_t Transformer::sampleToken(const std::vector<float>& logits, const SamplingParams& params) {
    static std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());

    if (params.temperature < 0.01f) {
        // Greedy
        return std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
    }

    // Apply temperature
    std::vector<float> scaled(logits.size());
    for (size_t i = 0; i < logits.size(); i++) {
        scaled[i] = logits[i] / params.temperature;
    }

    // Top-K filtering
    std::vector<std::pair<float, uint32_t>> candidates;
    candidates.reserve(logits.size());
    for (uint32_t i = 0; i < scaled.size(); i++) {
        candidates.push_back({scaled[i], i});
    }
    std::partial_sort(candidates.begin(),
                      candidates.begin() + std::min((int)candidates.size(), params.top_k),
                      candidates.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
    candidates.resize(std::min((int)candidates.size(), params.top_k));

    // Softmax over candidates
    float maxVal = candidates[0].first;
    float sumExp = 0.0f;
    std::vector<float> probs(candidates.size());
    for (size_t i = 0; i < candidates.size(); i++) {
        probs[i] = std::exp(candidates[i].first - maxVal);
        sumExp += probs[i];
    }
    for (auto& p : probs) p /= sumExp;

    // Top-P (nucleus) filtering
    float cumProb = 0.0f;
    size_t cutoff = probs.size();
    for (size_t i = 0; i < probs.size(); i++) {
        cumProb += probs[i];
        if (cumProb >= params.top_p) {
            cutoff = i + 1;
            break;
        }
    }
    probs.resize(cutoff);

    // Renormalize
    float sum = 0.0f;
    for (auto p : probs) sum += p;
    for (auto& p : probs) p /= sum;

    // Sample
    std::discrete_distribution<> dist(probs.begin(), probs.end());
    int idx = dist(rng);
    return candidates[idx].second;
}

// ═══════════════════════════════════════════
// GENERATE: Prefill + Decode loop
// ═══════════════════════════════════════════
std::vector<uint32_t> Transformer::generate(const std::vector<uint32_t>& promptTokens,
                                             const SamplingParams& params) {
    std::vector<uint32_t> output;

    // Prefill
    std::vector<float> logits = prefill(promptTokens);
    uint32_t nextToken = sampleToken(logits, params);
    output.push_back(nextToken);

    // Decode loop
    for (uint32_t i = 1; i < params.max_tokens; i++) {
        if (nextToken == params.stop_token) break;

        logits = decode(nextToken);
        nextToken = sampleToken(logits, params);
        output.push_back(nextToken);
    }

    return output;
}

} // namespace metal_llm