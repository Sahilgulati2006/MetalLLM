#include "metal_llm/transformer.h"
#include <cmath>
#include <iostream>
#include <algorithm>
#include <numeric>

namespace metal_llm {

// ═══════════════════════════════════════════
// New kernels needed for transformer
// ═══════════════════════════════════════════

static const char* kRoPESource = R"(
#include <metal_stdlib>
using namespace metal;

// Apply Rotary Positional Encoding to Q and K
// Each thread handles one (position, head, dimension_pair)
kernel void rope(
    device float* q [[buffer(0)]],          // [seq_len, num_heads, head_dim]
    device float* k [[buffer(1)]],          // [seq_len, num_kv_heads, head_dim]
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

    // Process Q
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

    // Process K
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

// Grouped Query Attention: multiple Q heads share KV heads
// Grid: (256, seq_len, num_q_heads)
kernel void gqa_attention(
    device const float* Q [[buffer(0)]],       // [seq_len, num_heads, head_dim]
    device const float* K [[buffer(1)]],       // [seq_len, num_kv_heads, head_dim]
    device const float* V [[buffer(2)]],       // [seq_len, num_kv_heads, head_dim]
    device float* output [[buffer(3)]],        // [seq_len, num_heads, head_dim]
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

    // Map Q head to KV head (GQA mapping)
    uint kv_head = q_head / (num_heads / num_kv_heads);

    threadgroup float scores[4096];
    threadgroup float shared[256];

    // Step 1: Compute attention scores Q[q_pos, q_head] dot K[k_pos, kv_head]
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

    // Step 2: Softmax
    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        local_max = max(local_max, scores[i]);
    }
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

    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        scores[i] /= sum_exp;
    }
    for (uint i = local_id; i < seq_len; i += threads_per_group) {
        if (i > q_pos) scores[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Weighted sum of V (using kv_head)
    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= q_pos; k_pos++) {
            weighted_sum += scores[k_pos] *
                           V[k_pos * num_kv_heads * head_dim + kv_head * head_dim + d];
        }
        output[q_pos * num_heads * head_dim + q_head * head_dim + d] = weighted_sum;
    }
}
)";

static const char* kResidualAddSource = R"(
#include <metal_stdlib>
using namespace metal;

// Element-wise addition: output = a + b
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

    // Free all weight buffers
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
    if (!m_runtime.hasKernel("rope")) {
        m_runtime.registerKernel("rope", kRoPESource);
    }
    if (!m_runtime.hasKernel("gqa_attention")) {
        m_runtime.registerKernel("gqa_attention", kGQAAttentionSource);
    }
    if (!m_runtime.hasKernel("residual_add")) {
        m_runtime.registerKernel("residual_add", kResidualAddSource);
    }
}

void Transformer::loadModel(const std::string& ggufPath) {
    std::cout << "Loading model from: " << ggufPath << std::endl;

    // Parse GGUF
    GGUFFile gguf = GGUFParser::parse(ggufPath);
    m_config = ModelConfig::fromGGUF(gguf);
    m_config.print();

    // Create tensor loader
    TensorLoader loader(m_runtime.device().raw());
    loader.load(ggufPath, gguf);

    std::cout << "\nLoading weights to GPU..." << std::endl;

    // Load embedding and output weights
    m_weights.token_embedding = loader.loadTensorAsFloat("token_embd.weight");
    std::cout << "  token_embd.weight loaded" << std::endl;

    m_weights.output_norm = loader.loadTensorAsFloat("output_norm.weight");
    std::cout << "  output_norm.weight loaded" << std::endl;

    m_weights.output_weight = loader.loadTensorAsFloat("output.weight");
    std::cout << "  output.weight loaded" << std::endl;

    // Load layer weights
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

        if ((i + 1) % 5 == 0 || i == m_config.num_layers - 1) {
            std::cout << "  Loaded layer " << i + 1 << "/" << m_config.num_layers << std::endl;
        }
    }

    m_loaded = true;
    std::cout << "Model loaded successfully!" << std::endl;
}

// ─── Embedding Lookup (CPU, then copy to GPU) ───
void Transformer::embedding(const std::vector<uint32_t>& tokenIds, MTL::Buffer* output) {
    uint32_t seq_len = tokenIds.size();
    uint32_t hidden = m_config.hidden_size;

    float* embData = (float*)m_weights.token_embedding->contents();
    float* outData = (float*)output->contents();

    for (uint32_t t = 0; t < seq_len; t++) {
        uint32_t tokenId = tokenIds[t];
        // Copy the embedding row for this token
        memcpy(outData + t * hidden, embData + tokenId * hidden, hidden * sizeof(float));
    }
}

// ─── Matrix Multiply Wrapper ───
void Transformer::matmul(MTL::Buffer* input, MTL::Buffer* weight, MTL::Buffer* output,
                         uint32_t M, uint32_t N, uint32_t K) {
    m_runtime.gemm(input, weight, output, M, N, K);
}

// ─── Apply RoPE ───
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

// ─── GQA Attention ───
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
        256, seq_len, num_heads,
        256, 1, 1);

    m_runtime.freeBuffer(bufSeqLen);
    m_runtime.freeBuffer(bufNumHeads);
    m_runtime.freeBuffer(bufNumKVHeads);
    m_runtime.freeBuffer(bufHeadDim);
    m_runtime.freeBuffer(bufScale);
}

// ═══════════════════════════════════════════
// FORWARD PASS
// ═══════════════════════════════════════════
std::vector<float> Transformer::forward(const std::vector<uint32_t>& tokenIds) {
    uint32_t seq_len = tokenIds.size();
    uint32_t hidden = m_config.hidden_size;
    uint32_t intermediate = m_config.intermediate_size;
    uint32_t num_heads = m_config.num_attention_heads;
    uint32_t num_kv_heads = m_config.num_kv_heads;
    uint32_t head_dim = m_config.head_dim;
    uint32_t kv_dim = num_kv_heads * head_dim;

    // ─── Allocate working buffers ───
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

    // ─── Step 1: Embedding lookup ───
    embedding(tokenIds, hidden_state);

    // ─── Step 2: Transformer layers ───
    for (uint32_t layer = 0; layer < m_config.num_layers; layer++) {
        LayerWeights& lw = m_weights.layers[layer];

        // Save residual
        memcpy(residual->contents(), hidden_state->contents(), hiddenSize);

        // ── Attention Block ──

        // RMSNorm
        m_runtime.rmsnorm(hidden_state, lw.attn_norm, norm_out,
                          seq_len, hidden, m_config.rms_norm_eps);

        // Q, K, V projections
        // norm_out: [seq_len, hidden] @ weight: [hidden, out_dim] = [seq_len, out_dim]
        matmul(norm_out, lw.attn_q, q_buf, seq_len, num_heads * head_dim, hidden);
        matmul(norm_out, lw.attn_k, k_buf, seq_len, kv_dim, hidden);
        matmul(norm_out, lw.attn_v, v_buf, seq_len, kv_dim, hidden);

        // Apply RoPE
        applyRoPE(q_buf, k_buf, seq_len, 0);

        // GQA Attention
        gqaAttention(q_buf, k_buf, v_buf, attn_out, seq_len);

        // Output projection: attn_out [seq_len, hidden] @ Wo [hidden, hidden]
        matmul(attn_out, lw.attn_output, proj_out, seq_len, hidden, hidden);

        // Residual add
        m_runtime.run1D("residual_add", {residual, proj_out, hidden_state},
                        seq_len * hidden);

        // ── FFN Block ──

        // Save residual
        memcpy(residual->contents(), hidden_state->contents(), hiddenSize);

        // RMSNorm
        m_runtime.rmsnorm(hidden_state, lw.ffn_norm, norm_out,
                          seq_len, hidden, m_config.rms_norm_eps);

        // Gate and Up projections
        matmul(norm_out, lw.ffn_gate, gate_buf, seq_len, intermediate, hidden);
        matmul(norm_out, lw.ffn_up, up_buf, seq_len, intermediate, hidden);

        // SiLU(gate) * up
        m_runtime.siluMultiply(gate_buf, up_buf, ffn_out, seq_len * intermediate);

        // Down projection
        matmul(ffn_out, lw.ffn_down, down_out, seq_len, hidden, intermediate);

        // Residual add
        m_runtime.run1D("residual_add", {residual, down_out, hidden_state},
                        seq_len * hidden);
    }

    // ─── Step 3: Final RMSNorm ───
    m_runtime.rmsnorm(hidden_state, m_weights.output_norm, norm_out,
                      seq_len, hidden, m_config.rms_norm_eps);

    // ─── Step 4: Output projection (only last token) ───
    // Get last token's hidden state
    size_t lastTokenOffset = (seq_len - 1) * hidden * sizeof(float);
    MTL::Buffer* lastHidden = m_runtime.allocBuffer(hidden * sizeof(float));
    memcpy(lastHidden->contents(),
           (uint8_t*)norm_out->contents() + lastTokenOffset,
           hidden * sizeof(float));

    // Project to vocab: [1, hidden] @ [hidden, vocab] = [1, vocab]
    size_t logitsSize = m_config.vocab_size * sizeof(float);
    MTL::Buffer* logitsBuf = m_runtime.allocBuffer(logitsSize);
    matmul(lastHidden, m_weights.output_weight, logitsBuf, 1, m_config.vocab_size, hidden);

    // Copy logits to CPU
    std::vector<float> logits(m_config.vocab_size);
    memcpy(logits.data(), logitsBuf->contents(), logitsSize);

    // ─── Cleanup working buffers ───
    m_runtime.freeBuffer(hidden_state);
    m_runtime.freeBuffer(residual);
    m_runtime.freeBuffer(norm_out);
    m_runtime.freeBuffer(q_buf);
    m_runtime.freeBuffer(k_buf);
    m_runtime.freeBuffer(v_buf);
    m_runtime.freeBuffer(attn_out);
    m_runtime.freeBuffer(proj_out);
    m_runtime.freeBuffer(gate_buf);
    m_runtime.freeBuffer(up_buf);
    m_runtime.freeBuffer(ffn_out);
    m_runtime.freeBuffer(down_out);
    m_runtime.freeBuffer(lastHidden);
    m_runtime.freeBuffer(logitsBuf);

    return logits;
}

} // namespace metal_llm