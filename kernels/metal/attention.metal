#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// Single-Head Causal Attention
// Each threadgroup computes attention for one query position
//
// For query at position `q_pos`:
//   1. Compute dot(Q[q_pos], K[k_pos]) for all k_pos <= q_pos
//   2. Scale by 1/sqrt(head_dim)
//   3. Softmax over valid positions
//   4. Weighted sum of V
// ═══════════════════════════════════════════════════════════════
kernel void attention_single_head(
    device const float* Q [[buffer(0)]],       // [seq_len, head_dim]
    device const float* K [[buffer(1)]],       // [seq_len, head_dim]
    device const float* V [[buffer(2)]],       // [seq_len, head_dim]
    device float* output [[buffer(3)]],        // [seq_len, head_dim]
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],       // 1.0 / sqrt(head_dim)
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint q_pos = tgid.y;    // which query position this threadgroup handles
    uint local_id = tid.x;
    uint threads_per_group = 256;

    threadgroup float scores[4096];   // max seq_len supported
    threadgroup float shared[256];    // for reductions

    // ─── Step 1: Compute Q[q_pos] dot K[k_pos] for all valid k_pos ───
    // Each thread handles multiple k positions
    for (uint k_pos = local_id; k_pos < seq_len; k_pos += threads_per_group) {
        if (k_pos <= q_pos) {
            // Compute dot product
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += Q[q_pos * head_dim + d] * K[k_pos * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        } else {
            // Causal mask: future positions get -infinity
            scores[k_pos] = -INFINITY;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ─── Step 2: Softmax over scores[0..q_pos] ───

    // Find max (for numerical stability)
    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        local_max = max(local_max, scores[i]);
    }
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] = max(shared[local_id], shared[local_id + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_score = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute exp(score - max) and sum
    float local_sum = 0.0f;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        float val = exp(scores[i] - max_score);
        scores[i] = val;
        local_sum += val;
    }
    shared[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] += shared[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Normalize
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        scores[i] /= sum_exp;
    }
    // Zero out masked positions
    for (uint i = local_id; i < seq_len; i += threads_per_group) {
        if (i > q_pos) scores[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ─── Step 3: Output = attention_weights × V ───
    // Each thread computes a subset of the head_dim output dimensions
    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= q_pos; k_pos++) {
            weighted_sum += scores[k_pos] * V[k_pos * head_dim + d];
        }
        output[q_pos * head_dim + d] = weighted_sum;
    }
}

// ═══════════════════════════════════════════════════════════════
// Multi-Head Attention
// Processes all heads in parallel
// Q, K, V are laid out as [num_heads, seq_len, head_dim]
// ═══════════════════════════════════════════════════════════════
kernel void attention_multi_head(
    device const float* Q [[buffer(0)]],       // [num_heads, seq_len, head_dim]
    device const float* K [[buffer(1)]],       // [num_heads, seq_len, head_dim]
    device const float* V [[buffer(2)]],       // [num_heads, seq_len, head_dim]
    device float* output [[buffer(3)]],        // [num_heads, seq_len, head_dim]
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint head = tgid.z;     // which head
    uint q_pos = tgid.y;    // which query position
    uint local_id = tid.x;
    uint threads_per_group = 256;

    // Offset into this head's data
    uint head_offset = head * seq_len * head_dim;

    threadgroup float scores[4096];
    threadgroup float shared[256];

    // ─── Step 1: Compute attention scores ───
    for (uint k_pos = local_id; k_pos < seq_len; k_pos += threads_per_group) {
        if (k_pos <= q_pos) {
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += Q[head_offset + q_pos * head_dim + d] *
                       K[head_offset + k_pos * head_dim + d];
            }
            scores[k_pos] = dot * scale;
        } else {
            scores[k_pos] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ─── Step 2: Softmax ───
    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group) {
        local_max = max(local_max, scores[i]);
    }
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared[local_id] = max(shared[local_id], shared[local_id + stride]);
        }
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
        if (local_id < stride) {
            shared[local_id] += shared[local_id + stride];
        }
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

    // ─── Step 3: Weighted sum of V ───
    for (uint d = local_id; d < head_dim; d += threads_per_group) {
        float weighted_sum = 0.0f;
        for (uint k_pos = 0; k_pos <= q_pos; k_pos++) {
            weighted_sum += scores[k_pos] * V[head_offset + k_pos * head_dim + d];
        }
        output[head_offset + q_pos * head_dim + d] = weighted_sum;
    }
}