#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal_llm/runtime.h"


namespace metal_llm {

// All built-in kernel shader sources
static const char* kVectorAddSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void vector_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* result [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    result[id] = a[id] + b[id];
}
)";

static const char* kGemmSource = R"(
#include <metal_stdlib>
using namespace metal;

constant uint TILE_SIZE = 16;

kernel void gemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float As[TILE_SIZE][TILE_SIZE];
    threadgroup float Bs[TILE_SIZE][TILE_SIZE];

    uint row = tgid.y * TILE_SIZE + tid.y;
    uint col = tgid.x * TILE_SIZE + tid.x;

    float sum = 0.0f;
    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (uint t = 0; t < numTiles; t++) {
        uint aCol = t * TILE_SIZE + tid.x;
        if (row < M && aCol < K) As[tid.y][tid.x] = A[row * K + aCol];
        else As[tid.y][tid.x] = 0.0f;

        uint bRow = t * TILE_SIZE + tid.y;
        if (bRow < K && col < N) Bs[tid.y][tid.x] = B[bRow * N + col];
        else Bs[tid.y][tid.x] = 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE_SIZE; i++) {
            sum += As[tid.y][i] * Bs[i][tid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
)";

static const char* kRMSNormSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void rmsnorm(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& hidden_dim [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;
    threadgroup float shared_sum[256];

    float partial_sum = 0.0f;
    for (uint i = local_id; i < hidden_dim; i += threads_per_group) {
        float val = input[row * hidden_dim + i];
        partial_sum += val * val;
    }
    shared_sum[local_id] = partial_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) shared_sum[local_id] += shared_sum[local_id + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float rms = sqrt(shared_sum[0] / float(hidden_dim) + epsilon);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i < hidden_dim; i += threads_per_group) {
        float val = input[row * hidden_dim + i];
        output[row * hidden_dim + i] = (val / rms) * weight[i];
    }
}
)";

static const char* kSiLUSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void silu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float x = input[id];
    output[id] = x / (1.0f + exp(-x));
}
kernel void silu_multiply(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    float x = gate[id];
    output[id] = (x / (1.0f + exp(-x))) * up[id];
}
)";

static const char* kSoftmaxSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void softmax(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;
    threadgroup float shared_data[256];

    float local_max = -INFINITY;
    for (uint i = local_id; i < cols; i += threads_per_group) {
        local_max = max(local_max, input[row * cols + i]);
    }
    shared_data[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride)
            shared_data[local_id] = max(shared_data[local_id], shared_data[local_id + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = shared_data[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = local_id; i < cols; i += threads_per_group) {
        float val = exp(input[row * cols + i] - row_max);
        output[row * cols + i] = val;
        local_sum += val;
    }
    shared_data[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) shared_data[local_id] += shared_data[local_id + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_sum = shared_data[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = local_id; i < cols; i += threads_per_group) {
        output[row * cols + i] /= row_sum;
    }
}
)";

static const char* kAttentionSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void attention_multi_head(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint head = tgid.z;
    uint q_pos = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;
    uint head_offset = head * seq_len * head_dim;

    threadgroup float scores[4096];
    threadgroup float shared[256];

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

    float local_max = -INFINITY;
    for (uint i = local_id; i <= q_pos; i += threads_per_group)
        local_max = max(local_max, scores[i]);
    shared[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) shared[local_id] = max(shared[local_id], shared[local_id + stride]);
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
        if (local_id < stride) shared[local_id] += shared[local_id + stride];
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
            weighted_sum += scores[k_pos] * V[head_offset + k_pos * head_dim + d];
        output[head_offset + q_pos * head_dim + d] = weighted_sum;
    }
}
)";

void Runtime::registerBuiltinKernels() {
    m_dispatcher.registerKernel("vector_add", kVectorAddSource);
    m_dispatcher.registerKernel("gemm_tiled", kGemmSource);
    m_dispatcher.registerKernel("rmsnorm", kRMSNormSource);
    m_dispatcher.registerKernels({"silu", "silu_multiply"}, kSiLUSource);
    m_dispatcher.registerKernel("softmax", kSoftmaxSource);
    m_dispatcher.registerKernel("attention_multi_head", kAttentionSource);
}

} // namespace metal_llm