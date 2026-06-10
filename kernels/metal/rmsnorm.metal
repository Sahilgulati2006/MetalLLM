#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// RMSNorm: Normalizes a row of hidden_dim elements
// Each threadgroup handles one row
// ═══════════════════════════════════════════════════════════════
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
    // Each threadgroup processes one row
    uint row = tgid.y;
    uint local_id = tid.x;
    uint threads_per_group = 256;

    // Shared memory for parallel reduction
    threadgroup float shared_sum[256];

    // Step 1: Each thread computes partial sum of squares
    float partial_sum = 0.0f;
    for (uint i = local_id; i < hidden_dim; i += threads_per_group) {
        float val = input[row * hidden_dim + i];
        partial_sum += val * val;
    }
    shared_sum[local_id] = partial_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Parallel reduction to compute total sum
    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_sum[local_id] += shared_sum[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: Compute RMS (only thread 0 has the final sum)
    float rms = sqrt(shared_sum[0] / float(hidden_dim) + epsilon);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Normalize and scale
    for (uint i = local_id; i < hidden_dim; i += threads_per_group) {
        float val = input[row * hidden_dim + i];
        output[row * hidden_dim + i] = (val / rms) * weight[i];
    }
}