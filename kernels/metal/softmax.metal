#include <metal_stdlib>
using namespace metal;

// ═══════════════════════════════════════════════════════════════
// Softmax: Numerically stable softmax over rows
// Each threadgroup handles one row of length `cols`
// ═══════════════════════════════════════════════════════════════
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

    // ─── PASS 1: Find max value in this row (for numerical stability) ───
    float local_max = -INFINITY;
    for (uint i = local_id; i < cols; i += threads_per_group) {
        float val = input[row * cols + i];
        local_max = max(local_max, val);
    }
    shared_data[local_id] = local_max;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction for max
    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_data[local_id] = max(shared_data[local_id], shared_data[local_id + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float row_max = shared_data[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ─── PASS 2: Compute exp(x - max) and sum ───
    float local_sum = 0.0f;
    for (uint i = local_id; i < cols; i += threads_per_group) {
        float val = exp(input[row * cols + i] - row_max);
        output[row * cols + i] = val;  // store exp temporarily
        local_sum += val;
    }
    shared_data[local_id] = local_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction for sum
    for (uint stride = threads_per_group / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_data[local_id] += shared_data[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float row_sum = shared_data[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ─── PASS 3: Divide by sum to get probabilities ───
    for (uint i = local_id; i < cols; i += threads_per_group) {
        output[row * cols + i] /= row_sum;
    }
}