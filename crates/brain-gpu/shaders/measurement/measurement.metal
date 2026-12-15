// ============================================================================
// Measurement - GPU Kernels for Honest Differential Scoring
// ============================================================================
// Session 23+: Anticipation measurement entirely on GPU
//
// C_diff = avg(traces[correct_char_neurons]) - avg(traces[ALL_other_char_neurons])
// D_diff = avg(traces[expected_char]) - avg(traces[alternative_char])
//
// Measured during SEPARATE test phase (no reward applied)
// Traces zeroed before test phase begins
//
// Cross-validation: GPU shader computes differential, Rust CPU computes same
// metric independently. Both must agree in sign (--verify mode).
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// Step 1: Find max trace value (for normalization) using parallel reduction
kernel void find_max_trace(
    device const float* traces [[buffer(0)]],
    device atomic_uint* max_fixed [[buffer(1)]],  // Max as fixed-point (×1000000)
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    float t = traces[gid];
    // Convert to fixed-point for atomic max
    uint t_fixed = uint(min(t, 1000.0f) * 1000000.0f);

    // Atomic max using compare-and-swap
    uint expected = atomic_load_explicit(max_fixed, memory_order_relaxed);
    while (t_fixed > expected) {
        if (atomic_compare_exchange_weak_explicit(max_fixed, &expected, t_fixed,
            memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// Step 2: Compute sum for target indices (normalized by max)
kernel void sum_target_traces(
    device const float* traces [[buffer(0)]],
    device const uint* target_indices [[buffer(1)]],  // Which indices are targets
    device atomic_uint* sum_fixed [[buffer(2)]],      // Sum as fixed-point
    device atomic_uint* count_out [[buffer(3)]],      // Count of targets
    constant uint& max_fixed [[buffer(4)]],           // Max value for normalization
    constant uint& num_targets [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_targets) return;

    uint idx = target_indices[gid];
    float t = traces[idx];

    // Normalize by max
    float max_val = float(max_fixed) / 1000000.0f;
    float normalized = (max_val > 0.0001f) ? min(t / max_val, 1.0f) : 0.0f;

    // Add to sum
    uint t_fixed = uint(normalized * 1000000.0f);
    atomic_fetch_add_explicit(sum_fixed, t_fixed, memory_order_relaxed);
    atomic_fetch_add_explicit(count_out, 1u, memory_order_relaxed);
}

// Step 3: Compute sum for NON-target indices (everything else)
kernel void sum_other_traces(
    device const float* traces [[buffer(0)]],
    device const uint* is_target [[buffer(1)]],       // Bitmap: 1 if target, 0 otherwise
    device atomic_uint* sum_fixed [[buffer(2)]],
    device atomic_uint* count_out [[buffer(3)]],
    constant uint& max_fixed [[buffer(4)]],
    constant uint& total_count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_count) return;

    // Skip if this is a target neuron
    if (is_target[gid] != 0u) return;

    float t = traces[gid];

    // Normalize by max
    float max_val = float(max_fixed) / 1000000.0f;
    float normalized = (max_val > 0.0001f) ? min(t / max_val, 1.0f) : 0.0f;

    uint t_fixed = uint(normalized * 1000000.0f);
    atomic_fetch_add_explicit(sum_fixed, t_fixed, memory_order_relaxed);
    atomic_fetch_add_explicit(count_out, 1u, memory_order_relaxed);
}

// Step 4: Compute anticipation score (single thread)
kernel void compute_anticipation_score(
    device const uint* target_sum [[buffer(0)]],
    device const uint* target_count [[buffer(1)]],
    device const uint* other_sum [[buffer(2)]],
    device const uint* other_count [[buffer(3)]],
    device float* result [[buffer(4)]],  // Output: anticipation score
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;

    float t_sum = float(target_sum[0]) / 1000000.0f;
    float o_sum = float(other_sum[0]) / 1000000.0f;
    uint t_n = target_count[0];
    uint o_n = other_count[0];

    float t_avg = (t_n > 0u) ? (t_sum / float(t_n)) : 0.0f;
    float o_avg = (o_n > 0u) ? (o_sum / float(o_n)) : 0.0f;

    result[0] = t_avg - o_avg;
}

// Combined: Compute differential between correct and incorrect patterns
// This is the main metric used in context-dependent prediction
kernel void compute_differential_score(
    device const float* traces [[buffer(0)]],
    device const uint* correct_indices [[buffer(1)]],
    device const uint* incorrect_indices [[buffer(2)]],
    device float* result [[buffer(3)]],               // Output: differential score
    constant uint& num_correct [[buffer(4)]],
    constant uint& num_incorrect [[buffer(5)]],
    constant uint& total_neurons [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // This kernel uses threadgroup reduction for efficiency
    // Each threadgroup handles a portion of the reduction

    // Shared memory for local reduction
    threadgroup float correct_sum_local[256];
    threadgroup float incorrect_sum_local[256];
    threadgroup float max_local[256];

    correct_sum_local[tid] = 0.0f;
    incorrect_sum_local[tid] = 0.0f;
    max_local[tid] = 0.0001f;

    // First pass: find max for normalization (single threadgroup, stride = 256 threads)
    for (uint i = gid; i < total_neurons; i += 256) {
        float t = traces[i];
        if (t > max_local[tid]) {
            max_local[tid] = t;
        }
    }

    // Reduce max within threadgroup
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && tid + s < 256) {
            if (max_local[tid + s] > max_local[tid]) {
                max_local[tid] = max_local[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float max_val = max_local[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Second pass: compute sums for correct indices
    for (uint i = tid; i < num_correct; i += 256) {
        uint idx = correct_indices[i];
        float t = traces[idx];
        float normalized = (max_val > 0.0001f) ? min(t / max_val, 1.0f) : 0.0f;
        correct_sum_local[tid] += normalized;
    }

    // Compute sums for incorrect indices
    for (uint i = tid; i < num_incorrect; i += 256) {
        uint idx = incorrect_indices[i];
        float t = traces[idx];
        float normalized = (max_val > 0.0001f) ? min(t / max_val, 1.0f) : 0.0f;
        incorrect_sum_local[tid] += normalized;
    }

    // Reduce sums within threadgroup
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && tid + s < 256) {
            correct_sum_local[tid] += correct_sum_local[tid + s];
            incorrect_sum_local[tid] += incorrect_sum_local[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Thread 0 of threadgroup 0 writes result
    if (tid == 0 && tgid == 0) {
        float correct_avg = (num_correct > 0u) ? (correct_sum_local[0] / float(num_correct)) : 0.0f;
        float incorrect_avg = (num_incorrect > 0u) ? (incorrect_sum_local[0] / float(num_incorrect)) : 0.0f;
        // Differential = (correct anticipation) - (incorrect anticipation)
        // Positive = correctly predicting
        result[0] = correct_avg - incorrect_avg;
    }
}

// Multi-chemical reward kernel (from brain-rust stdp.metal)
// Four neuromodulators shape plasticity differently
// Session F: ne_multiplier and serotonin_multiplier are now parameterized
kernel void apply_multi_chemical_reward(
    device float* weights [[buffer(0)]],
    device float* eligibility [[buffer(1)]],
    constant float& dopamine [[buffer(2)]],       // Reward signal (-1 to +1)
    constant float& norepinephrine [[buffer(3)]], // Novelty boost (0 to 1)
    constant float& acetylcholine [[buffer(4)]],  // Learning gate (0 to 1)
    constant float& serotonin [[buffer(5)]],      // Satisfaction (0 to 1)
    constant float& w_min [[buffer(6)]],
    constant float& w_max [[buffer(7)]],
    constant float& elig_decay [[buffer(8)]],
    constant uint& num_synapses [[buffer(9)]],
    constant float& ne_multiplier [[buffer(10)]],        // NE amplification (default: 2.0)
    constant float& serotonin_multiplier [[buffer(11)]], // 5HT dampening (default: 0.7)
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    // Acetylcholine: gates whether learning happens at all
    float learning_gate = acetylcholine;

    // Dopamine: provides reward direction
    float reward_signal = dopamine;

    // Norepinephrine: amplifies learning for novel/surprising events
    float salience_boost = 1.0f + norepinephrine * ne_multiplier;

    // Serotonin: dampens learning when satisfied
    float satisfaction_dampen = 1.0f - serotonin * serotonin_multiplier;

    // Combined modulation
    float modulation = learning_gate * reward_signal * salience_boost * satisfaction_dampen;

    // Apply to weights via eligibility
    float dw = eligibility[gid] * modulation;
    float new_weight = weights[gid] + dw;

    // Clamp to bounds
    weights[gid] = clamp(new_weight, w_min, w_max);

    // Decay eligibility after application
    eligibility[gid] *= elig_decay;
}
