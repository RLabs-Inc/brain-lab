// ============================================================================
// Spike-Timing Dependent Plasticity (STDP) - GPU Kernels
// ============================================================================
// STDP: Synapses strengthen when pre fires before post (LTP)
//       Synapses weaken when post fires before pre (LTD)
//
// Reward-STDP: Three-factor learning - STDP changes are gated by reward signal
//              Eligibility traces bridge the temporal gap between action and reward
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// Update spike traces (exponential decay + spike)
kernel void update_traces(
    device float* trace [[buffer(0)]],       // Trace values (per neuron)
    device const uint* fired [[buffer(1)]],  // Spike flags
    constant float& decay [[buffer(2)]],     // Trace decay rate
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    float t = trace[gid];

    // Decay trace
    t *= decay;

    // Boost trace if neuron fired
    if (fired[gid] > 0u) {
        t += 1.0f;
    }

    trace[gid] = t;
}

// Classic STDP weight update
kernel void stdp_update(
    device float* weights [[buffer(0)]],
    device const float* pre_trace [[buffer(1)]],
    device const float* post_trace [[buffer(2)]],
    device const uint* pre_fired [[buffer(3)]],
    device const uint* post_fired [[buffer(4)]],
    device const uint* pre_indices [[buffer(5)]],
    device const uint* post_indices [[buffer(6)]],
    constant float& a_plus [[buffer(7)]],    // LTP amplitude
    constant float& a_minus [[buffer(8)]],   // LTD amplitude
    constant float& w_min [[buffer(9)]],     // Minimum weight
    constant float& w_max [[buffer(10)]],    // Maximum weight
    constant uint& num_synapses [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];
    uint post_idx = post_indices[gid];

    float w = weights[gid];
    float dw = 0.0f;

    // LTP: Post fires, pre was recently active (pre_trace > 0)
    if (post_fired[post_idx] > 0u) {
        dw += a_plus * pre_trace[pre_idx];
    }

    // LTD: Pre fires, post was recently active (post_trace > 0)
    if (pre_fired[pre_idx] > 0u) {
        dw -= a_minus * post_trace[post_idx];
    }

    // Apply weight change with bounds
    w = clamp(w + dw, w_min, w_max);
    weights[gid] = w;
}

// Update eligibility traces for reward-modulated STDP
kernel void update_eligibility(
    device float* eligibility [[buffer(0)]],
    device const float* pre_trace [[buffer(1)]],
    device const float* post_trace [[buffer(2)]],
    device const uint* pre_fired [[buffer(3)]],
    device const uint* post_fired [[buffer(4)]],
    device const uint* pre_indices [[buffer(5)]],
    device const uint* post_indices [[buffer(6)]],
    constant float& decay [[buffer(7)]],     // Eligibility decay
    constant float& a_plus [[buffer(8)]],
    constant float& a_minus [[buffer(9)]],
    constant uint& num_synapses [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];
    uint post_idx = post_indices[gid];

    float elig = eligibility[gid];

    // Decay eligibility
    elig *= decay;

    // STDP-like update to eligibility (not weights directly)
    if (post_fired[post_idx] > 0u) {
        elig += a_plus * pre_trace[pre_idx];
    }
    if (pre_fired[pre_idx] > 0u) {
        elig -= a_minus * post_trace[post_idx];
    }

    eligibility[gid] = elig;
}

// Apply reward signal to convert eligibility to weight changes
kernel void apply_reward(
    device float* weights [[buffer(0)]],
    device float* eligibility [[buffer(1)]],
    constant float& reward [[buffer(2)]],
    constant float& w_min [[buffer(3)]],
    constant float& w_max [[buffer(4)]],
    constant float& learning_rate [[buffer(5)]],
    constant uint& num_synapses [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    float w = weights[gid];
    float elig = eligibility[gid];

    // Weight change = reward * eligibility * learning_rate
    float dw = reward * elig * learning_rate;

    // Apply with bounds
    w = clamp(w + dw, w_min, w_max);
    weights[gid] = w;
}

// Combined reward-modulated STDP update (more efficient single pass)
kernel void reward_stdp_update(
    device float* weights [[buffer(0)]],
    device float* eligibility [[buffer(1)]],
    device const float* pre_trace [[buffer(2)]],
    device const float* post_trace [[buffer(3)]],
    device const uint* pre_fired [[buffer(4)]],
    device const uint* post_fired [[buffer(5)]],
    device const uint* pre_indices [[buffer(6)]],
    device const uint* post_indices [[buffer(7)]],
    constant float& reward [[buffer(8)]],
    constant float& elig_decay [[buffer(9)]],
    constant float& a_plus [[buffer(10)]],
    constant float& a_minus [[buffer(11)]],
    constant float& w_min [[buffer(12)]],
    constant float& w_max [[buffer(13)]],
    constant float& learning_rate [[buffer(14)]],
    constant uint& num_synapses [[buffer(15)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];
    uint post_idx = post_indices[gid];

    float w = weights[gid];
    float elig = eligibility[gid];

    // 1. Decay eligibility
    elig *= elig_decay;

    // 2. Update eligibility based on STDP
    if (post_fired[post_idx] > 0u) {
        elig += a_plus * pre_trace[pre_idx];
    }
    if (pre_fired[pre_idx] > 0u) {
        elig -= a_minus * post_trace[post_idx];
    }

    // 3. Apply reward to weights
    float dw = reward * elig * learning_rate;
    w = clamp(w + dw, w_min, w_max);

    // 4. Store results
    weights[gid] = w;
    eligibility[gid] = elig;
}
