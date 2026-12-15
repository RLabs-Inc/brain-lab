// ============================================================================
// Synapse Transmission - GPU Kernel
// ============================================================================
// THE KEY OPERATION: Sparse scatter-add
// One thread per synapse - millions in parallel
//
// When a presynaptic neuron fires:
//   current[post] += weight * gain
//
// Uses atomic_fetch_add for safe concurrent writes
// (multiple synapses can target the same post-neuron)
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// Basic current-based synaptic transmission
kernel void synapse_transmit(
    device const uint* pre_fired [[buffer(0)]],      // Pre-synaptic spike flags
    device const uint* pre_indices [[buffer(1)]],    // Which pre-neuron each synapse from
    device const uint* post_indices [[buffer(2)]],   // Which post-neuron each synapse to
    device const float* weights [[buffer(3)]],       // Synaptic weights
    device atomic_float* post_current [[buffer(4)]], // Target current (atomic add!)
    constant float& gain [[buffer(5)]],              // Gain modulation (neuromodulators)
    constant uint& num_synapses [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];

    // Only transmit if pre-synaptic neuron fired
    if (pre_fired[pre_idx] > 0u) {
        uint post_idx = post_indices[gid];
        float current = weights[gid] * gain;

        // ATOMIC scatter-add - the magic that makes GPU parallelism work
        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// Conductance-based synaptic transmission (more biologically realistic)
kernel void synapse_transmit_conductance(
    device const uint* pre_fired [[buffer(0)]],
    device const uint* pre_indices [[buffer(1)]],
    device const uint* post_indices [[buffer(2)]],
    device const float* weights [[buffer(3)]],       // Conductance (nS)
    device const float* v_post [[buffer(4)]],        // Post-synaptic voltage
    device atomic_float* post_current [[buffer(5)]],
    constant float& e_rev [[buffer(6)]],             // Reversal potential (mV)
    constant float& gain [[buffer(7)]],
    constant uint& num_synapses [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];

    if (pre_fired[pre_idx] > 0u) {
        uint post_idx = post_indices[gid];

        // I = g * (E_rev - V)
        float g = weights[gid] * gain;
        float v = v_post[post_idx];
        float current = g * (e_rev - v);

        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// Reset current buffer to zero (preparation for next step)
kernel void reset_current(
    device float* current [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    current[gid] = 0.0f;
}

// Add uniform current to all neurons (background excitation, sensory input)
kernel void add_uniform_current(
    device float* current [[buffer(0)]],
    constant float& value [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    current[gid] += value;
}

// Sparse current injection (for specific neuron indices)
kernel void inject_sparse_current(
    device float* current [[buffer(0)]],
    device const uint* indices [[buffer(1)]],
    device const float* values [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uint idx = indices[gid];
    current[idx] += values[gid];
}
