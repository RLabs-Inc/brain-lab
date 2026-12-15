// ============================================================================
// Brain v2 Synapse Kernels - Inhibition + STP + Delays
// ============================================================================
// Session 36: Seven biological mechanisms that change everything
//
// This file contains:
//   1. synapse_transmit_v2 - Inhibition + STP modulation + synaptic delays
//   2. synapse_transmit_v2_no_delay - Simplified v2 without delays
//   3. update_spike_history - Circular buffer for delayed transmission
//   4. init_spike_history - Zero out spike history buffer
//   5. init_neuron_types - Set neuron types (excitatory/inhibitory)
//   6. compute_delay_from_distance - Distance-based synaptic delays
//
// Paper references:
//   - PMID 41209837: E/I balance at criticality
//   - PMID 33320855: STP-based working memory (τ_f=1500ms, τ_d=200ms)
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// synapse_transmit_v2: THE UPGRADED TRANSMISSION
// ============================================================================
// What's new vs synapse_transmit:
//   1. INHIBITION: neuron_type_buffer determines sign (exc=+1, inh=-1)
//   2. STP: effective_weight = base_weight * facilitation * depression
//   3. DELAYS: reads spike_history[delay] instead of current fired[]
//
// One thread per synapse, atomic scatter-add for concurrent writes
// ============================================================================
kernel void synapse_transmit_v2(
    // Original buffers
    device const uint* pre_indices [[buffer(0)]],       // Which pre-neuron
    device const uint* post_indices [[buffer(1)]],      // Which post-neuron
    device const float* weights [[buffer(2)]],          // Base synaptic weights
    device atomic_float* post_current [[buffer(3)]],    // Target current (atomic!)

    // Brain v2: Inhibition
    device const uint* neuron_type [[buffer(4)]],       // 0=excitatory, 1=inhibitory

    // Brain v2: Short-term plasticity
    device const float* facilitation [[buffer(5)]],     // STP facilitation state (u)
    device const float* depression [[buffer(6)]],       // STP depression state (x)

    // Brain v2: Synaptic delays
    device const uint* spike_history [[buffer(7)]],     // Circular spike buffer
    device const uint* delay_buffer [[buffer(8)]],      // Per-synapse delay (timesteps)
    constant uint& history_length [[buffer(9)]],        // Circular buffer size
    constant uint& current_step [[buffer(10)]],         // Current timestep (for circular index)

    // Standard params
    constant float& gain [[buffer(11)]],                // Global gain modulation
    constant uint& num_synapses [[buffer(12)]],
    constant uint& pre_pop_size [[buffer(13)]],         // For history indexing
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];
    uint delay = delay_buffer[gid];

    // Look up DELAYED spike from history circular buffer
    // spike_history layout: [neuron_0_step_0, neuron_0_step_1, ..., neuron_0_step_N,
    //                        neuron_1_step_0, neuron_1_step_1, ...]
    // Index: neuron_idx * history_length + ((current_step - delay) % history_length)
    uint delayed_step = (current_step - delay + history_length) % history_length;
    uint history_idx = pre_idx * history_length + delayed_step;
    uint did_fire = spike_history[history_idx];

    if (did_fire > 0u) {
        uint post_idx = post_indices[gid];

        // Compute effective weight with STP modulation
        // w_eff = w_base × u (facilitation) × x (depression)
        float w_base = weights[gid];
        float u = facilitation[gid];
        float x = depression[gid];
        float w_eff = w_base * u * x;

        // Apply inhibitory sign based on PRE-synaptic neuron type
        // Excitatory neurons produce positive current
        // Inhibitory neurons produce NEGATIVE current (GABA)
        float sign = (neuron_type[pre_idx] == 1u) ? -1.0f : 1.0f;

        float current = w_eff * gain * sign;

        // Atomic scatter-add for safe concurrent writes
        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// ============================================================================
// synapse_transmit_v2_no_delay: Simplified v2 without delays
// ============================================================================
// For when you want inhibition + STP but don't need delays yet
// Uses current fired[] buffer directly (like original synapse_transmit)
// ============================================================================
kernel void synapse_transmit_v2_no_delay(
    device const uint* pre_fired [[buffer(0)]],         // Pre-synaptic spike flags
    device const uint* pre_indices [[buffer(1)]],       // Which pre-neuron
    device const uint* post_indices [[buffer(2)]],      // Which post-neuron
    device const float* weights [[buffer(3)]],          // Base synaptic weights
    device atomic_float* post_current [[buffer(4)]],    // Target current (atomic!)
    device const uint* neuron_type [[buffer(5)]],       // 0=excitatory, 1=inhibitory
    device const float* facilitation [[buffer(6)]],     // STP facilitation (u)
    device const float* depression [[buffer(7)]],       // STP depression (x)
    constant float& gain [[buffer(8)]],
    constant uint& num_synapses [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pre_idx = pre_indices[gid];

    if (pre_fired[pre_idx] > 0u) {
        uint post_idx = post_indices[gid];

        // STP-modulated effective weight
        float w_eff = weights[gid] * facilitation[gid] * depression[gid];

        // Inhibitory sign from pre-synaptic neuron type
        float sign = (neuron_type[pre_idx] == 1u) ? -1.0f : 1.0f;

        float current = w_eff * gain * sign;
        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// ============================================================================
// update_spike_history: Store current spikes in circular buffer
// ============================================================================
// Called AFTER izhikevich_tick, BEFORE synapse_transmit_v2
// Maintains a circular buffer of spike history for delayed transmission
//
// Layout: spike_history[neuron_idx * history_length + step_idx]
// One thread per neuron
// ============================================================================
kernel void update_spike_history(
    device uint* spike_history [[buffer(0)]],       // Circular spike buffer (read/write)
    device const uint* fired [[buffer(1)]],         // Current spike flags
    constant uint& history_length [[buffer(2)]],    // Buffer size (= max_delay + 1)
    constant uint& current_step [[buffer(3)]],      // Current timestep
    constant uint& num_neurons [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_neurons) return;

    // Write current spike to the appropriate slot in circular buffer
    uint slot = current_step % history_length;
    uint idx = gid * history_length + slot;
    spike_history[idx] = fired[gid];
}

// ============================================================================
// init_spike_history: Zero out the spike history buffer
// ============================================================================
kernel void init_spike_history(
    device uint* spike_history [[buffer(0)]],
    constant uint& total_size [[buffer(1)]],     // num_neurons * history_length
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_size) return;
    spike_history[gid] = 0u;
}

// ============================================================================
// init_neuron_types: Set neuron types (excitatory/inhibitory)
// ============================================================================
// Called once at population construction
// type = 0 for excitatory, 1 for inhibitory
kernel void init_neuron_types(
    device uint* neuron_type [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    constant uint& inhibitory_start [[buffer(2)]],  // Index where inhibitory neurons begin
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    neuron_type[gid] = (gid >= inhibitory_start) ? 1u : 0u;
}

// ============================================================================
// compute_delay_from_distance: Set synaptic delays based on 3D distance
// ============================================================================
// Delay = round(distance * max_delay_ms / dt)
// Minimum delay = 1 timestep (even adjacent neurons have propagation time)
//
// Biological basis: axonal conduction velocity creates distance-dependent
// delays. This enables temporal coding where signals from different parts
// of the network arrive at precisely timed moments.
//
// Paper-informed delays (PMID 41209837):
//   E→E: ~1.5ms baseline, I→E/E→I: ~0.8ms baseline
// ============================================================================
kernel void compute_delay_from_distance(
    device uint* delay_buffer [[buffer(0)]],         // Output: delay per synapse (timesteps)
    device const float* distance [[buffer(1)]],      // 3D distance per synapse
    constant float& max_delay_ms [[buffer(2)]],      // Maximum delay in ms (~10ms)
    constant float& dt [[buffer(3)]],                // Timestep (ms)
    constant uint& min_delay [[buffer(4)]],          // Minimum delay (timesteps, >= 1)
    constant uint& max_delay_steps [[buffer(5)]],    // Maximum delay (timesteps)
    constant uint& num_synapses [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    float dist = distance[gid];
    // Linear mapping: delay_ms = dist * max_delay_ms
    // (max distance in unit cube = sqrt(3) ≈ 1.73, so this gives ~0-10ms range)
    float delay_ms = dist * max_delay_ms;
    uint delay_steps = uint(round(delay_ms / dt));

    // Clamp to valid range
    delay_steps = clamp(delay_steps, min_delay, max_delay_steps);
    delay_buffer[gid] = delay_steps;
}
