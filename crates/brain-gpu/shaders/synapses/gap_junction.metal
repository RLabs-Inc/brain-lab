// ============================================================================
// Gap Junction Kernels - Electrical Synapses with Plasticity
// ============================================================================
// Session 36: Brain v2 - Biological mechanism #6
//
// Gap junctions are direct electrical connections between neurons.
// Unlike chemical synapses: bidirectional, fast, voltage-based.
//
// CRITICAL BIOLOGY INSIGHT (PMID 10662841, J Neuroscience 2000):
//   Gap junctions primarily connect INHIBITORY interneurons (PV+),
//   NOT excitatory neurons. This creates synchronized inhibitory
//   ensembles that sharpen competition between predictions.
//
// PLASTICITY (PMID 29529034, PLoS Comp Bio 2018):
//   Gap junction conductance is NOT fixed — it adapts:
//   - gLTP (potentiation): spike-triggered, increases coupling
//   - gLTD (depression): burst-triggered, decreases coupling
//   This balance keeps the network at the edge of synchrony.
//
// For disambiguation:
//   Synchronized inhibitory clusters create sharp winner-take-all
//   dynamics. When context says "the", the inhibitory ensemble
//   suppresses 'a' prediction and amplifies 'e' prediction.
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// gap_junction_transmit: Bidirectional electrical coupling
// ============================================================================
// I_gj(i) = Σ g_gj(i,j) * (V_j - V_i)  for all connected neuron j
//
// One thread per gap junction (each junction connects two neurons)
// Current flows in BOTH directions (bidirectional)
// ============================================================================
kernel void gap_junction_transmit(
    device const float* voltage [[buffer(0)]],          // Membrane voltage of all neurons
    device atomic_float* current [[buffer(1)]],         // Output current (atomic add!)
    device const uint* neuron_a_indices [[buffer(2)]],  // First neuron in pair
    device const uint* neuron_b_indices [[buffer(3)]],  // Second neuron in pair
    device const float* conductance [[buffer(4)]],      // Gap junction strength
    constant uint& num_junctions [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_junctions) return;

    uint idx_a = neuron_a_indices[gid];
    uint idx_b = neuron_b_indices[gid];
    float g = conductance[gid];

    float v_a = voltage[idx_a];
    float v_b = voltage[idx_b];

    // Current flows from higher to lower voltage (Ohm's law)
    float I_ab = g * (v_b - v_a);  // Current into neuron A
    float I_ba = g * (v_a - v_b);  // Current into neuron B (= -I_ab)

    // Atomic add: both neurons receive current simultaneously
    atomic_fetch_add_explicit(&current[idx_a], I_ab, memory_order_relaxed);
    atomic_fetch_add_explicit(&current[idx_b], I_ba, memory_order_relaxed);
}

// ============================================================================
// gap_junction_plasticity: Activity-dependent gap junction tuning
// ============================================================================
// From PMID 29529034 (PLoS Comp Bio 2018):
//   - gLTP: Single spikes INCREASE coupling (α_LTP = 2.9 pA equivalent)
//     When one neuron spikes, strengthen the junction
//   - gLTD: Bursts (synchronized activity) DECREASE coupling
//     (α_LTD = 15.69 nS·ms⁻¹ equivalent)
//     This prevents excessive synchronization
//
// The balance keeps the network at a critical point:
//   Too much coupling → hypersynchrony → all neurons fire together → useless
//   Too little coupling → no synchronization → no coherent ensembles
//   Just right → synchronized inhibitory clusters that sharpen competition
// ============================================================================
kernel void gap_junction_plasticity(
    device float* conductance [[buffer(0)]],            // Gap junction strength (read/write)
    device const uint* fired [[buffer(1)]],             // Spike flags for all neurons
    device const float* trace [[buffer(2)]],            // Activity traces for burst detection
    device const uint* neuron_a_indices [[buffer(3)]],  // First neuron in pair
    device const uint* neuron_b_indices [[buffer(4)]],  // Second neuron in pair
    constant float& ltp_rate [[buffer(5)]],             // Potentiation rate (~0.001)
    constant float& ltd_rate [[buffer(6)]],             // Depression rate (~0.005)
    constant float& burst_threshold [[buffer(7)]],      // Trace level indicating burst (~0.5)
    constant float& g_min [[buffer(8)]],                // Minimum conductance (~0.001)
    constant float& g_max [[buffer(9)]],                // Maximum conductance (~0.2)
    constant uint& num_junctions [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_junctions) return;

    uint idx_a = neuron_a_indices[gid];
    uint idx_b = neuron_b_indices[gid];
    float g = conductance[gid];

    float dg = 0.0f;

    // gLTP: Spike-triggered potentiation
    // If either neuron spikes, strengthen the junction
    bool a_spiked = fired[idx_a] > 0u;
    bool b_spiked = fired[idx_b] > 0u;

    if (a_spiked || b_spiked) {
        dg += ltp_rate;
    }

    // gLTD: Burst-triggered depression
    // If BOTH neurons are in a burst (high trace), weaken the junction
    // This prevents runaway synchronization
    float trace_a = trace[idx_a];
    float trace_b = trace[idx_b];

    if (trace_a > burst_threshold && trace_b > burst_threshold) {
        // Both neurons bursting → too synchronized → depress
        float burst_intensity = min(trace_a, trace_b) - burst_threshold;
        dg -= ltd_rate * burst_intensity;
    }

    // Apply and clamp
    g = clamp(g + dg, g_min, g_max);
    conductance[gid] = g;
}

// ============================================================================
// gap_junction_init: Initialize gap junctions between inhibitory neurons
// ============================================================================
// Creates sparse gap junction connections between nearby inhibitory neurons
// Only called at network construction time (not during cascade)
kernel void gap_junction_init(
    device float* conductance [[buffer(0)]],
    constant float& initial_g [[buffer(1)]],        // Initial conductance (~0.05)
    constant uint& num_junctions [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_junctions) return;
    conductance[gid] = initial_g;
}
