// ============================================================================
// Short-Term Synaptic Plasticity (STP) - GPU Kernels
// ============================================================================
// Session 36: Brain v2 - Biological mechanism #2
//
// Implements the Tsodyks-Markram model of STP:
//   - FACILITATION: Recent spikes increase release probability (τ_f = 1500ms)
//   - DEPRESSION:   Recent spikes deplete vesicle resources (τ_d = 200ms)
//   - Effective weight = base_weight × facilitation × depression
//
// Paper reference: PMID 33320855 (PLoS Comp Bio 2020)
//   "Exact Neural Mass Model for Synaptic-Based Working Memory"
//   Key insight: τ_f >> τ_d enables ~1 second working memory from
//   synaptic dynamics alone, without persistent firing.
//
// For disambiguation:
//   - Frequent "th→e" transitions: depression accumulates → weaker
//   - Rare "th→a" transitions: facilitation recovers → stronger
//   - This AUTOMATICALLY amplifies surprising context transitions
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// STP parameters struct for cache efficiency
struct StpParams {
    float tau_f;          // Facilitation time constant (ms) - paper: 1500ms
    float tau_d;          // Depression time constant (ms) - paper: 200ms
    float U_base;         // Baseline utilization probability - paper: 0.2
    float dt;             // Timestep (ms) - typically 1.0
};

// ============================================================================
// stp_update: Update facilitation and depression for each synapse
// ============================================================================
// Called AFTER each cascade wave (after synapse_transmit, before next tick)
// One thread per synapse
//
// Between spikes: exponential recovery
//   facilitation → U_base (decays back to baseline, slow: τ_f = 1500ms)
//   depression → 1.0 (recovers available resources, fast: τ_d = 200ms)
//
// On pre-synaptic spike:
//   facilitation jumps UP:   u → u + U_base * (1 - u)
//   depression jumps DOWN:   x → x - u * x  (resources consumed)
// ============================================================================
kernel void stp_update(
    device float* facilitation [[buffer(0)]],    // Per-synapse facilitation state (u)
    device float* depression [[buffer(1)]],      // Per-synapse depression state (x)
    device const uint* pre_fired [[buffer(2)]],  // Pre-synaptic spike flags
    device const uint* pre_indices [[buffer(3)]],// Which pre-neuron each synapse from
    constant float& tau_f [[buffer(4)]],         // Facilitation time constant (1500ms)
    constant float& tau_d [[buffer(5)]],         // Depression time constant (200ms)
    constant float& U_base [[buffer(6)]],        // Baseline utilization (0.2)
    constant float& dt [[buffer(7)]],            // Timestep (1.0ms)
    constant uint& num_synapses [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    float u = facilitation[gid];  // Current facilitation (utilization probability)
    float x = depression[gid];    // Current depression (available resources)

    // Pre-compute exponential decays (compiler should optimize these for uniform params)
    // Using exact exponential decay for numerical stability
    float decay_f = exp(-dt / tau_f);  // ~0.9993 for dt=1ms, τ_f=1500ms
    float decay_d = exp(-dt / tau_d);  // ~0.9950 for dt=1ms, τ_d=200ms

    // Step 1: Continuous recovery (between spikes)
    // Facilitation decays toward U_base: u(t+dt) = U_base + (u(t) - U_base) * exp(-dt/τ_f)
    u = U_base + (u - U_base) * decay_f;
    // Depression recovers toward 1.0: x(t+dt) = 1.0 - (1.0 - x(t)) * exp(-dt/τ_d)
    x = 1.0f - (1.0f - x) * decay_d;

    // Step 2: Spike-triggered update
    uint pre_idx = pre_indices[gid];
    if (pre_fired[pre_idx] > 0u) {
        // Facilitation JUMPS up (release probability increases)
        u = u + U_base * (1.0f - u);

        // Depression JUMPS down (resources consumed)
        // Note: use the UPDATED u for depression (Markram convention)
        x = x * (1.0f - u);
    }

    // Clamp to valid range
    facilitation[gid] = clamp(u, 0.0f, 1.0f);
    depression[gid] = clamp(x, 0.0f, 1.0f);
}

// ============================================================================
// stp_init: Initialize STP buffers to resting state
// ============================================================================
// Call this once at startup or after reset
// Facilitation starts at U_base, depression starts at 1.0 (full resources)
kernel void stp_init(
    device float* facilitation [[buffer(0)]],
    device float* depression [[buffer(1)]],
    constant float& U_base [[buffer(2)]],
    constant uint& num_synapses [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    facilitation[gid] = U_base;  // Resting utilization probability
    depression[gid] = 1.0f;     // Full vesicle resources available
}
