// ============================================================================
// Izhikevich v2: WITH OSCILLATORY DYNAMICS
// ============================================================================
// Session 36: Brain v2 - Biological mechanism #5
//
// What's new vs izhikevich_tick:
//   1. BURST-LIKE theta oscillation (NOT sinusoidal! - PMID 30188889)
//      - Sharp ON pulses at ~7Hz create encoding/retrieval phases
//   2. NESTED gamma oscillation (~40Hz within theta)
//      - Each gamma cycle = one WM "slot" (PMID 22737207)
//   3. Phase-dependent modulation:
//      - Theta ON phase: boost input gain (encoding)
//      - Theta OFF phase: boost recurrent gain (retrieval)
//      - Gamma provides temporal binding within theta
//
// Burst-like approach: The paper (PMID 30188889) found that smooth
// sinusoids are LESS effective than burst-like inputs for driving
// state changes. We use duty-cycle-based pulses instead of sin().
//
// Per-neuron params (a,b,c,d) for mixed excitatory/inhibitory populations.
// ============================================================================

#include <metal_stdlib>
using namespace metal;

kernel void izhikevich_tick_v2(
    device float* v [[buffer(0)]],               // Membrane potential (per-neuron)
    device float* u [[buffer(1)]],               // Recovery variable (per-neuron)
    device const float* I [[buffer(2)]],         // Input current (per-neuron)
    device uint* fired [[buffer(3)]],            // Spike output (per-neuron)
    device const float* a [[buffer(4)]],         // Izhikevich a (per-neuron)
    device const float* b [[buffer(5)]],         // Izhikevich b (per-neuron)
    device const float* c [[buffer(6)]],         // Reset potential (per-neuron)
    device const float* d [[buffer(7)]],         // Recovery boost (per-neuron)
    constant float& dt [[buffer(8)]],            // Time step
    constant uint& count [[buffer(9)]],          // Number of neurons

    // Brain v2: Oscillatory parameters (global)
    constant uint& timestep [[buffer(10)]],      // Global timestep counter
    constant float& theta_freq [[buffer(11)]],   // Theta frequency (Hz, ~7)
    constant float& gamma_freq [[buffer(12)]],   // Gamma frequency (Hz, ~40)
    constant float& theta_amp [[buffer(13)]],    // Theta amplitude (current units)
    constant float& gamma_amp [[buffer(14)]],    // Gamma amplitude (current units)
    constant float& theta_duty [[buffer(15)]],   // Theta duty cycle (0-1, ~0.15)
    constant float& gamma_duty [[buffer(16)]],   // Gamma duty cycle (0-1, ~0.2)
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    float vi = v[gid];
    float ui = u[gid];
    float Ii = I[gid];
    float ai = a[gid];
    float bi = b[gid];
    float ci = c[gid];
    float di = d[gid];

    // Check for spike from previous step (2-step firing, consistent with v1)
    if (vi >= 30.0f) {
        v[gid] = ci;
        u[gid] = ui + di;
        fired[gid] = 1u;
        return;
    }

    // =============================================
    // Compute oscillatory current (burst-like)
    // =============================================
    float time_ms = float(timestep) * dt;

    // Theta phase: burst-like at ~7Hz
    // Period = 1000/7 ≈ 143ms
    float theta_period = 1000.0f / theta_freq;
    float theta_phase = fmod(time_ms, theta_period) / theta_period;
    float theta_on = (theta_phase < theta_duty) ? 1.0f : 0.0f;

    // Gamma phase: burst-like at ~40Hz, NESTED within theta
    // Period = 1000/40 = 25ms
    float gamma_period = 1000.0f / gamma_freq;
    float gamma_phase = fmod(time_ms, gamma_period) / gamma_period;
    float gamma_on = (gamma_phase < gamma_duty) ? 1.0f : 0.0f;

    // Combined oscillatory current:
    // Theta provides the slow envelope
    // Gamma provides fast temporal structure within theta bursts
    float I_osc = theta_amp * theta_on + gamma_amp * gamma_on * theta_on;

    // Add oscillatory current to input
    Ii += I_osc;

    // =============================================
    // Standard Izhikevich integration (4 sub-steps)
    // =============================================
    float sub_dt = dt * 0.25f;

    for (int step = 0; step < 4; step++) {
        float dv = (0.04f * vi * vi + 5.0f * vi + 140.0f - ui + Ii) * sub_dt;
        float du = ai * (bi * vi - ui) * sub_dt;

        vi += dv;
        ui += du;

        // Clamp voltage to prevent numerical explosion
        vi = clamp(vi, -100.0f, 40.0f);
    }

    v[gid] = vi;
    u[gid] = ui;
    fired[gid] = 0u;
}
