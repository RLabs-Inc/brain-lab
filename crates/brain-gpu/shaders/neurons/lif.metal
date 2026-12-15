// ============================================================================
// Leaky Integrate-and-Fire (LIF) Neuron Model - GPU Kernel
// ============================================================================
// The simplest biologically plausible spiking neuron:
//   tau_m * dv/dt = -(v - v_rest) + R * I
//   if v >= v_thresh: v = v_reset, spike!
//
// Fast and efficient - good for large-scale simulations.
// ============================================================================

#include <metal_stdlib>
using namespace metal;

kernel void lif_tick(
    device float* v [[buffer(0)]],           // Membrane potential (mV)
    device const float* I [[buffer(1)]],     // Input current
    device uint* fired [[buffer(2)]],        // Spike output (0 or 1)
    device const float* tau_m [[buffer(3)]], // Membrane time constant (ms)
    device const float* v_rest [[buffer(4)]],// Resting potential (mV)
    device const float* v_thresh [[buffer(5)]],// Spike threshold (mV)
    device const float* v_reset [[buffer(6)]],// Reset potential (mV)
    device const float* R [[buffer(7)]],     // Membrane resistance (MOhm)
    constant float& dt [[buffer(8)]],        // Time step (ms)
    constant uint& count [[buffer(9)]],      // Number of neurons
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    float vi = v[gid];
    float Ii = I[gid];
    float tau = tau_m[gid];
    float vr = v_rest[gid];
    float vt = v_thresh[gid];
    float vreset = v_reset[gid];
    float Ri = R[gid];

    // Check for spike
    if (vi >= vt) {
        v[gid] = vreset;
        fired[gid] = 1u;
        return;
    }

    // Integrate: tau_m * dv/dt = -(v - v_rest) + R * I
    // Using exponential Euler for stability
    float alpha = dt / tau;
    vi = vi + alpha * (-(vi - vr) + Ri * Ii);

    // Clamp voltage
    vi = clamp(vi, -100.0f, vt + 10.0f);

    v[gid] = vi;
    fired[gid] = 0u;
}

// LIF with refractory period
kernel void lif_tick_refractory(
    device float* v [[buffer(0)]],
    device const float* I [[buffer(1)]],
    device uint* fired [[buffer(2)]],
    device float* refractory [[buffer(3)]],  // Refractory time remaining (ms)
    device const float* tau_m [[buffer(4)]],
    device const float* v_rest [[buffer(5)]],
    device const float* v_thresh [[buffer(6)]],
    device const float* v_reset [[buffer(7)]],
    device const float* R [[buffer(8)]],
    constant float& dt [[buffer(9)]],
    constant float& t_ref [[buffer(10)]],    // Refractory period (ms)
    constant uint& count [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    float vi = v[gid];
    float ref = refractory[gid];

    // In refractory period?
    if (ref > 0.0f) {
        refractory[gid] = ref - dt;
        fired[gid] = 0u;
        return;
    }

    float Ii = I[gid];
    float tau = tau_m[gid];
    float vr = v_rest[gid];
    float vt = v_thresh[gid];
    float vreset = v_reset[gid];
    float Ri = R[gid];

    // Check for spike
    if (vi >= vt) {
        v[gid] = vreset;
        refractory[gid] = t_ref;
        fired[gid] = 1u;
        return;
    }

    // Integrate
    float alpha = dt / tau;
    vi = vi + alpha * (-(vi - vr) + Ri * Ii);
    vi = clamp(vi, -100.0f, vt + 10.0f);

    v[gid] = vi;
    fired[gid] = 0u;
}
