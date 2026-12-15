// ============================================================================
// Izhikevich Neuron Model - GPU Kernel
// ============================================================================
// The Izhikevich model captures rich biological dynamics with just 4 parameters:
//   dv/dt = 0.04v² + 5v + 140 - u + I
//   du/dt = a(bv - u)
//   if v >= 30: v = c, u += d (spike!)
//
// Different (a,b,c,d) values create 20+ distinct neuron types.
// ============================================================================

#include <metal_stdlib>
using namespace metal;

kernel void izhikevich_tick(
    device float* v [[buffer(0)]],           // Membrane potential (mV)
    device float* u [[buffer(1)]],           // Recovery variable
    device const float* I [[buffer(2)]],     // Input current
    device uint* fired [[buffer(3)]],        // Spike output (0 or 1)
    device const float* a [[buffer(4)]],     // Time constant of recovery
    device const float* b [[buffer(5)]],     // Sensitivity of recovery to voltage
    device const float* c [[buffer(6)]],     // Post-spike reset voltage
    device const float* d [[buffer(7)]],     // Post-spike recovery boost
    constant float& dt [[buffer(8)]],        // Time step (ms)
    constant uint& count [[buffer(9)]],      // Number of neurons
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

    // Check for spike from previous step
    if (vi >= 30.0f) {
        v[gid] = ci;
        u[gid] = ui + di;
        fired[gid] = 1u;
        return;
    }

    // Integrate dynamics with sub-stepping for stability
    // 4 sub-steps of dt/4 each
    float sub_dt = dt * 0.25f;

    for (int step = 0; step < 4; step++) {
        // dv/dt = 0.04v² + 5v + 140 - u + I
        float dv = (0.04f * vi * vi + 5.0f * vi + 140.0f - ui + Ii) * sub_dt;
        // du/dt = a(bv - u)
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
