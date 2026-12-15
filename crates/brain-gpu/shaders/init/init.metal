//! Initialization kernels — GPU-accelerated network construction
//!
//! Replaces CPU-side connectivity building, position generation, distance
//! computation, buffer fills, and utility operations. Uses hash_uint/hash_to_float
//! from structural.metal (must be compiled after structural in combined source).
//!
//! Session U: Move ALL computation to Metal.

#include <metal_stdlib>
using namespace metal;

// ─────────────────────────────────────────────────────────────
// Connectivity Generation
// ─────────────────────────────────────────────────────────────

/// Generate random connectivity: one thread per synapse, hash-based RNG.
/// Each thread produces one (pre, post) pair using deterministic hashing.
kernel void generate_random_connectivity(
    device uint* pre_indices [[buffer(0)]],
    device uint* post_indices [[buffer(1)]],
    constant uint& pre_size [[buffer(2)]],
    constant uint& post_size [[buffer(3)]],
    constant uint& num_synapses [[buffer(4)]],
    constant uint& seed [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint h1 = hash_uint(gid + seed);
    uint h2 = hash_uint(h1 + 0x9E3779B9u);

    pre_indices[gid] = h1 % pre_size;
    post_indices[gid] = h2 % post_size;
}

/// Generate all-to-all connectivity via integer arithmetic.
/// Synapse gid maps to (pre, post) = (gid / post_size, gid % post_size).
kernel void generate_all_to_all(
    device uint* pre_indices [[buffer(0)]],
    device uint* post_indices [[buffer(1)]],
    constant uint& post_size [[buffer(2)]],
    constant uint& num_synapses [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;
    pre_indices[gid] = gid / post_size;
    post_indices[gid] = gid % post_size;
}

/// Generate one-to-one connectivity: pre[i] = i, post[i] = i.
kernel void generate_one_to_one(
    device uint* pre_indices [[buffer(0)]],
    device uint* post_indices [[buffer(1)]],
    constant uint& num_synapses [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;
    pre_indices[gid] = gid;
    post_indices[gid] = gid;
}

/// Generate small-world ring lattice: each neuron connects to k neighbors.
/// Layout: gid = neuron * k + edge_within_neuron.
/// First k/2 edges go forward, next k/2 go backward (bidirectional).
kernel void generate_small_world_ring(
    device uint* pre_indices [[buffer(0)]],
    device uint* post_indices [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& k [[buffer(3)]],
    constant uint& num_synapses [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint neuron = gid / k;
    uint edge = gid % k;
    uint k_half = k / 2;

    if (neuron >= n) return;

    if (edge < k_half) {
        uint offset = edge + 1;
        pre_indices[gid] = neuron;
        post_indices[gid] = (neuron + offset) % n;
    } else {
        uint offset = edge - k_half + 1;
        uint neighbor = (neuron + offset) % n;
        pre_indices[gid] = neighbor;
        post_indices[gid] = neuron;
    }
}

/// Rewire small-world edges: each edge has probability p of being rewired.
kernel void rewire_small_world(
    device uint* post_indices [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant float& p [[buffer(2)]],
    constant uint& num_synapses [[buffer(3)]],
    constant uint& seed [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint h1 = hash_uint(gid + seed);
    float rand_val = hash_to_float(h1);

    if (rand_val < p) {
        uint h2 = hash_uint(h1 + 0x9E3779B9u);
        post_indices[gid] = h2 % n;
    }
}

// ─────────────────────────────────────────────────────────────
// Buffer Fill
// ─────────────────────────────────────────────────────────────

/// Fill f32 buffer with a constant value.
kernel void fill_f32(
    device float* buf [[buffer(0)]],
    constant float& value [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    buf[gid] = value;
}

/// Fill u32 buffer with a constant value.
kernel void fill_u32(
    device uint* buf [[buffer(0)]],
    constant uint& value [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    buf[gid] = value;
}

// ─────────────────────────────────────────────────────────────
// Position & Distance
// ─────────────────────────────────────────────────────────────

/// Generate random 3D positions in [0, 1) for each neuron.
kernel void generate_positions(
    device float* pos_x [[buffer(0)]],
    device float* pos_y [[buffer(1)]],
    device float* pos_z [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& seed [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    uint h1 = hash_uint(gid + seed);
    uint h2 = hash_uint(h1 + 0x9E3779B9u);
    uint h3 = hash_uint(h2 + 0x9E3779B9u);

    pos_x[gid] = hash_to_float(h1);
    pos_y[gid] = hash_to_float(h2);
    pos_z[gid] = hash_to_float(h3);
}

/// Compute Euclidean distance per synapse from pre/post 3D positions.
kernel void compute_distances_init(
    device float* distances [[buffer(0)]],
    device const uint* pre_indices [[buffer(1)]],
    device const uint* post_indices [[buffer(2)]],
    device const float* pre_x [[buffer(3)]],
    device const float* pre_y [[buffer(4)]],
    device const float* pre_z [[buffer(5)]],
    device const float* post_x [[buffer(6)]],
    device const float* post_y [[buffer(7)]],
    device const float* post_z [[buffer(8)]],
    constant uint& num_synapses [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;

    uint pi = pre_indices[gid];
    uint qi = post_indices[gid];
    float dx = pre_x[pi] - post_x[qi];
    float dy = pre_y[pi] - post_y[qi];
    float dz = pre_z[pi] - post_z[qi];
    distances[gid] = sqrt(dx * dx + dy * dy + dz * dz);
}

// ─────────────────────────────────────────────────────────────
// Utility
// ─────────────────────────────────────────────────────────────

/// Zero weights where synapse is inactive.
kernel void zero_pruned_weights_init(
    device float* weights [[buffer(0)]],
    device const uint* active [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    if (active[gid] == 0u) {
        weights[gid] = 0.0f;
    }
}

/// Set Izhikevich parameters for a range of neurons (fast-spiking from start_idx).
kernel void set_neuron_params_range(
    device float* a [[buffer(0)]],
    device float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    device float* d [[buffer(3)]],
    constant float& new_a [[buffer(4)]],
    constant float& new_b [[buffer(5)]],
    constant float& new_c [[buffer(6)]],
    constant float& new_d [[buffer(7)]],
    constant uint& start_idx [[buffer(8)]],
    constant uint& count [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    if (gid >= start_idx) {
        a[gid] = new_a;
        b[gid] = new_b;
        c[gid] = new_c;
        d[gid] = new_d;
    }
}

/// Count nonzero elements in a u32 buffer (atomic accumulation).
kernel void count_nonzero_init(
    device const uint* buf [[buffer(0)]],
    device atomic_uint* result [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    if (buf[gid] != 0u) {
        atomic_fetch_add_explicit(result, 1u, memory_order_relaxed);
    }
}

// Change only the sensory projection. The separate recurrent weights keep a
// strong input pulse from multiplying on every subsequent hop.
kernel void set_input_weight(
    device const uint* active [[buffer(0)]],
    device const uint* pre [[buffer(1)]],
    device const uint* post [[buffer(2)]],
    device float* weights [[buffer(3)]],
    constant uint& capacity [[buffer(4)]],
    constant uint& input_size [[buffer(5)]],
    constant float& weight [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity || active[gid] == 0u) return;
    if (pre[gid] < input_size && post[gid] >= input_size) {
        weights[gid] = weight;
    }
}
