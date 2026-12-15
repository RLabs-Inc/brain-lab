// ============================================================================
// Structural Plasticity - GPU Kernels
// ============================================================================
// Cambridge insight: Distance = cost, not prohibition
//
// Pruning: Remove weak synapses (weight-based + distance-based threshold)
// Growth: Add synapses between co-active neurons (probabilistic by distance)
//
// All operations happen on GPU to avoid CPU bottleneck
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// PRUNING KERNEL
// ============================================================================
// One thread per synapse slot
// Marks synapses for pruning based on:
//   1. Weight below threshold
//   2. Distance-adjusted threshold (long connections need stronger weights)
//   3. Density constraints (don't prune below minimum)

kernel void prune_synapses(
    device uint* active [[buffer(0)]],           // Active flags (read/write)
    device const float* weights [[buffer(1)]],   // Synapse weights
    device const float* distances [[buffer(2)]], // Synapse distances
    device atomic_uint* prune_count [[buffer(3)]], // Atomic counter for pruned
    constant float& base_threshold [[buffer(4)]],   // Base prune threshold
    constant float& distance_bias [[buffer(5)]],    // How much distance increases threshold
    constant uint& capacity [[buffer(6)]],          // Total synapse capacity
    constant uint& max_prune [[buffer(7)]],         // Max synapses to prune (density constraint)
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;
    if (active[gid] == 0u) return;  // Already inactive

    // Check if we've hit the prune limit
    uint current_pruned = atomic_load_explicit(prune_count, memory_order_relaxed);
    if (current_pruned >= max_prune) return;

    float weight = weights[gid];
    float dist = distances[gid];

    // Distance-adjusted threshold: long connections need stronger weights
    float threshold = base_threshold * (1.0f + distance_bias * dist);

    if (weight < threshold) {
        // Try to claim a prune slot
        uint old_count = atomic_fetch_add_explicit(prune_count, 1u, memory_order_relaxed);
        if (old_count < max_prune) {
            active[gid] = 0u;  // Mark as pruned
        } else {
            // Over limit, undo the increment (best effort)
            atomic_fetch_sub_explicit(prune_count, 1u, memory_order_relaxed);
        }
    }
}

// ============================================================================
// GROWTH CANDIDATE KERNEL
// ============================================================================
// Generates growth candidates using parallel random sampling
// Each thread tries to create one new synapse

// Simple hash-based PRNG for GPU
inline uint hash_uint(uint x) {
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

inline float hash_to_float(uint h) {
    return float(h) / float(0xFFFFFFFFu);
}

kernel void grow_synapses(
    device uint* active [[buffer(0)]],           // Active flags (read/write)
    device uint* pre_indices [[buffer(1)]],      // Pre neuron indices (write)
    device uint* post_indices [[buffer(2)]],     // Post neuron indices (write)
    device float* weights [[buffer(3)]],         // Weights (write)
    device float* distances [[buffer(4)]],       // Distances (write)
    device float* eligibility [[buffer(5)]],     // Eligibility traces (write)
    device const float* pre_traces [[buffer(6)]],  // Pre population traces
    device const float* post_traces [[buffer(7)]], // Post population traces
    device const float* pre_x [[buffer(8)]],     // Pre neuron positions
    device const float* pre_y [[buffer(9)]],
    device const float* pre_z [[buffer(10)]],
    device const float* post_x [[buffer(11)]],   // Post neuron positions
    device const float* post_y [[buffer(12)]],
    device const float* post_z [[buffer(13)]],
    device atomic_uint* grow_count [[buffer(14)]], // Atomic counter for grown
    constant float& activity_threshold [[buffer(15)]],  // Min trace to be "active"
    constant float& distance_cost [[buffer(16)]],       // Cambridge: distance = cost
    constant float& initial_weight [[buffer(17)]],
    constant float& weight_variance [[buffer(18)]],     // ±variance on initial weight
    constant uint& capacity [[buffer(19)]],
    constant uint& max_grow [[buffer(20)]],             // Max synapses to grow
    constant uint& num_pre [[buffer(21)]],
    constant uint& num_post [[buffer(22)]],
    constant uint& seed [[buffer(23)]],                 // Random seed
    device const uint* pre_alive [[buffer(24)]],
    device const uint* post_alive [[buffer(25)]],
    constant uint& masks [[buffer(26)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;

    // Check if we've hit the grow limit
    uint current_grown = atomic_load_explicit(grow_count, memory_order_relaxed);
    if (current_grown >= max_grow) return;

    // Only try to grow into inactive slots
    if (active[gid] != 0u) return;

    // Generate random pre and post indices
    uint h1 = hash_uint(gid + seed);
    uint h2 = hash_uint(h1);
    uint h3 = hash_uint(h2);
    uint h4 = hash_uint(h3);

    uint pre_idx = h1 % num_pre;
    uint post_idx = h2 % num_post;

    // Skip self-connections
    if (pre_idx == post_idx) return;
    if ((masks & 1u) && !pre_alive[pre_idx]) return;
    if ((masks & 2u) && !post_alive[post_idx]) return;

    // Check if both neurons are above activity threshold
    float pre_trace = pre_traces[pre_idx];
    float post_trace = post_traces[post_idx];

    if (pre_trace < activity_threshold || post_trace < activity_threshold) {
        return;
    }

    // Compute distance
    float dx = pre_x[pre_idx] - post_x[post_idx];
    float dy = pre_y[pre_idx] - post_y[post_idx];
    float dz = pre_z[pre_idx] - post_z[post_idx];
    float dist = sqrt(dx*dx + dy*dy + dz*dz);

    // Distance = cost: probability decreases with distance
    float prob = exp(-distance_cost * dist);
    float rand_val = hash_to_float(h3);

    if (rand_val > prob) {
        return;  // Distance cost rejected this connection
    }

    // Try to claim this slot
    uint old_count = atomic_fetch_add_explicit(grow_count, 1u, memory_order_relaxed);
    if (old_count >= max_grow) {
        // Over limit, undo
        atomic_fetch_sub_explicit(grow_count, 1u, memory_order_relaxed);
        return;
    }

    // Success! Create the synapse
    active[gid] = 1u;
    pre_indices[gid] = pre_idx;
    post_indices[gid] = post_idx;
    distances[gid] = dist;
    eligibility[gid] = 0.0f;

    // Initial weight with some variance
    float weight_rand = hash_to_float(h4) * 2.0f - 1.0f;  // [-1, 1]
    weights[gid] = initial_weight + weight_variance * weight_rand;
}

// ============================================================================
// COUNT ACTIVE SYNAPSES
// ============================================================================
// Parallel reduction to count active synapses efficiently

kernel void count_active(
    device const uint* active [[buffer(0)]],
    device atomic_uint* count [[buffer(1)]],
    constant uint& capacity [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;
    if (active[gid] != 0u) {
        atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// EMERGENCY SEEDING
// ============================================================================
// When network is critically sparse, force local connections regardless of activity

kernel void emergency_seed(
    device uint* active [[buffer(0)]],
    device uint* pre_indices [[buffer(1)]],
    device uint* post_indices [[buffer(2)]],
    device float* weights [[buffer(3)]],
    device float* distances [[buffer(4)]],
    device float* eligibility [[buffer(5)]],
    device const float* pre_x [[buffer(6)]],
    device const float* pre_y [[buffer(7)]],
    device const float* pre_z [[buffer(8)]],
    device const float* post_x [[buffer(9)]],
    device const float* post_y [[buffer(10)]],
    device const float* post_z [[buffer(11)]],
    device atomic_uint* seed_count [[buffer(12)]],
    constant float& max_distance [[buffer(13)]],    // Only seed local connections
    constant float& initial_weight [[buffer(14)]],
    constant uint& capacity [[buffer(15)]],
    constant uint& max_seed [[buffer(16)]],
    constant uint& num_pre [[buffer(17)]],
    constant uint& num_post [[buffer(18)]],
    constant uint& seed [[buffer(19)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;

    uint current_seeded = atomic_load_explicit(seed_count, memory_order_relaxed);
    if (current_seeded >= max_seed) return;

    if (active[gid] != 0u) return;  // Slot taken

    // Random pre/post
    uint h1 = hash_uint(gid + seed + 0x9E3779B9u);
    uint h2 = hash_uint(h1);

    uint pre_idx = h1 % num_pre;
    uint post_idx = h2 % num_post;

    if (pre_idx == post_idx) return;

    // Compute distance
    float dx = pre_x[pre_idx] - post_x[post_idx];
    float dy = pre_y[pre_idx] - post_y[post_idx];
    float dz = pre_z[pre_idx] - post_z[post_idx];
    float dist = sqrt(dx*dx + dy*dy + dz*dz);

    // Only seed local connections
    if (dist > max_distance) return;

    // Try to claim slot
    uint old_count = atomic_fetch_add_explicit(seed_count, 1u, memory_order_relaxed);
    if (old_count >= max_seed) {
        atomic_fetch_sub_explicit(seed_count, 1u, memory_order_relaxed);
        return;
    }

    active[gid] = 1u;
    pre_indices[gid] = pre_idx;
    post_indices[gid] = post_idx;
    distances[gid] = dist;
    weights[gid] = initial_weight;
    eligibility[gid] = 0.0f;
}

// ============================================================================
// COMPUTE THRESHOLDS FROM DISTRIBUTION
// ============================================================================
// Parallel reduction to compute percentile thresholds from weight distribution
// Uses histogram approach for efficiency

#define HISTOGRAM_BINS 256

kernel void build_weight_histogram(
    device const float* weights [[buffer(0)]],
    device const uint* active [[buffer(1)]],
    device atomic_uint* histogram [[buffer(2)]],  // HISTOGRAM_BINS bins
    constant uint& capacity [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;
    if (active[gid] == 0u) return;

    float w = weights[gid];
    // Map weight [0, 1] to bin [0, HISTOGRAM_BINS-1]
    uint bin = min(uint(w * float(HISTOGRAM_BINS)), uint(HISTOGRAM_BINS - 1));
    atomic_fetch_add_explicit(&histogram[bin], 1u, memory_order_relaxed);
}

// ============================================================================
// COMPUTE PERCENTILE FROM HISTOGRAM
// ============================================================================
// Single thread kernel - reads histogram and computes percentile threshold
// This is fast because histogram is only 256 bins

kernel void compute_percentile_from_histogram(
    device const uint* histogram [[buffer(0)]],   // HISTOGRAM_BINS bins
    device float* result [[buffer(1)]],            // Output: threshold value
    constant float& percentile [[buffer(2)]],      // e.g., 0.05 for bottom 5%
    constant uint& total_count [[buffer(3)]],      // Total active synapses
    uint gid [[thread_position_in_grid]]
) {
    // Only thread 0 computes
    if (gid != 0u) return;

    uint target = uint(float(total_count) * percentile);
    uint cumulative = 0u;

    for (uint bin = 0u; bin < HISTOGRAM_BINS; bin++) {
        cumulative += histogram[bin];
        if (cumulative >= target) {
            // Found the bin containing the percentile
            // Convert bin back to weight value
            result[0] = (float(bin) + 0.5f) / float(HISTOGRAM_BINS);
            return;
        }
    }

    // Fallback: return minimum threshold
    result[0] = 0.0f;
}

// ============================================================================
// COMPUTE TRACE SUM AND COUNT (for growth threshold)
// ============================================================================
// Parallel reduction to compute sum and count of traces

kernel void compute_trace_stats(
    device const float* traces [[buffer(0)]],
    device atomic_uint* sum_fixed [[buffer(1)]],   // Sum as fixed-point (×1000000)
    device atomic_uint* count [[buffer(2)]],
    constant float& min_trace [[buffer(3)]],       // Only count traces above this
    constant uint& capacity [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;

    float t = traces[gid];
    if (t > min_trace) {
        // Use fixed-point for atomic add (multiply by 1M, clamp to avoid overflow)
        uint t_fixed = uint(min(t, 1000.0f) * 1000000.0f);
        atomic_fetch_add_explicit(sum_fixed, t_fixed, memory_order_relaxed);
        atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// COMPUTE GROWTH THRESHOLD FROM STATS
// ============================================================================
// Single thread kernel - computes mean from sum/count

// Session Q: activity_weight parameterizes the pre/post balance:
//   w=0.5 → (pre+post)/2 (original behavior)
//   w=1.0 → pure pre_mean (grow near active pre neurons)
//   w=0.0 → pure post_mean (grow near active post neurons)
//   Adaptive: w = mean_pre / (mean_pre + mean_post) — weight by relative activity
kernel void compute_growth_threshold(
    device const uint* pre_sum_fixed [[buffer(0)]],
    device const uint* pre_count [[buffer(1)]],
    device const uint* post_sum_fixed [[buffer(2)]],
    device const uint* post_count [[buffer(3)]],
    device float* result [[buffer(4)]],            // Output: threshold value
    constant float& activity_weight [[buffer(5)]],  // Session Q: pre/post weighting [0,1]
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;

    // Convert fixed-point sums back to float
    float pre_sum = float(pre_sum_fixed[0]) / 1000000.0f;
    float post_sum = float(post_sum_fixed[0]) / 1000000.0f;
    uint pre_n = pre_count[0];
    uint post_n = post_count[0];

    float pre_mean = (pre_n > 0u) ? (pre_sum / float(pre_n)) : 0.0f;
    float post_mean = (post_n > 0u) ? (post_sum / float(post_n)) : 0.0f;

    // Threshold = weighted combination of means
    result[0] = pre_mean * activity_weight + post_mean * (1.0f - activity_weight);
}

// ============================================================================
// BATCHED PRUNING KERNEL
// ============================================================================
// Same as prune_synapses but designed for batched execution
// Uses pre-computed thresholds to avoid CPU round-trips

kernel void prune_synapses_batched(
    device uint* active [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* distances [[buffer(2)]],
    device atomic_uint* prune_count [[buffer(3)]],
    device const float* thresholds [[buffer(4)]],  // [0]=base, [1]=distance_bias
    device const uint* limits [[buffer(5)]],       // [0]=capacity, [1]=max_prune
    uint gid [[thread_position_in_grid]]
) {
    uint capacity = limits[0];
    uint max_prune = limits[1];

    if (gid >= capacity) return;
    if (active[gid] == 0u) return;

    uint current_pruned = atomic_load_explicit(prune_count, memory_order_relaxed);
    if (current_pruned >= max_prune) return;

    float base_threshold = thresholds[0];
    float distance_bias = thresholds[1];
    float weight = weights[gid];
    float dist = distances[gid];

    float threshold = base_threshold * (1.0f + distance_bias * dist);

    if (weight < threshold) {
        uint old_count = atomic_fetch_add_explicit(prune_count, 1u, memory_order_relaxed);
        if (old_count < max_prune) {
            active[gid] = 0u;
        } else {
            atomic_fetch_sub_explicit(prune_count, 1u, memory_order_relaxed);
        }
    }
}

// ============================================================================
// BATCHED GROWTH KERNEL
// ============================================================================
// Same as grow_synapses but uses pre-computed threshold

kernel void grow_synapses_batched(
    device uint* active [[buffer(0)]],
    device uint* pre_indices [[buffer(1)]],
    device uint* post_indices [[buffer(2)]],
    device float* weights [[buffer(3)]],
    device float* distances [[buffer(4)]],
    device float* eligibility [[buffer(5)]],
    device const float* pre_traces [[buffer(6)]],
    device const float* post_traces [[buffer(7)]],
    device const float* pre_x [[buffer(8)]],
    device const float* pre_y [[buffer(9)]],
    device const float* pre_z [[buffer(10)]],
    device const float* post_x [[buffer(11)]],
    device const float* post_y [[buffer(12)]],
    device const float* post_z [[buffer(13)]],
    device atomic_uint* grow_count [[buffer(14)]],
    device const float* params [[buffer(15)]],     // [0]=threshold, [1]=distance_cost, [2]=initial_weight, [3]=variance
    device const uint* limits [[buffer(16)]],      // [0]=capacity, [1]=max_grow, [2]=num_pre, [3]=num_post, [4]=seed
    device const uint* pre_alive [[buffer(24)]],
    device const uint* post_alive [[buffer(25)]],
    constant uint& masks [[buffer(26)]],
    uint gid [[thread_position_in_grid]]
) {
    uint capacity = limits[0];
    uint max_grow = limits[1];
    uint num_pre = limits[2];
    uint num_post = limits[3];
    uint seed = limits[4];

    if (gid >= capacity) return;

    uint current_grown = atomic_load_explicit(grow_count, memory_order_relaxed);
    if (current_grown >= max_grow) return;

    if (active[gid] != 0u) return;

    // Random indices
    uint h1 = hash_uint(gid + seed);
    uint h2 = hash_uint(h1);
    uint h3 = hash_uint(h2);
    uint h4 = hash_uint(h3);

    uint pre_idx = h1 % num_pre;
    uint post_idx = h2 % num_post;

    if (pre_idx == post_idx) return;
    if ((masks & 1u) && !pre_alive[pre_idx]) return;
    if ((masks & 2u) && !post_alive[post_idx]) return;

    float activity_threshold = params[0];
    float distance_cost = params[1];
    float initial_weight = params[2];
    float weight_variance = params[3];

    float pre_trace = pre_traces[pre_idx];
    float post_trace = post_traces[post_idx];

    if (pre_trace < activity_threshold || post_trace < activity_threshold) return;

    // Distance calculation
    float dx = pre_x[pre_idx] - post_x[post_idx];
    float dy = pre_y[pre_idx] - post_y[post_idx];
    float dz = pre_z[pre_idx] - post_z[post_idx];
    float dist = sqrt(dx*dx + dy*dy + dz*dz);

    // Distance = cost probability
    float prob = exp(-distance_cost * dist);
    float rand_val = hash_to_float(h3);

    if (rand_val > prob) return;

    // Claim slot
    uint old_count = atomic_fetch_add_explicit(grow_count, 1u, memory_order_relaxed);
    if (old_count >= max_grow) {
        atomic_fetch_sub_explicit(grow_count, 1u, memory_order_relaxed);
        return;
    }

    // Create synapse
    active[gid] = 1u;
    pre_indices[gid] = pre_idx;
    post_indices[gid] = post_idx;
    distances[gid] = dist;
    eligibility[gid] = 0.0f;

    float weight_rand = hash_to_float(h4) * 2.0f - 1.0f;
    weights[gid] = initial_weight + weight_variance * weight_rand;
}
