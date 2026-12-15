// ============================================================================
// Neurogenesis - GPU Kernels for Neuron Birth and Death
// ============================================================================
// The network can grow and prune NEURONS, not just synapses.
// Inspired by adult neurogenesis in hippocampus and olfactory bulb.
//
// Birth: Regions with high activity but poor performance need more neurons
// Death: Neurons that remain inactive with weak connections get pruned
// Placement: New neurons appear near high-demand regions
//
// "The network decides how much scale it needs" - Session 30
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// Note: hash_uint and hash_to_float are defined in structural_plasticity.metal

// ============================================================================
// COMPUTE REGIONAL ACTIVITY
// ============================================================================
// Spatial binning to identify which regions are active
// Grid divides 3D space into cells, each cell tracks activity
// grid_size is now a runtime parameter (Session Q: scales with cbrt(alive_count))

kernel void compute_regional_activity(
    device const float* traces [[buffer(0)]],     // Neuron activity traces
    device const float* x [[buffer(1)]],          // Neuron x positions
    device const float* y [[buffer(2)]],          // Neuron y positions
    device const float* z [[buffer(3)]],          // Neuron z positions
    device const uint* alive [[buffer(4)]],       // Which neurons are alive
    device atomic_uint* grid_activity [[buffer(5)]],  // Activity sum per cell (fixed-point)
    device atomic_uint* grid_count [[buffer(6)]],     // Neuron count per cell
    constant uint& num_neurons [[buffer(7)]],
    constant uint& grid_size [[buffer(8)]],       // Session Q: runtime grid size
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_neurons) return;
    if (alive[gid] == 0u) return;  // Skip dead neurons

    // Find which grid cell this neuron belongs to
    uint gx = min(uint(x[gid] * float(grid_size)), grid_size - 1u);
    uint gy = min(uint(y[gid] * float(grid_size)), grid_size - 1u);
    uint gz = min(uint(z[gid] * float(grid_size)), grid_size - 1u);
    uint cell_idx = gx + gy * grid_size + gz * grid_size * grid_size;

    // Add activity (fixed-point: x1000000)
    float trace = traces[gid];
    uint trace_fixed = uint(min(trace, 100.0f) * 1000000.0f);
    atomic_fetch_add_explicit(&grid_activity[cell_idx], trace_fixed, memory_order_relaxed);
    atomic_fetch_add_explicit(&grid_count[cell_idx], 1u, memory_order_relaxed);
}

// ============================================================================
// COMPUTE BIRTH PRESSURE
// ============================================================================
// High activity + few neurons = birth pressure
// Low activity or many neurons = no pressure

kernel void compute_birth_pressure(
    device const uint* grid_activity [[buffer(0)]],   // Activity sum (fixed-point)
    device const uint* grid_count [[buffer(1)]],      // Neuron count per cell
    device float* birth_pressure [[buffer(2)]],       // Output: pressure per cell
    constant float& activity_threshold [[buffer(3)]], // Min activity for birth
    constant uint& min_neurons_per_cell [[buffer(4)]], // Below this = pressure
    constant uint& grid_size [[buffer(5)]],           // Session Q: runtime grid size
    uint gid [[thread_position_in_grid]]
) {
    uint total_cells = grid_size * grid_size * grid_size;
    if (gid >= total_cells) return;

    // Convert fixed-point back to float
    float activity = float(grid_activity[gid]) / 1000000.0f;
    uint count = grid_count[gid];

    // Pressure = activity / (count + 1) - penalize crowded regions
    float avg_activity = (count > 0u) ? (activity / float(count)) : 0.0f;

    if (avg_activity < activity_threshold) {
        birth_pressure[gid] = 0.0f;  // Region not active enough
        return;
    }

    if (count >= min_neurons_per_cell) {
        birth_pressure[gid] = 0.0f;  // Region has enough neurons
        return;
    }

    // High activity + few neurons = high pressure
    // Pressure scales with how under-served the region is
    float deficit = float(min_neurons_per_cell - count) / float(min_neurons_per_cell);
    birth_pressure[gid] = avg_activity * deficit;
}

// ============================================================================
// COMPUTE DEATH PRESSURE (per neuron)
// ============================================================================
// Low activity + weak connections = death pressure
// Protected if: recently active OR has strong connections

kernel void compute_death_pressure(
    device const float* traces [[buffer(0)]],        // Activity traces
    device const uint* alive [[buffer(1)]],          // Alive mask
    device const uint* synapse_pre [[buffer(2)]],    // Synapse pre indices
    device const uint* synapse_post [[buffer(3)]],   // Synapse post indices
    device const float* synapse_weights [[buffer(4)]],// Synapse weights
    device const uint* synapse_active [[buffer(5)]], // Synapse active flags
    device float* death_pressure [[buffer(6)]],      // Output: pressure per neuron
    device atomic_uint* connection_count [[buffer(7)]], // Scratch: count connections
    device atomic_uint* weight_sum_fixed [[buffer(8)]], // Scratch: sum of weights (fixed-point)
    constant uint& num_neurons [[buffer(9)]],
    constant uint& num_synapses [[buffer(10)]],
    constant float& activity_threshold [[buffer(11)]], // Below this = inactive
    constant float& weight_threshold [[buffer(12)]],   // Below this avg weight = weak
    uint gid [[thread_position_in_grid]]
) {
    // Phase 1: Count connections per neuron (one thread per synapse)
    if (gid < num_synapses) {
        if (synapse_active[gid] != 0u) {
            uint pre = synapse_pre[gid];
            uint post = synapse_post[gid];
            float w = synapse_weights[gid];
            uint w_fixed = uint(w * 1000000.0f);

            // Count outgoing connections (from pre)
            atomic_fetch_add_explicit(&connection_count[pre], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&weight_sum_fixed[pre], w_fixed, memory_order_relaxed);

            // Count incoming connections (to post)
            atomic_fetch_add_explicit(&connection_count[post], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&weight_sum_fixed[post], w_fixed, memory_order_relaxed);
        }
    }
}

// Separate kernel for computing death pressure after connection counting
// Session Q: combination_mode parameterizes how weak+few connections combine:
//   0 = max(weak, few) — original, kills if EITHER is bad
//   1 = weak * few     — multiplicative, kills only if BOTH are bad
//   2 = (weak+few)/2   — average, balanced between the two
kernel void finalize_death_pressure(
    device const float* traces [[buffer(0)]],
    device const uint* alive [[buffer(1)]],
    device const uint* connection_count [[buffer(2)]],
    device const uint* weight_sum_fixed [[buffer(3)]],
    device float* death_pressure [[buffer(4)]],
    constant uint& num_neurons [[buffer(5)]],
    constant float& activity_threshold [[buffer(6)]],
    constant float& weight_threshold [[buffer(7)]],
    constant float& min_connections [[buffer(8)]],
    constant uint& combination_mode [[buffer(9)]],    // Session Q: 0=max, 1=product, 2=avg
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_neurons) return;
    if (alive[gid] == 0u) {
        death_pressure[gid] = 0.0f;  // Already dead
        return;
    }

    float trace = traces[gid];
    uint conn = connection_count[gid];
    float avg_weight = (conn > 0u) ? (float(weight_sum_fixed[gid]) / 1000000.0f / float(conn)) : 0.0f;

    // Protected if active
    if (trace >= activity_threshold) {
        death_pressure[gid] = 0.0f;
        return;
    }

    // Protected if well-connected
    if (float(conn) >= min_connections && avg_weight >= weight_threshold) {
        death_pressure[gid] = 0.0f;
        return;
    }

    // Death pressure = how inactive × how poorly connected
    float inactivity = 1.0f - (trace / activity_threshold);
    float weak_connections = 1.0f - min(avg_weight / weight_threshold, 1.0f);
    float few_connections = 1.0f - min(float(conn) / min_connections, 1.0f);

    // Need BOTH low activity AND poor connections — combination mode selectable
    float connection_penalty;
    if (combination_mode == 1u) {
        connection_penalty = weak_connections * few_connections;  // Only kills if BOTH bad
    } else if (combination_mode == 2u) {
        connection_penalty = (weak_connections + few_connections) * 0.5f;  // Balanced
    } else {
        connection_penalty = max(weak_connections, few_connections);  // Kills if EITHER bad
    }
    death_pressure[gid] = inactivity * connection_penalty;
}

// ============================================================================
// BIRTH NEURONS
// ============================================================================
// Activate dead slots in high-pressure regions

kernel void birth_neurons(
    device uint* alive [[buffer(0)]],                 // Alive mask (read/write)
    device float* x [[buffer(1)]],                    // Positions (write for new)
    device float* y [[buffer(2)]],
    device float* z [[buffer(3)]],
    device float* v [[buffer(4)]],                    // Membrane potential (init)
    device float* u [[buffer(5)]],                    // Recovery variable (init)
    device float* traces [[buffer(6)]],               // Activity trace (init to 0)
    device const float* birth_pressure [[buffer(7)]], // Pressure per grid cell
    device atomic_uint* birth_count [[buffer(8)]],    // Atomic counter
    constant uint& max_neurons [[buffer(9)]],         // Capacity
    constant uint& max_births [[buffer(10)]],         // Max to birth this step
    constant float& pressure_threshold [[buffer(11)]], // Min pressure to birth
    constant float& v_init [[buffer(12)]],            // Initial membrane potential
    constant float& u_init [[buffer(13)]],            // Initial recovery
    constant uint& seed [[buffer(14)]],               // Random seed
    constant uint& grid_size [[buffer(15)]],          // Session Q: runtime grid size
    constant float& birth_sigmoid_k [[buffer(16)]],   // Session Q: sigmoid steepness
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= max_neurons) return;

    // Only try to birth into dead slots
    if (alive[gid] != 0u) return;

    // Check if we've hit the birth limit
    uint current_births = atomic_load_explicit(birth_count, memory_order_relaxed);
    if (current_births >= max_births) return;

    // Random target cell
    uint h1 = hash_uint(gid + seed);
    uint h2 = hash_uint(h1);
    uint h3 = hash_uint(h2);
    uint h4 = hash_uint(h3);
    uint h5 = hash_uint(h4);

    uint total_cells = grid_size * grid_size * grid_size;
    uint cell_idx = h1 % total_cells;
    float pressure = birth_pressure[cell_idx];

    // Skip if pressure too low
    if (pressure < pressure_threshold) return;

    // Session Q: Sigmoid birth probability replaces linear min(pressure, 1.0)
    // Maps pressure through sigmoid: 1 / (1 + exp(-k * (pressure - 0.5)))
    // k controls steepness: k=0 → uniform 0.5, k→∞ → step function at 0.5
    float birth_prob = 1.0f / (1.0f + exp(-birth_sigmoid_k * (pressure - 0.5f)));
    float rand_val = hash_to_float(h2);
    if (rand_val > birth_prob) return;

    // Try to claim this slot
    uint old_count = atomic_fetch_add_explicit(birth_count, 1u, memory_order_relaxed);
    if (old_count >= max_births) {
        atomic_fetch_sub_explicit(birth_count, 1u, memory_order_relaxed);
        return;
    }

    // Success! Birth the neuron
    alive[gid] = 1u;

    // Position: within the target cell with some randomness
    float cell_size = 1.0f / float(grid_size);
    uint gx = cell_idx % grid_size;
    uint gy = (cell_idx / grid_size) % grid_size;
    uint gz = cell_idx / (grid_size * grid_size);

    x[gid] = (float(gx) + hash_to_float(h3)) * cell_size;
    y[gid] = (float(gy) + hash_to_float(h4)) * cell_size;
    z[gid] = (float(gz) + hash_to_float(h5)) * cell_size;

    // Initialize neuron state
    v[gid] = v_init;
    u[gid] = u_init;
    traces[gid] = 0.0f;
}

// ============================================================================
// KILL NEURONS
// ============================================================================
// Deactivate neurons with high death pressure

kernel void kill_neurons(
    device uint* alive [[buffer(0)]],
    device const float* death_pressure [[buffer(1)]],
    device atomic_uint* death_count [[buffer(2)]],
    constant uint& num_neurons [[buffer(3)]],
    constant uint& max_deaths [[buffer(4)]],
    constant float& pressure_threshold [[buffer(5)]],
    constant uint& seed [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_neurons) return;
    if (alive[gid] == 0u) return;  // Already dead

    uint current_deaths = atomic_load_explicit(death_count, memory_order_relaxed);
    if (current_deaths >= max_deaths) return;

    float pressure = death_pressure[gid];
    if (pressure < pressure_threshold) return;

    // Probability of death scales with pressure
    uint h1 = hash_uint(gid + seed);
    float death_prob = min(pressure, 1.0f);
    float rand_val = hash_to_float(h1);

    if (rand_val > death_prob) return;

    // Try to claim a death slot
    uint old_count = atomic_fetch_add_explicit(death_count, 1u, memory_order_relaxed);
    if (old_count >= max_deaths) {
        atomic_fetch_sub_explicit(death_count, 1u, memory_order_relaxed);
        return;
    }

    // Kill the neuron
    alive[gid] = 0u;
}

// ============================================================================
// DISCONNECT DEAD NEURONS
// ============================================================================
// Prune all synapses connected to dead neurons

kernel void disconnect_dead(
    device uint* synapse_active [[buffer(0)]],
    device const uint* synapse_pre [[buffer(1)]],
    device const uint* synapse_post [[buffer(2)]],
    device const uint* neuron_alive [[buffer(3)]],
    device atomic_uint* disconnect_count [[buffer(4)]],
    constant uint& num_synapses [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;
    if (synapse_active[gid] == 0u) return;  // Already inactive

    uint pre = synapse_pre[gid];
    uint post = synapse_post[gid];

    // If either endpoint is dead, disconnect
    if (neuron_alive[pre] == 0u || neuron_alive[post] == 0u) {
        synapse_active[gid] = 0u;
        atomic_fetch_add_explicit(disconnect_count, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// WIRE NEWBORN NEURONS
// ============================================================================
// Create initial local connections for newly born neurons
// These synapses get the standard learning treatment after

kernel void wire_newborn(
    device uint* synapse_active [[buffer(0)]],
    device uint* synapse_pre [[buffer(1)]],
    device uint* synapse_post [[buffer(2)]],
    device float* synapse_weights [[buffer(3)]],
    device float* synapse_distances [[buffer(4)]],
    device float* synapse_eligibility [[buffer(5)]],
    device const uint* neuron_alive [[buffer(6)]],
    device const uint* is_newborn [[buffer(7)]],      // 1 if this neuron was just born
    device const float* x [[buffer(8)]],
    device const float* y [[buffer(9)]],
    device const float* z [[buffer(10)]],
    device atomic_uint* wire_count [[buffer(11)]],
    constant uint& num_synapses [[buffer(12)]],
    constant uint& num_neurons [[buffer(13)]],
    constant uint& connections_per_newborn [[buffer(14)]],
    constant float& max_distance [[buffer(15)]],
    constant float& initial_weight [[buffer(16)]],
    constant uint& seed [[buffer(17)]],
    constant float& outgoing_ratio [[buffer(18)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_synapses) return;
    if (synapse_active[gid] != 0u) return;  // Slot taken

    // Random assignment: which newborn is this slot for?
    uint h1 = hash_uint(gid + seed);
    uint h2 = hash_uint(h1);
    uint h3 = hash_uint(h2);
    uint h4 = hash_uint(h3);

    uint newborn_idx = h1 % num_neurons;

    // Check if this is actually a newborn
    if (is_newborn[newborn_idx] == 0u) return;
    if (neuron_alive[newborn_idx] == 0u) return;

    // Random target neuron
    uint target_idx = h2 % num_neurons;
    if (target_idx == newborn_idx) return;
    if (neuron_alive[target_idx] == 0u) return;

    // Distance check
    float dx = x[newborn_idx] - x[target_idx];
    float dy = y[newborn_idx] - y[target_idx];
    float dz = z[newborn_idx] - z[target_idx];
    float dist = sqrt(dx*dx + dy*dy + dz*dz);

    if (dist > max_distance) return;

    // Direction: outgoing_ratio% outgoing from newborn, rest incoming to newborn
    uint pre_idx, post_idx;
    if (hash_to_float(h3) < outgoing_ratio) {
        pre_idx = newborn_idx;
        post_idx = target_idx;
    } else {
        pre_idx = target_idx;
        post_idx = newborn_idx;
    }

    // Try to claim this slot
    uint old_count = atomic_fetch_add_explicit(wire_count, 1u, memory_order_relaxed);
    // No limit check - just wire as many as we can

    synapse_active[gid] = 1u;
    synapse_pre[gid] = pre_idx;
    synapse_post[gid] = post_idx;
    synapse_weights[gid] = initial_weight;
    synapse_distances[gid] = dist;
    synapse_eligibility[gid] = 0.0f;
}

// ============================================================================
// COUNT ALIVE NEURONS
// ============================================================================

kernel void count_alive(
    device const uint* alive [[buffer(0)]],
    device atomic_uint* count [[buffer(1)]],
    constant uint& capacity [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;
    if (alive[gid] != 0u) {
        atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// MARK NEWBORNS (for wiring)
// ============================================================================
// Marks neurons that were just born this step (alive[i] changed from 0 to 1)

kernel void mark_newborns(
    device const uint* alive_before [[buffer(0)]],
    device const uint* alive_after [[buffer(1)]],
    device uint* is_newborn [[buffer(2)]],
    constant uint& capacity [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;

    if (alive_before[gid] == 0u && alive_after[gid] != 0u) {
        is_newborn[gid] = 1u;
    } else {
        is_newborn[gid] = 0u;
    }
}

// ============================================================================
// RESET GRID STATS
// ============================================================================
// Clear grid accumulators between steps

kernel void reset_grid_stats(
    device uint* grid_activity [[buffer(0)]],
    device uint* grid_count [[buffer(1)]],
    constant uint& grid_size [[buffer(2)]],       // Session Q: runtime grid size
    uint gid [[thread_position_in_grid]]
) {
    uint total_cells = grid_size * grid_size * grid_size;
    if (gid >= total_cells) return;

    grid_activity[gid] = 0u;
    grid_count[gid] = 0u;
}

// ============================================================================
// RESET NEURON STATS (for death pressure calculation)
// ============================================================================

kernel void reset_neuron_stats(
    device uint* connection_count [[buffer(0)]],
    device uint* weight_sum_fixed [[buffer(1)]],
    constant uint& capacity [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= capacity) return;

    connection_count[gid] = 0u;
    weight_sum_fixed[gid] = 0u;
}
