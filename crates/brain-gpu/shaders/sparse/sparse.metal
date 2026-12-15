// ============================================================================
// SPARSE GPU PRIMITIVES
// ============================================================================
// Ported from @rlabs-inc/sparse/native/sparse_v2.metal
// Core primitives: scatter_add, gather, prefix_sum, compact, reduce, count
// ============================================================================

#include <metal_stdlib>
using namespace metal;

// Constants matching sparse_v2.metal
constant uint SPARSE_SIMD_SIZE = 32;
constant uint SPARSE_REDUCE_N_READS = 4;
constant uint SPARSE_REDUCE_SINGLE_PASS_MAX = 4096;
constant uint SPARSE_TG_PAD = 4;

// ============================================================================
// SCATTER-ADD (atomic)
// ============================================================================

kernel void sparse_scatter_add_f32(
    device atomic_float* target       [[buffer(0)]],
    device const uint* indices        [[buffer(1)]],
    device const float* values        [[buffer(2)]],
    constant uint& count              [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        uint idx = indices[gid];
        float val = values[gid];
        atomic_fetch_add_explicit(&target[idx], val, memory_order_relaxed);
    }
}

// ============================================================================
// GATHER (f32 + u32)
// ============================================================================

kernel void sparse_gather_f32(
    device const float* source        [[buffer(0)]],
    device const uint* indices        [[buffer(1)]],
    device float* result              [[buffer(2)]],
    constant uint& count              [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        result[gid] = source[indices[gid]];
    }
}

kernel void sparse_gather_u32(
    device const uint* source         [[buffer(0)]],
    device const uint* indices        [[buffer(1)]],
    device uint* result               [[buffer(2)]],
    constant uint& count              [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        result[gid] = source[indices[gid]];
    }
}

// ============================================================================
// PREFIX SUM (EXCLUSIVE) - Hillis-Steele with SIMD intrinsics
// ============================================================================
// For uint arrays (used by compact). Single threadgroup handles up to 1024 elements.
// The host recursively scans group totals before each level of fixup.

kernel void sparse_prefix_sum_exclusive(
    device const uint* input          [[buffer(0)]],
    device uint* output               [[buffer(1)]],
    device uint* group_totals         [[buffer(2)]],
    constant uint& count              [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup uint simd_sums[32 + SPARSE_TG_PAD];

    // Load value (cast to uint for prefix sum)
    uint val = (gid < count) ? input[gid] : 0u;

    // SIMD-level exclusive scan
    uint simd_scanned = simd_prefix_exclusive_sum(val);

    // Store total of each SIMD group (inclusive = exclusive + val)
    uint inclusive_total = simd_scanned + val;
    if (simd_lane == SPARSE_SIMD_SIZE - 1) {
        simd_sums[simd_group] = inclusive_total;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // First SIMD group scans the simd_sums
    uint num_simd_groups = (tg_size + SPARSE_SIMD_SIZE - 1) / SPARSE_SIMD_SIZE;
    if (simd_group == 0 && simd_lane < num_simd_groups) {
        uint simd_val = simd_sums[simd_lane];
        simd_val = simd_prefix_exclusive_sum(simd_val);
        simd_sums[simd_lane] = simd_val;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Add simd_group prefix to each element
    uint prefix = (simd_group > 0) ? simd_sums[simd_group] : 0u;
    uint result_val = simd_scanned + prefix;

    // Write output
    if (gid < count) {
        output[gid] = result_val;
    }

    // Write group total (last thread of threadgroup)
    if (lid == tg_size - 1) {
        // Total for this group = last exclusive + last value
        uint group_total = result_val + val;
        group_totals[group_id] = group_total;
    }
}

// ============================================================================
// PREFIX SUM FIXUP - Second pass for large arrays
// ============================================================================
// Adds per-threadgroup offsets computed by scanning group_totals.

kernel void sparse_prefix_sum_fixup(
    device uint* data                 [[buffer(0)]],
    device const uint* group_offsets  [[buffer(1)]],
    constant uint& count              [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint group_id [[threadgroup_position_in_grid]]
) {
    if (gid < count && group_id > 0) {
        data[gid] += group_offsets[group_id];
    }
}

// ============================================================================
// COMPACT - Active mask → dense indices via prefix sum
// ============================================================================

kernel void sparse_compact(
    device const uint* active         [[buffer(0)]],
    device const uint* prefix_sum     [[buffer(1)]],
    device uint* output               [[buffer(2)]],
    constant uint& count              [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count && active[gid] != 0) {
        uint write_pos = prefix_sum[gid];
        output[write_pos] = gid;
    }
}

// ============================================================================
// REDUCE SUM - Hierarchical with SIMD intrinsics
// ============================================================================
// Single-pass for count <= SPARSE_REDUCE_SINGLE_PASS_MAX, multi-pass for larger.

kernel void sparse_reduce_sum(
    device const float* input         [[buffer(0)]],
    device float* output              [[buffer(1)]],
    constant uint& count              [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float shared_sums[32 + SPARSE_TG_PAD];

    // Thread-local accumulation with N-reads
    float sum = 0.0f;
    uint base = gid * SPARSE_REDUCE_N_READS;
    for (uint i = 0; i < SPARSE_REDUCE_N_READS && base + i < count; i++) {
        sum += input[base + i];
    }

    // SIMD reduction
    sum = simd_sum(sum);

    // Lane 0 of each SIMD group writes to shared memory
    if (simd_lane == 0) {
        shared_sums[simd_group] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // First SIMD group does final reduction
    uint simd_groups = (tg_size + SPARSE_SIMD_SIZE - 1) / SPARSE_SIMD_SIZE;
    if (simd_group == 0) {
        float val = (simd_lane < simd_groups) ? shared_sums[simd_lane] : 0.0f;
        val = simd_sum(val);

        if (lid == 0) {
            output[0] = val;
        }
    }
}

// Two-pass variant: pass1 reduces to per-group intermediates
kernel void sparse_reduce_sum_pass1(
    device const float* input         [[buffer(0)]],
    device float* output              [[buffer(1)]],
    constant uint& count              [[buffer(2)]],
    constant uint& elements_per_group [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float shared_sums[32 + SPARSE_TG_PAD];

    uint group_start = group_id * elements_per_group;
    uint group_end = min(group_start + elements_per_group, count);

    // Thread-local accumulation with strided access
    float sum = 0.0f;
    for (uint idx = group_start + lid * SPARSE_REDUCE_N_READS; idx < group_end; idx += tg_size * SPARSE_REDUCE_N_READS) {
        for (uint i = 0; i < SPARSE_REDUCE_N_READS && idx + i < group_end; i++) {
            sum += input[idx + i];
        }
    }

    // SIMD reduction
    sum = simd_sum(sum);

    if (simd_lane == 0) {
        shared_sums[simd_group] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint simd_groups = (tg_size + SPARSE_SIMD_SIZE - 1) / SPARSE_SIMD_SIZE;
    if (simd_group == 0) {
        float val = (simd_lane < simd_groups) ? shared_sums[simd_lane] : 0.0f;
        val = simd_sum(val);

        if (lid == 0) {
            output[group_id] = val;
        }
    }
}

// ============================================================================
// COUNT NONZERO - Same reduction pattern, counts non-zero uint elements
// ============================================================================

kernel void sparse_count_nonzero(
    device const uint* input          [[buffer(0)]],
    device uint* output               [[buffer(1)]],
    constant uint& count              [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup uint shared_counts[32 + SPARSE_TG_PAD];

    // Thread-local counting with N-reads
    uint cnt = 0;
    uint base = gid * SPARSE_REDUCE_N_READS;
    for (uint i = 0; i < SPARSE_REDUCE_N_READS && base + i < count; i++) {
        if (input[base + i] != 0) {
            cnt += 1;
        }
    }

    // SIMD reduction
    cnt = simd_sum(cnt);

    if (simd_lane == 0) {
        shared_counts[simd_group] = cnt;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint simd_groups = (tg_size + SPARSE_SIMD_SIZE - 1) / SPARSE_SIMD_SIZE;
    if (simd_group == 0) {
        uint val = (simd_lane < simd_groups) ? shared_counts[simd_lane] : 0u;
        val = simd_sum(val);

        if (lid == 0) {
            output[0] = val;
        }
    }
}

// ============================================================================
// Shared slot selection for the flat network. Do not touch endpoints in
// inactive headroom, where the synapse buffers may be uninitialized.
struct SlotRange {
    uint count;
    uint masked;
};

inline bool resolve_slot(uint gid, constant SlotRange& range,
                         device const uint* map, thread uint& sid) {
    if (gid >= range.count) return false;
    if (range.masked != 0u) {
        sid = gid;
        return map[gid] != 0u;
    }
    sid = map[gid];
    return true;
}

// ============================================================================
// SPARSE SYNAPSE TRANSMIT
// ============================================================================
// Identical to synapse_transmit but with active_indices indirection:
//   gid indexes into active_indices, sid = active_indices[gid] is the real synapse ID.
// Only processes active (non-pruned) synapses.

kernel void synapse_transmit_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device const uint* pre_fired       [[buffer(1)]],
    device const uint* pre_indices     [[buffer(2)]],
    device const uint* post_indices    [[buffer(3)]],
    device const float* weights        [[buffer(4)]],
    device atomic_float* post_current  [[buffer(5)]],
    constant float& gain               [[buffer(6)]],
    constant SlotRange& range          [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;
    uint pre_idx = pre_indices[sid];
    if (pre_fired[pre_idx] > 0u) {
        uint post_idx = post_indices[sid];
        float current = weights[sid] * gain;
        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// ============================================================================
// SPARSE STDP WEIGHT UPDATE
// ============================================================================
// Identical to stdp_update but with active_indices indirection:
//   gid indexes into active_indices, sid = active_indices[gid] is the real synapse ID.
// Flat-brain pattern: single trace buffer as both pre_trace and post_trace,
// single fired buffer as both pre_fired and post_fired.

kernel void stdp_update_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device float* weights              [[buffer(1)]],
    device const float* pre_trace      [[buffer(2)]],
    device const float* post_trace     [[buffer(3)]],
    device const uint* pre_fired       [[buffer(4)]],
    device const uint* post_fired      [[buffer(5)]],
    device const uint* pre_indices     [[buffer(6)]],
    device const uint* post_indices    [[buffer(7)]],
    constant float& a_plus             [[buffer(8)]],
    constant float& a_minus            [[buffer(9)]],
    constant float& w_min              [[buffer(10)]],
    constant float& w_max              [[buffer(11)]],
    constant SlotRange& range          [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    uint pre_idx = pre_indices[sid];
    uint post_idx = post_indices[sid];

    float w = weights[sid];
    float dw = 0.0f;

    // LTP: Post fires, pre was recently active
    if (post_fired[post_idx] > 0u) {
        dw += a_plus * pre_trace[pre_idx];
    }

    // LTD: Pre fires, post was recently active
    if (pre_fired[pre_idx] > 0u) {
        dw -= a_minus * post_trace[post_idx];
    }

    w = clamp(w + dw, w_min, w_max);
    weights[sid] = w;
}

// ============================================================================
// SPARSE ELIGIBILITY UPDATE
// ============================================================================
// Identical to update_eligibility but with active_indices indirection.
// Same flat-brain pattern: single trace/fired buffers for pre and post.

kernel void update_eligibility_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device float* eligibility          [[buffer(1)]],
    device const float* pre_trace      [[buffer(2)]],
    device const float* post_trace     [[buffer(3)]],
    device const uint* pre_fired       [[buffer(4)]],
    device const uint* post_fired      [[buffer(5)]],
    device const uint* pre_indices     [[buffer(6)]],
    device const uint* post_indices    [[buffer(7)]],
    constant float& decay              [[buffer(8)]],
    constant float& a_plus             [[buffer(9)]],
    constant float& a_minus            [[buffer(10)]],
    constant SlotRange& range          [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    uint pre_idx = pre_indices[sid];
    uint post_idx = post_indices[sid];

    float elig = eligibility[sid];

    // Decay eligibility
    elig *= decay;

    // STDP-like update to eligibility (not weights directly)
    if (post_fired[post_idx] > 0u) {
        elig += a_plus * pre_trace[pre_idx];
    }
    if (pre_fired[pre_idx] > 0u) {
        elig -= a_minus * post_trace[post_idx];
    }

    eligibility[sid] = elig;
}

// ============================================================================
// SPARSE REWARD STDP UPDATE
// ============================================================================
// Combined reward-modulated STDP: decay eligibility, STDP update, reward application.
// Identical to reward_stdp_update but with active_indices indirection.
// Same flat-brain pattern: single trace/fired buffers for pre and post.

kernel void reward_stdp_update_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device float* weights              [[buffer(1)]],
    device float* eligibility          [[buffer(2)]],
    device const float* pre_trace      [[buffer(3)]],
    device const float* post_trace     [[buffer(4)]],
    device const uint* pre_fired       [[buffer(5)]],
    device const uint* post_fired      [[buffer(6)]],
    device const uint* pre_indices     [[buffer(7)]],
    device const uint* post_indices    [[buffer(8)]],
    constant float& reward             [[buffer(9)]],
    constant float& elig_decay         [[buffer(10)]],
    constant float& a_plus             [[buffer(11)]],
    constant float& a_minus            [[buffer(12)]],
    constant float& w_min              [[buffer(13)]],
    constant float& w_max              [[buffer(14)]],
    constant float& learning_rate      [[buffer(15)]],
    constant SlotRange& range          [[buffer(16)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    uint pre_idx = pre_indices[sid];
    uint post_idx = post_indices[sid];

    float w = weights[sid];
    float elig = eligibility[sid];

    // 1. Decay eligibility
    elig *= elig_decay;

    // 2. Update eligibility based on STDP
    if (post_fired[post_idx] > 0u) {
        elig += a_plus * pre_trace[pre_idx];
    }
    if (pre_fired[pre_idx] > 0u) {
        elig -= a_minus * post_trace[post_idx];
    }

    // 3. Apply reward to weights
    float dw = reward * elig * learning_rate;
    w = clamp(w + dw, w_min, w_max);

    // 4. Store results
    weights[sid] = w;
    eligibility[sid] = elig;
}

// ============================================================================
// SPARSE APPLY REWARD
// ============================================================================
// Identical to apply_reward but with active_indices indirection.
// dw = reward * eligibility * learning_rate

kernel void apply_reward_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device float* weights              [[buffer(1)]],
    device float* eligibility          [[buffer(2)]],
    constant float& reward             [[buffer(3)]],
    constant float& w_min              [[buffer(4)]],
    constant float& w_max              [[buffer(5)]],
    constant float& learning_rate      [[buffer(6)]],
    constant SlotRange& range          [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    float w = weights[sid];
    float elig = eligibility[sid];

    float dw = reward * elig * learning_rate;
    w = clamp(w + dw, w_min, w_max);
    weights[sid] = w;
}

// ============================================================================
// SPARSE MULTI-CHEMICAL REWARD
// ============================================================================
// Identical to apply_multi_chemical_reward but with active_indices indirection.
// Formula: ach * da * (1 + ne*ne_mult) * (1 - serotonin*5ht_mult)

kernel void apply_multi_chemical_reward_sparse(
    device const uint* active_indices       [[buffer(0)]],
    device float* weights                   [[buffer(1)]],
    device float* eligibility               [[buffer(2)]],
    constant float& dopamine                [[buffer(3)]],
    constant float& norepinephrine          [[buffer(4)]],
    constant float& acetylcholine           [[buffer(5)]],
    constant float& serotonin               [[buffer(6)]],
    constant float& w_min                   [[buffer(7)]],
    constant float& w_max                   [[buffer(8)]],
    constant float& elig_decay              [[buffer(9)]],
    constant SlotRange& range               [[buffer(10)]],
    constant float& ne_multiplier           [[buffer(11)]],
    constant float& serotonin_multiplier    [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    float learning_gate = acetylcholine;
    float reward_signal = dopamine;
    float salience_boost = 1.0f + norepinephrine * ne_multiplier;
    float satisfaction_dampen = 1.0f - serotonin * serotonin_multiplier;

    float modulation = learning_gate * reward_signal * salience_boost * satisfaction_dampen;

    float dw = eligibility[sid] * modulation;
    float new_weight = weights[sid] + dw;
    weights[sid] = clamp(new_weight, w_min, w_max);

    eligibility[sid] *= elig_decay;
}

// ============================================================================
// SPARSE V2 TRANSMIT (NO DELAY) — Inhibition + STP + Indirection
// ============================================================================
// Same as synapse_transmit_v2_no_delay but with active_indices indirection:
//   gid indexes into active_indices, sid = active_indices[gid] is the real synapse ID.
// Features: inhibitory sign from neuron_type, STP modulation (facilitation * depression).

kernel void synapse_transmit_v2_no_delay_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device const uint* pre_fired       [[buffer(1)]],
    device const uint* pre_indices     [[buffer(2)]],
    device const uint* post_indices    [[buffer(3)]],
    device const float* weights        [[buffer(4)]],
    device atomic_float* post_current  [[buffer(5)]],
    device const uint* neuron_type     [[buffer(6)]],
    device const float* facilitation   [[buffer(7)]],
    device const float* depression     [[buffer(8)]],
    constant float& gain               [[buffer(9)]],
    constant SlotRange& range          [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    uint pre_idx = pre_indices[sid];
    if (pre_fired[pre_idx] > 0u) {
        uint post_idx = post_indices[sid];

        // STP-modulated effective weight
        float w_eff = weights[sid] * facilitation[sid] * depression[sid];

        // Inhibitory sign from pre-synaptic neuron type
        float sign = (neuron_type[pre_idx] == 1u) ? -1.0f : 1.0f;

        float current = w_eff * gain * sign;
        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// ============================================================================
// SPARSE V2 TRANSMIT (FULL) — Delays + Inhibition + STP + Indirection
// ============================================================================
// Same as synapse_transmit_v2 but with active_indices indirection.
// Reads delayed spike from spike_history circular buffer.
// Features: per-synapse delays, inhibitory sign, STP modulation.

kernel void synapse_transmit_v2_sparse(
    device const uint* active_indices  [[buffer(0)]],
    device const uint* pre_indices     [[buffer(1)]],
    device const uint* post_indices    [[buffer(2)]],
    device const float* weights        [[buffer(3)]],
    device atomic_float* post_current  [[buffer(4)]],
    device const uint* neuron_type     [[buffer(5)]],
    device const float* facilitation   [[buffer(6)]],
    device const float* depression     [[buffer(7)]],
    device const uint* spike_history   [[buffer(8)]],
    device const uint* delay_buffer    [[buffer(9)]],
    constant uint& history_length      [[buffer(10)]],
    constant uint& current_step        [[buffer(11)]],
    constant float& gain               [[buffer(12)]],
    constant SlotRange& range          [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sid;
    if (!resolve_slot(gid, range, active_indices, sid)) return;

    uint pre_idx = pre_indices[sid];
    uint delay = delay_buffer[sid];

    // Look up DELAYED spike from history circular buffer
    uint delayed_step = (current_step - delay + history_length) % history_length;
    uint history_idx = pre_idx * history_length + delayed_step;
    uint did_fire = spike_history[history_idx];

    if (did_fire > 0u) {
        uint post_idx = post_indices[sid];

        // STP-modulated effective weight
        float w_eff = weights[sid] * facilitation[sid] * depression[sid];

        // Inhibitory sign from pre-synaptic neuron type
        float sign = (neuron_type[pre_idx] == 1u) ? -1.0f : 1.0f;

        float current = w_eff * gain * sign;
        atomic_fetch_add_explicit(&post_current[post_idx], current, memory_order_relaxed);
    }
}

// Two-pass count_nonzero: pass1 reduces to per-group intermediates
kernel void sparse_count_nonzero_pass1(
    device const uint* input          [[buffer(0)]],
    device uint* output               [[buffer(1)]],
    constant uint& count              [[buffer(2)]],
    constant uint& elements_per_group [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup uint shared_counts[32 + SPARSE_TG_PAD];

    uint group_start = group_id * elements_per_group;
    uint group_end = min(group_start + elements_per_group, count);

    uint cnt = 0;
    for (uint idx = group_start + lid * SPARSE_REDUCE_N_READS; idx < group_end; idx += tg_size * SPARSE_REDUCE_N_READS) {
        for (uint i = 0; i < SPARSE_REDUCE_N_READS && idx + i < group_end; i++) {
            if (input[idx + i] != 0) {
                cnt += 1;
            }
        }
    }

    cnt = simd_sum(cnt);

    if (simd_lane == 0) {
        shared_counts[simd_group] = cnt;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint simd_groups = (tg_size + SPARSE_SIMD_SIZE - 1) / SPARSE_SIMD_SIZE;
    if (simd_group == 0) {
        uint val = (simd_lane < simd_groups) ? shared_counts[simd_lane] : 0u;
        val = simd_sum(val);

        if (lid == 0) {
            output[group_id] = val;
        }
    }
}
