#include <metal_stdlib>
using namespace metal;

// Local arrivals use the same wheel on both builds. The optional extra
// storage is disjoint per stream and read only up to the published count.
#if SPILL > 0
#define ARRIVAL(i) ((i) < CAP ? due[i] : extra[now*SPILL + ((i)-CAP)])
#define WHEEL_MEMORY (mem_flags::mem_threadgroup | mem_flags::mem_device)
#else
#define ARRIVAL(i) due[i]
#define WHEEL_MEMORY mem_flags::mem_threadgroup
#endif

// One SIMD group per query. Packed graph addresses count uints. No random
// tie breaking: combine every maximal projection across the entire group.
kernel void frontier(device const uint *g [[buffer(0)]],
                     device const uint *inputs [[buffer(1)]],
                     device uint *trace [[buffer(2)]],
                     device uint4 *stats [[buffer(3)]],
                     constant uint &ticks [[buffer(4)]],
#ifdef LIVE_ROWS
                     device const uint *motor [[buffer(5)]],
#endif
#if SPILL > 0
                     device uint *overflowSlots [[buffer(6)]],
#endif
                     uint stream [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]],
                     uint width [[threads_per_simdgroup]]) {
#if SPILL > 0
    device uint *extra = overflowSlots + stream*DELAYS*SPILL;
#endif
    threadgroup uint wheel[DELAYS * CAP];
    threadgroup atomic_uint sizes[DELAYS];
    for (uint i = lane; i < DELAYS; i += width)
        atomic_store_explicit(&sizes[i], 0u, memory_order_relaxed);
    uint candidates = 0, packets = 0, visits = 0;
    bool overflow = false;
    for (uint tick = 0; tick < ticks; ++tick) {
        threadgroup_barrier(WHEEL_MEMORY);
        uint now = tick % DELAYS;
        uint base = 6 * (stream * ticks + tick);
        uint stimulus[6], output[6] = {};
        bool clamped = false;
        for (uint j = 0; j < 6; ++j) {
            stimulus[j] = inputs[base+j];
            clamped |= stimulus[j] != 0;
        }
        uint best = 0;
        uint n = atomic_load_explicit(&sizes[now], memory_order_relaxed);
        if (!clamped && n) {
            threadgroup uint *due = wheel + now * CAP;
            for (uint i = 0; i < n; ++i) {
                uint p = ARRIVAL(i), first = g[p+1], count = g[p+2];
                for (uint k = lane; k < count; k += width) {
                    ++visits;
#ifdef LIVE_ROWS
                    uint edge = first + 2*k;
                    device const uint *projection = motor + 7*g[edge+1];
#else
                    uint edge = first + 8*k;
                    device const uint *projection = g + edge + 1;
#endif
                    uint partner = g[edge];
                    bool fires = partner == 0;
                    for (uint m = 0; !fires && m < n; ++m)
                        fires = ARRIVAL(m) == partner;
                    if (!fires) continue;
                    uint strength = projection[0];
                    if (strength >= best) {
                        for (uint j = 0; j < 6; ++j)
                            output[j] = (strength > best ? 0u : output[j]) | projection[1+j];
                        best = strength;
                    }
                }
            }
            uint top = simd_max(best);
            for (uint j = 0; j < 6; ++j)
                output[j] = simd_or(best == top ? output[j] : 0u);
        }
        // Consume before refilling, including paths exactly one wheel long.
        threadgroup_barrier(WHEEL_MEMORY);
        if (lane == 0) {
            atomic_store_explicit(&sizes[now], 0u, memory_order_relaxed);
            for (uint j = 0; j < 6; ++j) trace[base+j] = output[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 6; ++j) {
            uint bits = clamped ? stimulus[j] : output[j];
#ifdef SPLIT_BITS
            // Each lane owns the directory for its bit of the current word.
            bits &= 1u << lane;
            const uint startCandidate = 0, stride = 1;
#else
            const uint startCandidate = lane, stride = width;
#endif
            while (bits) {
                uint key = 2 * (32*j + ctz(bits));
                bits &= bits - 1;
                uint first = g[key], count = g[key+1];
                for (uint k = startCandidate; k < count; k += stride) {
                    ++candidates;
                    uint a = first + 8*k;
                    bool fires = true;
                    for (uint b = 0; b < 6; ++b) {
                        uint required = g[a+b];
                        fires &= ((clamped ? stimulus[b] : output[b]) & required) == required;
                    }
                    if (!fires) continue;
                    uint start = g[a+6], len = g[a+7];
                    for (uint m = 0; m < len; ++m) {
                        uint p = start + 3*m;
#ifdef LIVE_ROWS
                        if (!g[p]) continue;
#endif
                        uint slot = (now + g[p]) % DELAYS;
                        uint dst = atomic_fetch_add_explicit(&sizes[slot], 1u, memory_order_relaxed);
                        if (dst < CAP) wheel[slot*CAP+dst] = p;
#if SPILL > 0
                        else if (dst < CAP + SPILL) extra[slot*SPILL + (dst-CAP)] = p;
#endif
                        else overflow = true;
                        ++packets;
                    }
                }
            }
        }
        if (simd_any(overflow)) {
            if (lane == 0) stats[stream] = uint4(0,0,0,1);
            return;
        }
    }
    uint4 totals = uint4(simd_sum(candidates),simd_sum(packets),simd_sum(visits),0);
    if (lane == 0) stats[stream] = totals;
}
