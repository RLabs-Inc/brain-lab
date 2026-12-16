#include <metal_stdlib>
using namespace metal;

// Each lane owns one assembly. For a source id s and a delay d the tap is
// (d-1)*32+s. All lanes execute every shuffle, including in the last block.
inline bool arrived(uint history, uint tap) {
    uint record = simd_shuffle(history, ushort(tap & 31u));
    return ((record >> (tap >> 5)) & 1u) != 0;
}

kernel void lanes(device const uint *g [[buffer(0)]],
                  device const uint *inputs [[buffer(1)]],
                  device uint *trace [[buffer(2)]],
                  device uint4 *stats [[buffer(3)]],
                  constant uint &ticks [[buffer(4)]],
                  uint stream [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    device const uint *ranges = g + 8*32;
    uint edges = ranges[2*32*DELAYS];
    device const uint *pairs = ranges + 2*32*DELAYS + 1;
    device const uint *motor = pairs + edges;
    uint required[6], anyBit = 0;
    for (uint b=0; b<6; ++b) {
        required[b] = g[6*lane+b];
        anyBit |= required[b];
    }
    uint occupied = g[6*32+lane], senders = g[7*32+lane];
    uint history = 0, future = 0, candidates = 0, packets = 0, visits = 0;
    for (uint t=0; t<ticks; ++t) {
        uint base = 6*(stream*ticks+t);
        uint stimulus[6], output[6] = {}, best = 0;
        bool clamp = false;
        for (uint b=0; b<6; ++b) {
            stimulus[b]=inputs[base+b];
            clamp |= stimulus[b] != 0;
        }
        if (!clamp) {
            uint pending = occupied & history;
#if ADAPTIVE
            // At least one block to enumerate and one to examine each
            // due list. This cost estimate changes work, never votes.
            bool scan = 2*simd_sum(popcount(pending)) >= (edges+31)/32;
#else
            const bool scan = !SPARSE;
#endif
            bool once = scan;
            while (once || (!scan && simd_any(pending!=0u))) {
                once = false;
                uint start = 0, count = edges;
                if (!scan) {
                    uint owner = simd_min(pending ? lane : 32u);
                    uint delay = ctz(simd_shuffle(pending, ushort(owner)));
                    if (owner==lane) pending &= pending-1;
                    uint key = 2*(delay*32+owner);
                    start = ranges[key];
                    count = ranges[key+1];
                }
                for (uint j=0; j<count; j+=32) {
                    bool valid = j+lane < count;
                    uint i=start + min(j+lane,count-1);
                    uint pair = pairs[i];
                    bool partner = arrived(history, pair>>16);
                    if (scan) partner &= arrived(history, pair&65535u);
                    visits += uint(valid);
                    if (valid && partner) {
                        device const uint *p = motor + 7*i;
                        uint weight = p[0];
                        if (weight>=best) {
                            for (uint b=0; b<6; ++b)
                                output[b]=(weight>best ? 0u : output[b]) | p[b+1];
                            best=weight;
                        }
                    }
                }
            }
            uint top = simd_max(best);
            for (uint b=0; b<6; ++b)
                output[b]=simd_or(best==top ? output[b] : 0u);
        }
        bool fires=anyBit!=0;
        for (uint b=0; b<6; ++b) {
            if (lane==b) trace[base+b]=output[b];
            uint spikes = clamp ? stimulus[b] : output[b];
            fires &= (spikes & required[b])==required[b];
        }
        candidates += uint(anyBit!=0);
        history = (history<<1) | uint(fires);
        // Separately keep the original capacity contract. Lane d counts
        // arrivals due d+1 ticks from now, including beyond the readout.
        uint matched = simd_or(fires ? 1u<<lane : 0u);
        uint sent = popcount(matched & senders);
        packets += sent;
        uint shifted = simd_shuffle_down(future, 1u);
        future = (lane+1<DELAYS ? shifted : 0u)+sent;
        if (simd_any(future>CAP)) {
            if (lane==0) stats[stream]=uint4(0,0,0,1);
            return;
        }
    }
    uint4 totals=uint4(simd_sum(candidates),simd_sum(packets),simd_sum(visits),0);
    if (lane==0) stats[stream]=totals;
}
