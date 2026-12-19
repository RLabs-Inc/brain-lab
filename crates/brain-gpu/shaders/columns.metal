#include <metal_stdlib>
using namespace metal;

// SHARE is both the number of lanes per column and SIMD groups per request.
// All 8 candidates of one column are inside a single SIMD group.
struct Params { uint width, seed, length, rows, teach, plastic, trace; };
struct Cell { uint source, state; };

inline uint mix32(uint x) {
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    return x^(x>>16);
}

inline uint decide(uint vote) {
    uint support=0;
    for (ushort j=0; j<32; ++j) {
        uint other=simd_shuffle(vote,j);
        support+=uint(vote!=256 && other==vote);
    }
    uint top=simd_max(support);
    uint low=simd_min(support==top ? vote : 256u);
    uint high=simd_max(support==top ? vote : 0u);
    return top>=2 && low==high ? low : 256u;
}

kernel void columns(constant Params &p [[buffer(0)]],
    device Cell *population [[buffer(1)]],
    device const uchar *events [[buffer(2)]],
    device const uchar *teachers [[buffer(3)]],
    device uint *predictions [[buffer(4)]],
    device uint *trace [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if SHARE > 1
    // Only the last column of each SIMD group sends to another group.
    // Alternating banks keep a fast group from overwriting a pending read.
    threadgroup uint boundary[2][SHARE];
    threadgroup uint votes[32];
#endif
    uint col=(32*simd+lane)/SHARE;
    uint worker=lane%SHARE;
    uint salt=mix32(p.seed^(col*0x9e3779b9u));
    uint w=p.width;
    device Cell *bank=population+col*w;
    uint end=p.teach ? p.rows : group+1;
    for (uint row=group; row<end; ++row) {
        uint active=w;
        for (uint t=0; t<p.length; ++t) {
            uint prev=active;
            uint neighbor=simd_shuffle(prev,ushort((lane+32-SHARE)&31));
#if SHARE > 1
            if (t!=0) {
                if (lane==31) boundary[t&1][simd]=prev;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane<SHARE) neighbor=boundary[t&1][(simd+SHARE-1)%SHARE];
            }
#endif
            uint signal=uint(events[row*p.length+t])*0x85ebca6bu;
            if (neighbor!=w) signal^=mix32(neighbor^0xbb67ae85u);
            uint first=mix32(prev^salt);
            uint stride=mix32(first^0x243f6a88u)|1u;
            // Lowest branch wins a tied drive. Rank zero means silence.
            uint rank=0;
            #pragma unroll
            for (uint j=worker; j<8; j+=SHARE) {
                uint id=(first+j*stride)&(w-1);
                int drive=int(mix32(id^salt^signal)>>24);
                if (p.plastic) {
                    Cell c=bank[id];
                    if (c.source!=prev) drive-=32*int((c.state>>10)&3);
                }
                if (drive>=96) rank=max(rank,(uint(drive)<<3)|(7-j));
            }
            #pragma unroll
            for (ushort step=1; step<SHARE; step*=2)
                rank=max(rank,simd_shuffle_xor(rank,step));
            uint branch=7-(rank&7);
            active=rank ? (first+branch*stride)&(w-1) : w;
            if (p.trace && worker==0) trace[(row*p.length+t)*32+col]=active;
            // Only the lane which read the winning address can write it.
            // Distinct branches have distinct addresses (odd stride).
            if (p.teach && rank && branch%SHARE==worker) {
                Cell c=bank[active];
                if (p.plastic) {
                    uint s=(c.state>>10)&3;
                    if (!s) c.source=prev;
                    uint next=c.source==prev ? min(s+1,3u) : s-1;
                    if (!next) c.source=0;
                    c.state=(c.state&~(3u<<10))|(next<<10);
                }
                c.state|=1u<<12;
                bank[active]=c;
            }
#if SHARE > 1
            if (p.teach) simdgroup_barrier(mem_flags::mem_device);
#endif
        }
        uint state=0;
        if (worker==0 && active!=w) state=bank[active].state;
        uint vote=(state&(3u<<8)) ? state&255 : 256;
#if SHARE > 1
        if (worker==0) votes[col]=vote;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd==0) {
            uint prediction=decide(votes[lane]);
            if (!lane) predictions[row]=prediction;
        }
#else
        uint prediction=decide(vote);
        if (!lane) predictions[row]=prediction;
#endif
        if (p.teach) {
            // Seal the decision before exposing its target to the update.
#if SHARE > 1
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#else
            simdgroup_barrier(mem_flags::mem_device);
#endif
            if (worker==0 && active!=w) {
                uint y=teachers[row];
                uint s=(state>>8)&3;
                bool same=!s || (state&255)==y;
                uint next=same ? min(s+1,3u) : s-1;
                uint port=!next ? 0 : (same ? y : state&255);
                bank[active].state=(state&~1023u)|(1u<<13)|(next<<8)|port;
            }
#if SHARE > 1
            simdgroup_barrier(mem_flags::mem_device);
#endif
        }
    }
}
