// One SIMD group owns a distinct row. Commands contain observed sensory
// events only. A positive init means retain prior weights. Other values
// are the common offset earned before the first non-silent observation.
kernel void teach(device const uint *commands [[buffer(0)]],
                  device int *weights [[buffer(1)]],
                  device uint *motor [[buffer(2)]],
                  uint job [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    device const uint *header = commands + 4*job;
    uint id = header[0], first = header[2], count = header[3];
    int init = as_type<int>(header[1]);
    uint bits[6], active = 0;
    int strength = 2147483647;
    for (uint b = 0; b < 6; ++b) {
        uint ch = b*32 + lane;
        bool fires = false;
        if (ch < 180) {
            uint pos = 180*id + ch;
            int w = init > 0 ? weights[pos] : init;
            for (uint i = 0; i < count; ++i) {
                bool up = (commands[first + 6*i + b] & (1u << lane)) != 0;
                if (up) {
                    if (w < 2147483647) ++w;
                } else if (w > (-2147483647 - 1)) {
                    --w;
                }
            }
            weights[pos] = w;
            fires = w > 0;
            if (fires) {
                ++active;
                strength = min(strength, w);
            }
        }
        bits[b] = simd_or(fires ? (1u << lane) : 0u);
    }
    uint total = simd_sum(active);
    int weakest = simd_min(strength);
    // Clear the entire old projection on loss of support, including ties.
    if (lane == 0) motor[7*id] = total == 20 ? uint(weakest) : 0;
    if (lane < 6) motor[7*id+1+lane] = total == 20 ? bits[lane] : 0;
}
