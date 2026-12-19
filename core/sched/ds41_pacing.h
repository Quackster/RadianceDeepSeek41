#pragma once
#include <algorithm>
#include <cstdint>

namespace rad::ds41_pacing {

// Fit at least a quantum into the remaining allowance. The caller still
// applies the actual token budget and any stricter explicit chunk limit.
inline int64_t restore_rows(int64_t pos, int64_t target_ms, int64_t planned, int64_t quantum) {
    const int64_t rows = pos < 196608 ? 832 : pos < 262144 ? 704 : pos < 524288 ? 512 : 256;
    const int64_t limit = rows * std::clamp<int64_t>(target_ms, 0, 920) / 920;
    return std::max<int64_t>(1, (limit - planned) / quantum) * quantum;
}

// Bound a deep prefix's first mixed step before the timing controller
// has seen the new context length. Rows include attention over the prefix.
inline int64_t initial(int64_t pos, int64_t ms, int64_t cap, int64_t quantum) {
    if (pos < 131072 || ms <= 0 || cap < quantum) return cap;
    const double rows = double(ms) / (0.34 + 0.00000082 * double(pos));
    if (rows >= double(cap)) return cap;
    return std::max<int64_t>(1, int64_t(rows) / quantum) * quantum;
}

// The configured automatic share remains an upper bound. More live
// writers lengthen the next burst. Do not defer prefill indefinitely.
inline int64_t turns(double elapsed, double decode, double share, bool deep,
                     int64_t limit, int prompts, int writers) {
    if (!(elapsed > 0) || !(share > 0) || limit < 1) return 0;
    if (!(decode > 0)) return 1;
    const int extra = std::clamp(prompts, 1, 4) - 1;
    const int occupied = std::clamp(writers, 3, 7) - 3;
    const double ratio = writers >= 2 ? 1.05 + .05 * extra + .075 * occupied : .85;
    const double n = elapsed * std::min(share, deep ? 1.5 : ratio) / decode;
    const int64_t cap = deep ? limit : std::min<int64_t>(30, limit);
    return n >= double(cap) ? cap : std::max<int64_t>(1, int64_t(n));
}
}  // namespace rad::ds41_pacing
