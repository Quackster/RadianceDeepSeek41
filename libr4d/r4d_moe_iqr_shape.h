#pragma once

namespace r4d_iqr {

/* A class's parts must be whole tiles and normally whole trellis runs. DeepSeek
 * stores gate and up together as nine continuous runs. The second part starts
 * at row 2304, whose predecessor is row 2303. moe_iqr_kernel's tile() numbers
 * weight tiles across the entire class, so the midpoint needs no new seam. */
constexpr bool moe_parts_fit(long long n, long long k, long long parts, long long run,
                             long long experts, long long top_k) {
    if (parts <= 0 || parts > 255 || n <= 0 || run <= 0 || n % (16 * parts)) return false;
    if ((n / parts) % run == 0) return true;
    return parts == 2 && n == 4608 && k == 5120 && run == 512 && experts <= 384 && top_k == 6;
}

/* The low-rate packed map shares one weight decode across eight 16-row tiles.
 * Keep the run map for small chunks and other projections. Rows are routed
 * slots across all six choices, including slots outside the current cohort. */
constexpr bool low_pack_form(unsigned bits, unsigned L) {
    return (bits == 1 && L == 15) || (bits == 2 && (L == 15 || L == 16));
}

constexpr bool low_pack_shape(long long n, long long k, long long parts,
                              long long experts, long long top_k, long long rows) {
    return top_k == 6 && experts <= 64 && rows >= 6 * 4096 &&
           ((n == 4608 && k == 5120 && parts == 2) || (n == 5120 && k == 2304 && parts == 1));
}

}  // namespace r4d_iqr
