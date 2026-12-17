#pragma once

#include "rad_abi.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

/* Four equal spans of [Q_A | KV]. Rank 2 straddles the boundary. Pin the
 * split to what the untuned skinny GEMM selects on the UNSLICED matrix:
 * changing K reduction order would change rounded bf16 results. */
static inline int r4d_ds41_qkv_slice(const RadArgs* a, RadStream s, RadLaunchFn launch) {
    if (!a || !launch || !a->t || !a->p || a->n_t != 4 || a->rank < 0 || a->rank >= 4 ||
        (a->world_size != 4 && a->world_size != 6)) return RAD_E_INVAL;
    const char* dt = rad_args_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "bf16")) return RAD_E_UNSUPPORTED;
    const auto* t = a->t;
    const int64_t rows = t[0].shape[0];
    if (rows < 1 || rows > 6) return RAD_E_SHAPE;
    const int64_t height[] = { rows, 1280, 512, rows };
    for (int i = 0; i < 4; ++i) {
        const int width = i == 3 ? 448 : 5120;
        if (!t[i].data || (reinterpret_cast<uintptr_t>(t[i].data) & 15) ||
            t[i].rank != 2 || t[i].dtype != RAD_BF16 || t[i].shape[0] != height[i] ||
            t[i].shape[1] != width || t[i].stride[0] != width || t[i].stride[1] != 1)
            return RAD_E_SHAPE;
    }
    long long chain = 0;
    rad_args_geti(a, "chain", &chain);
    const int start = 448 * a->rank;
    for (int i = 1; i <= 2; ++i) {
        const int base = i == 1 ? 0 : 1280;
        const int lo = std::max(start, base);
        const int n = std::min(start + 448, i == 1 ? 1280 : 1792) - lo;
        if (n <= 0) continue;
        RadTensor ts[] = { t[0], t[i], t[3] };
        ts[1].data = static_cast<uint16_t*>(ts[1].data) + (lo - base) * 5120;
        ts[1].shape[0] = n;
        ts[2].data = static_cast<uint16_t*>(ts[2].data) + (lo - start);
        ts[2].shape[1] = n;
        const RadParam ps[] = { RAD_INT("M", rows), RAD_INT("N", n), RAD_INT("K", 5120),
                                RAD_STR("dtype", "bf16"), RAD_INT("sk", i == 1 ? 2 : 4),
                                RAD_INT("chain", chain) };
        RadArgs sub = *a;
        sub.t = ts; sub.n_t = 3; sub.p = ps; sub.n_p = 6;
        const int rc = launch(&sub, s);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}
