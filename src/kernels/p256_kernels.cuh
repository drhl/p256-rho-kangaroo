#pragma once

#include "field/fe_p256_mont.cuh"
#include "field/fe_p256_solinas.cuh"

namespace p256 {

#ifdef __CUDACC__

// ===========================================================================
// 32-bit walk metadata helpers (exact mirror of fe_p256_cpu.hpp)
// ===========================================================================
__device__ __forceinline__ u32 dev_pack_meta(u32 esc, u32 snap_x22, u32 snap_cnt, u32 snap_lg2) {
    return (esc & 1u)
         | ((snap_x22 & 0x3FFFFFu) << 1)
         | ((snap_cnt & 0x3Fu) << 23)
         | ((snap_lg2 & 0x7u) << 29);
}

__device__ __forceinline__ u32 dev_unpack_esc(u32 m)      { return m & 1u; }
__device__ __forceinline__ u32 dev_unpack_snap_x22(u32 m) { return (m >> 1) & 0x3FFFFFu; }
__device__ __forceinline__ u32 dev_unpack_snap_cnt(u32 m) { return (m >> 23) & 0x3Fu; }
__device__ __forceinline__ u32 dev_unpack_snap_lg2(u32 m) { return (m >> 29) & 0x7u; }

// ===========================================================================
// Cold-path exact affine doubling and special addition on NIST P-256 (a = -3)
// ===========================================================================
template <typename Fe>
__device__ __forceinline__ void ec_double_cold_p256(fe_p256 x, fe_p256 y, fe_p256& nx, fe_p256& ny) {
    // a = -3 => numerator = 3*(x^2 - 1) in active domain (1 = Fe::one())
    fe_p256 x2m1 = fe_p256_sub_b_norm(Fe::sqr(x), Fe::one());
    fe_p256 num  = fe_p256_add(fe_p256_add(x2m1, x2m1), x2m1);
    fe_p256 den  = fe_p256_norm(fe_p256_add(y, y));
    fe_p256 lam  = Fe::mul(num, Fe::inv(den));
    fe_p256 x2s  = fe_p256_norm(fe_p256_add(x, x));
    nx = fe_p256_norm(fe_p256_sub_b_norm(Fe::sqr(lam), x2s));
    ny = fe_p256_norm(fe_p256_sub_b_norm(Fe::mul(lam, fe_p256_sub_b_norm(x, nx)), y));
}

#ifdef P256_ENABLE_CORNER_COUNTERS
__device__ unsigned long long g_p256_corner_inf_in     = 0ULL;
__device__ unsigned long long g_p256_corner_double     = 0ULL;
__device__ unsigned long long g_p256_corner_inv_to_inf = 0ULL;
#endif

template <typename Fe>
__device__ __forceinline__ void ec_add_special_cold_p256(
        fe_p256 x, fe_p256 y, fe_p256 qx, fe_p256 qy, fe_p256& nx, fe_p256& ny) {
    if (fe_p256_is_zero(x) && fe_p256_is_zero(y)) {
#ifdef P256_ENABLE_CORNER_COUNTERS
        atomicAdd(&g_p256_corner_inf_in, 1ULL);
#endif
        nx = qx;
        ny = qy;
    } else if (fe_p256_eq(y, qy) && !fe_p256_is_zero(y)) {
#ifdef P256_ENABLE_CORNER_COUNTERS
        atomicAdd(&g_p256_corner_double, 1ULL);
#endif
        ec_double_cold_p256<Fe>(x, y, nx, ny);
    } else {
#ifdef P256_ENABLE_CORNER_COUNTERS
        atomicAdd(&g_p256_corner_inv_to_inf, 1ULL);
#endif
        nx = fe_p256{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        ny = fe_p256{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    }
}

// ===========================================================================
// Post-inversion Z/2 update helper shared across P0, P1, P2, P3
//   - Affine point addition + Z/2 negation canonicalization (even y)
//   - Stateless deferred 2-cycle escape (trigger_esc)
//   - 22-bit Brent trap filter (two-stage confirmation via TrapFlags[wid] = 2u)
//   - DP counter emission
// ===========================================================================
template <typename Fe>
__device__ __forceinline__ void p256_finish_step(
        fe_p256& x, fe_p256& y, u32& meta,
        fe_p256 inv_d, bool z_special, int idx,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        uint8_t* __restrict__ TrapFlags,
        u64* __restrict__ dpc,
        long wid, u32 kmask, u32 dpmask) {
    fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
    fe_p256 qy = fe_p256_ldg_tbl(GY, idx);

    fe_p256 nx, ny;
    if (!z_special) {
        fe_p256 dy   = fe_p256_sub_b_norm(qy, y);
        fe_p256 lam  = Fe::mul(dy, inv_d);
        fe_p256 lam2 = Fe::sqr(lam);
        nx = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_sub_b_norm(lam2, x), qx));
        ny = fe_p256_norm(fe_p256_sub_b_norm(Fe::mul(lam, fe_p256_sub_b_norm(x, nx)), y));
    } else {
        ec_add_special_cold_p256<Fe>(x, y, qx, qy, nx, ny);
    }

    fe_p256 xc, yc;
    u32 changed;
    canon_neg_p256(nx, ny, xc, yc, changed);

    u32 esc   = dev_unpack_esc(meta);
    u32 h_new = hash_x32_p256(xc);
    bool trigger_esc = (esc == 0u) && (changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));

    if (trigger_esc) {
        meta |= 1u;
    } else {
        u32 snap_x22 = dev_unpack_snap_x22(meta);
        u32 snap_cnt = dev_unpack_snap_cnt(meta);
        u32 snap_lg2 = dev_unpack_snap_lg2(meta);
        u32 cur_x22  = xc.v0 & 0x3FFFFFu;

        if (cur_x22 == snap_x22 && snap_cnt > 0u) {
            if (TrapFlags != nullptr) TrapFlags[wid] = 2u;
            snap_x22 = cur_x22;
            snap_cnt = 0u;
            snap_lg2 = 0u;
        } else {
            snap_cnt += 1u;
            if (snap_cnt >= (1u << snap_lg2)) {
                snap_x22 = cur_x22;
                snap_cnt = 0u;
                if (snap_lg2 < 5u) snap_lg2 += 1u;
            }
        }

        x    = xc;
        y    = yc;
        meta = dev_pack_meta(0u, snap_x22, snap_cnt, snap_lg2);

        if ((xc.v0 & dpmask) == 0u && !(fe_p256_is_zero(xc) && fe_p256_is_zero(yc))) {
            if (dpc != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(dpc), 1ULL);
            }
        }
    }
}

// ===========================================================================
// 1. L2-SoA & L2-Resident SoA Batched-Affine Z/2 Pollard Rho Kernel
//    Covers:
//      P0_solinas_l2soa    (SolinasTraits, DRAM-bound M=128)
//      P1_mont_l2soa       (MontTraits,    DRAM-bound M=128)
//      P2_mont_l2resident  (MontTraits,    L2-Resident <=110 MiB < 128 MiB L2)
//      P2_solinas_l2res    (SolinasTraits, L2-Resident control)
// ===========================================================================
template <typename Fe, int BDIM, int MIN_BLKS>
__global__ __launch_bounds__(BDIM, MIN_BLKS) void k_walk_p256_l2soa_t(
        uint4* __restrict__ Xa, uint4* __restrict__ Ya,
        uint4* __restrict__ Pref, u32* __restrict__ Meta,
        uint8_t* __restrict__ TrapFlags,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        u64* __restrict__ dpc,
        long B, int M, int K, int n_esc, int T, int log2dp) {
    long tid = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= B) return;

    const long W       = static_cast<long>(M) * B;
    const u32 kmask    = static_cast<u32>(K - 1);
    const u32 escmask  = static_cast<u32>(n_esc - 1);
    const u32 dpmask   = (log2dp >= 32) ? 0xFFFFFFFFu : ((1u << log2dp) - 1u);

    for (int t = 0; t < T; ++t) {
        fe_p256 acc = Fe::one();
        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            long wid = static_cast<long>(m) * B + tid;
            fe_p256 x = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y = fe_p256_load_soa(Ya, wid, W);
            u32 meta = Meta[wid];
            u32 esc  = dev_unpack_esc(meta);
            u32 h    = hash_x32_p256(x);
            int idx  = esc ? (K + static_cast<int>((h >> 16) & escmask))
                           : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z   = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));
            fe_p256 de = z ? Fe::one() : dx;
            acc = (m == 0) ? de : Fe::mul(acc, de);
            if (m < M - 1) {
                fe_p256_store_soa(Pref, wid, W, acc);
            }
        }

        fe_p256 inv_all = Fe::inv(acc);

        #pragma unroll 1
        for (int m = M - 1; m >= 0; --m) {
            long wid = static_cast<long>(m) * B + tid;
            fe_p256 x  = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y  = fe_p256_load_soa(Ya, wid, W);
            u32 meta = Meta[wid];
            u32 esc  = dev_unpack_esc(meta);
            u32 h    = hash_x32_p256(x);
            int idx  = esc ? (K + static_cast<int>((h >> 16) & escmask))
                           : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z   = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));

            fe_p256 inv_d;
            if (m == 0) {
                inv_d = inv_all;
            } else {
                fe_p256 pf = fe_p256_load_soa(Pref, wid - B, W);
                inv_d = Fe::mul(inv_all, pf);
                if (!z) {
                    inv_all = Fe::mul(inv_all, dx);
                }
            }

            p256_finish_step<Fe>(x, y, meta, inv_d, z, idx, GX, GY, TrapFlags, dpc, wid, kmask, dpmask);
            fe_p256_store_soa(Xa, wid, W, x);
            fe_p256_store_soa(Ya, wid, W, y);
            Meta[wid] = meta;
        }
    }
}

// ===========================================================================
// 2. P3 Zero-DRAM Cooperative SMEM Kernel (All-SMEM & Hybrid, 0 B DRAM hot loop!)
//    - Active walker coordinates (x, y) live 100% in registers (W_REG) + SMEM (W_SMEM)
//    - Lane-striped sP & sPrefG -> ZERO SMEM bank conflicts
//    - Zero sThrPref SMEM (recomputes de_0 / de_1 on backward pass for W_TOT in {2, 3}),
//      enabling M_eff = 32..48 inside 97,280 B < 101,376 B sm_120 SMEM limit!
//    - Strict `#pragma unroll 1` on walker & group loops -> 0 B stack, 0 B spills!
// ===========================================================================
template <typename Fe, int BDIM, int W_REG, int W_SMEM, int K_INV_WARPS, int MIN_BLKS>
__global__ __launch_bounds__(BDIM, MIN_BLKS) void k_walk_p256_coop_smem_t(
        uint4* __restrict__ Xa, uint4* __restrict__ Ya,
        u32* __restrict__ Meta, uint8_t* __restrict__ TrapFlags,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        u64* __restrict__ dpc,
        int K, int n_esc, int T, int log2dp) {
    static_assert(W_REG >= 0 && W_REG <= 1, "W_REG must be 0 or 1 for 256-bit");
    static_assert(W_SMEM >= 1 && (W_REG + W_SMEM) >= 2 && (W_REG + W_SMEM) <= 3,
                  "W_TOT = W_REG + W_SMEM must be 2 or 3");
    static_assert(BDIM % (32 * K_INV_WARPS) == 0, "BDIM must be divisible by 32 * K_INV_WARPS");

    constexpr int W_TOT    = W_REG + W_SMEM;
    constexpr int N_WARPS  = BDIM / 32;
    constexpr int G_THR    = N_WARPS / K_INV_WARPS;
    constexpr int INV_THR  = K_INV_WARPS * 32;
    constexpr int G_STRIDE = BDIM - INV_THR;

    extern __shared__ uint4 smem[];
    const int ltid = threadIdx.x;
    const long B   = static_cast<long>(gridDim.x) * BDIM;
    const long tid = static_cast<long>(blockIdx.x) * BDIM + ltid;
    const long W   = static_cast<long>(W_TOT) * B;

    // Split-SoA SMEM layout (every uint4 access has 0 bank conflicts)
    uint4* sP     = smem;                                       // 2 * BDIM uint4
    uint4* sPrefG = sP + 2 * BDIM;                              // 2 * G_STRIDE uint4
    uint4* sX     = sPrefG + 2 * G_STRIDE;                      // 2 * W_SMEM * BDIM uint4
    uint4* sY     = sX + 2 * W_SMEM * BDIM;                     // 2 * W_SMEM * BDIM uint4

    fe_p256 rx0{}, ry0{};
    u32 meta0 = 0u, meta1 = 0u, meta2 = 0u;

    auto get_meta = [&](int w) -> u32 {
        if constexpr (W_TOT == 2) {
            return (w == 0) ? meta0 : meta1;
        } else {
            return (w == 0) ? meta0 : ((w == 1) ? meta1 : meta2);
        }
    };
    auto set_meta = [&](int w, u32 val) {
        if constexpr (W_TOT == 2) {
            if (w == 0) meta0 = val; else meta1 = val;
        } else {
            if (w == 0) meta0 = val;
            else if (w == 1) meta1 = val;
            else meta2 = val;
        }
    };

    if constexpr (W_REG == 1) {
        rx0 = fe_p256_load_soa(Xa, tid, W);
        ry0 = fe_p256_load_soa(Ya, tid, W);
        meta0 = Meta[tid];
    }
    #pragma unroll 1
    for (int ws = 0; ws < W_SMEM; ++ws) {
        int w = W_REG + ws;
        long wid = static_cast<long>(w) * B + tid;
        fe_p256 x = fe_p256_load_soa(Xa, wid, W);
        fe_p256 y = fe_p256_load_soa(Ya, wid, W);
        fe_p256_store_smem(sX + 2 * ws * BDIM, ltid, BDIM, x);
        fe_p256_store_smem(sY + 2 * ws * BDIM, ltid, BDIM, y);
        set_meta(w, Meta[wid]);
    }

    auto load_w_xy = [&](int w, fe_p256& ox, fe_p256& oy) {
        if constexpr (W_REG == 1) {
            if (w == 0) { ox = rx0; oy = ry0; return; }
        }
        int ws = w - W_REG;
        ox = fe_p256_load_smem(sX + 2 * ws * BDIM, ltid, BDIM);
        oy = fe_p256_load_smem(sY + 2 * ws * BDIM, ltid, BDIM);
    };

    auto store_w_xy = [&](int w, fe_p256 ix, fe_p256 iy) {
        if constexpr (W_REG == 1) {
            if (w == 0) { rx0 = ix; ry0 = iy; return; }
        }
        int ws = w - W_REG;
        fe_p256_store_smem(sX + 2 * ws * BDIM, ltid, BDIM, ix);
        fe_p256_store_smem(sY + 2 * ws * BDIM, ltid, BDIM, iy);
    };

    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(n_esc - 1);
    const u32 dpmask  = (log2dp >= 32) ? 0xFFFFFFFFu : ((1u << log2dp) - 1u);

    auto compute_de = [&](int w, u32 z_mask) -> fe_p256 {
        if (((z_mask >> w) & 1u) != 0u) return Fe::one();
        fe_p256 x, y;
        load_w_xy(w, x, y);
        u32 esc = dev_unpack_esc(get_meta(w));
        u32 h   = hash_x32_p256(x);
        int idx = esc ? (K + static_cast<int>((h >> 16) & escmask))
                      : static_cast<int>(h & kmask);
        fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
        return fe_p256_sub_b_norm(qx, x);
    };

    for (int t = 0; t < T; ++t) {
        u32 z_mask = 0u;
        fe_p256 acc = Fe::one();

        #pragma unroll 1
        for (int w = 0; w < W_TOT; ++w) {
            fe_p256 x, y;
            load_w_xy(w, x, y);
            u32 esc = dev_unpack_esc(get_meta(w));
            u32 h   = hash_x32_p256(x);
            int idx = esc ? (K + static_cast<int>((h >> 16) & escmask))
                          : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z   = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));
            if (z) z_mask |= (1u << w);
            fe_p256 de = z ? Fe::one() : dx;
            acc = (w == 0) ? de : Fe::mul(acc, de);
        }

        fe_p256_store_smem(sP, ltid, BDIM, acc);
        __syncthreads();

        // Cooperative lane-striped batch inversion across G_THR warps per inversion warp
        if (ltid < INV_THR) {
            const int inv_warp = ltid >> 5;
            const int lane     = ltid & 31;
            const int w_base   = inv_warp * G_THR;
            auto slot = [w_base, lane](int j) -> int {
                return ((w_base + j) << 5) | lane;
            };
            auto pslot = [inv_warp, lane](int j) -> int {
                return ((inv_warp * (G_THR - 1) + j) << 5) | lane;
            };

            fe_p256 gacc = fe_p256_load_smem(sP, slot(0), BDIM);
            if constexpr (G_THR > 1) {
                fe_p256_store_smem(sPrefG, pslot(0), G_STRIDE, gacc);
                #pragma unroll 1
                for (int j = 1; j < G_THR; ++j) {
                    fe_p256 v = fe_p256_load_smem(sP, slot(j), BDIM);
                    gacc = Fe::mul(gacc, v);
                    if (j < G_THR - 1) {
                        fe_p256_store_smem(sPrefG, pslot(j), G_STRIDE, gacc);
                    }
                }
            }
            fe_p256 ginv = Fe::inv(gacc);
            if constexpr (G_THR > 1) {
                #pragma unroll 1
                for (int j = G_THR - 1; j >= 1; --j) {
                    fe_p256 v  = fe_p256_load_smem(sP, slot(j), BDIM);
                    fe_p256 pj = fe_p256_load_smem(sPrefG, pslot(j - 1), G_STRIDE);
                    fe_p256_store_smem(sP, slot(j), BDIM, Fe::mul(ginv, pj));
                    ginv = Fe::mul(ginv, v);
                }
            }
            fe_p256_store_smem(sP, slot(0), BDIM, ginv);
        }
        __syncthreads();

        fe_p256 inv_all = fe_p256_load_smem(sP, ltid, BDIM);
        #pragma unroll 1
        for (int w = W_TOT - 1; w >= 0; --w) {
            fe_p256 x, y;
            load_w_xy(w, x, y);
            u32 m_w = get_meta(w);
            bool z  = ((z_mask >> w) & 1u) != 0u;
            u32 esc = dev_unpack_esc(m_w);
            u32 h   = hash_x32_p256(x);
            int idx = esc ? (K + static_cast<int>((h >> 16) & escmask))
                          : static_cast<int>(h & kmask);

            fe_p256 inv_d;
            if (w == 0) {
                inv_d = inv_all;
            } else {
                fe_p256 pf;
                if (w == 1) {
                    pf = compute_de(0, z_mask);
                } else {
                    // w == 2: recompute de_0 * de_1 (0 B sThrPref SMEM!)
                    pf = Fe::mul(compute_de(0, z_mask), compute_de(1, z_mask));
                }
                inv_d = Fe::mul(inv_all, pf);
                if (!z) {
                    fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
                    fe_p256 dx = fe_p256_sub_b_norm(qx, x);
                    inv_all = Fe::mul(inv_all, dx);
                }
            }

            long wid = static_cast<long>(w) * B + tid;
            p256_finish_step<Fe>(x, y, m_w, inv_d, z, idx, GX, GY, TrapFlags, dpc, wid, kmask, dpmask);
            set_meta(w, m_w);
            store_w_xy(w, x, y);
        }
        __syncthreads();
    }

    if constexpr (W_REG == 1) {
        fe_p256_store_soa(Xa, tid, W, rx0);
        fe_p256_store_soa(Ya, tid, W, ry0);
        Meta[tid] = meta0;
    }
    #pragma unroll 1
    for (int ws = 0; ws < W_SMEM; ++ws) {
        int w = W_REG + ws;
        long wid = static_cast<long>(w) * B + tid;
        fe_p256 x = fe_p256_load_smem(sX + 2 * ws * BDIM, ltid, BDIM);
        fe_p256 y = fe_p256_load_smem(sY + 2 * ws * BDIM, ltid, BDIM);
        fe_p256_store_soa(Xa, wid, W, x);
        fe_p256_store_soa(Ya, wid, W, y);
        Meta[wid] = get_meta(w);
    }
}

template <int BDIM, int W_SMEM, int K_INV_WARPS>
constexpr size_t coop_smem_bytes_p256() {
    constexpr int INV_THR  = K_INV_WARPS * 32;
    constexpr int G_STRIDE = BDIM - INV_THR;
    constexpr size_t n_u4  = static_cast<size_t>(2 * BDIM)
                           + static_cast<size_t>(2 * G_STRIDE)
                           + static_cast<size_t>(4 * W_SMEM * BDIM);
    return n_u4 * sizeof(uint4);
}

// ===========================================================================
// 2b. P4 L2-Resident Multi-Warp Cooperative Kernel (256-bit Blackwell Design!)
//    Combines the strengths of L2-Resident SoA and Cooperative SMEM:
//      - Walkers (Xa, Ya, Pref, Meta) fit in Blackwell's 128 MiB L2 (<= 110 MiB)
//      - Only sP + sPrefG live in SMEM (14-28 KiB -> unlocks 2 blk/SM, 512 thr/SM!)
//      - K_INV_WARPS = 2..4 warps/block (4-8 inversion warps/SM -> ALL 4 SMSPs active
//        during 255S+12M Fermat inversion!)
//      - Achieves large effective batch M_eff = M * G_THR = 48..64 inside L2!
//      - 0 B stack frame, 0 B spills, 0 SMEM load bank conflicts (<0.0008/step store).
// ===========================================================================
template <typename Fe, int BDIM, int K_INV_WARPS, int MIN_BLKS>
__global__ __launch_bounds__(BDIM, MIN_BLKS) void k_walk_p256_l2res_coop_t(
        uint4* __restrict__ Xa, uint4* __restrict__ Ya,
        uint4* __restrict__ Pref, u32* __restrict__ Meta,
        uint8_t* __restrict__ TrapFlags,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        u64* __restrict__ dpc,
        long B, int M, int K, int n_esc, int T, int log2dp) {
    static_assert(BDIM % (32 * K_INV_WARPS) == 0, "BDIM must be divisible by 32 * K_INV_WARPS");
    constexpr int N_WARPS  = BDIM / 32;
    constexpr int G_THR    = N_WARPS / K_INV_WARPS;
    constexpr int INV_THR  = K_INV_WARPS * 32;
    constexpr int G_STRIDE = BDIM - INV_THR;

    extern __shared__ uint4 smem[];
    const int  ltid = threadIdx.x;
    const long tid  = static_cast<long>(blockIdx.x) * BDIM + ltid;
    const long W    = static_cast<long>(M) * B;
    const long WP   = static_cast<long>(M - 1) * B;

    uint4* sP     = smem;
    uint4* sPrefG = sP + 2 * BDIM;

    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(n_esc - 1);
    const u32 dpmask  = (log2dp >= 32) ? 0xFFFFFFFFu : ((1u << log2dp) - 1u);

    for (int t = 0; t < T; ++t) {
        fe_p256 acc = Fe::one();
        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            long wid = static_cast<long>(m) * B + tid;
            fe_p256 x = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y = fe_p256_load_soa(Ya, wid, W);
            u32 meta = Meta[wid];
            u32 esc  = dev_unpack_esc(meta);
            u32 h    = hash_x32_p256(x);
            int idx  = esc ? (K + static_cast<int>((h >> 16) & escmask))
                           : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z   = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));
            fe_p256 de = z ? Fe::one() : dx;
            acc = (m == 0) ? de : Fe::mul(acc, de);
            if (m < M - 1) {
                fe_p256_store_soa(Pref, wid, WP, acc);
            }
        }

        fe_p256_store_smem(sP, ltid, BDIM, acc);
        __syncthreads();

        if (ltid < INV_THR) {
            const int inv_warp = ltid >> 5;
            const int lane     = ltid & 31;
            const int w_base   = inv_warp * G_THR;
            auto slot = [w_base, lane](int j) -> int {
                return ((w_base + j) << 5) | lane;
            };
            auto pslot = [inv_warp, lane](int j) -> int {
                return ((inv_warp * (G_THR - 1) + j) << 5) | lane;
            };

            fe_p256 gacc = fe_p256_load_smem(sP, slot(0), BDIM);
            if constexpr (G_THR > 1) {
                fe_p256_store_smem(sPrefG, pslot(0), G_STRIDE, gacc);
                #pragma unroll 1
                for (int j = 1; j < G_THR; ++j) {
                    fe_p256 v = fe_p256_load_smem(sP, slot(j), BDIM);
                    gacc = Fe::mul(gacc, v);
                    if (j < G_THR - 1) {
                        fe_p256_store_smem(sPrefG, pslot(j), G_STRIDE, gacc);
                    }
                }
            }
            fe_p256 ginv = Fe::inv(gacc);
            if constexpr (G_THR > 1) {
                #pragma unroll 1
                for (int j = G_THR - 1; j >= 1; --j) {
                    fe_p256 v  = fe_p256_load_smem(sP, slot(j), BDIM);
                    fe_p256 pj = fe_p256_load_smem(sPrefG, pslot(j - 1), G_STRIDE);
                    fe_p256_store_smem(sP, slot(j), BDIM, Fe::mul(ginv, pj));
                    ginv = Fe::mul(ginv, v);
                }
            }
            fe_p256_store_smem(sP, slot(0), BDIM, ginv);
        }
        __syncthreads();

        fe_p256 inv_all = fe_p256_load_smem(sP, ltid, BDIM);
        #pragma unroll 1
        for (int m = M - 1; m >= 0; --m) {
            long wid = static_cast<long>(m) * B + tid;
            fe_p256 x  = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y  = fe_p256_load_soa(Ya, wid, W);
            u32 meta = Meta[wid];
            u32 esc  = dev_unpack_esc(meta);
            u32 h    = hash_x32_p256(x);
            int idx  = esc ? (K + static_cast<int>((h >> 16) & escmask))
                           : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z   = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));

            fe_p256 inv_d;
            if (m == 0) {
                inv_d = inv_all;
            } else {
                fe_p256 pf = fe_p256_load_soa(Pref, wid - B, WP);
                inv_d = Fe::mul(inv_all, pf);
                if (!z) {
                    inv_all = Fe::mul(inv_all, dx);
                }
            }

            p256_finish_step<Fe>(x, y, meta, inv_d, z, idx, GX, GY, TrapFlags, dpc, wid, kmask, dpmask);
            fe_p256_store_soa(Xa, wid, W, x);
            fe_p256_store_soa(Ya, wid, W, y);
            Meta[wid] = meta;
        }
        __syncthreads();
    }
}

template <int BDIM, int K_INV_WARPS>
constexpr size_t l2res_coop_smem_bytes_p256() {
    constexpr int INV_THR  = K_INV_WARPS * 32;
    constexpr int G_STRIDE = BDIM - INV_THR;
    constexpr size_t n_u4  = static_cast<size_t>(2 * BDIM) + static_cast<size_t>(2 * G_STRIDE);
    return n_u4 * sizeof(uint4);
}

// ===========================================================================
// 3. Two-Stage Exact <=32-Move Cycle Confirmation & Refill Kernel (Zero False Positives)
//    Runs post-batch on walkers flagged by the 22-bit Brent filter (TrapFlags[wid] == 2).
//    Records exact confirmed cycle count, false positive count, and cycle-length histogram!
// ===========================================================================
template <typename Fe>
__global__ void k_confirm_cycles_p256_t(
        uint4* __restrict__ Xa, uint4* __restrict__ Ya,
        u32* __restrict__ Meta, uint8_t* __restrict__ TrapFlags,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        const uint4* __restrict__ RefillX, const uint4* __restrict__ RefillY,
        u64* __restrict__ refill_head, long refill_cap,
        u64* __restrict__ confirmed_cnt, u64* __restrict__ false_pos_cnt,
        u64* __restrict__ len_hist, // length 32
        long W, int K, int n_esc) {
    long wid = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (wid >= W) return;
    if (TrapFlags[wid] != 2u) return;

    fe_p256 start_x = fe_p256_load_soa(Xa, wid, W);
    fe_p256 start_y = fe_p256_load_soa(Ya, wid, W);
    u32 esc = dev_unpack_esc(Meta[wid]);
    fe_p256 cx = start_x, cy = start_y;
    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(n_esc - 1);

    int confirmed_len = 0;
    int moves = 0;
    #pragma unroll 1
    for (int s = 0; s < 64 && moves < 32; ++s) {
        u32 h   = hash_x32_p256(cx);
        int idx = esc ? (K + static_cast<int>((h >> 16) & escmask))
                      : static_cast<int>(h & kmask);
        fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
        fe_p256 qy = fe_p256_ldg_tbl(GY, idx);
        fe_p256 dx = fe_p256_sub_b_norm(qx, cx);
        bool z = fe_p256_is_zero(dx) || (fe_p256_is_zero(cx) && fe_p256_is_zero(cy));
        fe_p256 nx, ny;
        if (!z) {
            fe_p256 dy   = fe_p256_sub_b_norm(qy, cy);
            fe_p256 lam  = Fe::mul(dy, Fe::inv(dx));
            fe_p256 lam2 = Fe::sqr(lam);
            nx = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_sub_b_norm(lam2, cx), qx));
            ny = fe_p256_norm(fe_p256_sub_b_norm(Fe::mul(lam, fe_p256_sub_b_norm(cx, nx)), cy));
        } else {
            ec_add_special_cold_p256<Fe>(cx, cy, qx, qy, nx, ny);
        }
        fe_p256 xc, yc;
        u32 chg;
        canon_neg_p256(nx, ny, xc, yc, chg);
        u32 h_new = hash_x32_p256(xc);
        bool trig = (esc == 0u) && (chg != 0u) && ((h_new & kmask) == static_cast<u32>(idx));
        if (trig) {
            esc = 1u;
        } else {
            cx = xc;
            cy = yc;
            esc = 0u;
            ++moves;
            if (fe_p256_eq(cx, start_x) && fe_p256_eq(cy, start_y)) {
                confirmed_len = moves;
                break;
            }
        }
    }

    if (confirmed_len > 0) {
        if (confirmed_cnt != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(confirmed_cnt), 1ULL);
        }
        if (len_hist != nullptr) {
            int bin = (confirmed_len < 32) ? confirmed_len : 31;
            atomicAdd(reinterpret_cast<unsigned long long*>(len_hist + bin), 1ULL);
        }
        // Reseed cleanly from refill pool if provided
        if (RefillX != nullptr && RefillY != nullptr && refill_head != nullptr && refill_cap > 0) {
            unsigned long long slot = atomicAdd(reinterpret_cast<unsigned long long*>(refill_head), 1ULL);
            long ridx = static_cast<long>(slot % static_cast<unsigned long long>(refill_cap));
            fe_p256 rx = fe_p256_load_soa(RefillX, ridx, refill_cap);
            fe_p256 ry = fe_p256_load_soa(RefillY, ridx, refill_cap);
            fe_p256_store_soa(Xa, wid, W, rx);
            fe_p256_store_soa(Ya, wid, W, ry);
            Meta[wid] = dev_pack_meta(0u, rx.v0 & 0x3FFFFFu, 0u, 0u);
        }
    } else {
        if (false_pos_cnt != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(false_pos_cnt), 1ULL);
        }
    }
    TrapFlags[wid] = 0u;
}

// ===========================================================================
// 4. Fast GPU Independent Pseudorandom Point Seeding Kernel (Jacobian Mont)
//    Generates `count` completely independent P-256 points [s_i]G (each s_i
//    drawn via SplitMix64 from seed + i) in milliseconds, guaranteeing ZERO
//    arithmetic-progression linear relations in step tables or walker seeds!
// ===========================================================================
__device__ __forceinline__ u64 dev_splitmix64(u64& state) {
    u64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ void dev_jac_double_mont(
        fe_p256& X, fe_p256& Y, fe_p256& Z, bool& inf) {
    if (inf || fe_p256_is_zero(Y)) { inf = true; return; }
    fe_p256 Z2  = fe_p256_sqr_mont(Z);
    fe_p256 t1  = fe_p256_sub_b_norm(X, fe_p256_norm(Z2));
    fe_p256 t2  = fe_p256_add(X, Z2);
    fe_p256 M1  = fe_p256_mul_mont(t1, t2);
    fe_p256 M   = fe_p256_add(fe_p256_add(M1, M1), M1);
    fe_p256 Y2  = fe_p256_sqr_mont(Y);
    fe_p256 S2  = fe_p256_add(X, X);
    fe_p256 S   = fe_p256_mul_mont(fe_p256_add(S2, S2), Y2);
    fe_p256 X3  = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_sqr_mont(M), fe_p256_norm(fe_p256_add(S, S))));
    fe_p256 Y4  = fe_p256_sqr_mont(Y2);
    fe_p256 Y42 = fe_p256_add(Y4, Y4);
    fe_p256 Y44 = fe_p256_add(Y42, Y42);
    fe_p256 Y48 = fe_p256_norm(fe_p256_add(Y44, Y44));
    fe_p256 Y3  = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_mul_mont(M, fe_p256_sub_b_norm(S, X3)), Y48));
    fe_p256 Z3  = fe_p256_norm(fe_p256_mul_mont(fe_p256_add(Y, Y), Z));
    X = X3; Y = Y3; Z = Z3;
}

__device__ __forceinline__ void dev_jac_add_mixed_mont(
        fe_p256& X, fe_p256& Y, fe_p256& Z, bool& inf,
        fe_p256 qx, fe_p256 qy) {
    if (inf) {
        X = qx; Y = qy; Z = MontTraits::one(); inf = false;
        return;
    }
    fe_p256 Z2 = fe_p256_sqr_mont(Z);
    fe_p256 U2 = fe_p256_mul_mont(qx, Z2);
    fe_p256 S2 = fe_p256_mul_mont(qy, fe_p256_mul_mont(Z2, Z));
    fe_p256 H  = fe_p256_norm(fe_p256_sub_b_norm(U2, fe_p256_norm(X)));
    fe_p256 R  = fe_p256_norm(fe_p256_sub_b_norm(S2, fe_p256_norm(Y)));
    if (fe_p256_is_zero(H)) {
        if (fe_p256_is_zero(R)) dev_jac_double_mont(X, Y, Z, inf);
        else inf = true;
        return;
    }
    fe_p256 H2   = fe_p256_sqr_mont(H);
    fe_p256 H3   = fe_p256_mul_mont(H2, H);
    fe_p256 U1H2 = fe_p256_norm(fe_p256_mul_mont(X, H2));
    fe_p256 X3   = fe_p256_norm(fe_p256_sub_b_norm(
                       fe_p256_sub_b_norm(fe_p256_sqr_mont(R), fe_p256_norm(H3)),
                       fe_p256_norm(fe_p256_add(U1H2, U1H2))));
    fe_p256 Y3   = fe_p256_norm(fe_p256_sub_b_norm(
                       fe_p256_mul_mont(R, fe_p256_sub_b_norm(U1H2, X3)),
                       fe_p256_norm(fe_p256_mul_mont(Y, H3))));
    fe_p256 Z3   = fe_p256_norm(fe_p256_mul_mont(Z, H));
    X = X3; Y = Y3; Z = Z3;
}

// Output format:
//   is_table = true  -> contiguous uint4 pairs (for __ldg step tables GX/GY)
//   is_table = false -> split-SoA (for walker/refill arrays Xa/Ya + optional Meta)
//   canonicalize_neg -> canonicalize y to even (for walkers/refills, NOT needed for step tables)
__global__ void k_seed_rand_pts_p256(
        const uint4* __restrict__ G_pow2_x_mont,
        const uint4* __restrict__ G_pow2_y_mont,
        uint4* __restrict__ outX, uint4* __restrict__ outY,
        u32* __restrict__ outMeta,
        long count, u64 seed, bool out_mont, bool is_table, bool canonicalize_neg) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;

    u64 st = seed ^ (static_cast<u64>(i) * 0xD1B54A32D192ED03ULL + 0x94D049BB133111EBULL);
    u64 w0 = dev_splitmix64(st);
    u64 w1 = dev_splitmix64(st);
    u64 w2 = dev_splitmix64(st);
    u64 w3 = dev_splitmix64(st);
    // Keep top bit 0 so 255-bit scalar is strictly in [1, n-1] (n > 2^255)
    w3 &= 0x7FFFFFFFFFFFFFFFULL;
    if ((w0 | w1 | w2 | w3) == 0ULL) w0 = 1ULL;

    fe_p256 X{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    fe_p256 Y{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    fe_p256 Z{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    bool inf = true;

    // Iterate 4 register-resident 64-bit words directly (avoids local-memory limbs[8] stack frame)
    auto accum_word = [&](u64 word, int base_bit) {
        #pragma unroll 1
        for (int b = 0; b < 64; ++b) {
            if ((word >> b) & 1ULL) {
                int idx = base_bit + b;
                fe_p256 qx = fe_p256_ldg_tbl(G_pow2_x_mont, idx);
                fe_p256 qy = fe_p256_ldg_tbl(G_pow2_y_mont, idx);
                dev_jac_add_mixed_mont(X, Y, Z, inf, qx, qy);
            }
        }
    };
    accum_word(w0, 0);
    accum_word(w1, 64);
    accum_word(w2, 128);
    accum_word(w3, 192);

    fe_p256 zinv  = fe_p256_inv_mont(Z);
    fe_p256 zinv2 = fe_p256_sqr_mont(zinv);
    fe_p256 zinv3 = fe_p256_mul_mont(zinv2, zinv);
    fe_p256 ax = fe_p256_norm(fe_p256_mul_mont(X, zinv2));
    fe_p256 ay = fe_p256_norm(fe_p256_mul_mont(Y, zinv3));

    if (!out_mont) {
        ax = fe_p256_from_mont(ax);
        ay = fe_p256_from_mont(ay);
    }
    if (canonicalize_neg) {
        fe_p256 xc, yc;
        u32 chg;
        canon_neg_p256(ax, ay, xc, yc, chg);
        ax = xc;
        ay = yc;
    }

    if (is_table) {
        outX[2 * i]     = make_uint4(ax.v0, ax.v1, ax.v2, ax.v3);
        outX[2 * i + 1] = make_uint4(ax.v4, ax.v5, ax.v6, ax.v7);
        outY[2 * i]     = make_uint4(ay.v0, ay.v1, ay.v2, ay.v3);
        outY[2 * i + 1] = make_uint4(ay.v4, ay.v5, ay.v6, ay.v7);
    } else {
        fe_p256_store_soa(outX, i, count, ax);
        fe_p256_store_soa(outY, i, count, ay);
        if (outMeta != nullptr) {
            outMeta[i] = dev_pack_meta(0u, ax.v0 & 0x3FFFFFu, 0u, 0u);
        }
    }
}

#endif // __CUDACC__

} // namespace p256
