#pragma once

// ===========================================================================
// NIST P-256 (secp256r1) P4 4-SMSP GPU Kangaroo Solver & Production DP-Writer
//
// Built directly on existing:
//   - src/field/fe_p256_mont.cuh   (Special 2^96 zero-IMAD Montgomery engine)
//   - src/kernels/p256_kernels.cuh (P4 cooperative batch-inversion & Brent confirm)
//   - src/kangaroo/p256_kangaroo_common.hpp (32-byte DpRecordP256 & Z/2 Kangaroo)
//
// Provides three zero-spill, zero-stack CUDA kernels:
//   1. k_init_kangaroo_walkers_p256  : Fast GPU walker seeding bit-exact with CPU
//   2. k_p256_kangaroo_p4_t          : End-to-end Z/2 Equivalence-Class Kangaroo
//                                      on P4 4-SMSP cooperative batch-inversion
//                                      with real 32-byte global DP ring-buffer!
//   3. k_p256_rho_p4_dpwriter_t      : Production P4i Pollard rho kernel WITH
//                                      real 32-byte global DP record writes &
//                                      overflow counter (paired with
//                                      k_confirm_cycles_p256_t for full
//                                      DP-writer + cycle-confirm overhead).
// ===========================================================================

#include "field/fe_p256_mont.cuh"
#include "kangaroo/p256_kangaroo_common.hpp"
#include "kernels/p256_kernels.cuh"

namespace p256 {
namespace kangaroo {

#ifdef __CUDACC__

// ---------------------------------------------------------------------------
// Pack/unpack 128-bit DistFlags (16 bytes = 1 coalesced uint4 per walker)
//   .x, .y => uint64_t dist_lo
//   .z, .w => uint64_t dist_hi_flags (bits [55:0] signed hi, [63:56] flags)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dev_unpack_dist_flags(
        uint4 v, i128_p256& dist_out, uint32_t& flags_out) {
    uint64_t lo     = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
    uint64_t packed = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
    dist_out.lo = lo;
    dist_out.hi = unpack_dist_hi(packed);
    flags_out   = unpack_dist_flags(packed);
}

__device__ __forceinline__ uint4 dev_pack_dist_flags(i128_p256 dist, uint32_t flags) {
    uint64_t packed = pack_dist_hi_flags(dist.hi, flags);
    return make_uint4(
        static_cast<u32>(dist.lo),
        static_cast<u32>(dist.lo >> 32),
        static_cast<u32>(packed),
        static_cast<u32>(packed >> 32));
}

__device__ __forceinline__ i128_p256 dev_ldg_jump_s(const uint4* __restrict__ JumpS, int idx) {
    uint4 v = __ldg(JumpS + idx);
    uint64_t lo = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
    uint64_t hi = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
    return i128_p256{lo, static_cast<int64_t>(hi)};
}

// Coalesced 32-byte global DP ring-buffer record emission (two 128-bit STG.E.128)
__device__ __forceinline__ void dev_emit_dp_record(
        DpRecordP256* __restrict__ dp_buf,
        u64* __restrict__ dp_count,
        u64* __restrict__ dp_overflow,
        u64 dp_cap,
        bool ring_wrap,
        fe_p256 xc,
        i128_p256 dist,
        uint32_t flags,
        uint32_t walker_id) {
    if (dp_count == nullptr) return;
    unsigned long long slot = atomicAdd(reinterpret_cast<unsigned long long*>(dp_count), 1ULL);
    if (dp_buf == nullptr || dp_cap == 0ULL) return;

    u64 write_idx = static_cast<u64>(slot);
    if (write_idx >= dp_cap) {
        if (ring_wrap) {
            write_idx %= dp_cap;
        } else {
            if (dp_overflow != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(dp_overflow), 1ULL);
            }
            return;
        }
    }

    uint64_t x_hi   = static_cast<uint64_t>(xc.v6) | (static_cast<uint64_t>(xc.v7) << 32);
    uint64_t hi_flg = pack_dist_hi_flags(dist.hi, flags);
    uint32_t x_hash = dp_x_lo_hash(xc.v0, xc.v1, xc.v2, xc.v3, xc.v4, xc.v5);

    uint4* dst = reinterpret_cast<uint4*>(dp_buf + write_idx);
    dst[0] = make_uint4(
        static_cast<u32>(x_hi),
        static_cast<u32>(x_hi >> 32),
        static_cast<u32>(dist.lo),
        static_cast<u32>(dist.lo >> 32));
    dst[1] = make_uint4(
        static_cast<u32>(hi_flg),
        static_cast<u32>(hi_flg >> 32),
        x_hash,
        walker_id);
}

// Cold-path exact affine Montgomery addition (for GPU walker initialization)
__device__ __forceinline__ void dev_ec_add_affine_mont(
        fe_p256 ax, fe_p256 ay, fe_p256 bx, fe_p256 by,
        fe_p256& nx, fe_p256& ny) {
    if (fe_p256_is_zero(ax) && fe_p256_is_zero(ay)) {
        nx = bx; ny = by; return;
    }
    if (fe_p256_is_zero(bx) && fe_p256_is_zero(by)) {
        nx = ax; ny = ay; return;
    }
    fe_p256 dx = fe_p256_norm(fe_p256_sub_b_norm(bx, ax));
    if (fe_p256_is_zero(dx)) {
        ec_add_special_cold_p256<MontTraits>(ax, ay, bx, by, nx, ny);
        return;
    }
    fe_p256 dy   = fe_p256_sub_b_norm(by, ay);
    fe_p256 lam  = fe_p256_mul_mont(dy, fe_p256_inv_mont(dx));
    fe_p256 lam2 = fe_p256_sqr_mont(lam);
    nx = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_sub_b_norm(lam2, ax), bx));
    ny = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_mul_mont(lam, fe_p256_sub_b_norm(ax, nx)), ay));
}

// ===========================================================================
// 1. Fast GPU Kangaroo Walker Initialization Kernel (0 B stack, bit-exact w/ CPU)
// ===========================================================================
__global__ __launch_bounds__(256, 2) void k_init_kangaroo_walkers_p256(
        const uint4* __restrict__ G_pow2_x_mont,
        const uint4* __restrict__ G_pow2_y_mont,
        fe_p256 Qs_x_mont,
        fe_p256 Qs_y_mont,
        uint4* __restrict__ Xa,
        uint4* __restrict__ Ya,
        u32* __restrict__ Meta,
        uint4* __restrict__ DistFlags,
        uint8_t* __restrict__ TrapFlags,
        long num_walkers,
        int bits,
        u64 trial_seed) {
    long wid = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (wid >= num_walkers) return;

    bool is_wild = false;
    i128_p256 off{};
    kang_initial_offset(bits, static_cast<uint64_t>(num_walkers), trial_seed,
                        static_cast<uint64_t>(wid), is_wild, off);

    bool neg_off = false;
    i128_p256 mag = i128_abs(off, neg_off);

    fe_p256 X{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    fe_p256 Y{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    fe_p256 Z{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    bool inf = true;

    // Scalar-loop directly over 64-bit words (no indexed local array => 0 B stack frame!)
    u64 w_lo = mag.lo;
    #pragma unroll 1
    for (int b = 0; b < 64; ++b) {
        if ((w_lo >> b) & 1ULL) {
            fe_p256 qx = fe_p256_ldg_tbl(G_pow2_x_mont, b);
            fe_p256 qy = fe_p256_ldg_tbl(G_pow2_y_mont, b);
            dev_jac_add_mixed_mont(X, Y, Z, inf, qx, qy);
        }
    }
    u64 w_hi = static_cast<u64>(mag.hi);
    if (w_hi != 0ULL) {
        #pragma unroll 1
        for (int b = 0; b < 63; ++b) {
            if ((w_hi >> b) & 1ULL) {
                fe_p256 qx = fe_p256_ldg_tbl(G_pow2_x_mont, 64 + b);
                fe_p256 qy = fe_p256_ldg_tbl(G_pow2_y_mont, 64 + b);
                dev_jac_add_mixed_mont(X, Y, Z, inf, qx, qy);
            }
        }
    }

    fe_p256 ax{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    fe_p256 ay{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (!inf && !fe_p256_is_zero(Z)) {
        fe_p256 zinv  = fe_p256_inv_mont(Z);
        fe_p256 zinv2 = fe_p256_sqr_mont(zinv);
        fe_p256 zinv3 = fe_p256_mul_mont(zinv2, zinv);
        ax = fe_p256_norm(fe_p256_mul_mont(X, zinv2));
        ay = fe_p256_norm(fe_p256_mul_mont(Y, zinv3));
        if (neg_off) {
            ay = fe_p256_neg_norm(ay);
        }
    }

    if (is_wild) {
        fe_p256 rx, ry;
        dev_ec_add_affine_mont(Qs_x_mont, Qs_y_mont, ax, ay, rx, ry);
        ax = rx;
        ay = ry;
    }

    fe_p256 xc, yc;
    u32 chg = 0u;
    canon_neg_p256(ax, ay, xc, yc, chg);

    i128_p256 dist = off;
    uint32_t flags = is_wild ? KANG_FLAG_WILD : 0u;
    if (chg != 0u) {
        dist = i128_neg(dist);
        if (is_wild) flags |= KANG_FLAG_SIGMA_NEG;
    }

    fe_p256_store_soa(Xa, wid, num_walkers, xc);
    fe_p256_store_soa(Ya, wid, num_walkers, yc);
    Meta[wid]      = dev_pack_meta(0u, xc.v0 & 0x3FFFFFu, 0u, 0u);
    DistFlags[wid] = dev_pack_dist_flags(dist, flags);
    if (TrapFlags != nullptr) {
        TrapFlags[wid] = 0u;
    }
}

// ===========================================================================
// 2. P4 4-SMSP Cooperative Batch-Inversion Z/2 Kangaroo Solver Kernel
//    - Real global 32-byte DpRecordP256 ring-buffer emission + overflow counter
//    - Signed 120-bit distance + Wild sigma tracking in single 16 B uint4
//    - Stateless 2-cycle deferred escape + 22-bit Brent 4-cycle escape
//    - Bit-exact agreement with kangaroo_step_cpu()
// ===========================================================================
__device__ __forceinline__ void p256_kangaroo_finish_step(
        fe_p256& x, fe_p256& y, u32& meta,
        uint4* __restrict__ DistFlags,
        fe_p256 inv_d, bool z_special, int idx,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        const uint4* __restrict__ JumpS,
        uint8_t* __restrict__ TrapFlags,
        DpRecordP256* __restrict__ dp_buf,
        u64* __restrict__ dp_count,
        u64* __restrict__ dp_overflow,
        u64 dp_cap,
        long wid, u32 kmask, u32 dpmask,
        bool enable_brent_escape) {
    fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
    fe_p256 qy = fe_p256_ldg_tbl(GY, idx);

    fe_p256 nx, ny;
    if (!z_special) {
        fe_p256 dy   = fe_p256_sub_b_norm(qy, y);
        fe_p256 lam  = fe_p256_mul_mont(dy, inv_d);
        fe_p256 lam2 = fe_p256_sqr_mont(lam);
        nx = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_sub_b_norm(lam2, x), qx));
        ny = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_mul_mont(lam, fe_p256_sub_b_norm(x, nx)), y));
    } else {
        ec_add_special_cold_p256<MontTraits>(x, y, qx, qy, nx, ny);
    }

    fe_p256 xc, yc;
    u32 changed;
    canon_neg_p256(nx, ny, xc, yc, changed);

    u32 esc   = dev_unpack_esc(meta);
    u32 h_new = hash_x32_p256(xc);
    bool trigger_esc = (esc == 0u) && (changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));

    if (trigger_esc) {
        meta |= 1u;
        return;
    }

    // Load & update signed 120-bit distance + Wild sigma sign (single 128-bit LDG/STG)
    i128_p256 dist{};
    uint32_t flags = 0u;
    dev_unpack_dist_flags(DistFlags[wid], dist, flags);
    i128_p256 step_s = dev_ldg_jump_s(JumpS, idx);
    dist = i128_add(dist, step_s);
    flags &= (KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG);
    if (changed != 0u) {
        dist = i128_neg(dist);
        if ((flags & KANG_FLAG_WILD) != 0u) {
            flags ^= KANG_FLAG_SIGMA_NEG;
        }
    }

    // 22-bit Brent cycle detector with optional 1-step escape
    u32 snap_x22 = dev_unpack_snap_x22(meta);
    u32 snap_cnt = dev_unpack_snap_cnt(meta);
    u32 snap_lg2 = dev_unpack_snap_lg2(meta);
    u32 cur_x22  = xc.v0 & 0x3FFFFFu;
    u32 next_esc = 0u;

    if (cur_x22 == snap_x22 && snap_cnt > 0u) {
        if (TrapFlags != nullptr) TrapFlags[wid] = 2u;
        if (enable_brent_escape) next_esc = 1u;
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
    meta = dev_pack_meta(next_esc, snap_x22, snap_cnt, snap_lg2);
    DistFlags[wid] = dev_pack_dist_flags(dist, flags);

    if ((xc.v0 & dpmask) == 0u && !(fe_p256_is_zero(xc) && fe_p256_is_zero(yc))) {
        uint32_t rec_flags = flags
                           | ((changed != 0u)  ? KANG_FLAG_Y_NEGATED : 0u)
                           | ((next_esc != 0u) ? KANG_FLAG_BRENT_ESC : 0u);
        dev_emit_dp_record(dp_buf, dp_count, dp_overflow, dp_cap, false,
                           xc, dist, rec_flags, static_cast<uint32_t>(wid));
    }
}

template <int BDIM, int K_INV_WARPS, int MIN_BLKS>
__global__ __launch_bounds__(BDIM, MIN_BLKS) void k_p256_kangaroo_p4_t(
        uint4* __restrict__ Xa, uint4* __restrict__ Ya,
        uint4* __restrict__ Pref, u32* __restrict__ Meta,
        uint4* __restrict__ DistFlags, uint8_t* __restrict__ TrapFlags,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        const uint4* __restrict__ JumpS,
        DpRecordP256* __restrict__ dp_buf,
        u64* __restrict__ dp_count,
        u64* __restrict__ dp_overflow,
        u64 dp_cap,
        long B, int M, int K, int n_esc, int T, int log2dp,
        bool enable_brent_escape) {
    static_assert(BDIM % (32 * K_INV_WARPS) == 0, "BDIM must be divisible by 32 * K_INV_WARPS");
    constexpr int N_WARPS  = BDIM / 32;
    constexpr int G_THR    = N_WARPS / K_INV_WARPS;
    constexpr int INV_THR  = K_INV_WARPS * 32;
    constexpr int G_STRIDE = BDIM - INV_THR;

    extern __shared__ uint4 smem[];
    const int  ltid = threadIdx.x;
    const long tid  = static_cast<long>(blockIdx.x) * BDIM + ltid;
    const long W    = static_cast<long>(M) * B;
    const long WP   = (M > 1) ? (static_cast<long>(M - 1) * B) : B;

    uint4* sP     = smem;
    uint4* sPrefG = sP + 2 * BDIM;

    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(n_esc - 1);
    const u32 dpmask  = (log2dp >= 32) ? 0xFFFFFFFFu : ((1u << log2dp) - 1u);

    for (int t = 0; t < T; ++t) {
        fe_p256 acc = MontTraits::one();
        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            long wid  = static_cast<long>(m) * B + tid;
            fe_p256 x = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y = fe_p256_load_soa(Ya, wid, W);
            u32 meta  = Meta[wid];
            u32 esc   = dev_unpack_esc(meta);
            u32 h     = hash_x32_p256(x);
            int idx   = esc ? (K + static_cast<int>((h >> 24) & escmask))
                            : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z     = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));
            fe_p256 de = z ? MontTraits::one() : dx;
            acc = (m == 0) ? de : fe_p256_mul_mont(acc, de);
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
                    gacc = fe_p256_mul_mont(gacc, v);
                    if (j < G_THR - 1) {
                        fe_p256_store_smem(sPrefG, pslot(j), G_STRIDE, gacc);
                    }
                }
            }
            fe_p256 ginv = fe_p256_inv_mont(gacc);
            if constexpr (G_THR > 1) {
                #pragma unroll 1
                for (int j = G_THR - 1; j >= 1; --j) {
                    fe_p256 v  = fe_p256_load_smem(sP, slot(j), BDIM);
                    fe_p256 pj = fe_p256_load_smem(sPrefG, pslot(j - 1), G_STRIDE);
                    fe_p256_store_smem(sP, slot(j), BDIM, fe_p256_mul_mont(ginv, pj));
                    ginv = fe_p256_mul_mont(ginv, v);
                }
            }
            fe_p256_store_smem(sP, slot(0), BDIM, ginv);
        }
        __syncthreads();

        fe_p256 inv_all = fe_p256_load_smem(sP, ltid, BDIM);
        #pragma unroll 1
        for (int m = M - 1; m >= 0; --m) {
            long wid  = static_cast<long>(m) * B + tid;
            fe_p256 x = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y = fe_p256_load_soa(Ya, wid, W);
            u32 meta  = Meta[wid];
            u32 esc   = dev_unpack_esc(meta);
            u32 h     = hash_x32_p256(x);
            int idx   = esc ? (K + static_cast<int>((h >> 24) & escmask))
                            : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z     = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));

            fe_p256 inv_d;
            if (m == 0) {
                inv_d = inv_all;
            } else {
                fe_p256 pf = fe_p256_load_soa(Pref, wid - B, WP);
                inv_d = fe_p256_mul_mont(inv_all, pf);
                if (!z) {
                    inv_all = fe_p256_mul_mont(inv_all, dx);
                }
            }

            p256_kangaroo_finish_step(
                x, y, meta, DistFlags, inv_d, z, idx, GX, GY, JumpS, TrapFlags,
                dp_buf, dp_count, dp_overflow, dp_cap,
                wid, kmask, dpmask, enable_brent_escape);
            fe_p256_store_soa(Xa, wid, W, x);
            fe_p256_store_soa(Ya, wid, W, y);
            Meta[wid] = meta;
        }
        __syncthreads();
    }
}

// ===========================================================================
// 3. Production P4i Pollard Rho Kernel WITH Real Global DP-Record Writer
//    (Directly quantifies real DP-buffer + cycle-confirmation overhead vs
//     counter-only P4i from p256_kernels.cuh in 300 s sustained burn-in!)
//    Note: Uses (h >> 16) & escmask identically to k_confirm_cycles_p256_t
//    so k_confirm_cycles_p256_t<MontTraits> works directly post-launch!
// ===========================================================================
template <int BDIM, int K_INV_WARPS, int MIN_BLKS>
__global__ __launch_bounds__(BDIM, MIN_BLKS) void k_p256_rho_p4_dpwriter_t(
        uint4* __restrict__ Xa, uint4* __restrict__ Ya,
        uint4* __restrict__ Pref, u32* __restrict__ Meta,
        uint8_t* __restrict__ TrapFlags,
        const uint4* __restrict__ GX, const uint4* __restrict__ GY,
        DpRecordP256* __restrict__ dp_buf,
        u64* __restrict__ dp_count,
        u64* __restrict__ dp_overflow,
        u64 dp_cap,
        u64 base_step_epoch,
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
    const long WP   = (M > 1) ? (static_cast<long>(M - 1) * B) : B;

    uint4* sP     = smem;
    uint4* sPrefG = sP + 2 * BDIM;

    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(n_esc - 1);
    const u32 dpmask  = (log2dp >= 32) ? 0xFFFFFFFFu : ((1u << log2dp) - 1u);

    for (int t = 0; t < T; ++t) {
        fe_p256 acc = MontTraits::one();
        #pragma unroll 1
        for (int m = 0; m < M; ++m) {
            long wid  = static_cast<long>(m) * B + tid;
            fe_p256 x = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y = fe_p256_load_soa(Ya, wid, W);
            u32 meta  = Meta[wid];
            u32 esc   = dev_unpack_esc(meta);
            u32 h     = hash_x32_p256(x);
            int idx   = esc ? (K + static_cast<int>((h >> 16) & escmask))
                            : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z     = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));
            fe_p256 de = z ? MontTraits::one() : dx;
            acc = (m == 0) ? de : fe_p256_mul_mont(acc, de);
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
                    gacc = fe_p256_mul_mont(gacc, v);
                    if (j < G_THR - 1) {
                        fe_p256_store_smem(sPrefG, pslot(j), G_STRIDE, gacc);
                    }
                }
            }
            fe_p256 ginv = fe_p256_inv_mont(gacc);
            if constexpr (G_THR > 1) {
                #pragma unroll 1
                for (int j = G_THR - 1; j >= 1; --j) {
                    fe_p256 v  = fe_p256_load_smem(sP, slot(j), BDIM);
                    fe_p256 pj = fe_p256_load_smem(sPrefG, pslot(j - 1), G_STRIDE);
                    fe_p256_store_smem(sP, slot(j), BDIM, fe_p256_mul_mont(ginv, pj));
                    ginv = fe_p256_mul_mont(ginv, v);
                }
            }
            fe_p256_store_smem(sP, slot(0), BDIM, ginv);
        }
        __syncthreads();

        fe_p256 inv_all = fe_p256_load_smem(sP, ltid, BDIM);
        #pragma unroll 1
        for (int m = M - 1; m >= 0; --m) {
            long wid  = static_cast<long>(m) * B + tid;
            fe_p256 x = fe_p256_load_soa(Xa, wid, W);
            fe_p256 y = fe_p256_load_soa(Ya, wid, W);
            u32 meta  = Meta[wid];
            u32 esc   = dev_unpack_esc(meta);
            u32 h     = hash_x32_p256(x);
            int idx   = esc ? (K + static_cast<int>((h >> 16) & escmask))
                            : static_cast<int>(h & kmask);
            fe_p256 qx = fe_p256_ldg_tbl(GX, idx);
            fe_p256 dx = fe_p256_sub_b_norm(qx, x);
            bool z     = fe_p256_is_zero(dx) || (fe_p256_is_zero(x) && fe_p256_is_zero(y));

            fe_p256 inv_d;
            if (m == 0) {
                inv_d = inv_all;
            } else {
                fe_p256 pf = fe_p256_load_soa(Pref, wid - B, WP);
                inv_d = fe_p256_mul_mont(inv_all, pf);
                if (!z) {
                    inv_all = fe_p256_mul_mont(inv_all, dx);
                }
            }

            fe_p256 qy = fe_p256_ldg_tbl(GY, idx);
            fe_p256 nx, ny;
            if (!z) {
                fe_p256 dy   = fe_p256_sub_b_norm(qy, y);
                fe_p256 lam  = fe_p256_mul_mont(dy, inv_d);
                fe_p256 lam2 = fe_p256_sqr_mont(lam);
                nx = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_sub_b_norm(lam2, x), qx));
                ny = fe_p256_norm(fe_p256_sub_b_norm(fe_p256_mul_mont(lam, fe_p256_sub_b_norm(x, nx)), y));
            } else {
                ec_add_special_cold_p256<MontTraits>(x, y, qx, qy, nx, ny);
            }

            fe_p256 xc, yc;
            u32 changed;
            canon_neg_p256(nx, ny, xc, yc, changed);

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
                    uint32_t rec_flags = KANG_FLAG_RHO_DP
                                       | ((changed != 0u) ? KANG_FLAG_Y_NEGATED : 0u);
                    i128_p256 step_tag = i128_from_u64(base_step_epoch + static_cast<u64>(t + 1));
                    dev_emit_dp_record(dp_buf, dp_count, dp_overflow, dp_cap, true,
                                       xc, step_tag, rec_flags, static_cast<uint32_t>(wid));
                }
            }

            fe_p256_store_soa(Xa, wid, W, x);
            fe_p256_store_soa(Ya, wid, W, y);
            Meta[wid] = meta;
        }
        __syncthreads();
    }
}

#endif // __CUDACC__

} // namespace kangaroo
} // namespace p256
