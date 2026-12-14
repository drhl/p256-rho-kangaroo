// NIST P-256 (secp256r1) Blackwell Microbenchmark, P0-P3 Ablation Ladder & Z/2 K-Sweep
//
// Direct 1:1 same-curve benchmark against Buran & Nguyen (IACR ePrint 2026/2469,
// NIST P-256: 1.632 G it/s on 600 W RTX PRO 6000 Blackwell Workstation):
//   1. Isolated 8x u32 inline PTX field ops: Special 2^96 Montgomery vs FIPS 186-4 Solinas
//   2. Ablation ladder P0 -> P1 -> P2 -> P3 (+ Solinas Zero-DRAM/L2-Resident controls)
//   3. Live GPU empirical K-sweep validating p_{4,alt}^{Z/2} = 1 / (4 K^2) via
//      two-stage exact Brent cycle confirmation (zero false positives).

#include "field/fe_p256_cpu.hpp"
#include "host/nvml_logger.hpp"
#include "kernels/p256_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace p256;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                            \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// ===========================================================================
// 1. Named Field Microbenchmark Kernels (for timing + cuobjdump --dump-sass)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void k_bench_p256_mul_mont(
        const uint4* __restrict__ A, const uint4* __restrict__ B,
        uint4* __restrict__ C, long n, int reps) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a = fe_p256_load_soa(A, i, n);
    fe_p256 b = fe_p256_load_soa(B, i, n);
    fe_p256 c0 = a;
    fe_p256 c1{a.v0 ^ 1u, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6, a.v7};
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        c0 = fe_p256_mul_mont(c0, b);
        c1 = fe_p256_mul_mont(c1, b);
    }
    fe_p256_store_soa(C, i, n, fe_p256{
        c0.v0 ^ c1.v0, c0.v1 ^ c1.v1, c0.v2 ^ c1.v2, c0.v3 ^ c1.v3,
        c0.v4 ^ c1.v4, c0.v5 ^ c1.v5, c0.v6 ^ c1.v6, c0.v7 ^ c1.v7
    });
}

extern "C" __global__ __launch_bounds__(256, 2) void k_bench_p256_sqr_mont(
        const uint4* __restrict__ A, uint4* __restrict__ C, long n, int reps) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a = fe_p256_load_soa(A, i, n);
    fe_p256 c0 = a;
    fe_p256 c1{a.v0 ^ 1u, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6, a.v7};
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        c0 = fe_p256_sqr_mont(c0);
        c1 = fe_p256_sqr_mont(c1);
    }
    fe_p256_store_soa(C, i, n, fe_p256{
        c0.v0 ^ c1.v0, c0.v1 ^ c1.v1, c0.v2 ^ c1.v2, c0.v3 ^ c1.v3,
        c0.v4 ^ c1.v4, c0.v5 ^ c1.v5, c0.v6 ^ c1.v6, c0.v7 ^ c1.v7
    });
}

extern "C" __global__ __launch_bounds__(256, 2) void k_bench_p256_inv_mont(
        const uint4* __restrict__ A, uint4* __restrict__ C, long n, int reps) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a = fe_p256_load_soa(A, i, n);
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        a = fe_p256_inv_mont(a);
    }
    fe_p256_store_soa(C, i, n, a);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_bench_p256_mul_sol(
        const uint4* __restrict__ A, const uint4* __restrict__ B,
        uint4* __restrict__ C, long n, int reps) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a = fe_p256_load_soa(A, i, n);
    fe_p256 b = fe_p256_load_soa(B, i, n);
    fe_p256 c0 = a;
    fe_p256 c1{a.v0 ^ 1u, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6, a.v7};
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        c0 = fe_p256_mul_sol(c0, b);
        c1 = fe_p256_mul_sol(c1, b);
    }
    fe_p256_store_soa(C, i, n, fe_p256{
        c0.v0 ^ c1.v0, c0.v1 ^ c1.v1, c0.v2 ^ c1.v2, c0.v3 ^ c1.v3,
        c0.v4 ^ c1.v4, c0.v5 ^ c1.v5, c0.v6 ^ c1.v6, c0.v7 ^ c1.v7
    });
}

extern "C" __global__ __launch_bounds__(256, 2) void k_bench_p256_sqr_sol(
        const uint4* __restrict__ A, uint4* __restrict__ C, long n, int reps) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a = fe_p256_load_soa(A, i, n);
    fe_p256 c0 = a;
    fe_p256 c1{a.v0 ^ 1u, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6, a.v7};
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        c0 = fe_p256_sqr_sol(c0);
        c1 = fe_p256_sqr_sol(c1);
    }
    fe_p256_store_soa(C, i, n, fe_p256{
        c0.v0 ^ c1.v0, c0.v1 ^ c1.v1, c0.v2 ^ c1.v2, c0.v3 ^ c1.v3,
        c0.v4 ^ c1.v4, c0.v5 ^ c1.v5, c0.v6 ^ c1.v6, c0.v7 ^ c1.v7
    });
}

extern "C" __global__ __launch_bounds__(256, 2) void k_bench_p256_inv_sol(
        const uint4* __restrict__ A, uint4* __restrict__ C, long n, int reps) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a = fe_p256_load_soa(A, i, n);
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        a = fe_p256_inv_sol(a);
    }
    fe_p256_store_soa(C, i, n, a);
}

// ===========================================================================
// 2. Host Helpers & Deterministic EC Seeding
// ===========================================================================
namespace {

struct SplitMix64 {
    u64 s;
    explicit SplitMix64(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    fe_p256_host next_fe() {
        fe_p256_host r{};
        for (int i = 0; i < 4; ++i) {
            u64 v = next();
            r.v[2 * i]     = static_cast<u32>(v);
            r.v[2 * i + 1] = static_cast<u32>(v >> 32);
        }
        return r;
    }
};

std::string utc_now_iso() {
    std::time_t t = std::time(nullptr);
    std::tm gmt{};
#if defined(_WIN32)
    gmtime_s(&gmt, &t);
#else
    gmtime_r(&t, &gmt);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &gmt);
    return buf;
}

void pack_soa_host(const std::vector<fe_p256_host>& src, std::vector<uint4>& dst) {
    size_t n = src.size();
    dst.resize(2 * n);
    for (size_t i = 0; i < n; ++i) {
        dst[i]     = make_uint4(src[i].v[0], src[i].v[1], src[i].v[2], src[i].v[3]);
        dst[i + n] = make_uint4(src[i].v[4], src[i].v[5], src[i].v[6], src[i].v[7]);
    }
}

void pack_tbl_host(const std::vector<fe_p256_host>& src, std::vector<uint4>& dst) {
    size_t n = src.size();
    dst.resize(2 * n);
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i]     = make_uint4(src[i].v[0], src[i].v[1], src[i].v[2], src[i].v[3]);
        dst[2 * i + 1] = make_uint4(src[i].v[4], src[i].v[5], src[i].v[6], src[i].v[7]);
    }
}

struct GpuPow2Table {
    uint4* dGx = nullptr;
    uint4* dGy = nullptr;
    void init() {
        const auto& tbl = get_G_pow2_mont_table();
        std::vector<fe_p256_host> hx(256), hy(256);
        for (int i = 0; i < 256; ++i) { hx[i] = tbl[i].x; hy[i] = tbl[i].y; }
        std::vector<uint4> px, py;
        pack_tbl_host(hx, px);
        pack_tbl_host(hy, py);
        size_t bytes = px.size() * sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&dGx, bytes));
        CUDA_CHECK(cudaMalloc(&dGy, bytes));
        CUDA_CHECK(cudaMemcpy(dGx, px.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dGy, py.data(), bytes, cudaMemcpyHostToDevice));
    }
    void seed_points(uint4* outX, uint4* outY, u32* outMeta,
                     long count, u64 seed, bool out_mont, bool is_table, bool canonicalize_neg) const {
        int grid = static_cast<int>((count + 255) / 256);
        k_seed_rand_pts_p256<<<grid, 256>>>(dGx, dGy, outX, outY, outMeta,
                                            count, seed, out_mont, is_table, canonicalize_neg);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    void destroy() {
        if (dGx) cudaFree(dGx);
        if (dGy) cudaFree(dGy);
        dGx = dGy = nullptr;
    }
};

// ===========================================================================
// 3. Ablation Variant Registry (P0 .. P3 + Controls)
// ===========================================================================
struct AblationSpec {
    std::string name;
    std::string stage;
    std::string field_engine;
    bool is_mont;
    bool is_coop;
    int blks_per_sm;
    int bdim;
    int batch_M;       // L2-SoA M, or CoopSMEM W_TOT
    int m_eff;         // Effective inversion batch size
    int w_reg;
    int w_smem;
    int k_inv_warps;
    size_t smem_bytes;
    const void* fn_ptr;
    void (*launch_l2)(uint4*, uint4*, uint4*, u32*, uint8_t*, const uint4*, const uint4*,
                      u64*, int, int, long, int, int, int, int, int);
    void (*launch_coop)(uint4*, uint4*, u32*, uint8_t*, const uint4*, const uint4*,
                        u64*, int, int, size_t, int, int, int, int);
    void (*launch_l2coop)(uint4*, uint4*, uint4*, u32*, uint8_t*, const uint4*, const uint4*,
                          u64*, int, int, size_t, long, int, int, int, int, int);
};

template <typename Fe, int BDIM, int MIN_BLKS>
void wrap_l2(uint4* Xa, uint4* Ya, uint4* Pref, u32* Meta, uint8_t* TrapFlags,
             const uint4* GX, const uint4* GY, u64* dpc,
             int grid, int /*bdim*/, long B, int M, int K, int n_esc, int T, int log2dp) {
    k_walk_p256_l2soa_t<Fe, BDIM, MIN_BLKS><<<grid, BDIM>>>(
        Xa, Ya, Pref, Meta, TrapFlags, GX, GY, dpc, B, M, K, n_esc, T, log2dp);
}

template <typename Fe, int BDIM, int W_REG, int W_SMEM, int K_INV, int MIN_BLKS>
void wrap_coop(uint4* Xa, uint4* Ya, u32* Meta, uint8_t* TrapFlags,
               const uint4* GX, const uint4* GY, u64* dpc,
               int grid, int /*bdim*/, size_t smem, int K, int n_esc, int T, int log2dp) {
    auto fn = k_walk_p256_coop_smem_t<Fe, BDIM, W_REG, W_SMEM, K_INV, MIN_BLKS>;
    if (smem > 49152) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    }
    fn<<<grid, BDIM, smem>>>(Xa, Ya, Meta, TrapFlags, GX, GY, dpc, K, n_esc, T, log2dp);
}

template <typename Fe, int BDIM, int K_INV, int MIN_BLKS>
void wrap_l2coop(uint4* Xa, uint4* Ya, uint4* Pref, u32* Meta, uint8_t* TrapFlags,
                 const uint4* GX, const uint4* GY, u64* dpc,
                 int grid, int /*bdim*/, size_t smem, long B, int M, int K, int n_esc, int T, int log2dp) {
    k_walk_p256_l2res_coop_t<Fe, BDIM, K_INV, MIN_BLKS><<<grid, BDIM, smem>>>(
        Xa, Ya, Pref, Meta, TrapFlags, GX, GY, dpc, B, M, K, n_esc, T, log2dp);
}

#define MK_L2(NAME, STAGE, FE, IS_M, FNAME, BPM, BDIM, MB, MVAL) \
    AblationSpec{ \
        NAME, STAGE, FNAME, IS_M, false, BPM, BDIM, MVAL, MVAL, 0, 0, 0, 0, \
        reinterpret_cast<const void*>(k_walk_p256_l2soa_t<FE, BDIM, MB>), \
        wrap_l2<FE, BDIM, MB>, nullptr, nullptr \
    }

#define MK_COOP(NAME, STAGE, FE, IS_M, FNAME, BPM, BDIM, WR, WS, KINV, MB) \
    AblationSpec{ \
        NAME, STAGE, FNAME, IS_M, true, BPM, BDIM, (WR + WS), \
        ((BDIM / (32 * KINV)) * (WR + WS)), WR, WS, KINV, \
        coop_smem_bytes_p256<BDIM, WS, KINV>(), \
        reinterpret_cast<const void*>(k_walk_p256_coop_smem_t<FE, BDIM, WR, WS, KINV, MB>), \
        nullptr, wrap_coop<FE, BDIM, WR, WS, KINV, MB>, nullptr \
    }

#define MK_L2COOP(NAME, STAGE, FE, IS_M, FNAME, BPM, BDIM, KINV, MB, MVAL) \
    AblationSpec{ \
        NAME, STAGE, FNAME, IS_M, false, BPM, BDIM, MVAL, \
        ((BDIM / (32 * KINV)) * MVAL), 0, 0, KINV, \
        l2res_coop_smem_bytes_p256<BDIM, KINV>(), \
        reinterpret_cast<const void*>(k_walk_p256_l2res_coop_t<FE, BDIM, KINV, MB>), \
        nullptr, nullptr, wrap_l2coop<FE, BDIM, KINV, MB> \
    }

const std::vector<AblationSpec>& get_variants() {
    static const std::vector<AblationSpec> v = {
        // P0: Solinas + DRAM-bound L2-SoA
        MK_L2("P0_solinas_l2soa_m128",      "P0", SolinasTraits, false, "solinas",   2, 256, 2, 128),
        MK_L2("P0_solinas_l2soa_m64",       "P0", SolinasTraits, false, "solinas",   2, 256, 2, 64),

        // P1: Special 2^96 Montgomery + DRAM-bound L2-SoA
        MK_L2("P1_mont_l2soa_m128",         "P1", MontTraits,    true,  "mont_2p96", 2, 256, 2, 128),
        MK_L2("P1_mont_l2soa_m64",          "P1", MontTraits,    true,  "mont_2p96", 2, 256, 2, 64),

        // P2: L2-Resident SoA (<= 110 MiB < 128 MiB Blackwell L2) sweep + Solinas controls
        MK_L2("P2_mont_l2res_b128_1blk_m32","P2", MontTraits,    true,  "mont_2p96", 1, 128, 1, 32),
        MK_L2("P2_mont_l2res_b128_1blk_m48","P2", MontTraits,    true,  "mont_2p96", 1, 128, 1, 48),
        MK_L2("P2_mont_l2res_b128_1blk_m64","P2", MontTraits,    true,  "mont_2p96", 1, 128, 1, 64),
        MK_L2("P2_mont_l2res_b128_2blk_m24","P2", MontTraits,    true,  "mont_2p96", 2, 128, 2, 24),
        MK_L2("P2_mont_l2res_b256_1blk_m24","P2", MontTraits,    true,  "mont_2p96", 1, 256, 1, 24),
        MK_L2("P2_sol_l2res_b128_1blk_m48", "P2_ctrl", SolinasTraits, false, "solinas", 1, 128, 1, 48),
        MK_L2("P2_sol_l2res_b256_1blk_m24", "P2_ctrl", SolinasTraits, false, "solinas", 1, 256, 1, 24),

        // P3: Zero-DRAM Cooperative SMEM (0 B DRAM hot loop, 0 bank conflicts, 0 B spills!)
        MK_COOP("P3a_mont_allsmem_b512_w2_k1",     "P3", MontTraits,    true,  "mont_2p96", 1, 512, 0, 2, 1, 1),
        MK_COOP("P3b_mont_allsmem_b384_w3_k1",     "P3", MontTraits,    true,  "mont_2p96", 1, 384, 0, 3, 1, 1),
        MK_COOP("P3c_mont_hybrid_b384_w1p2_k1",    "P3", MontTraits,    true,  "mont_2p96", 1, 384, 1, 2, 1, 1),
        MK_COOP("P3d_mont_allsmem_b256_w2_k1_mb2", "P3", MontTraits,    true,  "mont_2p96", 2, 256, 0, 2, 1, 2),
        MK_COOP("P3f_mont_allsmem_b512_w2_k2",     "P3", MontTraits,    true,  "mont_2p96", 1, 512, 0, 2, 2, 1),
        MK_COOP("P3_sol_hybrid_b384_w1p2_k1",      "P3_ctrl", SolinasTraits, false, "solinas", 1, 384, 1, 2, 1, 1),

        // P4: L2-Resident Multi-Warp Cooperative Inversion (<=110 MiB L2 + 512 thr/SM + 4-8 inv warps/SM!)
        MK_L2COOP("P4a_mont_l2coop_b256_2blk_k2_m12", "P4", MontTraits, true,  "mont_2p96", 2, 256, 2, 2, 12),
        MK_L2COOP("P4b_mont_l2coop_b256_2blk_k4_m12", "P4", MontTraits, true,  "mont_2p96", 2, 256, 4, 2, 12),
        MK_L2COOP("P4c_mont_l2coop_b256_2blk_k2_m16", "P4", MontTraits, true,  "mont_2p96", 2, 256, 2, 2, 16),
        MK_L2COOP("P4d_mont_l2coop_b512_1blk_k4_m12", "P4", MontTraits, true,  "mont_2p96", 1, 512, 4, 1, 12),
        MK_L2COOP("P4e_mont_l2coop_b384_1blk_k4_m16", "P4", MontTraits, true,  "mont_2p96", 1, 384, 4, 1, 16),
        MK_L2COOP("P4f_mont_l2coop_b256_2blk_k4_m16", "P4", MontTraits, true,  "mont_2p96", 2, 256, 4, 2, 16),
        MK_L2COOP("P4g_mont_l2coop_b256_2blk_k4_m24", "P4", MontTraits, true,  "mont_2p96", 2, 256, 4, 2, 24),
        MK_L2COOP("P4h_mont_l2coop_b512_1blk_k8_m12", "P4", MontTraits, true,  "mont_2p96", 1, 512, 8, 1, 12),
        MK_L2COOP("P4i_mont_l2coop_b512_1blk_k4_m16", "P4", MontTraits, true,  "mont_2p96", 1, 512, 4, 1, 16),
        MK_L2COOP("P4_sol_l2coop_b512_1blk_k4_m12",   "P4_ctrl", SolinasTraits, false, "solinas", 1, 512, 4, 1, 12),
        MK_L2COOP("P4_sol_l2coop_b256_2blk_k4_m12",   "P4_ctrl", SolinasTraits, false, "solinas", 2, 256, 4, 2, 12),
        MK_L2COOP("P4_sol_l2coop_b384_1blk_k4_m16",   "P4_ctrl", SolinasTraits, false, "solinas", 1, 384, 4, 1, 16),

        // Extra lockstep L2-SoA high-occupancy L2-knee points (M = 12, 16, 24, 32 at 512 thr/SM + M=192)
        MK_L2("P2b_mont_l2res_b256_2blk_m12", "P2", MontTraits, true, "mont_2p96", 2, 256, 2, 12),
        MK_L2("P2c_mont_l2res_b256_2blk_m16", "P2", MontTraits, true, "mont_2p96", 2, 256, 2, 16),
        MK_L2("P2d_mont_l2res_b256_2blk_m24", "P2", MontTraits, true, "mont_2p96", 2, 256, 2, 24),
        MK_L2("P2e_mont_l2res_b256_2blk_m32", "P2", MontTraits, true, "mont_2p96", 2, 256, 2, 32),
        MK_L2("P1b_mont_l2soa_m192",          "P1", MontTraits, true, "mont_2p96", 2, 256, 2, 192),
    };
    return v;
}

struct BenchRow {
    std::string name;
    std::string stage;
    std::string field_engine;
    bool is_coop = false;
    int grid = 0;
    int bdim = 0;
    int batch_M = 0;
    int m_eff = 0;
    long total_walkers = 0;
    double working_set_MiB = 0.0;
    size_t smem_bytes = 0;
    int num_regs = 0;
    size_t local_bytes = 0;
    double elapsed_s = 0.0;
    u64 total_ops = 0;
    double raw_Gops_s = 0.0;
    double mean_power_W = 0.0;
    double max_power_W = 0.0;
    double mean_sm_MHz = 0.0;
    double mean_temp_C = 0.0;
    double mops_per_W = 0.0;
    double ratio_vs_bn_p256 = 0.0;
    unsigned long long ecc_dbe = 0;
};

int run_bench(int cuda_dev, double target_sec, const std::string& only_variant,
              int T_override, int launches_override, const std::string& out_path) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_dev));
    NvmlLogger nvml;
    nvml.init_for_cuda_device(cuda_dev);
    const int sms = prop.multiProcessorCount;
    constexpr double BN_P256_GOPS = 1.632; // Buran & Nguyen ePrint 2026/2469 [S]

    std::printf("=== NIST P-256 (secp256r1) Blackwell Benchmark (%s, %d SMs, cc %d.%d, ECC %s) ===\n",
                prop.name, sms, prop.major, prop.minor, nvml.ecc_current().c_str());

    double g_mul_mont = 0.0, g_sqr_mont = 0.0, g_inv_mont = 0.0;
    double g_mul_sol  = 0.0, g_sqr_sol  = 0.0, g_inv_sol  = 0.0;
    int regs_mul_mont = 0, regs_sqr_mont = 0, regs_inv_mont = 0;
    int regs_mul_sol  = 0, regs_sqr_sol  = 0, regs_inv_sol  = 0;

    // 1. Isolated field microbenchmarks (skipped if --only targets a single walk kernel)
    if (only_variant.empty() || only_variant == "field") {
        const long N_FIELD = static_cast<long>(sms) * 512 * 2;
        SplitMix64 rng(20261214256ULL);
        std::vector<fe_p256_host> hA(N_FIELD), hB(N_FIELD);
        for (long i = 0; i < N_FIELD; ++i) {
            hA[i] = fe_norm_h(rng.next_fe());
            hB[i] = fe_norm_h(rng.next_fe());
        }
        std::vector<uint4> pA, pB;
        pack_soa_host(hA, pA);
        pack_soa_host(hB, pB);

        uint4 *dA, *dB, *dC;
        size_t fbytes = static_cast<size_t>(2 * N_FIELD) * sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&dA, fbytes));
        CUDA_CHECK(cudaMalloc(&dB, fbytes));
        CUDA_CHECK(cudaMalloc(&dC, fbytes));
        CUDA_CHECK(cudaMemcpy(dA, pA.data(), fbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, pB.data(), fbytes, cudaMemcpyHostToDevice));

        int fgrid = static_cast<int>((N_FIELD + 255) / 256);
        auto get_regs = [](const void* fn) {
            cudaFuncAttributes a{};
            CUDA_CHECK(cudaFuncGetAttributes(&a, fn));
            return a.numRegs;
        };
        regs_mul_mont = get_regs(reinterpret_cast<const void*>(k_bench_p256_mul_mont));
        regs_sqr_mont = get_regs(reinterpret_cast<const void*>(k_bench_p256_sqr_mont));
        regs_inv_mont = get_regs(reinterpret_cast<const void*>(k_bench_p256_inv_mont));
        regs_mul_sol  = get_regs(reinterpret_cast<const void*>(k_bench_p256_mul_sol));
        regs_sqr_sol  = get_regs(reinterpret_cast<const void*>(k_bench_p256_sqr_sol));
        regs_inv_sol  = get_regs(reinterpret_cast<const void*>(k_bench_p256_inv_sol));

        auto time_field = [&](const char* name, int regs, auto launch_fn, double ops_per_call) -> double {
            launch_fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            int iters = 0;
            double dt = 0.0;
            do {
                launch_fn();
                CUDA_CHECK(cudaDeviceSynchronize());
                iters++;
                dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            } while (dt < std::min(target_sec, 1.5));
            double gops = (ops_per_call * iters) / (dt * 1e9);
            std::printf("  field %-16s (regs=%3d) : %8.3f G ops/s  (%.2f s, %d launches)\n",
                        name, regs, gops, dt, iters);
            std::fflush(stdout);
            return gops;
        };

        g_mul_mont = time_field("fe_p256_mul_mont", regs_mul_mont, [&]() {
            k_bench_p256_mul_mont<<<fgrid, 256>>>(dA, dB, dC, N_FIELD, 512);
        }, static_cast<double>(N_FIELD) * 512.0 * 2.0);
        g_sqr_mont = time_field("fe_p256_sqr_mont", regs_sqr_mont, [&]() {
            k_bench_p256_sqr_mont<<<fgrid, 256>>>(dA, dC, N_FIELD, 512);
        }, static_cast<double>(N_FIELD) * 512.0 * 2.0);
        g_inv_mont = time_field("fe_p256_inv_mont", regs_inv_mont, [&]() {
            k_bench_p256_inv_mont<<<fgrid, 256>>>(dA, dC, N_FIELD, 16);
        }, static_cast<double>(N_FIELD) * 16.0);

        g_mul_sol = time_field("fe_p256_mul_sol", regs_mul_sol, [&]() {
            k_bench_p256_mul_sol<<<fgrid, 256>>>(dA, dB, dC, N_FIELD, 512);
        }, static_cast<double>(N_FIELD) * 512.0 * 2.0);
        g_sqr_sol = time_field("fe_p256_sqr_sol", regs_sqr_sol, [&]() {
            k_bench_p256_sqr_sol<<<fgrid, 256>>>(dA, dC, N_FIELD, 512);
        }, static_cast<double>(N_FIELD) * 512.0 * 2.0);
        g_inv_sol = time_field("fe_p256_inv_sol", regs_inv_sol, [&]() {
            k_bench_p256_inv_sol<<<fgrid, 256>>>(dA, dC, N_FIELD, 16);
        }, static_cast<double>(N_FIELD) * 16.0);

        std::printf("  >> Mont / Solinas speedup: mul=%.3fx, sqr=%.3fx, inv=%.3fx\n",
                    g_mul_mont / g_mul_sol, g_sqr_mont / g_sqr_sol, g_inv_mont / g_inv_sol);

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        if (only_variant == "field") return 0;
    }

    // 2. Step tables (K = 16384, n_esc = 32 -> 1.02 MiB in Blackwell L2), independent random scalars!
    // Validate power-of-two table sizes and K <= 65536 so escape index (h >> 16) never overlaps (h & (K - 1)).
    constexpr int K = 16384, N_ESC = 32, LOG2DP = 28;
    static_assert((K > 0) && ((K & (K - 1)) == 0) && (K <= 65536),
                  "K must be a power of two <= 65536 (disjoint from h >> 16 escape bits)");
    static_assert((N_ESC > 0) && ((N_ESC & (N_ESC - 1)) == 0) && (N_ESC <= 65536),
                  "N_ESC must be a power of two <= 65536");
    GpuPow2Table pow2;
    pow2.init();

    uint4 *dGX_m, *dGY_m, *dGX_s, *dGY_s;
    size_t tbytes = static_cast<size_t>(2 * (K + N_ESC)) * sizeof(uint4);
    CUDA_CHECK(cudaMalloc(&dGX_m, tbytes)); CUDA_CHECK(cudaMalloc(&dGY_m, tbytes));
    CUDA_CHECK(cudaMalloc(&dGX_s, tbytes)); CUDA_CHECK(cudaMalloc(&dGY_s, tbytes));
    pow2.seed_points(dGX_m, dGY_m, nullptr, K + N_ESC, 2026121401ULL, true,  true, false);
    pow2.seed_points(dGX_s, dGY_s, nullptr, K + N_ESC, 2026121401ULL, false, true, false);

    std::vector<BenchRow> rows;
    for (const auto& sp : get_variants()) {
        if (!only_variant.empty() && sp.name != only_variant) continue;

        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, sp.fn_ptr));

        const int grid = sms * sp.blks_per_sm;
        const long B   = static_cast<long>(grid) * sp.bdim;
        const long W   = B * sp.batch_M;
        const double ws_mib = sp.is_coop
            ? (static_cast<double>(sp.smem_bytes) * grid / (1024.0 * 1024.0))
            : (static_cast<double>(W) * (68.0 + 32.0 * (sp.batch_M - 1) / sp.batch_M) / (1024.0 * 1024.0));

        uint4 *dX, *dY, *dPref = nullptr;
        u32* dMeta;
        uint8_t* dTrap;
        u64* dDpc;
        size_t wbytes = static_cast<size_t>(2 * W) * sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&dX, wbytes));
        CUDA_CHECK(cudaMalloc(&dY, wbytes));
        if (!sp.is_coop) CUDA_CHECK(cudaMalloc(&dPref, wbytes));
        CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(W) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&dTrap, static_cast<size_t>(W) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&dDpc, sizeof(u64)));
        pow2.seed_points(dX, dY, dMeta, W, 2026121499ULL, sp.is_mont, false, true);
        CUDA_CHECK(cudaMemset(dTrap, 0, static_cast<size_t>(W) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(dDpc, 0, sizeof(u64)));

        const uint4* dGX = sp.is_mont ? dGX_m : dGX_s;
        const uint4* dGY = sp.is_mont ? dGY_m : dGY_s;

        int T_launch = (T_override > 0)
            ? T_override
            : (sp.is_coop ? 1024 : std::max(8, static_cast<int>(450000000ULL / static_cast<u64>(W))));

        auto run_one = [&](int T_steps) {
            if (sp.is_coop) {
                sp.launch_coop(dX, dY, dMeta, dTrap, dGX, dGY, dDpc,
                               grid, sp.bdim, sp.smem_bytes, K, N_ESC, T_steps, LOG2DP);
            } else if (sp.launch_l2coop != nullptr) {
                sp.launch_l2coop(dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc,
                                 grid, sp.bdim, sp.smem_bytes, B, sp.batch_M, K, N_ESC, T_steps, LOG2DP);
            } else {
                sp.launch_l2(dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc,
                             grid, sp.bdim, B, sp.batch_M, K, N_ESC, T_steps, LOG2DP);
            }
        };

        // Warmup (skipped if explicit launches_override == 1 for ncu)
        if (launches_override != 1) {
            run_one(std::min(T_launch, sp.is_coop ? 256 : 8));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::atomic<unsigned long long> cum_ops{0};
        if (nvml.ready() && launches_override != 1) nvml.start(&cum_ops, 200);

        auto t0 = std::chrono::steady_clock::now();
        int launches = 0;
        double dt = 0.0;
        do {
            run_one(T_launch);
            CUDA_CHECK(cudaDeviceSynchronize());
            launches++;
            cum_ops.fetch_add(static_cast<unsigned long long>(W) * static_cast<unsigned long long>(T_launch),
                              std::memory_order_relaxed);
            dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (launches_override > 0 && launches >= launches_override) break;
        } while (dt < target_sec);

        NvmlWindowStats nst{};
        if (nvml.ready() && launches_override != 1) {
            nvml.stop();
            nst = NvmlLogger::summarize(nvml.samples(), 0.2);
            if (nst.count == 0) {
                auto smp = nvml.read_once(dt);
                nst.mean_power_W = smp.power_W;
                nst.max_power_W  = smp.power_W;
                nst.mean_sm_MHz  = smp.sm_MHz;
                nst.mean_temp_C  = smp.temp_C;
                nst.max_ecc_dbe  = smp.ecc_dbe;
            }
        } else if (nvml.ready()) {
            auto smp = nvml.read_once(dt);
            nst.mean_power_W = smp.power_W;
            nst.max_power_W  = smp.power_W;
            nst.mean_sm_MHz  = smp.sm_MHz;
            nst.mean_temp_C  = smp.temp_C;
            nst.max_ecc_dbe  = smp.ecc_dbe;
        }

        u64 ops = static_cast<u64>(W) * static_cast<u64>(T_launch) * static_cast<u64>(launches);
        double gops = static_cast<double>(ops) / (dt * 1e9);
        double mops_w = (nst.mean_power_W > 0.0) ? ((gops * 1000.0) / nst.mean_power_W) : 0.0;

        BenchRow row{};
        row.name = sp.name;
        row.stage = sp.stage;
        row.field_engine = sp.field_engine;
        row.is_coop = sp.is_coop;
        row.grid = grid;
        row.bdim = sp.bdim;
        row.batch_M = sp.batch_M;
        row.m_eff = sp.m_eff;
        row.total_walkers = W;
        row.working_set_MiB = ws_mib;
        row.smem_bytes = sp.smem_bytes;
        row.num_regs = attr.numRegs;
        row.local_bytes = attr.localSizeBytes;
        row.elapsed_s = dt;
        row.total_ops = ops;
        row.raw_Gops_s = gops;
        row.mean_power_W = nst.mean_power_W;
        row.max_power_W = nst.max_power_W;
        row.mean_sm_MHz = nst.mean_sm_MHz;
        row.mean_temp_C = nst.mean_temp_C;
        row.mops_per_W = mops_w;
        row.ratio_vs_bn_p256 = gops / BN_P256_GOPS;
        row.ecc_dbe = nst.max_ecc_dbe;
        rows.push_back(row);

        std::printf("  %-30s | regs=%3d lmem=%2zuB smem=%5zuB | M_eff=%3d | %6.3f G it/s (%.2fx BN) | %5.0f MHz | %5.1f W | %5.2f M/s/W | %2.0f C\n",
                    row.name.c_str(), row.num_regs, row.local_bytes, row.smem_bytes,
                    row.m_eff, row.raw_Gops_s, row.ratio_vs_bn_p256,
                    row.mean_sm_MHz, row.mean_power_W, row.mops_per_W, row.mean_temp_C);
        std::fflush(stdout);

        cudaFree(dX); cudaFree(dY);
        if (dPref) cudaFree(dPref);
        cudaFree(dMeta); cudaFree(dTrap); cudaFree(dDpc);
    }

    cudaFree(dGX_m); cudaFree(dGY_m);
    cudaFree(dGX_s); cudaFree(dGY_s);
    pow2.destroy();

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << "{\n"
          << "  \"schema_version\": \"secp256r1-blackwell-rho.ablation.v1\",\n"
          << "  \"captured_utc\": \"" << utc_now_iso() << "\",\n"
          << "  \"meta\": {\n"
          << "    \"curve\": \"NIST P-256 (secp256r1, p = 2^256 - 2^224 + 2^192 + 2^96 - 1, a = -3, Aut = Z/2)\",\n"
          << "    \"gpu_name\": \"" << prop.name << "\",\n"
          << "    \"sms\": " << sms << ",\n"
          << "    \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n"
          << "    \"nvml_driver_version\": \"" << nvml.driver_version() << "\",\n"
          << "    \"ecc_mode\": \"" << nvml.ecc_current() << "\",\n"
          << "    \"K\": " << K << ",\n"
          << "    \"n_esc\": " << N_ESC << ",\n"
          << "    \"reference_buran_nguyen_eprint_2026_2469_p256_Gops_s\": 1.632\n"
          << "  },\n"
          << "  \"field_microbenchmarks\": {\n"
          << "    \"fe_p256_mul_mont_Gops_s\": " << std::fixed << std::setprecision(4) << g_mul_mont << ",\n"
          << "    \"fe_p256_sqr_mont_Gops_s\": " << g_sqr_mont << ",\n"
          << "    \"fe_p256_inv_mont_Ginv_s\": " << g_inv_mont << ",\n"
          << "    \"fe_p256_mul_sol_Gops_s\": " << g_mul_sol << ",\n"
          << "    \"fe_p256_sqr_sol_Gops_s\": " << g_sqr_sol << ",\n"
          << "    \"fe_p256_inv_sol_Ginv_s\": " << g_inv_sol << ",\n"
          << "    \"regs_mul_mont\": " << regs_mul_mont << ",\n"
          << "    \"regs_sqr_mont\": " << regs_sqr_mont << ",\n"
          << "    \"regs_inv_mont\": " << regs_inv_mont << ",\n"
          << "    \"regs_mul_sol\": " << regs_mul_sol << ",\n"
          << "    \"regs_sqr_sol\": " << regs_sqr_sol << ",\n"
          << "    \"regs_inv_sol\": " << regs_inv_sol << ",\n"
          << "    \"speedup_mont_over_sol_mul\": " << ((g_mul_sol > 0.0) ? (g_mul_mont / g_mul_sol) : 0.0) << ",\n"
          << "    \"speedup_mont_over_sol_sqr\": " << ((g_sqr_sol > 0.0) ? (g_sqr_mont / g_sqr_sol) : 0.0) << ",\n"
          << "    \"speedup_mont_over_sol_inv\": " << ((g_inv_sol > 0.0) ? (g_inv_mont / g_inv_sol) : 0.0) << "\n"
          << "  },\n"
          << "  \"ablation_walks\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            f << "    {\n"
              << "      \"name\": \"" << r.name << "\",\n"
              << "      \"stage\": \"" << r.stage << "\",\n"
              << "      \"field_engine\": \"" << r.field_engine << "\",\n"
              << "      \"is_coop_smem\": " << (r.is_coop ? "true" : "false") << ",\n"
              << "      \"grid\": " << r.grid << ",\n"
              << "      \"bdim\": " << r.bdim << ",\n"
              << "      \"batch_M\": " << r.batch_M << ",\n"
              << "      \"m_eff\": " << r.m_eff << ",\n"
              << "      \"total_walkers\": " << r.total_walkers << ",\n"
              << "      \"working_set_MiB\": " << std::setprecision(2) << r.working_set_MiB << ",\n"
              << "      \"smem_bytes\": " << r.smem_bytes << ",\n"
              << "      \"num_regs\": " << r.num_regs << ",\n"
              << "      \"local_bytes\": " << r.local_bytes << ",\n"
              << "      \"elapsed_s\": " << std::setprecision(4) << r.elapsed_s << ",\n"
              << "      \"total_ops\": " << r.total_ops << ",\n"
              << "      \"raw_Gops_s\": " << r.raw_Gops_s << ",\n"
              << "      \"mean_power_W\": " << std::setprecision(2) << r.mean_power_W << ",\n"
              << "      \"max_power_W\": " << r.max_power_W << ",\n"
              << "      \"mean_sm_MHz\": " << std::setprecision(1) << r.mean_sm_MHz << ",\n"
              << "      \"mean_temp_C\": " << r.mean_temp_C << ",\n"
              << "      \"mops_per_W\": " << std::setprecision(3) << r.mops_per_W << ",\n"
              << "      \"ratio_vs_bn_p256\": " << std::setprecision(4) << r.ratio_vs_bn_p256 << ",\n"
              << "      \"ecc_dbe\": " << r.ecc_dbe << "\n"
              << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
        std::printf("Wrote ablation results to %s\n", out_path.c_str());
    }
    return 0;
}

// ===========================================================================
// 4. Live GPU Empirical Verification of the Z/2 4-Cycle Law:
//      p_{4,alt}^{Z/2} = 1 / (4 K^2),  p_trap^{Z/2} = 1/(4K^2) + 1/(8*n_esc*K^2)
//    Uses two-stage exact cycle confirmation & refill across K in {1024, 4096, 16384, 32768}.
// ===========================================================================
struct KSweepRow {
    int K = 0;
    int n_esc = 32;
    int dp_bits = 26;
    double table_KB = 0.0;
    u64 total_ops = 0;
    double elapsed_s = 0.0;
    double raw_Gops_s = 0.0;
    u64 total_dps = 0;
    double z_dp = 0.0;
    u64 confirmed_cycles = 0;
    u64 confirmed_len4 = 0;
    u64 confirmed_len2 = 0;
    u64 confirmed_len3 = 0;
    u64 confirmed_len_gt4 = 0;
    u64 false_positives = 0;
    double p_trap_emp = 0.0;
    double p_trap_theory = 0.0;
    double c_emp_K2 = 0.0;
    double c4_emp_K2 = 0.0;
    double z_trap = 0.0;
    double z_len4 = 0.0;
    double ratio_vs_z6_theory = 0.0;
};

int run_k_sweep(int cuda_dev, u64 base_ops, int k_only, const std::string& out_path) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_dev));
    NvmlLogger nvml;
    nvml.init_for_cuda_device(cuda_dev);
    const int sms = prop.multiProcessorCount;

    // Use high-throughput L2-Resident Multi-Warp Coop P4d (b=512, 1blk/SM, K_INV=4, M=12, M_eff=48)
    // Total walkers = 188 * 512 * 12 = 1,155,072 unique independent walkers (106.5 MiB < 128 MiB L2!)
    constexpr int BDIM = 512;
    constexpr int K_INV = 4;
    constexpr int MIN_BLKS = 1;
    constexpr int M_WALK = 12;
    constexpr size_t SMEM = l2res_coop_smem_bytes_p256<BDIM, K_INV>();

    const int grid = sms;
    const long B   = static_cast<long>(grid) * BDIM;
    const long W   = B * M_WALK; // 1,155,072 unique walkers
    const int N_ESC = 32;
    const int DP_BITS = 26;
    const int T_BATCH = 256; // 295.7M steps/batch; <=0.0062% cycle spin per batch even at K=1024!

    std::printf("=== NIST P-256 Z/2 4-Cycle Law Empirical K-Sweep (%s, P4d W=%ld unique walkers, T=%d) ===\n",
                prop.name, W, T_BATCH);

    // Generate 100% independent 255-bit random walkers + refill pool on GPU (zero linear relations!)
    std::printf("  Generating %ld independent random walkers + 65536 refill points on GPU...\n", W);
    std::fflush(stdout);
    const long REFILL_CAP = 65536;
    GpuPow2Table pow2;
    pow2.init();

    uint4 *dX, *dY, *dPref, *dRefX, *dRefY;
    u32* dMeta;
    uint8_t* dTrap;
    u64 *dDpc, *dRefHead, *dConf, *dFP, *dHist;
    size_t wbytes = static_cast<size_t>(2 * W) * sizeof(uint4);
    size_t pbytes = static_cast<size_t>(2 * (W - B)) * sizeof(uint4);
    size_t rbytes = static_cast<size_t>(2 * REFILL_CAP) * sizeof(uint4);
    CUDA_CHECK(cudaMalloc(&dX, wbytes));
    CUDA_CHECK(cudaMalloc(&dY, wbytes));
    CUDA_CHECK(cudaMalloc(&dPref, pbytes));
    CUDA_CHECK(cudaMalloc(&dRefX, rbytes));
    CUDA_CHECK(cudaMalloc(&dRefY, rbytes));
    CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(W) * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&dTrap, static_cast<size_t>(W) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dDpc, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dRefHead, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dConf, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dFP, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dHist, 32 * sizeof(u64)));
    pow2.seed_points(dRefX, dRefY, nullptr, REFILL_CAP, 20261214888ULL, true, false, true);

    auto fn = k_walk_p256_l2res_coop_t<MontTraits, BDIM, K_INV, MIN_BLKS>;

    // Adaptive step budget per K so even K=32768 gets high statistical power (~60+ cycles!)
    struct KTarget { int K; u64 target_ops; };
    std::vector<KTarget> targets;
    if (base_ops > 0) {
        targets = {
            {1024,  base_ops},
            {4096,  base_ops * 2},
            {16384, base_ops * 4},
            {32768, base_ops * 8}
        };
    } else {
        targets = {
            {1024,   25000000000ULL}, // ~6,050 confirmed cycles (~4.5 s)
            {4096,   50000000000ULL}, // ~756 confirmed cycles (~9 s)
            {16384, 120000000000ULL}, // ~113 confirmed cycles (~20 s)
            {32768, 260000000000ULL}  // ~61 confirmed cycles (~44 s)
        };
    }

    std::vector<KSweepRow> rows;
    int confirm_grid = static_cast<int>((W + 255) / 256);

    for (const auto& kt : targets) {
        if (k_only > 0 && kt.K != k_only) continue;
        if (kt.K <= 0 || (kt.K & (kt.K - 1)) != 0 || kt.K > 65536) {
            std::fprintf(stderr, "ERROR: K=%d must be a power of two <= 65536\n", kt.K);
            return 1;
        }
        uint4 *dGX, *dGY;
        size_t tbytes = static_cast<size_t>(2 * (kt.K + N_ESC)) * sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&dGX, tbytes));
        CUDA_CHECK(cudaMalloc(&dGY, tbytes));
        pow2.seed_points(dGX, dGY, nullptr, kt.K + N_ESC, 20261214555ULL + static_cast<u64>(kt.K), true, true, false);
        pow2.seed_points(dX, dY, dMeta, W, 20261214777ULL + static_cast<u64>(kt.K), true, false, true);
        CUDA_CHECK(cudaMemset(dTrap, 0, static_cast<size_t>(W) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(dDpc, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dRefHead, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dConf, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dFP, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dHist, 0, 32 * sizeof(u64)));

        const u64 ops_per_batch = static_cast<u64>(W) * static_cast<u64>(T_BATCH);
        const u64 n_batches = std::max<u64>(1ULL, (kt.target_ops + ops_per_batch - 1) / ops_per_batch);

        auto t0 = std::chrono::steady_clock::now();
        for (u64 b = 0; b < n_batches; ++b) {
            fn<<<grid, BDIM, SMEM>>>(dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc,
                                     B, M_WALK, kt.K, N_ESC, T_BATCH, DP_BITS);
            k_confirm_cycles_p256_t<MontTraits><<<confirm_grid, 256>>>(
                dX, dY, dMeta, dTrap, dGX, dGY, dRefX, dRefY, dRefHead, REFILL_CAP,
                dConf, dFP, dHist, W, kt.K, N_ESC);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        u64 h_dpc = 0, h_conf = 0, h_fp = 0;
        u64 h_hist[32] = {};
        CUDA_CHECK(cudaMemcpy(&h_dpc,  dDpc,  sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_conf, dConf, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_fp,   dFP,   sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_hist,  dHist, 32 * sizeof(u64), cudaMemcpyDeviceToHost));

        u64 total_ops = n_batches * ops_per_batch;
        double gops = static_cast<double>(total_ops) / (dt * 1e9);
        double Kd = static_cast<double>(kt.K);
        double p_trap_th = 1.0 / (4.0 * Kd * Kd) + 1.0 / (8.0 * N_ESC * Kd * Kd);
        double p4_alt_th = 1.0 / (4.0 * Kd * Kd);
        double p_emp = static_cast<double>(h_conf) / static_cast<double>(total_ops);
        double c_emp = p_emp * Kd * Kd;
        double c4_emp = (static_cast<double>(h_hist[4]) / static_cast<double>(total_ops)) * Kd * Kd;

        double exp_trap = static_cast<double>(total_ops) * p_trap_th;
        double exp_len4 = static_cast<double>(total_ops) * p4_alt_th;
        double z_trap = (static_cast<double>(h_conf) - exp_trap) / std::sqrt(std::max(1.0, exp_trap));
        double z_len4 = (static_cast<double>(h_hist[4]) - exp_len4) / std::sqrt(std::max(1.0, exp_len4));

        double exp_dp = static_cast<double>(total_ops) / static_cast<double>(1ULL << DP_BITS);
        double z_dp = (static_cast<double>(h_dpc) - exp_dp) / std::sqrt(std::max(1.0, exp_dp));

        u64 gt4 = 0;
        for (int l = 5; l < 32; ++l) gt4 += h_hist[l];

        KSweepRow row{};
        row.K = kt.K;
        row.n_esc = N_ESC;
        row.dp_bits = DP_BITS;
        row.table_KB = static_cast<double>(kt.K + N_ESC) * 64.0 / 1024.0;
        row.total_ops = total_ops;
        row.elapsed_s = dt;
        row.raw_Gops_s = gops;
        row.total_dps = h_dpc;
        row.z_dp = z_dp;
        row.confirmed_cycles = h_conf;
        row.confirmed_len4 = h_hist[4];
        row.confirmed_len2 = h_hist[2];
        row.confirmed_len3 = h_hist[3];
        row.confirmed_len_gt4 = gt4;
        row.false_positives = h_fp;
        row.p_trap_emp = p_emp;
        row.p_trap_theory = p_trap_th;
        row.c_emp_K2 = c_emp;
        row.c4_emp_K2 = c4_emp;
        row.z_trap = z_trap;
        row.z_len4 = z_len4;
        row.ratio_vs_z6_theory = c4_emp / (1.0 / 36.0);
        rows.push_back(row);

        std::printf("  K=%5d (%6.1f KB) | ops=%6.2fG (%5.2fs, %.3f G/s) | conf=%5llu (len2=%llu len3=%llu len4=%llu >4=%llu, FP=%llu) | c_all=%.4f (th 0.2539, z=%+.2f) | c4=%.4f (th 0.2500, z=%+.2f, %.2fx Z/6)\n",
                    row.K, row.table_KB, static_cast<double>(row.total_ops) / 1e9, row.elapsed_s, row.raw_Gops_s,
                    (unsigned long long)row.confirmed_cycles,
                    (unsigned long long)row.confirmed_len2,
                    (unsigned long long)row.confirmed_len3,
                    (unsigned long long)row.confirmed_len4,
                    (unsigned long long)row.confirmed_len_gt4,
                    (unsigned long long)row.false_positives,
                    row.c_emp_K2, row.z_trap, row.c4_emp_K2, row.z_len4, row.ratio_vs_z6_theory);
        std::fflush(stdout);

        cudaFree(dGX);
        cudaFree(dGY);
    }

    cudaFree(dX); cudaFree(dY); cudaFree(dPref); cudaFree(dRefX); cudaFree(dRefY);
    cudaFree(dMeta); cudaFree(dTrap); cudaFree(dDpc);
    cudaFree(dRefHead); cudaFree(dConf); cudaFree(dFP); cudaFree(dHist);
    pow2.destroy();

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << "{\n"
          << "  \"schema_version\": \"secp256r1-blackwell-rho.k_sweep.v1\",\n"
          << "  \"captured_utc\": \"" << utc_now_iso() << "\",\n"
          << "  \"meta\": {\n"
          << "    \"curve\": \"NIST P-256 (secp256r1, Z/2 negation)\",\n"
          << "    \"gpu_name\": \"" << prop.name << "\",\n"
          << "    \"ecc_mode\": \"" << nvml.ecc_current() << "\",\n"
          << "    \"kernel\": \"P4d_mont_l2coop_b512_1blk_k4_m12\",\n"
          << "    \"unique_walkers\": " << W << ",\n"
          << "    \"steps_per_batch\": " << T_BATCH << ",\n"
          << "    \"n_esc\": " << N_ESC << ",\n"
          << "    \"theory_p4_alt_Z2_coeff\": 0.25,\n"
          << "    \"theory_p_trap_Z2_coeff\": " << std::fixed << std::setprecision(6) << (0.25 + 1.0 / (8.0 * N_ESC)) << ",\n"
          << "    \"theory_ratio_Z2_over_Z6\": 9.0\n"
          << "  },\n"
          << "  \"sweep\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            f << "    {\n"
              << "      \"K\": " << r.K << ",\n"
              << "      \"n_esc\": " << r.n_esc << ",\n"
              << "      \"table_KB\": " << std::setprecision(2) << r.table_KB << ",\n"
              << "      \"total_ops\": " << r.total_ops << ",\n"
              << "      \"elapsed_s\": " << std::setprecision(4) << r.elapsed_s << ",\n"
              << "      \"raw_Gops_s\": " << r.raw_Gops_s << ",\n"
              << "      \"total_dps_d26\": " << r.total_dps << ",\n"
              << "      \"z_dp_d26\": " << r.z_dp << ",\n"
              << "      \"confirmed_cycles\": " << r.confirmed_cycles << ",\n"
              << "      \"confirmed_len2\": " << r.confirmed_len2 << ",\n"
              << "      \"confirmed_len3\": " << r.confirmed_len3 << ",\n"
              << "      \"confirmed_len4\": " << r.confirmed_len4 << ",\n"
              << "      \"confirmed_len_gt4\": " << r.confirmed_len_gt4 << ",\n"
              << "      \"false_positives_filtered\": " << r.false_positives << ",\n"
              << "      \"p_trap_emp\": " << std::scientific << std::setprecision(6) << r.p_trap_emp << ",\n"
              << "      \"p_trap_theory\": " << r.p_trap_theory << ",\n"
              << "      \"c_trap_K2_emp\": " << std::fixed << std::setprecision(5) << r.c_emp_K2 << ",\n"
              << "      \"c_len4_K2_emp\": " << r.c4_emp_K2 << ",\n"
              << "      \"z_trap\": " << std::setprecision(3) << r.z_trap << ",\n"
              << "      \"z_len4\": " << r.z_len4 << ",\n"
              << "      \"ratio_len4_vs_z6_theory\": " << std::setprecision(3) << r.ratio_vs_z6_theory << "\n"
              << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
        std::printf("Wrote K-sweep results to %s\n", out_path.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    int cuda_dev = 0;
    bool do_bench = false;
    bool do_ksweep = false;
    double seconds = 3.0;
    int T_override = 0;
    int launches_override = 0;
    int k_only = 0;
    u64 k_base_ops = 0;
    std::string only_variant;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) cuda_dev = std::atoi(argv[++i]);
        else if (a == "--bench") do_bench = true;
        else if (a == "--k-sweep") do_ksweep = true;
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--only" && i + 1 < argc) only_variant = argv[++i];
        else if (a == "--T" && i + 1 < argc) T_override = std::atoi(argv[++i]);
        else if (a == "--launches" && i + 1 < argc) launches_override = std::atoi(argv[++i]);
        else if (a == "--k-only" && i + 1 < argc) k_only = std::atoi(argv[++i]);
        else if (a == "--k-base-ops" && i + 1 < argc) k_base_ops = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--list") {
            for (const auto& sp : get_variants()) {
                std::printf("%s\n", sp.name.c_str());
            }
            return 0;
        }
    }

    if (!do_bench && !do_ksweep) do_bench = true;
    CUDA_CHECK(cudaSetDevice(cuda_dev));

    int rc = 0;
    if (do_bench)  rc |= run_bench(cuda_dev, seconds, only_variant, T_override, launches_override, out_path);
    if (do_ksweep) rc |= run_k_sweep(cuda_dev, k_base_ops, k_only, out_path);
    return rc;
}
