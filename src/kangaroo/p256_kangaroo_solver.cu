// ===========================================================================
// NIST P-256 (secp256r1) End-to-End Z/2 Kangaroo Solver & Production DP-Writer
//
// Production verification, bounded-interval audit, and sustained DP burn-in modes:
//   --mode self-test          : CPU vs GPU bit-exact walk/DP check + live 40-bit solve
//   --mode kangaroo-audit     : N independent random-key solves on NIST P-256
//                               (GPU P4 -> 32 B DP buffer -> host resolver -> [d]G==Q)
//                               with 95% bootstrap CI, Lilliefors Rayleigh KS diagnostics, JSON report
//   --mode dp-overhead-burnin : 300 s sustained thermal burn-in of P4i WITH real
//                               global 32 B DpRecordP256 writes + k_confirm_cycles
//                               + 1 Hz NVML telemetry + warm-GPU A/B/C overhead delta
// ===========================================================================

#include "field/fe_p256_cpu.hpp"
#include "host/nvml_logger.hpp"
#include "kangaroo/p256_kangaroo_common.hpp"
#include "kangaroo/p256_kangaroo_gpu.cuh"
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
using namespace p256::kangaroo;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                            \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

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

fe_p256 host_to_dev_fe(const fe_p256_host& h) {
    return fe_p256{h.v[0], h.v[1], h.v[2], h.v[3], h.v[4], h.v[5], h.v[6], h.v[7]};
}

void pack_tbl_host(const std::vector<fe_p256_host>& src, std::vector<uint4>& dst) {
    size_t n = src.size();
    dst.resize(2 * n);
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i]     = make_uint4(src[i].v[0], src[i].v[1], src[i].v[2], src[i].v[3]);
        dst[2 * i + 1] = make_uint4(src[i].v[4], src[i].v[5], src[i].v[6], src[i].v[7]);
    }
}

void unpack_soa_host(const std::vector<uint4>& src, long n, std::vector<fe_p256_host>& dst) {
    dst.resize(static_cast<size_t>(n));
    for (long i = 0; i < n; ++i) {
        uint4 lo = src[static_cast<size_t>(i)];
        uint4 hi = src[static_cast<size_t>(i + n)];
        dst[static_cast<size_t>(i)] = fe_p256_host{{
            lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w
        }};
    }
}

struct GpuPow2Mont {
    uint4* dGx = nullptr;
    uint4* dGy = nullptr;

    void init() {
        const auto& tbl = get_G_pow2_mont_table();
        std::vector<fe_p256_host> hx(256), hy(256);
        for (int i = 0; i < 256; ++i) {
            hx[i] = tbl[i].x;
            hy[i] = tbl[i].y;
        }
        std::vector<uint4> px, py;
        pack_tbl_host(hx, px);
        pack_tbl_host(hy, py);
        size_t bytes = px.size() * sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&dGx, bytes));
        CUDA_CHECK(cudaMalloc(&dGy, bytes));
        CUDA_CHECK(cudaMemcpy(dGx, px.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dGy, py.data(), bytes, cudaMemcpyHostToDevice));
    }

    void destroy() {
        if (dGx) cudaFree(dGx);
        if (dGy) cudaFree(dGy);
        dGx = dGy = nullptr;
    }
};

struct GpuJumpTable {
    uint4* dGX    = nullptr;
    uint4* dGY    = nullptr;
    uint4* dJumpS = nullptr;
    uint32_t K     = 0;
    uint32_t n_esc = 0;

    void upload(const KangarooJumpTable& tbl) {
        destroy();
        K = tbl.K;
        n_esc = tbl.n_esc;
        size_t total = tbl.jump_pts_mont.size();
        std::vector<fe_p256_host> hx(total), hy(total);
        std::vector<uint4> js(total);
        for (size_t i = 0; i < total; ++i) {
            hx[i] = tbl.jump_pts_mont[i].x;
            hy[i] = tbl.jump_pts_mont[i].y;
            uint64_t lo = tbl.jump_s[i].lo;
            uint64_t hi = static_cast<uint64_t>(tbl.jump_s[i].hi);
            js[i] = make_uint4(
                static_cast<u32>(lo), static_cast<u32>(lo >> 32),
                static_cast<u32>(hi), static_cast<u32>(hi >> 32));
        }
        std::vector<uint4> px, py;
        pack_tbl_host(hx, px);
        pack_tbl_host(hy, py);
        CUDA_CHECK(cudaMalloc(&dGX, px.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dGY, py.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dJumpS, js.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMemcpy(dGX, px.data(), px.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dGY, py.data(), py.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dJumpS, js.data(), js.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    }

    void destroy() {
        if (dGX) cudaFree(dGX);
        if (dGY) cudaFree(dGY);
        if (dJumpS) cudaFree(dJumpS);
        dGX = dGY = dJumpS = nullptr;
    }
};

struct KangarooLaunchGeom {
    int  grid       = 1;
    int  bdim       = 256;
    int  k_inv      = 2;
    int  batch_M    = 1;
    long B          = 256;
    long W          = 256;
    size_t smem     = 0;
};

KangarooLaunchGeom select_kangaroo_geom(int bits, int sms, int user_M) {
    KangarooLaunchGeom g{};
    if (user_M > 0) {
        g.grid    = sms;
        g.bdim    = 512;
        g.k_inv   = 4;
        g.batch_M = user_M;
    } else if (bits <= 42) {
        g.grid    = std::min(sms, 16);
        g.bdim    = 256;
        g.k_inv   = 2;
        g.batch_M = 1;
    } else if (bits <= 50) {
        g.grid    = std::min(sms, 64);
        g.bdim    = 256;
        g.k_inv   = 2;
        g.batch_M = 2;
    } else if (bits <= 58) {
        g.grid    = sms;
        g.bdim    = 256;
        g.k_inv   = 2;
        g.batch_M = 2;
    } else if (bits <= 64) {
        g.grid    = sms;
        g.bdim    = 512;
        g.k_inv   = 4;
        g.batch_M = 4;
    } else {
        g.grid    = sms;
        g.bdim    = 512;
        g.k_inv   = 4;
        g.batch_M = 8;
    }
    g.B = static_cast<long>(g.grid) * g.bdim;
    g.W = g.B * g.batch_M;
    g.smem = (g.bdim == 512)
           ? l2res_coop_smem_bytes_p256<512, 4>()
           : l2res_coop_smem_bytes_p256<256, 2>();
    return g;
}

void launch_kangaroo_p4(
        const KangarooLaunchGeom& g,
        uint4* dXa, uint4* dYa, uint4* dPref, u32* dMeta,
        uint4* dDistFlags, uint8_t* dTrapFlags,
        const uint4* dGX, const uint4* dGY, const uint4* dJumpS,
        DpRecordP256* dDpBuf, u64* dDpCount, u64* dDpOverflow, u64 dp_cap,
        int K, int n_esc, int T, int log2dp, bool enable_brent_escape) {
    if (g.bdim == 512) {
        k_p256_kangaroo_p4_t<512, 4, 1><<<g.grid, 512, g.smem>>>(
            dXa, dYa, dPref, dMeta, dDistFlags, dTrapFlags,
            dGX, dGY, dJumpS, dDpBuf, dDpCount, dDpOverflow, dp_cap,
            g.B, g.batch_M, K, n_esc, T, log2dp, enable_brent_escape);
    } else {
        k_p256_kangaroo_p4_t<256, 2, 1><<<g.grid, 256, g.smem>>>(
            dXa, dYa, dPref, dMeta, dDistFlags, dTrapFlags,
            dGX, dGY, dJumpS, dDpBuf, dDpCount, dDpOverflow, dp_cap,
            g.B, g.batch_M, K, n_esc, T, log2dp, enable_brent_escape);
    }
}

struct TrialOutcome {
    int           trial_idx       = 0;
    bool          solved          = false;
    bool          exact_key_match = false;
    i128_p256     secret_d        = i128_zero();
    i128_p256     recovered_d     = i128_zero();
    ec_pt_p256    Q_std{};
    u64           total_ops       = 0ULL;
    double        ops_over_sqrtW  = 0.0;
    double        elapsed_s       = 0.0;
    double        gops_s          = 0.0;
    u64           dps_collected   = 0ULL;
    u64           dp_overflows    = 0ULL;
    CollisionKind collision_kind  = CollisionKind::None;
};

// Reusable GPU workspace for fast multi-trial Kangaroo audits
struct KangarooGpuWorkspace {
    KangarooLaunchGeom geom{};
    uint4*        dXa         = nullptr;
    uint4*        dYa         = nullptr;
    uint4*        dPref       = nullptr;
    u32*          dMeta       = nullptr;
    uint4*        dDistFlags  = nullptr;
    uint8_t*      dTrapFlags  = nullptr;
    DpRecordP256* dDpBuf      = nullptr;
    u64*          dDpCount    = nullptr;
    u64*          dDpOverflow = nullptr;
    u64           dp_cap      = 0ULL;
    std::vector<DpRecordP256> hDpBuf;

    void allocate(const KangarooLaunchGeom& g, u64 dp_capacity) {
        destroy();
        geom   = g;
        dp_cap = dp_capacity;
        size_t wbytes = static_cast<size_t>(2 * g.W) * sizeof(uint4);
        size_t pbytes = (g.batch_M > 1)
                      ? (static_cast<size_t>(2 * (g.batch_M - 1) * g.B) * sizeof(uint4))
                      : (2 * sizeof(uint4));
        CUDA_CHECK(cudaMalloc(&dXa, wbytes));
        CUDA_CHECK(cudaMalloc(&dYa, wbytes));
        CUDA_CHECK(cudaMalloc(&dPref, pbytes));
        CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(g.W) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&dDistFlags, static_cast<size_t>(g.W) * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dTrapFlags, static_cast<size_t>(g.W) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&dDpBuf, static_cast<size_t>(dp_cap) * sizeof(DpRecordP256)));
        CUDA_CHECK(cudaMalloc(&dDpCount, sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&dDpOverflow, sizeof(u64)));
        hDpBuf.resize(static_cast<size_t>(dp_cap));
    }

    void destroy() {
        if (dXa) cudaFree(dXa);
        if (dYa) cudaFree(dYa);
        if (dPref) cudaFree(dPref);
        if (dMeta) cudaFree(dMeta);
        if (dDistFlags) cudaFree(dDistFlags);
        if (dTrapFlags) cudaFree(dTrapFlags);
        if (dDpBuf) cudaFree(dDpBuf);
        if (dDpCount) cudaFree(dDpCount);
        if (dDpOverflow) cudaFree(dDpOverflow);
        dXa = dYa = dPref = dDistFlags = nullptr;
        dMeta = nullptr;
        dTrapFlags = nullptr;
        dDpBuf = nullptr;
        dDpCount = dDpOverflow = nullptr;
    }
};

TrialOutcome solve_single_key_gpu(
        const GpuPow2Mont& pow2,
        const GpuJumpTable& gtbl,
        KangarooGpuWorkspace& ws,
        const KangarooConfig& cfg,
        i128_p256 secret_d,
        u64 trial_seed,
        int trial_idx) {
    TrialOutcome out{};
    out.trial_idx = trial_idx;
    out.secret_d  = secret_d;

    const i128_p256 base_a = i128_zero();
    const ec_pt_p256 Q_std = ec_scal_mul_G_fast_h(i128_nonneg_to_fe_scalar(secret_d), false);
    out.Q_std = Q_std;
    i128_p256 midpoint{};
    const ec_pt_p256 Qs_mont = compute_shifted_target_mont_h(Q_std, base_a, cfg.bits, midpoint);

    const uint32_t dp_bits = (cfg.dp_bits > 0u) ? cfg.dp_bits : auto_select_dp_bits(cfg.bits, cfg.num_walkers);
    const double sqrtW_d = std::ldexp(1.0, cfg.bits / 2) * ((cfg.bits & 1) ? 1.4142135623730951 : 1.0);
    const u64 max_ops = static_cast<u64>(std::min(1.8e19, 12.0 * sqrtW_d + static_cast<double>(ws.geom.W) * 64.0));

    // Choose batch steps T so each GPU launch emits ~min(dp_cap / 4, 65536) DPs and takes ~5-40 ms
    const double expected_dps_per_step = static_cast<double>(ws.geom.W) / std::ldexp(1.0, static_cast<int>(dp_bits));
    int T_batch = 64;
    if (expected_dps_per_step > 0.0) {
        double target_dps = std::min(static_cast<double>(ws.dp_cap) * 0.25, 65536.0);
        int t_dp = static_cast<int>(std::floor(target_dps / expected_dps_per_step));
        T_batch = std::clamp(t_dp, 4, 512);
    }
    // Cap per-batch ops to ~0.08 * sqrt(W) so we don't massively overshoot solve ops!
    int t_overshoot = std::max(4, static_cast<int>(std::floor((0.08 * sqrtW_d) / static_cast<double>(ws.geom.W))));
    if (T_batch > t_overshoot) T_batch = t_overshoot;

    // Seed walkers on GPU
    auto t0 = std::chrono::steady_clock::now();
    int init_grid = static_cast<int>((ws.geom.W + 255) / 256);
    k_init_kangaroo_walkers_p256<<<init_grid, 256>>>(
        pow2.dGx, pow2.dGy,
        host_to_dev_fe(Qs_mont.x), host_to_dev_fe(Qs_mont.y),
        ws.dXa, ws.dYa, ws.dMeta, ws.dDistFlags, ws.dTrapFlags,
        ws.geom.W, cfg.bits, trial_seed);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Size initial host hash table from expected DPs
    size_t est_dps = static_cast<size_t>(std::min(1.6e7, (2.5 * sqrtW_d) / std::ldexp(1.0, static_cast<int>(dp_bits))));
    DpCollectorP256 collector(Q_std, base_a, cfg.bits, std::max<size_t>(est_dps * 2, 16384));

    u64 total_ops = 0ULL;
    u64 total_ovf = 0ULL;

    while (total_ops < max_ops) {
        CUDA_CHECK(cudaMemset(ws.dDpCount, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(ws.dDpOverflow, 0, sizeof(u64)));

        launch_kangaroo_p4(
            ws.geom, ws.dXa, ws.dYa, ws.dPref, ws.dMeta, ws.dDistFlags, ws.dTrapFlags,
            gtbl.dGX, gtbl.dGY, gtbl.dJumpS,
            ws.dDpBuf, ws.dDpCount, ws.dDpOverflow, ws.dp_cap,
            static_cast<int>(gtbl.K), static_cast<int>(gtbl.n_esc),
            T_batch, static_cast<int>(dp_bits), cfg.enable_brent_escape);
        CUDA_CHECK(cudaDeviceSynchronize());

        total_ops += static_cast<u64>(ws.geom.W) * static_cast<u64>(T_batch);

        u64 batch_dps = 0ULL, batch_ovf = 0ULL;
        CUDA_CHECK(cudaMemcpy(&batch_dps, ws.dDpCount, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&batch_ovf, ws.dDpOverflow, sizeof(u64), cudaMemcpyDeviceToHost));
        total_ovf += batch_ovf;

        u64 to_copy = std::min(batch_dps, ws.dp_cap);
        if (to_copy > 0ULL) {
            CUDA_CHECK(cudaMemcpy(ws.hDpBuf.data(), ws.dDpBuf,
                                  static_cast<size_t>(to_copy) * sizeof(DpRecordP256),
                                  cudaMemcpyDeviceToHost));
            if (collector.insert_batch(ws.hDpBuf.data(), static_cast<size_t>(to_copy))) {
                break;
            }
        }
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto& res = collector.result();

    out.solved          = res.solved;
    out.recovered_d     = res.recovered_d;
    out.exact_key_match = res.solved && i128_eq(res.recovered_d, secret_d)
                       && ec_verify_key_i128_std_h(res.recovered_d, Q_std);
    out.total_ops       = total_ops;
    out.ops_over_sqrtW  = static_cast<double>(total_ops) / sqrtW_d;
    out.elapsed_s       = dt;
    out.gops_s          = (dt > 0.0) ? (static_cast<double>(total_ops) / (dt * 1e9)) : 0.0;
    out.dps_collected   = res.total_dps_seen;
    out.dp_overflows    = total_ovf;
    out.collision_kind  = res.kind;
    return out;
}

// ===========================================================================
// Mode 1: --mode self-test (CPU vs GPU bit-exact walk/DP + live 40-bit solve)
// ===========================================================================
int run_self_test(int cuda_dev) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_dev));
    std::printf("=== P-256 Kangaroo GPU Self-Test (%s, %d SMs, cc %d.%d) ===\n",
                prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    // 1. i128 & DpRecordP256 sanity checks
    {
        i128_p256 a = i128_from_i64(-123456789012345LL);
        i128_p256 b = i128_from_u64(0xCAFEBABE12345678ULL);
        i128_p256 s = i128_add(a, b);
        i128_p256 r = i128_sub(s, b);
        if (!i128_eq(r, a)) {
            std::fprintf(stderr, "FAIL: i128 add/sub round-trip\n");
            return 1;
        }
        uint64_t pk = pack_dist_hi_flags(-17LL, KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG);
        if (unpack_dist_hi(pk) != -17LL || unpack_dist_flags(pk) != (KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG)) {
            std::fprintf(stderr, "FAIL: dist_hi_flags pack/unpack\n");
            return 1;
        }
    }

    // 2. Bit-exact CPU vs GPU initialization, stepping, and DP emission test
    const int bits = 40;
    KangarooConfig cfg{};
    cfg.bits                = bits;
    cfg.jump_k              = 64u;
    cfg.n_esc               = 32u;
    cfg.dp_bits             = 4u;
    cfg.num_walkers         = 2048ULL;
    cfg.enable_brent_escape = true;

    KangarooJumpTable htbl = build_jump_table(cfg);
    GpuPow2Mont pow2;
    pow2.init();
    GpuJumpTable gtbl;
    gtbl.upload(htbl);

    const i128_p256 secret_d = i128_from_u64(0x000000A53C719B2FULL & ((1ULL << bits) - 1ULL));
    const ec_pt_p256 Q_std   = ec_scal_mul_G_fast_h(i128_nonneg_to_fe_scalar(secret_d), false);
    i128_p256 midpoint{};
    const ec_pt_p256 Qs_mont = compute_shifted_target_mont_h(Q_std, i128_zero(), bits, midpoint);

    const u64 trial_seed = 0x20261214CAFE0001ULL;

    // CPU init
    std::vector<KangarooWalkerCpu> cpu_walkers;
    init_kangaroo_walkers_cpu(cfg, Qs_mont, trial_seed, cpu_walkers);

    // GPU init (grid=4, bdim=256, k_inv=2, M=2 => B=1024, W=2048)
    KangarooLaunchGeom g{};
    g.grid    = 4;
    g.bdim    = 256;
    g.k_inv   = 2;
    g.batch_M = 2;
    g.B       = 1024;
    g.W       = 2048;
    g.smem    = l2res_coop_smem_bytes_p256<256, 2>();

    KangarooGpuWorkspace ws;
    ws.allocate(g, 262144ULL);

    k_init_kangaroo_walkers_p256<<<8, 256>>>(
        pow2.dGx, pow2.dGy,
        host_to_dev_fe(Qs_mont.x), host_to_dev_fe(Qs_mont.y),
        ws.dXa, ws.dYa, ws.dMeta, ws.dDistFlags, ws.dTrapFlags,
        g.W, bits, trial_seed);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto verify_states = [&](const char* stage) -> bool {
        std::vector<uint4> hXa(2 * g.W), hYa(2 * g.W), hDF(g.W);
        std::vector<u32> hMeta(g.W);
        CUDA_CHECK(cudaMemcpy(hXa.data(), ws.dXa, hXa.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hYa.data(), ws.dYa, hYa.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hMeta.data(), ws.dMeta, hMeta.size() * sizeof(u32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hDF.data(), ws.dDistFlags, hDF.size() * sizeof(uint4), cudaMemcpyDeviceToHost));

        std::vector<fe_p256_host> gx, gy;
        unpack_soa_host(hXa, g.W, gx);
        unpack_soa_host(hYa, g.W, gy);

        for (long i = 0; i < g.W; ++i) {
            const auto& cw = cpu_walkers[static_cast<size_t>(i)];
            uint4 df = hDF[static_cast<size_t>(i)];
            uint64_t dlo = static_cast<uint64_t>(df.x) | (static_cast<uint64_t>(df.y) << 32);
            uint64_t dpk = static_cast<uint64_t>(df.z) | (static_cast<uint64_t>(df.w) << 32);
            i128_p256 gdist{dlo, unpack_dist_hi(dpk)};
            uint32_t gflags = unpack_dist_flags(dpk);

            if (!fe_eq_h(gx[static_cast<size_t>(i)], cw.x) ||
                !fe_eq_h(gy[static_cast<size_t>(i)], cw.y) ||
                hMeta[static_cast<size_t>(i)] != cw.meta ||
                !i128_eq(gdist, cw.dist) ||
                gflags != cw.flags) {
                std::fprintf(stderr, "FAIL [%s] mismatch at walker %ld!\n", stage, i);
                std::fprintf(stderr, "  CPU x=%s dist=%s flags=%u meta=0x%08x\n",
                             fe_to_hex(cw.x).c_str(), i128_to_hex(cw.dist).c_str(), cw.flags, cw.meta);
                std::fprintf(stderr, "  GPU x=%s dist=%s flags=%u meta=0x%08x\n",
                             fe_to_hex(gx[static_cast<size_t>(i)]).c_str(), i128_to_hex(gdist).c_str(),
                             gflags, hMeta[static_cast<size_t>(i)]);
                return false;
            }
        }
        return true;
    };

    if (!verify_states("init")) return 1;
    std::printf("  [PASS] Bit-exact CPU vs GPU walker initialization (2,048 walkers, K=64)\n");

    // Step 64 iterations on both CPU and GPU and compare states + emitted DP sets
    const int T_test = 64;
    const u32 dpmask = (1u << cfg.dp_bits) - 1u;
    std::vector<DpRecordP256> cpu_dps;
    for (int t = 0; t < T_test; ++t) {
        for (size_t i = 0; i < cpu_walkers.size(); ++i) {
            DpRecordP256 rec{};
            if (kangaroo_step_cpu(cpu_walkers[i], htbl, dpmask, cfg.enable_brent_escape, rec)) {
                cpu_dps.push_back(rec);
            }
        }
    }

    CUDA_CHECK(cudaMemset(ws.dDpCount, 0, sizeof(u64)));
    CUDA_CHECK(cudaMemset(ws.dDpOverflow, 0, sizeof(u64)));
    launch_kangaroo_p4(
        g, ws.dXa, ws.dYa, ws.dPref, ws.dMeta, ws.dDistFlags, ws.dTrapFlags,
        gtbl.dGX, gtbl.dGY, gtbl.dJumpS,
        ws.dDpBuf, ws.dDpCount, ws.dDpOverflow, ws.dp_cap,
        static_cast<int>(gtbl.K), static_cast<int>(gtbl.n_esc),
        T_test, static_cast<int>(cfg.dp_bits), cfg.enable_brent_escape);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (!verify_states("step_64")) return 1;

    u64 gpu_dp_cnt = 0ULL, gpu_dp_ovf = 0ULL;
    CUDA_CHECK(cudaMemcpy(&gpu_dp_cnt, ws.dDpCount, sizeof(u64), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gpu_dp_ovf, ws.dDpOverflow, sizeof(u64), cudaMemcpyDeviceToHost));
    if (gpu_dp_ovf != 0ULL || gpu_dp_cnt != static_cast<u64>(cpu_dps.size())) {
        std::fprintf(stderr, "FAIL: DP count mismatch CPU=%zu GPU=%llu ovf=%llu\n",
                     cpu_dps.size(), static_cast<unsigned long long>(gpu_dp_cnt),
                     static_cast<unsigned long long>(gpu_dp_ovf));
        return 1;
    }

    std::vector<DpRecordP256> gpu_dps(static_cast<size_t>(gpu_dp_cnt));
    CUDA_CHECK(cudaMemcpy(gpu_dps.data(), ws.dDpBuf,
                          gpu_dps.size() * sizeof(DpRecordP256), cudaMemcpyDeviceToHost));
    auto dp_less = [](const DpRecordP256& a, const DpRecordP256& b) {
        if (a.walker_id != b.walker_id) return a.walker_id < b.walker_id;
        if (a.x_hi != b.x_hi) return a.x_hi < b.x_hi;
        if (a.x_lo_hash != b.x_lo_hash) return a.x_lo_hash < b.x_lo_hash;
        if (a.dist_lo != b.dist_lo) return a.dist_lo < b.dist_lo;
        return a.dist_hi_flags < b.dist_hi_flags;
    };
    std::sort(cpu_dps.begin(), cpu_dps.end(), dp_less);
    std::sort(gpu_dps.begin(), gpu_dps.end(), dp_less);
    for (size_t i = 0; i < cpu_dps.size(); ++i) {
        if (std::memcmp(&cpu_dps[i], &gpu_dps[i], sizeof(DpRecordP256)) != 0) {
            std::fprintf(stderr, "FAIL: DpRecordP256 mismatch at sorted index %zu!\n", i);
            return 1;
        }
    }
    std::printf("  [PASS] Bit-exact CPU vs GPU walk & DP emission (%d steps x 2,048 walkers = %d ops, %zu exact DPs)\n",
                T_test, T_test * 2048, cpu_dps.size());

    // 3. Fast end-to-end 40-bit NIST P-256 live GPU solve
    KangarooConfig solve_cfg{};
    solve_cfg.bits                = 40;
    solve_cfg.jump_k              = 1024u;
    solve_cfg.n_esc               = 32u;
    solve_cfg.dp_bits             = 4u;
    solve_cfg.num_walkers         = static_cast<uint64_t>(g.W);
    solve_cfg.enable_brent_escape = true;

    KangarooJumpTable stbl = build_jump_table(solve_cfg);
    gtbl.upload(stbl);
    TrialOutcome res = solve_single_key_gpu(pow2, gtbl, ws, solve_cfg, secret_d, trial_seed ^ 0x40ULL, 0);
    if (!res.exact_key_match) {
        std::fprintf(stderr, "FAIL: 40-bit GPU solve failed (solved=%d)\n", res.solved ? 1 : 0);
        return 1;
    }
    std::printf("  [PASS] Live 40-bit NIST P-256 GPU solve: d=%s verified ([d]G==Q), ops=%llu (%.3f*sqrt(W)), %.3f s, %llu DPs\n",
                i128_to_hex(res.recovered_d).c_str(),
                static_cast<unsigned long long>(res.total_ops),
                res.ops_over_sqrtW, res.elapsed_s,
                static_cast<unsigned long long>(res.dps_collected));

    ws.destroy();
    gtbl.destroy();
    pow2.destroy();
    std::printf("=== SELF-TEST PASSED ===\n");
    return 0;
}

// ===========================================================================
// Mode 2: --mode kangaroo-audit (N independent random-key GPU solves + JSON)
// ===========================================================================
int run_kangaroo_audit(
        int cuda_dev, int bits, int trials, uint32_t jump_k,
        uint32_t dp_bits_opt, int user_M, u64 seed, const std::string& out_path) {
    if (bits < 24 || bits > 72) {
        std::fprintf(stderr, "ERROR: --bits must be in [24, 72] (got %d)\n", bits);
        return 1;
    }
    if (trials < 1) {
        std::fprintf(stderr, "ERROR: --trials must be >= 1\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_dev));
    NvmlLogger nvml;
    nvml.init_for_cuda_device(cuda_dev);
    const int sms = prop.multiProcessorCount;

    KangarooLaunchGeom geom = select_kangaroo_geom(bits, sms, user_M);
    uint32_t eff_k = (jump_k > 0u) ? jump_k : ((bits >= 59) ? 4096u : 1024u);
    if (!is_power_of_two_u32(eff_k) || eff_k < 64u || eff_k > 16384u) {
        std::fprintf(stderr, "ERROR: --jump-k must be a power of 2 in [64, 16384]\n");
        return 1;
    }

    KangarooConfig cfg{};
    cfg.bits                = bits;
    cfg.jump_k              = eff_k;
    cfg.n_esc               = 32u;
    cfg.num_walkers         = static_cast<uint64_t>(geom.W);
    cfg.dp_bits             = (dp_bits_opt > 0u) ? dp_bits_opt : auto_select_dp_bits(bits, cfg.num_walkers);
    cfg.table_seed          = seed;
    cfg.enable_brent_escape = true;

    const double sqrtW_d = std::ldexp(1.0, bits / 2) * ((bits & 1) ? 1.4142135623730951 : 1.0);
    const double dp_tail_ratio = (static_cast<double>(geom.W) * std::ldexp(1.0, static_cast<int>(cfg.dp_bits))) / sqrtW_d;

    std::printf("=== NIST P-256 Z/2 Kangaroo Audit (%s, %d SMs, ECC %s) ===\n",
                prop.name, sms, nvml.ecc_current().c_str());
    std::printf("  bits=%d (sqrt(W)=%.3e), trials=%d, K=%u, n_esc=%u, dp_bits=%u\n",
                bits, sqrtW_d, trials, cfg.jump_k, cfg.n_esc, cfg.dp_bits);
    std::printf("  P4 geom: grid=%d, bdim=%d, K_INV=%d, M=%d -> W=%ld walkers (DP tail m/theta=%.3f*sqrt(W))\n",
                geom.grid, geom.bdim, geom.k_inv, geom.batch_M, geom.W, dp_tail_ratio);

    GpuPow2Mont pow2;
    pow2.init();
    KangarooJumpTable htbl = build_jump_table(cfg);
    GpuJumpTable gtbl;
    gtbl.upload(htbl);

    KangarooGpuWorkspace ws;
    ws.allocate(geom, 1048576ULL); // 32 MiB device DP buffer per batch drain

    cudaFuncAttributes attr{};
    const void* fn = (geom.bdim == 512)
        ? reinterpret_cast<const void*>(k_p256_kangaroo_p4_t<512, 4, 1>)
        : reinterpret_cast<const void*>(k_p256_kangaroo_p4_t<256, 2, 1>);
    CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
    std::printf("  Kernel regs=%d, localBytes=%zu B, smem=%zu B\n",
                attr.numRegs, attr.localSizeBytes, geom.smem);

    std::atomic<unsigned long long> cum_ops{0};
    if (nvml.ready()) nvml.start(&cum_ops, 500);

    std::vector<TrialOutcome> outcomes;
    outcomes.reserve(static_cast<size_t>(trials));
    std::vector<double> ratios;
    ratios.reserve(static_cast<size_t>(trials));

    u64 key_rng = seed ^ (static_cast<u64>(bits) * 0x9E3779B97F4A7C15ULL) ^ 0xA1B2C3D4E5F60789ULL;

    int solved_cnt = 0;
    int tw_cnt = 0, ww_cnt = 0;
    u64 total_ops_all = 0ULL, total_dps_all = 0ULL, total_ovf_all = 0ULL;
    double total_time_s = 0.0;

    for (int tr = 0; tr < trials; ++tr) {
        // Generate uniform random secret key d in [1, 2^b - 1] with full b-bit entropy
        // (independent 64-bit limbs guarantee zero trailing-zero bias for bits in [65..72]).
        u64 r_lo = kang_splitmix64(key_rng);
        u64 r_hi = kang_splitmix64(key_rng);
        i128_p256 secret_d{};
        if (bits < 64) {
            secret_d.lo = r_lo & ((1ULL << bits) - 1ULL);
            secret_d.hi = 0LL;
        } else if (bits == 64) {
            secret_d.lo = r_lo;
            secret_d.hi = 0LL;
        } else {
            const int hi_bits = bits - 64;
            secret_d.lo = r_lo;
            secret_d.hi = static_cast<int64_t>(r_hi & ((1ULL << hi_bits) - 1ULL));
        }
        if (i128_is_zero(secret_d)) secret_d = i128_from_u64(1ULL);

        u64 tseed = kang_splitmix64(key_rng);
        TrialOutcome res = solve_single_key_gpu(pow2, gtbl, ws, cfg, secret_d, tseed, tr);
        cum_ops.fetch_add(res.total_ops, std::memory_order_relaxed);

        outcomes.push_back(res);
        if (res.exact_key_match) {
            solved_cnt++;
            ratios.push_back(res.ops_over_sqrtW);
            if (res.collision_kind == CollisionKind::TameWild) tw_cnt++;
            else if (res.collision_kind == CollisionKind::WildWildOppSign) ww_cnt++;
        }
        total_ops_all += res.total_ops;
        total_dps_all += res.dps_collected;
        total_ovf_all += res.dp_overflows;
        total_time_s  += res.elapsed_s;

        std::printf("  [trial %3d/%3d] %s | c=%.4f*sqrt(W) | ops=%11llu | %.3f s (%.3f G/s) | DPs=%7llu | kind=%s\n",
                    tr + 1, trials,
                    res.exact_key_match ? "PASS" : "FAIL",
                    res.ops_over_sqrtW,
                    static_cast<unsigned long long>(res.total_ops),
                    res.elapsed_s, res.gops_s,
                    static_cast<unsigned long long>(res.dps_collected),
                    res.collision_kind == CollisionKind::TameWild ? "T-W"
                        : (res.collision_kind == CollisionKind::WildWildOppSign ? "W+-W-" : "none"));
        std::fflush(stdout);
    }

    NvmlWindowStats nst{};
    if (nvml.ready()) {
        nvml.stop();
        nst = NvmlLogger::summarize(nvml.samples(), 0.0);
    }

    KangarooAuditStats st = compute_audit_stats(ratios);
    double agg_gops = (total_time_s > 0.0) ? (static_cast<double>(total_ops_all) / (total_time_s * 1e9)) : 0.0;

    std::printf("\n=== AUDIT SUMMARY (%d-bit NIST P-256, %d/%d verified) ===\n", bits, solved_cnt, trials);
    std::printf("  mean(ops/sqrt(W)) = %.4f +/- %.4f (95%% boot CI [%.4f, %.4f])\n",
                st.mean_c, st.sd_c, st.ci95_boot_lo, st.ci95_boot_hi);
    std::printf("  median=%.4f, min=%.4f, max=%.4f, sd/mean=%.4f (pure Rayleigh=0.5227; scale-mixture >0.5227)\n",
                st.median_c, st.min_c, st.max_c, st.sd_over_mean);
    std::printf("  Descriptive Rayleigh KS D=%.4f (p_lilliefors=%.4f, uncal_p=%.4f) | Collisions: T-W=%d, W+-W-=%d\n",
                st.rayleigh_ks_D, st.rayleigh_ks_p_lilliefors, st.rayleigh_ks_p_approx, tw_cnt, ww_cnt);
    std::printf("  Aggregate: %.3f G ops/s, %.2f s total, %llu DPs, %llu overflows, ECC DBE=%llu\n",
                agg_gops, total_time_s,
                static_cast<unsigned long long>(total_dps_all),
                static_cast<unsigned long long>(total_ovf_all),
                nst.max_ecc_dbe);

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << std::fixed << std::setprecision(6);
        f << "{\n";
        f << "  \"schema_version\": \"secp256r1-blackwell-rho.kangaroo_audit.v1\",\n";
        f << "  \"captured_utc\": \"" << utc_now_iso() << "\",\n";
        f << "  \"gpu\": {\n";
        f << "    \"name\": \"" << prop.name << "\",\n";
        f << "    \"sms\": " << sms << ",\n";
        f << "    \"cc\": \"" << prop.major << "." << prop.minor << "\",\n";
        f << "    \"driver\": \"" << nvml.driver_version() << "\",\n";
        f << "    \"ecc_current\": \"" << nvml.ecc_current() << "\",\n";
        f << "    \"kernel_regs\": " << attr.numRegs << ",\n";
        f << "    \"kernel_local_bytes\": " << attr.localSizeBytes << ",\n";
        f << "    \"mean_power_W\": " << nst.mean_power_W << ",\n";
        f << "    \"mean_sm_MHz\": " << nst.mean_sm_MHz << ",\n";
        f << "    \"mean_temp_C\": " << nst.mean_temp_C << ",\n";
        f << "    \"max_ecc_dbe\": " << nst.max_ecc_dbe << "\n";
        f << "  },\n";
        f << "  \"config\": {\n";
        f << "    \"bits\": " << bits << ",\n";
        f << "    \"trials\": " << trials << ",\n";
        f << "    \"jump_k\": " << cfg.jump_k << ",\n";
        f << "    \"n_esc\": " << cfg.n_esc << ",\n";
        f << "    \"dp_bits\": " << cfg.dp_bits << ",\n";
        f << "    \"grid\": " << geom.grid << ",\n";
        f << "    \"bdim\": " << geom.bdim << ",\n";
        f << "    \"k_inv_warps\": " << geom.k_inv << ",\n";
        f << "    \"batch_M\": " << geom.batch_M << ",\n";
        f << "    \"walkers\": " << geom.W << ",\n";
        f << "    \"mean_jump_s_hex\": \"" << i128_to_hex(htbl.mean_s) << "\",\n";
        f << "    \"dp_tail_over_sqrtW\": " << dp_tail_ratio << ",\n";
        f << "    \"g_x_hex\": \"" << fe_to_hex(GX_FE) << "\",\n";
        f << "    \"g_y_hex\": \"" << fe_to_hex(GY_FE) << "\",\n";
        f << "    \"seed\": " << seed << "\n";
        f << "  },\n";
        f << "  \"summary\": {\n";
        f << "    \"solved\": " << solved_cnt << ",\n";
        f << "    \"trials\": " << trials << ",\n";
        f << "    \"mean_c\": " << st.mean_c << ",\n";
        f << "    \"median_c\": " << st.median_c << ",\n";
        f << "    \"sd_c\": " << st.sd_c << ",\n";
        f << "    \"min_c\": " << st.min_c << ",\n";
        f << "    \"max_c\": " << st.max_c << ",\n";
        f << "    \"sd_over_mean\": " << st.sd_over_mean << ",\n";
        f << "    \"rayleigh_sd_over_mean_theory\": 0.522723,\n";
        f << "    \"ci95_norm_lo\": " << st.ci95_norm_lo << ",\n";
        f << "    \"ci95_norm_hi\": " << st.ci95_norm_hi << ",\n";
        f << "    \"ci95_boot_lo\": " << st.ci95_boot_lo << ",\n";
        f << "    \"ci95_boot_hi\": " << st.ci95_boot_hi << ",\n";
        f << "    \"rayleigh_ks_D\": " << st.rayleigh_ks_D << ",\n";
        f << "    \"rayleigh_ks_p_lilliefors\": " << st.rayleigh_ks_p_lilliefors << ",\n";
        f << "    \"rayleigh_ks_p_approx\": " << st.rayleigh_ks_p_approx << ",\n";
        f << "    \"ks_note\": \"" << st.ks_note << "\",\n";
        f << "    \"collisions_tame_wild\": " << tw_cnt << ",\n";
        f << "    \"collisions_wild_wild_opp_sign\": " << ww_cnt << ",\n";
        f << "    \"aggregate_Gops_s\": " << agg_gops << ",\n";
        f << "    \"total_elapsed_s\": " << total_time_s << ",\n";
        f << "    \"total_ops\": " << total_ops_all << ",\n";
        f << "    \"total_dps\": " << total_dps_all << ",\n";
        f << "    \"total_dp_overflows\": " << total_ovf_all << "\n";
        f << "  },\n";
        f << "  \"trials\": [\n";
        for (size_t i = 0; i < outcomes.size(); ++i) {
            const auto& o = outcomes[i];
            f << "    {\"trial\": " << o.trial_idx
              << ", \"verified\": " << (o.exact_key_match ? "true" : "false")
              << ", \"d_hex\": \"" << i128_to_hex(o.recovered_d) << "\""
              << ", \"q_x_hex\": \"" << fe_to_hex(o.Q_std.x) << "\""
              << ", \"q_y_hex\": \"" << fe_to_hex(o.Q_std.y) << "\""
              << ", \"ops\": " << o.total_ops
              << ", \"c\": " << o.ops_over_sqrtW
              << ", \"elapsed_s\": " << o.elapsed_s
              << ", \"gops_s\": " << o.gops_s
              << ", \"dps\": " << o.dps_collected
              << ", \"dp_overflows\": " << o.dp_overflows
              << ", \"kind\": \""
              << (o.collision_kind == CollisionKind::TameWild ? "tame_wild"
                  : (o.collision_kind == CollisionKind::WildWildOppSign ? "wild_wild_opp_sign" : "none"))
              << "\"}" << (i + 1 < outcomes.size() ? "," : "") << "\n";
        }
        f << "  ]\n";
        f << "}\n";
        std::printf("  Saved JSON audit report -> %s\n", out_path.c_str());
    }

    ws.destroy();
    gtbl.destroy();
    pow2.destroy();
    return (solved_cnt == trials && total_ovf_all == 0ULL) ? 0 : 1;
}

// ===========================================================================
// Mode 3: --mode dp-overhead-burnin (300 s sustained P4i + DP-writer + confirm)
// ===========================================================================
struct BurninStageMetrics {
    std::string label;
    double elapsed_s        = 0.0;
    u64    total_ops        = 0ULL;
    double raw_Gops_s       = 0.0;
    u64    dp_emitted       = 0ULL;
    u64    dp_overflow      = 0ULL;
    u64    confirmed_cycles = 0ULL;
    u64    false_positives  = 0ULL;
    u64    cycle_hist[32]   = {};
    NvmlWindowStats nvml_all{};
    NvmlWindowStats nvml_steady{}; // after discarding first 20%
    std::vector<NvmlSample> series_1hz;
};

struct PairedSeriesStats {
    double mean      = 0.0;
    double median    = 0.0;
    double sd        = 0.0;
    double ci95_lo   = 0.0;
    double ci95_hi   = 0.0;
    double min_val   = 0.0;
    double max_val   = 0.0;
};

PairedSeriesStats summarize_series(const std::vector<double>& vals) {
    PairedSeriesStats s{};
    if (vals.empty()) return s;
    std::vector<double> sorted = vals;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    s.min_val = sorted.front();
    s.max_val = sorted.back();
    s.median  = (n & 1u) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    double sum = 0.0;
    for (double v : vals) sum += v;
    s.mean = sum / static_cast<double>(n);
    if (n > 1) {
        double ss = 0.0;
        for (double v : vals) {
            double d = v - s.mean;
            ss += d * d;
        }
        s.sd = std::sqrt(ss / static_cast<double>(n - 1));
        // Exact two-sided Student-t 95% critical values for df = 1..30 (normal fallback >30)
        static constexpr double T975[31] = {
            1.959964, 12.706205, 4.302653, 3.182446, 2.776445, 2.570582,
            2.446912,  2.364624, 2.306004, 2.262157, 2.228139, 2.200985,
            2.178813,  2.160369, 2.144787, 2.131450, 2.119905, 2.109816,
            2.100922,  2.093024, 2.085963, 2.079614, 2.073873, 2.068658,
            2.063899,  2.059539, 2.055529, 2.051831, 2.048407, 2.045230, 2.042272
        };
        const size_t df = n - 1;
        const double tcrit = (df <= 30) ? T975[df] : 1.959964;
        const double hw = tcrit * s.sd / std::sqrt(static_cast<double>(n));
        s.ci95_lo = s.mean - hw;
        s.ci95_hi = s.mean + hw;
    } else {
        s.ci95_lo = s.mean;
        s.ci95_hi = s.mean;
    }
    return s;
}

struct DpReplayAudit {
    u64 checked_structural   = 0ULL;
    u64 valid_structural     = 0ULL;
    u64 replayed_attempted   = 0ULL;
    u64 replayed_skipped_cyc = 0ULL;
    u64 replayed_malformed   = 0ULL;
    u64 replayed_mask_pass   = 0ULL;
    u64 replayed_on_curve    = 0ULL;
    u64 replayed_bit_exact   = 0ULL;
    u64 replayed_verified    = 0ULL;
    bool gate_passed         = false;
};

int run_dp_overhead_burnin(
        int cuda_dev, double duration_s, int dp_bits, int K, int M,
        double warmup_s, double compare_s, int repeats, const std::string& out_path) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_dev));
    NvmlLogger nvml;
    nvml.init_for_cuda_device(cuda_dev);
    const int sms = prop.multiProcessorCount;

    constexpr int BDIM  = 512;
    constexpr int K_INV = 4;
    constexpr int N_ESC = 32;
    const int  grid = sms;
    const long B    = static_cast<long>(grid) * BDIM;
    const long W    = B * M;
    const size_t smem = l2res_coop_smem_bytes_p256<BDIM, K_INV>();
    const u64 dp_cap = 4194304ULL; // 4M records = 128 MiB global ring buffer

    std::printf("=== P-256 P4i Production DP-Writer & 300 s Thermal Burn-In (%s, %d SMs, ECC %s) ===\n",
                prop.name, sms, nvml.ecc_current().c_str());
    std::printf("  Config: P4i (grid=%d, bdim=%d, K_INV=%d, M=%d, W=%ld), K=%d, n_esc=%d, dp_bits=%d\n",
                grid, BDIM, K_INV, M, W, K, N_ESC, dp_bits);
    std::printf("  Schedule: warmup=%.0f s -> Stage A (P4i_dp + confirm)=%.0f s -> Stage B (P4i_cnt + confirm)=%.0f s -> Stage C (P4i_cnt bare)=%.0f s\n",
                warmup_s, duration_s, compare_s, compare_s);

    cudaFuncAttributes attr_dp{}, attr_cnt{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr_dp, reinterpret_cast<const void*>(k_p256_rho_p4_dpwriter_t<BDIM, K_INV, 1>)));
    CUDA_CHECK(cudaFuncGetAttributes(&attr_cnt, reinterpret_cast<const void*>(k_walk_p256_l2res_coop_t<MontTraits, BDIM, K_INV, 1>)));
    std::printf("  ptxas/runtime attrs: P4i_dp regs=%d local=%zu B | P4i_cnt regs=%d local=%zu B | smem=%zu B\n",
                attr_dp.numRegs, attr_dp.localSizeBytes,
                attr_cnt.numRegs, attr_cnt.localSizeBytes, smem);

    GpuPow2Mont pow2;
    pow2.init();

    // Allocate step table, walker arrays, refill pool, DP ring buffer, cycle counters
    uint4 *dGX, *dGY, *dXa, *dYa, *dPref, *dRefX, *dRefY;
    u32* dMeta;
    uint8_t* dTrap;
    DpRecordP256* dDpBuf;
    u64 *dDpCount, *dDpOverflow, *dRefHead, *dConfCnt, *dFpCnt, *dLenHist;

    const long REFILL_CAP = 65536;
    size_t tbytes = static_cast<size_t>(2 * (K + N_ESC)) * sizeof(uint4);
    size_t wbytes = static_cast<size_t>(2 * W) * sizeof(uint4);
    size_t pbytes = static_cast<size_t>(2 * (M - 1) * B) * sizeof(uint4);
    size_t rbytes = static_cast<size_t>(2 * REFILL_CAP) * sizeof(uint4);

    CUDA_CHECK(cudaMalloc(&dGX, tbytes));
    CUDA_CHECK(cudaMalloc(&dGY, tbytes));
    CUDA_CHECK(cudaMalloc(&dXa, wbytes));
    CUDA_CHECK(cudaMalloc(&dYa, wbytes));
    CUDA_CHECK(cudaMalloc(&dPref, pbytes));
    CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(W) * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&dTrap, static_cast<size_t>(W) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dRefX, rbytes));
    CUDA_CHECK(cudaMalloc(&dRefY, rbytes));
    CUDA_CHECK(cudaMalloc(&dDpBuf, static_cast<size_t>(dp_cap) * sizeof(DpRecordP256)));
    CUDA_CHECK(cudaMalloc(&dDpCount, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dDpOverflow, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dRefHead, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dConfCnt, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dFpCnt, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&dLenHist, 32 * sizeof(u64)));

    auto seed_pts = [&](uint4* ox, uint4* oy, u32* om, long cnt, u64 sd, bool is_tbl, bool canon) {
        int sg = static_cast<int>((cnt + 255) / 256);
        k_seed_rand_pts_p256<<<sg, 256>>>(pow2.dGx, pow2.dGy, ox, oy, om, cnt, sd, true, is_tbl, canon);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    seed_pts(dGX, dGY, nullptr, K + N_ESC, 2026121401ULL, true, false);
    seed_pts(dXa, dYa, dMeta, W, 2026121499ULL, false, true);
    seed_pts(dRefX, dRefY, nullptr, REFILL_CAP, 2026121455ULL, false, true);
    CUDA_CHECK(cudaMemset(dTrap, 0, static_cast<size_t>(W) * sizeof(uint8_t)));

    // Keep launch granularity ~20-35 ms (~97 steps/launch at W=1.54M) to minimize 1 Hz NVML window quantization
    const int T_launch = std::max(16, static_cast<int>(150000000ULL / static_cast<u64>(W)));
    const int confirm_grid = static_cast<int>((W + 255) / 256);

    // Thermal pre-heat so all three stages start at the same steady-state GPU temperature!
    if (warmup_s > 0.0) {
        std::printf("  [Warmup] Pre-heating GPU for %.0f s to reach thermal equilibrium...\n", warmup_s);
        std::fflush(stdout);
        CUDA_CHECK(cudaMemset(dDpCount, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dDpOverflow, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dRefHead, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dConfCnt, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dFpCnt, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dLenHist, 0, 32 * sizeof(u64)));
        auto tw0 = std::chrono::steady_clock::now();
        u64 ep = 0ULL;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() < warmup_s) {
            k_p256_rho_p4_dpwriter_t<BDIM, K_INV, 1><<<grid, BDIM, smem>>>(
                dXa, dYa, dPref, dMeta, dTrap, dGX, dGY,
                dDpBuf, dDpCount, dDpOverflow, dp_cap, ep,
                B, M, K, N_ESC, T_launch, dp_bits);
            k_confirm_cycles_p256_t<MontTraits><<<confirm_grid, 256>>>(
                dXa, dYa, dMeta, dTrap, dGX, dGY,
                dRefX, dRefY, dRefHead, REFILL_CAP,
                dConfCnt, dFpCnt, dLenHist, W, K, N_ESC);
            CUDA_CHECK(cudaDeviceSynchronize());
            ep += static_cast<u64>(T_launch);
        }
        if (nvml.ready()) {
            auto s = nvml.read_once();
            std::printf("  [Warmup done] T=%u C, P=%.1f W, SM=%u MHz\n", s.temp_C, s.power_W, s.sm_MHz);
        }
    }

    auto run_stage = [&](const std::string& label, double dur, bool use_dpwriter, bool use_confirm) -> BurninStageMetrics {
        BurninStageMetrics st{};
        st.label = label;
        CUDA_CHECK(cudaMemset(dTrap, 0, static_cast<size_t>(W) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(dDpCount, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dDpOverflow, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dRefHead, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dConfCnt, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dFpCnt, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dLenHist, 0, 32 * sizeof(u64)));
        CUDA_CHECK(cudaMemset(dRefHead, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dConfCnt, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dFpCnt, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dLenHist, 0, 32 * sizeof(u64)));

        std::atomic<unsigned long long> cum_ops{0};
        if (nvml.ready()) nvml.start(&cum_ops, 1000); // Exact 1 Hz NVML logging

        auto t0 = std::chrono::steady_clock::now();
        u64 epoch = 0ULL;
        u64 launches = 0ULL;
        double dt = 0.0;
        do {
            if (use_dpwriter) {
                k_p256_rho_p4_dpwriter_t<BDIM, K_INV, 1><<<grid, BDIM, smem>>>(
                    dXa, dYa, dPref, dMeta, dTrap, dGX, dGY,
                    dDpBuf, dDpCount, dDpOverflow, dp_cap, epoch,
                    B, M, K, N_ESC, T_launch, dp_bits);
            } else {
                k_walk_p256_l2res_coop_t<MontTraits, BDIM, K_INV, 1><<<grid, BDIM, smem>>>(
                    dXa, dYa, dPref, dMeta, dTrap, dGX, dGY, dDpCount,
                    B, M, K, N_ESC, T_launch, dp_bits);
            }
            if (use_confirm) {
                k_confirm_cycles_p256_t<MontTraits><<<confirm_grid, 256>>>(
                    dXa, dYa, dMeta, dTrap, dGX, dGY,
                    dRefX, dRefY, dRefHead, REFILL_CAP,
                    dConfCnt, dFpCnt, dLenHist, W, K, N_ESC);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            launches++;
            epoch += static_cast<u64>(T_launch);
            cum_ops.fetch_add(static_cast<unsigned long long>(W) * static_cast<unsigned long long>(T_launch),
                              std::memory_order_relaxed);
            dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } while (dt < dur);

        if (nvml.ready()) {
            nvml.stop();
            st.series_1hz  = nvml.samples();
            st.nvml_all    = NvmlLogger::summarize(st.series_1hz, 0.0);
            st.nvml_steady = NvmlLogger::summarize(st.series_1hz, dur * 0.2);
        }

        st.elapsed_s  = dt;
        st.total_ops  = launches * static_cast<u64>(W) * static_cast<u64>(T_launch);
        st.raw_Gops_s = static_cast<double>(st.total_ops) / (dt * 1e9);

        CUDA_CHECK(cudaMemcpy(&st.dp_emitted, dDpCount, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&st.dp_overflow, dDpOverflow, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&st.confirmed_cycles, dConfCnt, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&st.false_positives, dFpCnt, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st.cycle_hist, dLenHist, 32 * sizeof(u64), cudaMemcpyDeviceToHost));

        std::printf("  [%s] %.2f s | %.4f G it/s (1Hz mean=%.4f +/- %.4f) | P=%.1f W | SM=%.0f MHz | T=%.1f C | DPs=%llu | cyc=%llu (fp=%llu) | ECC DBE=%llu\n",
                    label.c_str(), st.elapsed_s, st.raw_Gops_s,
                    st.nvml_steady.mean_Gops_s, st.nvml_steady.std_Gops_s,
                    st.nvml_steady.mean_power_W, st.nvml_steady.mean_sm_MHz, st.nvml_steady.mean_temp_C,
                    static_cast<unsigned long long>(st.dp_emitted),
                    static_cast<unsigned long long>(st.confirmed_cycles),
                    static_cast<unsigned long long>(st.false_positives),
                    st.nvml_all.max_ecc_dbe);
        std::fflush(stdout);
        return st;
    };

    // Download step table once to host for cryptographic CPU replay verification of emitted DPs
    std::vector<fe_p256_host> hTblX(static_cast<size_t>(K + N_ESC));
    std::vector<fe_p256_host> hTblY(static_cast<size_t>(K + N_ESC));
    {
        std::vector<uint4> rawGX(static_cast<size_t>(2 * (K + N_ESC)));
        std::vector<uint4> rawGY(static_cast<size_t>(2 * (K + N_ESC)));
        CUDA_CHECK(cudaMemcpy(rawGX.data(), dGX, tbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rawGY.data(), dGY, tbytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < K + N_ESC; ++i) {
            uint4 lo = rawGX[static_cast<size_t>(2 * i)];
            uint4 hi = rawGX[static_cast<size_t>(2 * i + 1)];
            hTblX[static_cast<size_t>(i)] = fe_p256_host{{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
            lo = rawGY[static_cast<size_t>(2 * i)];
            hi = rawGY[static_cast<size_t>(2 * i + 1)];
            hTblY[static_cast<size_t>(i)] = fe_p256_host{{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
        }
    }

    auto verify_dp_replay_stage_a = [&](
            const BurninStageMetrics& st_a,
            const std::vector<fe_p256_host>& snapX,
            const std::vector<fe_p256_host>& snapY,
            const std::vector<u32>& snapMeta) -> DpReplayAudit {
        DpReplayAudit audit{};
        audit.checked_structural = std::min<u64>(st_a.dp_emitted, 1024ULL);
        if (audit.checked_structural == 0ULL) return audit;

        std::vector<DpRecordP256> sample_recs(static_cast<size_t>(audit.checked_structural));
        CUDA_CHECK(cudaMemcpy(sample_recs.data(), dDpBuf,
                              static_cast<size_t>(audit.checked_structural) * sizeof(DpRecordP256),
                              cudaMemcpyDeviceToHost));
        for (const auto& r : sample_recs) {
            const bool flags_clean = ((r.flags() & ~KANG_FLAG_Y_NEGATED) == KANG_FLAG_RHO_DP);
            if (flags_clean && r.x_hi != 0ULL && r.dist_lo > 0ULL && r.dist().hi == 0LL
                && r.walker_id < static_cast<uint32_t>(W)) {
                audit.valid_structural++;
            } else {
                audit.replayed_malformed++;
            }
        }

        // Select up to 64 early emitted DPs (smallest step count) for full bit-exact 32-byte CPU replay:
        // verifies (1) DP bitmask predicate, (2) canonical even-y on NIST P-256 curve equation,
        // (3) independently derived rec_flags (KANG_FLAG_RHO_DP | KANG_FLAG_Y_NEGATED) & walker_id,
        // and (4) full 32-byte std::memcmp match against GPU DpRecordP256 output (with sticky GPU trap semantics).
        std::vector<size_t> order(sample_recs.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return sample_recs[a].dist_lo < sample_recs[b].dist_lo;
        });

        const u32 dpmask = (dp_bits >= 32) ? 0xFFFFFFFFu : ((1u << dp_bits) - 1u);
        const u64 max_replay_steps = 16384ULL;
        for (size_t idx_i : order) {
            if (audit.replayed_attempted >= 64ULL) break;
            const auto& r = sample_recs[idx_i];
            const u64 target_step = r.dist_lo;
            if (target_step == 0ULL || r.dist().hi != 0LL || r.walker_id >= static_cast<uint32_t>(W)) {
                continue; // Already counted in audit.replayed_malformed above; triggers hard gate FAIL.
            }
            if (target_step > max_replay_steps) {
                continue; // Legitimate deep step beyond CPU replay horizon; gate still requires attempted > 0.
            }
            const uint32_t expected_wid = r.walker_id;
            WalkerStateP256 wst{
                snapX[static_cast<size_t>(expected_wid)],
                snapY[static_cast<size_t>(expected_wid)],
                snapMeta[static_cast<size_t>(expected_wid)],
                0u
            };
            bool reseeded_on_gpu = false;
            bool dp_hit_final = false;
            u32 y_negated_final = 0u;
            for (u64 s = 1ULL; s <= target_step; ++s) {
                // Mirror GPU sticky TrapFlags[wid] semantics: trap_flag stays sticky across steps
                // within a T_launch window and is only checked & cleared at launch boundaries.
                u32 step_changed = 0u;
                bool is_dp = walk_p256_step_cpu<true>(wst, hTblX.data(), hTblY.data(), K, N_ESC, dpmask, &step_changed);
                if (s == target_step) {
                    dp_hit_final = is_dp;
                    y_negated_final = step_changed;
                } else if (s % static_cast<u64>(T_launch) == 0ULL) {
                    if (wst.trap_flag == 2u) {
                        int clen = confirm_cycle_cpu<true>(ec_pt_p256{wst.x, wst.y}, unpack_esc_h(wst.meta),
                                                           hTblX.data(), hTblY.data(), K, N_ESC);
                        wst.trap_flag = 0u;
                        if (clen > 0) {
                            reseeded_on_gpu = true;
                            break;
                        }
                    }
                }
            }
            if (reseeded_on_gpu) {
                audit.replayed_skipped_cyc++;
                continue;
            }
            audit.replayed_attempted++;
            const bool mask_ok  = dp_hit_final && ((wst.x.v[0] & dpmask) == 0u);
            const bool curve_ok = ((wst.y.v[0] & 1u) == 0u) && ec_is_on_curve_mont_h(ec_pt_p256{wst.x, wst.y});
            const uint32_t expected_flags = KANG_FLAG_RHO_DP
                                          | ((y_negated_final != 0u) ? KANG_FLAG_Y_NEGATED : 0u);
            const DpRecordP256 expected_rec = make_dp_record_limbs(
                wst.x.v[0], wst.x.v[1], wst.x.v[2], wst.x.v[3],
                wst.x.v[4], wst.x.v[5], wst.x.v[6], wst.x.v[7],
                i128_from_u64(target_step), expected_flags, expected_wid);
            const bool exact_ok = (std::memcmp(&expected_rec, &r, sizeof(DpRecordP256)) == 0);
            if (mask_ok)  audit.replayed_mask_pass++;
            if (curve_ok) audit.replayed_on_curve++;
            if (exact_ok) audit.replayed_bit_exact++;
            if (mask_ok && curve_ok && exact_ok) audit.replayed_verified++;
        }
        audit.gate_passed = (st_a.dp_emitted > 0ULL)
                         && (st_a.dp_overflow == 0ULL)
                         && (audit.checked_structural > 0ULL)
                         && (audit.valid_structural == audit.checked_structural)
                         && (audit.replayed_malformed == 0ULL)
                         && (audit.replayed_attempted > 0ULL)
                         && (audit.replayed_verified == audit.replayed_attempted);
        std::printf("  [DP Spot-Check] Structural: %llu/%llu (malformed=%llu) | 32B Replay: %llu/%llu verified "
                    "(mask=%llu, on-curve=%llu, memcmp32=%llu, cyc-skipped=%llu) | Gate: %s\n",
                    static_cast<unsigned long long>(audit.valid_structural),
                    static_cast<unsigned long long>(audit.checked_structural),
                    static_cast<unsigned long long>(audit.replayed_malformed),
                    static_cast<unsigned long long>(audit.replayed_verified),
                    static_cast<unsigned long long>(audit.replayed_attempted),
                    static_cast<unsigned long long>(audit.replayed_mask_pass),
                    static_cast<unsigned long long>(audit.replayed_on_curve),
                    static_cast<unsigned long long>(audit.replayed_bit_exact),
                    static_cast<unsigned long long>(audit.replayed_skipped_cyc),
                    audit.gate_passed ? "PASS" : "FAIL");
        return audit;
    };

    auto capture_walker_snapshot = [&](std::vector<fe_p256_host>& outX,
                                       std::vector<fe_p256_host>& outY,
                                       std::vector<u32>& outMeta) {
        std::vector<uint4> rawXa(static_cast<size_t>(2 * W));
        std::vector<uint4> rawYa(static_cast<size_t>(2 * W));
        outMeta.resize(static_cast<size_t>(W));
        CUDA_CHECK(cudaMemcpy(rawXa.data(), dXa, wbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rawYa.data(), dYa, wbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(outMeta.data(), dMeta, static_cast<size_t>(W) * sizeof(u32), cudaMemcpyDeviceToHost));
        unpack_soa_host(rawXa, W, outX);
        unpack_soa_host(rawYa, W, outY);
    };

    const int eff_repeats = std::max(1, repeats);
    struct InterleavedRound {
        int round_idx = 0;
        std::string order_tag;
        BurninStageMetrics a{};
        BurninStageMetrics b{};
        BurninStageMetrics c{};
        double dp_write_oh_pct = 0.0;
        double confirm_oh_pct  = 0.0;
        double total_oh_pct    = 0.0;
    };

    std::vector<InterleavedRound> rounds;
    DpReplayAudit dp_audit{};
    BurninStageMetrics st_a{}, st_b{}, st_c{};
    double dp_write_overhead_pct = 0.0;
    double confirm_overhead_pct  = 0.0;
    double total_overhead_pct    = 0.0;

    if (eff_repeats == 1) {
        std::vector<fe_p256_host> snapX, snapY;
        std::vector<u32> snapMeta;
        capture_walker_snapshot(snapX, snapY, snapMeta);
        st_a = run_stage("A_P4i_dpwriter_confirm", duration_s, true, true);
        dp_audit = verify_dp_replay_stage_a(st_a, snapX, snapY, snapMeta);
        st_b = run_stage("B_P4i_counter_confirm", compare_s, false, true);
        st_c = run_stage("C_P4i_counter_bare",    compare_s, false, false);
        dp_write_overhead_pct = (st_b.raw_Gops_s > 0.0)
            ? (100.0 * (st_b.raw_Gops_s - st_a.raw_Gops_s) / st_b.raw_Gops_s) : 0.0;
        confirm_overhead_pct  = (st_c.raw_Gops_s > 0.0)
            ? (100.0 * (st_c.raw_Gops_s - st_b.raw_Gops_s) / st_c.raw_Gops_s) : 0.0;
        total_overhead_pct    = (st_c.raw_Gops_s > 0.0)
            ? (100.0 * (st_c.raw_Gops_s - st_a.raw_Gops_s) / st_c.raw_Gops_s) : 0.0;
    } else {
        static constexpr char PERMS[6][4] = {"ABC", "BCA", "CAB", "ACB", "BAC", "CBA"};
        rounds.reserve(static_cast<size_t>(eff_repeats));
        for (int r = 0; r < eff_repeats; ++r) {
            InterleavedRound rd{};
            rd.round_idx = r;
            rd.order_tag = PERMS[r % 6];
            std::printf("\n  --- Interleaved Round %d/%d (order=%s) ---\n", r + 1, eff_repeats, rd.order_tag.c_str());
            for (int k = 0; k < 3; ++k) {
                char code = rd.order_tag[static_cast<size_t>(k)];
                if (code == 'A') {
                    std::vector<fe_p256_host> snapX, snapY;
                    std::vector<u32> snapMeta;
                    if (r == 0) capture_walker_snapshot(snapX, snapY, snapMeta);
                    rd.a = run_stage("A_P4i_dpwriter_confirm", duration_s, true, true);
                    if (r == 0) dp_audit = verify_dp_replay_stage_a(rd.a, snapX, snapY, snapMeta);
                } else if (code == 'B') {
                    rd.b = run_stage("B_P4i_counter_confirm", compare_s, false, true);
                } else {
                    rd.c = run_stage("C_P4i_counter_bare", compare_s, false, false);
                }
            }
            rd.dp_write_oh_pct = (rd.b.raw_Gops_s > 0.0)
                ? (100.0 * (rd.b.raw_Gops_s - rd.a.raw_Gops_s) / rd.b.raw_Gops_s) : 0.0;
            rd.confirm_oh_pct  = (rd.c.raw_Gops_s > 0.0)
                ? (100.0 * (rd.c.raw_Gops_s - rd.b.raw_Gops_s) / rd.c.raw_Gops_s) : 0.0;
            rd.total_oh_pct    = (rd.c.raw_Gops_s > 0.0)
                ? (100.0 * (rd.c.raw_Gops_s - rd.a.raw_Gops_s) / rd.c.raw_Gops_s) : 0.0;
            std::printf("  [Round %d paired] DP_write=%+.3f%%, confirm=%+.3f%%, total=%+.3f%%\n",
                        r + 1, rd.dp_write_oh_pct, rd.confirm_oh_pct, rd.total_oh_pct);
            rounds.push_back(rd);
        }
        st_a = rounds[0].a;
        st_b = rounds[0].b;
        st_c = rounds[0].c;
        std::vector<double> v_dp, v_cf, v_tot;
        for (const auto& rd : rounds) {
            v_dp.push_back(rd.dp_write_oh_pct);
            v_cf.push_back(rd.confirm_oh_pct);
            v_tot.push_back(rd.total_oh_pct);
        }
        auto s_dp  = summarize_series(v_dp);
        auto s_cf  = summarize_series(v_cf);
        auto s_tot = summarize_series(v_tot);
        dp_write_overhead_pct = s_dp.median;
        confirm_overhead_pct  = s_cf.median;
        total_overhead_pct    = s_tot.median;
        std::printf("\n=== INTERLEAVED %d-ROUND SUMMARY (Paired Median / Mean +/- 95%% CI) ===\n", eff_repeats);
        std::printf("  DP-write overhead : median %+.3f%% | mean %+.3f%% (95%% CI [%+.3f%%, %+.3f%%])\n",
                    s_dp.median, s_dp.mean, s_dp.ci95_lo, s_dp.ci95_hi);
        std::printf("  Confirm overhead  : median %+.3f%% | mean %+.3f%% (95%% CI [%+.3f%%, %+.3f%%])\n",
                    s_cf.median, s_cf.mean, s_cf.ci95_lo, s_cf.ci95_hi);
        std::printf("  Total overhead    : median %+.3f%% | mean %+.3f%% (95%% CI [%+.3f%%, %+.3f%%])\n",
                    s_tot.median, s_tot.mean, s_tot.ci95_lo, s_tot.ci95_hi);
    }

    std::printf("\n=== BURN-IN OVERHEAD DECOMPOSITION (Thermal Equilibrium) ===\n");
    std::printf("  Pure 32 B global DP-record write overhead : %+.3f%%\n", dp_write_overhead_pct);
    std::printf("  Active k_confirm_cycles overhead          : %+.3f%%\n", confirm_overhead_pct);
    std::printf("  Total production (DP + confirm) overhead  : %+.3f%%\n", total_overhead_pct);

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << std::fixed << std::setprecision(6);
        auto write_stage = [&](const BurninStageMetrics& s, bool include_series) {
            f << "{\n";
            f << "      \"label\": \"" << s.label << "\",\n";
            f << "      \"elapsed_s\": " << s.elapsed_s << ",\n";
            f << "      \"total_ops\": " << s.total_ops << ",\n";
            f << "      \"raw_Gops_s\": " << s.raw_Gops_s << ",\n";
            f << "      \"dp_emitted\": " << s.dp_emitted << ",\n";
            f << "      \"dp_overflow\": " << s.dp_overflow << ",\n";
            f << "      \"confirmed_cycles\": " << s.confirmed_cycles << ",\n";
            f << "      \"false_positives\": " << s.false_positives << ",\n";
            f << "      \"steady_1hz_mean_Gops_s\": " << s.nvml_steady.mean_Gops_s << ",\n";
            f << "      \"steady_1hz_std_Gops_s\": " << s.nvml_steady.std_Gops_s << ",\n";
            f << "      \"steady_mean_power_W\": " << s.nvml_steady.mean_power_W << ",\n";
            f << "      \"steady_max_power_W\": " << s.nvml_steady.max_power_W << ",\n";
            f << "      \"steady_mean_sm_MHz\": " << s.nvml_steady.mean_sm_MHz << ",\n";
            f << "      \"steady_mean_temp_C\": " << s.nvml_steady.mean_temp_C << ",\n";
            f << "      \"steady_max_temp_C\": " << s.nvml_steady.max_temp_C << ",\n";
            f << "      \"union_throttle_mask\": " << s.nvml_all.union_throttle_mask << ",\n";
            f << "      \"max_ecc_sbe\": " << s.nvml_all.max_ecc_sbe << ",\n";
            f << "      \"max_ecc_dbe\": " << s.nvml_all.max_ecc_dbe;
            if (include_series) {
                f << ",\n      \"nvml_1hz\": [\n";
                for (size_t i = 0; i < s.series_1hz.size(); ++i) {
                    const auto& x = s.series_1hz[i];
                    f << "        {\"t_s\": " << x.t_sec
                      << ", \"gops_s\": " << x.inst_Gops_s
                      << ", \"power_W\": " << x.power_W
                      << ", \"sm_MHz\": " << x.sm_MHz
                      << ", \"temp_C\": " << x.temp_C
                      << ", \"throttle\": " << x.throttle_mask
                      << ", \"ecc_dbe\": " << x.ecc_dbe << "}"
                      << (i + 1 < s.series_1hz.size() ? "," : "") << "\n";
                }
                f << "      ]\n";
            } else {
                f << "\n";
            }
            f << "    }";
        };

        f << "{\n";
        f << "  \"schema_version\": \"secp256r1-blackwell-rho.dp_burnin.v1\",\n";
        f << "  \"captured_utc\": \"" << utc_now_iso() << "\",\n";
        f << "  \"gpu\": {\n";
        f << "    \"name\": \"" << prop.name << "\",\n";
        f << "    \"sms\": " << sms << ",\n";
        f << "    \"cc\": \"" << prop.major << "." << prop.minor << "\",\n";
        f << "    \"driver\": \"" << nvml.driver_version() << "\",\n";
        f << "    \"ecc_current\": \"" << nvml.ecc_current() << "\",\n";
        f << "    \"p4i_dp_regs\": " << attr_dp.numRegs << ",\n";
        f << "    \"p4i_dp_local_bytes\": " << attr_dp.localSizeBytes << ",\n";
        f << "    \"p4i_cnt_regs\": " << attr_cnt.numRegs << ",\n";
        f << "    \"p4i_cnt_local_bytes\": " << attr_cnt.localSizeBytes << "\n";
        f << "  },\n";
        f << "  \"config\": {\n";
        f << "    \"K\": " << K << ",\n";
        f << "    \"n_esc\": " << N_ESC << ",\n";
        f << "    \"dp_bits\": " << dp_bits << ",\n";
        f << "    \"M\": " << M << ",\n";
        f << "    \"walkers\": " << W << ",\n";
        f << "    \"dp_ring_cap\": " << dp_cap << ",\n";
        f << "    \"warmup_s\": " << warmup_s << ",\n";
        f << "    \"burnin_duration_s\": " << duration_s << ",\n";
        f << "    \"compare_duration_s\": " << compare_s << ",\n";
        f << "    \"repeats\": " << eff_repeats << "\n";
        f << "  },\n";
        f << "  \"overhead_summary\": {\n";
        f << "    \"dp_write_overhead_pct\": " << dp_write_overhead_pct << ",\n";
        f << "    \"cycle_confirm_overhead_pct\": " << confirm_overhead_pct << ",\n";
        f << "    \"total_production_overhead_pct\": " << total_overhead_pct << ",\n";
        f << "    \"valid_dp_spot_samples\": " << dp_audit.valid_structural << ",\n";
        f << "    \"checked_dp_spot_samples\": " << dp_audit.checked_structural << ",\n";
        f << "    \"replayed_dp_attempted\": " << dp_audit.replayed_attempted << ",\n";
        f << "    \"replayed_dp_verified\": " << dp_audit.replayed_verified << ",\n";
        f << "    \"replayed_dp_mask_pass\": " << dp_audit.replayed_mask_pass << ",\n";
        f << "    \"replayed_dp_on_curve\": " << dp_audit.replayed_on_curve << ",\n";
        f << "    \"replayed_dp_bit_exact\": " << dp_audit.replayed_bit_exact << ",\n";
        f << "    \"replayed_dp_memcmp_32b_pass\": " << dp_audit.replayed_bit_exact << ",\n";
        f << "    \"replayed_dp_malformed\": " << dp_audit.replayed_malformed << ",\n";
        f << "    \"replayed_dp_skipped_cycles\": " << dp_audit.replayed_skipped_cyc << ",\n";
        f << "    \"dp_replay_gate_passed\": " << (dp_audit.gate_passed ? "true" : "false") << "\n";
        f << "  },\n";
        if (eff_repeats >= 2) {
            std::vector<double> vA, vB, vC, vDp, vCf, vTot;
            for (const auto& rd : rounds) {
                vA.push_back(rd.a.raw_Gops_s);
                vB.push_back(rd.b.raw_Gops_s);
                vC.push_back(rd.c.raw_Gops_s);
                vDp.push_back(rd.dp_write_oh_pct);
                vCf.push_back(rd.confirm_oh_pct);
                vTot.push_back(rd.total_oh_pct);
            }
            auto write_stat = [&](const char* key, const PairedSeriesStats& s, bool comma) {
                f << "    \"" << key << "\": {"
                  << "\"median\": " << s.median
                  << ", \"mean\": " << s.mean
                  << ", \"sd\": " << s.sd
                  << ", \"ci95_lo\": " << s.ci95_lo
                  << ", \"ci95_hi\": " << s.ci95_hi
                  << ", \"min\": " << s.min_val
                  << ", \"max\": " << s.max_val
                  << "}" << (comma ? "," : "") << "\n";
            };
            f << "  \"interleaved_summary\": {\n";
            write_stat("stage_a_Gops_s", summarize_series(vA), true);
            write_stat("stage_b_Gops_s", summarize_series(vB), true);
            write_stat("stage_c_Gops_s", summarize_series(vC), true);
            write_stat("dp_write_overhead_pct", summarize_series(vDp), true);
            write_stat("cycle_confirm_overhead_pct", summarize_series(vCf), true);
            write_stat("total_production_overhead_pct", summarize_series(vTot), false);
            f << "  },\n";
            f << "  \"interleaved_rounds\": [\n";
            for (size_t i = 0; i < rounds.size(); ++i) {
                const auto& rd = rounds[i];
                f << "    {\"round\": " << rd.round_idx
                  << ", \"order\": \"" << rd.order_tag << "\""
                  << ", \"a_Gops_s\": " << rd.a.raw_Gops_s
                  << ", \"b_Gops_s\": " << rd.b.raw_Gops_s
                  << ", \"c_Gops_s\": " << rd.c.raw_Gops_s
                  << ", \"a_power_W\": " << rd.a.nvml_steady.mean_power_W
                  << ", \"b_power_W\": " << rd.b.nvml_steady.mean_power_W
                  << ", \"c_power_W\": " << rd.c.nvml_steady.mean_power_W
                  << ", \"a_temp_C\": " << rd.a.nvml_steady.mean_temp_C
                  << ", \"dp_write_oh_pct\": " << rd.dp_write_oh_pct
                  << ", \"confirm_oh_pct\": " << rd.confirm_oh_pct
                  << ", \"total_oh_pct\": " << rd.total_oh_pct
                  << ", \"a_dps\": " << rd.a.dp_emitted
                  << ", \"a_ecc_dbe\": " << rd.a.nvml_all.max_ecc_dbe
                  << "}" << (i + 1 < rounds.size() ? "," : "") << "\n";
            }
            f << "  ],\n";
        }
        f << "  \"stages\": {\n";
        f << "    \"stage_a_dpwriter_confirm\": "; write_stage(st_a, true); f << ",\n";
        f << "    \"stage_b_counter_confirm\": ";  write_stage(st_b, false); f << ",\n";
        f << "    \"stage_c_counter_bare\": ";     write_stage(st_c, false); f << "\n";
        f << "  }\n";
        f << "}\n";
        std::printf("  Saved JSON burn-in report -> %s\n", out_path.c_str());
    }

    cudaFree(dGX); cudaFree(dGY); cudaFree(dXa); cudaFree(dYa);
    cudaFree(dPref); cudaFree(dMeta); cudaFree(dTrap);
    cudaFree(dRefX); cudaFree(dRefY); cudaFree(dDpBuf);
    cudaFree(dDpCount); cudaFree(dDpOverflow); cudaFree(dRefHead);
    cudaFree(dConfCnt); cudaFree(dFpCnt); cudaFree(dLenHist);
    pow2.destroy();
    return (st_a.nvml_all.max_ecc_dbe == 0ULL && dp_audit.gate_passed) ? 0 : 1;
}

void print_usage(const char* prog) {
    std::printf("Usage: %s --mode <self-test|kangaroo-audit|dp-overhead-burnin> [OPTIONS]\n", prog);
    std::printf("Options:\n");
    std::printf("  --device N          CUDA device index (default: 0)\n");
    std::printf("  --mode MODE         self-test | kangaroo-audit | dp-overhead-burnin\n");
    std::printf("  --bits B            Bit-width of unknown interval W=2^B for kangaroo-audit (default: 56)\n");
    std::printf("  --trials N          Number of independent random keys to solve (default: 50)\n");
    std::printf("  --jump-k K          Jump table size power of 2 in [64, 16384] (default: auto 1024/4096)\n");
    std::printf("  --dp-bits D         Distinguished point bits (default: auto for audit, 26 for burnin)\n");
    std::printf("  --walkers-m M       Override batch M per thread for P4 (default: auto / 16 for burnin)\n");
    std::printf("  --duration SEC      Burn-in duration in seconds for Stage A (default: 300)\n");
    std::printf("  --warmup-sec SEC    Thermal pre-heat duration before Stage A (default: 30)\n");
    std::printf("  --compare-sec SEC   Warm comparison duration for Stages B & C (default: 60)\n");
    std::printf("  --repeats N         Interleaved counterbalanced A/B/C rounds (default: 1)\n");
    std::printf("  --K K               Step table size for dp-overhead-burnin (default: 32768)\n");
    std::printf("  --seed S            64-bit deterministic seed (default: KANG_DOMAIN_SEED)\n");
    std::printf("  --out PATH          Write structured JSON report to PATH\n");
}

} // namespace

int main(int argc, char** argv) {
    int cuda_dev = 0;
    std::string mode = "self-test";
    int bits = 56;
    int trials = 50;
    uint32_t jump_k = 0u;
    uint32_t dp_bits = 0u;
    int user_M = 0;
    double duration_s = 300.0;
    double warmup_s = 30.0;
    double compare_s = 60.0;
    int repeats = 1;
    int burnin_K = 32768;
    u64 seed = KANG_DOMAIN_SEED;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: Missing argument after %s\n", opt);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--device")           cuda_dev   = std::atoi(need("--device"));
        else if (arg == "--mode")        mode       = need("--mode");
        else if (arg == "--bits")        bits       = std::atoi(need("--bits"));
        else if (arg == "--trials")      trials     = std::atoi(need("--trials"));
        else if (arg == "--jump-k")      jump_k     = static_cast<uint32_t>(std::strtoul(need("--jump-k"), nullptr, 10));
        else if (arg == "--dp-bits")     dp_bits    = static_cast<uint32_t>(std::strtoul(need("--dp-bits"), nullptr, 10));
        else if (arg == "--walkers-m" || arg == "--M") user_M = std::atoi(need(arg.c_str()));
        else if (arg == "--duration")    duration_s = std::atof(need("--duration"));
        else if (arg == "--warmup-sec")  warmup_s   = std::atof(need("--warmup-sec"));
        else if (arg == "--compare-sec") compare_s  = std::atof(need("--compare-sec"));
        else if (arg == "--repeats")     repeats    = std::atoi(need("--repeats"));
        else if (arg == "--K")           burnin_K   = std::atoi(need("--K"));
        else if (arg == "--seed")        seed       = std::strtoull(need("--seed"), nullptr, 10);
        else if (arg == "--out")         out_path   = need("--out");
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "ERROR: Unknown option '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    CUDA_CHECK(cudaSetDevice(cuda_dev));

    if (mode == "self-test") {
        return run_self_test(cuda_dev);
    } else if (mode == "kangaroo-audit") {
        return run_kangaroo_audit(cuda_dev, bits, trials, jump_k, dp_bits, user_M, seed, out_path);
    } else if (mode == "dp-overhead-burnin") {
        int eff_dp = (dp_bits > 0u) ? static_cast<int>(dp_bits) : 26;
        int eff_M  = (user_M > 0) ? user_M : 16;
        return run_dp_overhead_burnin(cuda_dev, duration_s, eff_dp, burnin_K, eff_M,
                                      warmup_s, compare_s, repeats, out_path);
    } else {
        std::fprintf(stderr, "ERROR: Unknown --mode '%s'\n", mode.c_str());
        print_usage(argv[0]);
        return 1;
    }
}
