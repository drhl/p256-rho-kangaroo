// ===========================================================================
// Pure C++20 Multi-Threaded CPU Verification & Live End-to-End Kangaroo Suite
// for NIST P-256 (secp256r1)
//
// Zero CUDA dependency! Compile with:
//   g++ -O3 -march=native -std=c++20 -Wall -Wextra -Werror -Isrc
//       tests/test_p256_kangaroo_cpu.cpp -o /tmp/test_p256_kangaroo_cpu -lpthread
//
// Verifies live on CPU:
//   1. FIPS 186-4 EC arithmetic (add, doubling a=-3, inverse, O, scalar mul)
//   2. Portable i128 signed math & 32-byte DpRecordP256 layout/packing
//   3. Deterministic jump table (K=64 & K=1024) & Z/2 walker invariant P = sigma*Q' + delta*G
//   4. 100% bit-exact agreement between batched Montgomery CPU step and scalar reference
//   5. 10/10 live 32-bit solves at K=64 (with Brent 4-cycle escape)
//   6. 50/50 live 32-bit solves at K=1024 (measuring exact c_emp, sd/mean, Rayleigh KS)
//   7. 5/5 live 40-bit solves at K=1024 (multi-million-step real DP collection & resolution)
//   8. Optional --dump-json PATH exporting all keys & test vectors for independent Python audit
// ===========================================================================

#include "field/fe_p256_cpu.hpp"
#include "kangaroo/p256_kangaroo_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace p256;
using namespace p256::kangaroo;

namespace {

// Batched Montgomery inversion Kangaroo step for a contiguous slice of walkers.
// Uses Montgomery's trick (1 fe_inv_mont_h per batch) -> ~24x faster than per-step inversion,
// while remaining 100% bit-exact identical to kangaroo_step_cpu()!
void kangaroo_batch_step_cpu(
        KangarooWalkerCpu* walkers,
        size_t count,
        const KangarooJumpTable& tbl,
        u32 dpmask,
        bool enable_brent_escape,
        std::vector<fe_p256_host>& dx_buf,
        std::vector<fe_p256_host>& pref_buf,
        std::vector<u32>& idx_buf,
        std::vector<uint8_t>& z_buf,
        std::vector<DpRecordP256>& dp_out) {
    if (count == 0) return;
    if (dx_buf.size() < count) {
        dx_buf.resize(count);
        pref_buf.resize(count);
        idx_buf.resize(count);
        z_buf.resize(count);
    }

    const u32 kmask   = tbl.K - 1u;
    const u32 escmask = tbl.n_esc - 1u;

    // Forward pass: accumulate product of dx = qx - x
    fe_p256_host acc = R_MOD_P_FE;
    for (size_t i = 0; i < count; ++i) {
        const auto& w = walkers[i];
        const u32 esc = unpack_esc_h(w.meta);
        const u32 h   = hash_x32_h(w.x);
        const u32 idx = esc ? (tbl.K + ((h >> 24) & escmask)) : (h & kmask);
        idx_buf[i] = idx;

        const fe_p256_host& qx = tbl.jump_pts_mont[idx].x;
        const fe_p256_host dx  = fe_sub_b_norm_h(qx, w.x);
        const bool z = fe_is_zero_h(dx) || (fe_is_zero_h(w.x) && fe_is_zero_h(w.y));
        dx_buf[i] = dx;
        z_buf[i]  = z ? 1u : 0u;

        const fe_p256_host de = z ? R_MOD_P_FE : dx;
        acc = (i == 0) ? de : fe_mul_mont_h(acc, de);
        pref_buf[i] = acc;
    }

    // Single modular inversion for the entire batch!
    fe_p256_host inv_all = fe_inv_mont_h(acc);

    // Backward pass: recover individual inv_d and finish Z/2 Kangaroo step
    for (size_t i = count; i-- > 0;) {
        KangarooWalkerCpu& w = walkers[i];
        const u32 idx  = idx_buf[i];
        const bool z   = (z_buf[i] != 0u);

        fe_p256_host inv_d;
        if (i == 0) {
            inv_d = inv_all;
        } else {
            inv_d = fe_mul_mont_h(inv_all, pref_buf[i - 1]);
            if (!z) {
                inv_all = fe_mul_mont_h(inv_all, dx_buf[i]);
            }
        }

        const ec_pt_p256& jp = tbl.jump_pts_mont[idx];
        ec_pt_p256 nxt{};
        if (!z) {
            const fe_p256_host dy  = fe_sub_b_norm_h(jp.y, w.y);
            const fe_p256_host lam = fe_mul_mont_h(dy, inv_d);
            nxt.x = fe_norm_h(fe_sub_b_norm_h(fe_sub_b_norm_h(fe_sqr_mont_h(lam), w.x), jp.x));
            nxt.y = fe_norm_h(fe_sub_b_norm_h(fe_mul_mont_h(lam, fe_sub_b_norm_h(w.x, nxt.x)), w.y));
        } else {
            nxt = ec_add_h<true>(ec_pt_p256{w.x, w.y}, jp);
        }

        const CanonNegResult cr = canon_neg_h(nxt.x, nxt.y);
        const u32 esc   = unpack_esc_h(w.meta);
        const u32 h_new = hash_x32_h(cr.xc);
        const bool trigger_esc = (esc == 0u) && (cr.changed != 0u) && ((h_new & kmask) == idx);

        if (trigger_esc) {
            w.meta |= 1u;
            continue;
        }

        i128_p256 ndist = i128_add(w.dist, tbl.jump_s[idx]);
        uint32_t nflags = w.flags & (KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG);
        if (cr.changed != 0u) {
            ndist = i128_neg(ndist);
            if ((nflags & KANG_FLAG_WILD) != 0u) {
                nflags ^= KANG_FLAG_SIGMA_NEG;
            }
        }

        u32 snap_x22 = unpack_snap_x22_h(w.meta);
        u32 snap_cnt = unpack_snap_cnt_h(w.meta);
        u32 snap_lg2 = unpack_snap_lg2_h(w.meta);
        const u32 cur_x22 = cr.xc.v[0] & 0x3FFFFFu;
        u32 next_esc = 0u;

        if (cur_x22 == snap_x22 && snap_cnt > 0u) {
            w.trap_flag = 2u;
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

        w.x     = cr.xc;
        w.y     = cr.yc;
        w.meta  = pack_meta_h(next_esc, snap_x22, snap_cnt, snap_lg2);
        w.dist  = ndist;
        w.flags = nflags;

        if (((cr.xc.v[0] & dpmask) == 0u) && !(fe_is_zero_h(cr.xc) && fe_is_zero_h(cr.yc))) {
            uint32_t rec_flags = nflags
                               | ((cr.changed != 0u) ? KANG_FLAG_Y_NEGATED : 0u)
                               | ((next_esc != 0u)   ? KANG_FLAG_BRENT_ESC : 0u);
            dp_out.push_back(make_dp_record_limbs(
                cr.xc.v[0], cr.xc.v[1], cr.xc.v[2], cr.xc.v[3],
                cr.xc.v[4], cr.xc.v[5], cr.xc.v[6], cr.xc.v[7],
                ndist, rec_flags, w.walker_id));
        }
    }
}

struct CpuSolveResult {
    bool          solved          = false;
    bool          verified        = false;
    i128_p256     secret_d        = i128_zero();
    i128_p256     recovered_d     = i128_zero();
    ec_pt_p256    Q_std{};
    uint64_t      ops             = 0ULL;
    double        c_ratio         = 0.0;
    double        elapsed_s       = 0.0;
    uint64_t      dps             = 0ULL;
    CollisionKind kind            = CollisionKind::None;
};

// Multi-threaded parallel CPU solver for a single random key d in [0, 2^bits)
CpuSolveResult solve_kangaroo_cpu_mt(
        const KangarooConfig& cfg,
        const KangarooJumpTable& tbl,
        i128_p256 secret_d,
        uint64_t trial_seed,
        int num_threads,
        int steps_per_round) {
    CpuSolveResult out{};
    out.secret_d = secret_d;
    out.Q_std    = ec_scal_mul_G_fast_h(i128_nonneg_to_fe_scalar(secret_d), false);

    const i128_p256 base_a = i128_zero();
    i128_p256 midpoint{};
    const ec_pt_p256 Qs_mont = compute_shifted_target_mont_h(out.Q_std, base_a, cfg.bits, midpoint);

    const uint32_t dp_bits = (cfg.dp_bits > 0u) ? cfg.dp_bits : auto_select_dp_bits(cfg.bits, cfg.num_walkers);
    const u32 dpmask = (dp_bits >= 32u) ? 0xFFFFFFFFu : ((1u << dp_bits) - 1u);
    const double sqrtW_d = std::ldexp(1.0, cfg.bits / 2) * ((cfg.bits & 1) ? 1.4142135623730951 : 1.0);
    const uint64_t max_ops = static_cast<uint64_t>(12.0 * sqrtW_d + static_cast<double>(cfg.num_walkers) * 64.0);

    auto t0 = std::chrono::steady_clock::now();

    std::vector<KangarooWalkerCpu> walkers;
    init_kangaroo_walkers_cpu(cfg, Qs_mont, trial_seed, walkers);

    const size_t n_walkers = walkers.size();
    const int n_thr = std::max(1, std::min(num_threads, static_cast<int>(n_walkers)));

    size_t est_dps = static_cast<size_t>(std::max(1024.0, (3.0 * sqrtW_d) / std::ldexp(1.0, static_cast<int>(dp_bits))));
    DpCollectorP256 collector(out.Q_std, base_a, cfg.bits, est_dps);

    std::vector<std::vector<DpRecordP256>> thr_dps(static_cast<size_t>(n_thr));
    std::vector<std::vector<fe_p256_host>> thr_dx(static_cast<size_t>(n_thr));
    std::vector<std::vector<fe_p256_host>> thr_pref(static_cast<size_t>(n_thr));
    std::vector<std::vector<u32>>          thr_idx(static_cast<size_t>(n_thr));
    std::vector<std::vector<uint8_t>>      thr_z(static_cast<size_t>(n_thr));

    uint64_t total_ops = 0ULL;
    while (total_ops < max_ops) {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_thr));
        for (int tid = 0; tid < n_thr; ++tid) {
            size_t s = (n_walkers * static_cast<size_t>(tid)) / static_cast<size_t>(n_thr);
            size_t e = (n_walkers * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_thr);
            thr_dps[static_cast<size_t>(tid)].clear();
            threads.emplace_back([&, tid, s, e]() {
                for (int step = 0; step < steps_per_round; ++step) {
                    kangaroo_batch_step_cpu(
                        walkers.data() + s, e - s, tbl, dpmask, cfg.enable_brent_escape,
                        thr_dx[static_cast<size_t>(tid)],
                        thr_pref[static_cast<size_t>(tid)],
                        thr_idx[static_cast<size_t>(tid)],
                        thr_z[static_cast<size_t>(tid)],
                        thr_dps[static_cast<size_t>(tid)]);
                }
            });
        }
        for (auto& th : threads) th.join();

        total_ops += static_cast<uint64_t>(n_walkers) * static_cast<uint64_t>(steps_per_round);

        bool done = false;
        for (int tid = 0; tid < n_thr; ++tid) {
            const auto& v = thr_dps[static_cast<size_t>(tid)];
            if (!v.empty() && collector.insert_batch(v.data(), v.size())) {
                done = true;
                break;
            }
        }
        if (done) break;
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto& res = collector.result();

    out.solved      = res.solved;
    out.recovered_d = res.recovered_d;
    out.verified    = res.solved && i128_eq(res.recovered_d, secret_d)
                   && ec_verify_key_i128_std_h(res.recovered_d, out.Q_std);
    out.ops         = total_ops;
    out.c_ratio     = static_cast<double>(total_ops) / sqrtW_d;
    out.elapsed_s   = dt;
    out.dps         = res.total_dps_seen;
    out.kind        = res.kind;
    return out;
}

bool run_unit_tests(std::vector<ec_pt_p256>& exported_pts,
                    KangarooJumpTable& exported_tbl_k64,
                    size_t& out_unit_dp_count) {
    std::printf("[1/5] Unit tests: FIPS 186-4 EC ops, i128, DpRecordP256, jump table, invariant...\n");

    // FIPS 186-4 G, [2]G, [3]G, doubling, inverse, O
    const ec_pt_p256 G_std{GX_FE, GY_FE};
    const ec_pt_p256 G_mont{fe_to_mont_h(GX_FE), fe_to_mont_h(GY_FE)};
    if (!ec_is_on_curve_std_h(G_std) || !ec_is_on_curve_mont_h(G_mont)) {
        std::fprintf(stderr, "FAIL: G not on curve\n");
        return false;
    }

    ec_pt_p256 G2_m = ec_double_h<true>(G_mont);
    ec_pt_p256 G2_s{fe_from_mont_h(G2_m.x), fe_from_mont_h(G2_m.y)};
    if (!fe_eq_h(G2_s.x, G2X_FE) || !fe_eq_h(G2_s.y, G2Y_FE)) {
        std::fprintf(stderr, "FAIL: [2]G mismatch\n");
        return false;
    }
    ec_pt_p256 G3_m = ec_add_h<true>(G2_m, G_mont);
    ec_pt_p256 G3_s{fe_from_mont_h(G3_m.x), fe_from_mont_h(G3_m.y)};
    if (!fe_eq_h(G3_s.x, G3X_FE) || !fe_eq_h(G3_s.y, G3Y_FE)) {
        std::fprintf(stderr, "FAIL: [3]G mismatch\n");
        return false;
    }
    // P + P via ec_add_h (doubling corner)
    ec_pt_p256 G2_add_m = ec_add_h<true>(G_mont, G_mont);
    if (!fe_eq_h(G2_add_m.x, G2_m.x) || !fe_eq_h(G2_add_m.y, G2_m.y)) {
        std::fprintf(stderr, "FAIL: P + P != 2P\n");
        return false;
    }
    // P + (-P) == O (inverse corner)
    ec_pt_p256 negG_m{G_mont.x, fe_neg_norm_h(G_mont.y)};
    ec_pt_p256 inf_m = ec_add_h<true>(G_mont, negG_m);
    if (!ec_is_inf_h(inf_m)) {
        std::fprintf(stderr, "FAIL: G + (-G) != O\n");
        return false;
    }
    // O + G == G
    ec_pt_p256 og_m = ec_add_h<true>(inf_m, G_mont);
    if (!fe_eq_h(og_m.x, G_mont.x) || !fe_eq_h(og_m.y, G_mont.y)) {
        std::fprintf(stderr, "FAIL: O + G != G\n");
        return false;
    }

    // Export 5 test points for independent Python check: G, 2G, 3G, [123456789]G, [2^40 - 17]G
    exported_pts.push_back(G_std);
    exported_pts.push_back(G2_s);
    exported_pts.push_back(G3_s);
    exported_pts.push_back(ec_scal_mul_G_fast_h(i128_nonneg_to_fe_scalar(i128_from_u64(123456789ULL)), false));
    exported_pts.push_back(ec_scal_mul_G_fast_h(i128_nonneg_to_fe_scalar(i128_from_u64((1ULL << 40) - 17ULL)), false));

    // i128 signed 120-bit boundary tests
    {
        i128_p256 pos_hi{0xFEDCBA9876543210ULL, 0x003FFFFFFFFFFF01LL};
        i128_p256 neg_hi = i128_neg(pos_hi);
        if (!i128_is_zero(i128_add(pos_hi, neg_hi))) {
            std::fprintf(stderr, "FAIL: i128 pos + (-pos) != 0\n");
            return false;
        }
        uint64_t pk1 = pack_dist_hi_flags(pos_hi.hi, KANG_FLAG_WILD);
        uint64_t pk2 = pack_dist_hi_flags(neg_hi.hi, KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG);
        if (unpack_dist_hi(pk1) != pos_hi.hi || unpack_dist_flags(pk1) != KANG_FLAG_WILD) {
            std::fprintf(stderr, "FAIL: 120-bit positive dist_hi pack/unpack\n");
            return false;
        }
        if (unpack_dist_hi(pk2) != neg_hi.hi || unpack_dist_flags(pk2) != (KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG)) {
            std::fprintf(stderr, "FAIL: 120-bit negative dist_hi pack/unpack\n");
            return false;
        }
        // i128_div2 on negative even integer crossing 64-bit boundary
        i128_p256 even_neg{0x0000000000000002ULL, -5LL};
        i128_p256 half = i128_div2(even_neg);
        if (!i128_eq(i128_add(half, half), even_neg)) {
            std::fprintf(stderr, "FAIL: i128_div2 negative boundary\n");
            return false;
        }
    }

    // Jump table check (K=64) + exact [s_i]G verification
    KangarooConfig cfg{};
    cfg.bits                = 32;
    cfg.jump_k              = 64u;
    cfg.n_esc               = 32u;
    cfg.dp_bits             = 4u;
    cfg.num_walkers         = 256ULL;
    cfg.enable_brent_escape = true;

    exported_tbl_k64 = build_jump_table(cfg);
    if (exported_tbl_k64.jump_s.size() != 96 || exported_tbl_k64.jump_pts_mont.size() != 96) {
        std::fprintf(stderr, "FAIL: jump table size mismatch\n");
        return false;
    }
    for (size_t i = 0; i < exported_tbl_k64.jump_s.size(); ++i) {
        if (!ec_is_on_curve_mont_h(exported_tbl_k64.jump_pts_mont[i])) {
            std::fprintf(stderr, "FAIL: jump point %zu not on curve\n", i);
            return false;
        }
    }

    // Bit-exact comparison: scalar reference kangaroo_step_cpu vs batched kangaroo_batch_step_cpu
    // + algebraic invariant check P == delta*G (Tame) and P == sigma*Q' + delta*G (Wild) on all 256 walkers!
    const i128_p256 secret_d = i128_from_u64(0x9A3B5C7DULL);
    const ec_pt_p256 Q_std   = ec_scal_mul_G_fast_h(i128_nonneg_to_fe_scalar(secret_d), false);
    i128_p256 midpoint{};
    const ec_pt_p256 Qs_mont = compute_shifted_target_mont_h(Q_std, i128_zero(), cfg.bits, midpoint);
    const i128_p256 k_shift  = i128_sub(secret_d, midpoint);

    std::vector<KangarooWalkerCpu> w_ref, w_bat;
    init_kangaroo_walkers_cpu(cfg, Qs_mont, 0x1122334455667788ULL, w_ref);
    w_bat = w_ref;

    const u32 dpmask = (1u << cfg.dp_bits) - 1u;
    std::vector<DpRecordP256> dps_ref, dps_bat;
    std::vector<fe_p256_host> dx_b, pref_b;
    std::vector<u32> idx_b;
    std::vector<uint8_t> z_b;

    constexpr int STEPS = 64;
    for (int t = 0; t < STEPS; ++t) {
        for (size_t i = 0; i < w_ref.size(); ++i) {
            DpRecordP256 rec{};
            if (kangaroo_step_cpu(w_ref[i], exported_tbl_k64, dpmask, cfg.enable_brent_escape, rec)) {
                dps_ref.push_back(rec);
            }
        }
        kangaroo_batch_step_cpu(
            w_bat.data(), w_bat.size(), exported_tbl_k64, dpmask, cfg.enable_brent_escape,
            dx_b, pref_b, idx_b, z_b, dps_bat);
    }

    for (size_t i = 0; i < w_ref.size(); ++i) {
        if (!fe_eq_h(w_ref[i].x, w_bat[i].x) ||
            !fe_eq_h(w_ref[i].y, w_bat[i].y) ||
            w_ref[i].meta != w_bat[i].meta ||
            !i128_eq(w_ref[i].dist, w_bat[i].dist) ||
            w_ref[i].flags != w_bat[i].flags ||
            w_ref[i].trap_flag != w_bat[i].trap_flag) {
            std::fprintf(stderr, "FAIL: batched vs scalar mismatch at walker %zu\n", i);
            return false;
        }
        // Verify Z/2 canonical invariant: y must be even, and P == (sigma*k + delta)*G!
        if ((w_ref[i].y.v[0] & 1u) != 0u) {
            std::fprintf(stderr, "FAIL: walker %zu y is not canonical even!\n", i);
            return false;
        }
        i128_p256 eff_exp = w_ref[i].dist;
        if ((w_ref[i].flags & KANG_FLAG_WILD) != 0u) {
            i128_p256 sk = ((w_ref[i].flags & KANG_FLAG_SIGMA_NEG) != 0u) ? i128_neg(k_shift) : k_shift;
            eff_exp = i128_add(sk, eff_exp);
        }
        ec_pt_p256 exp_pt = ec_scal_mul_signed_G_mont_h(eff_exp);
        if (!fe_eq_h(exp_pt.x, w_ref[i].x) || !fe_eq_h(exp_pt.y, w_ref[i].y)) {
            std::fprintf(stderr, "FAIL: algebraic invariant broken at walker %zu after %d steps!\n", i, STEPS);
            return false;
        }
    }

    // Compare emitted DP sets (exact multiset equality; backward pass emits reverse walker order)
    if (dps_ref.size() != dps_bat.size()) {
        std::fprintf(stderr, "FAIL: DP count mismatch ref=%zu bat=%zu\n", dps_ref.size(), dps_bat.size());
        return false;
    }
    auto dp_less = [](const DpRecordP256& a, const DpRecordP256& b) {
        if (a.walker_id != b.walker_id) return a.walker_id < b.walker_id;
        if (a.x_hi != b.x_hi) return a.x_hi < b.x_hi;
        if (a.x_lo_hash != b.x_lo_hash) return a.x_lo_hash < b.x_lo_hash;
        if (a.dist_lo != b.dist_lo) return a.dist_lo < b.dist_lo;
        return a.dist_hi_flags < b.dist_hi_flags;
    };
    std::sort(dps_ref.begin(), dps_ref.end(), dp_less);
    std::sort(dps_bat.begin(), dps_bat.end(), dp_less);
    for (size_t i = 0; i < dps_ref.size(); ++i) {
        if (std::memcmp(&dps_ref[i], &dps_bat[i], sizeof(DpRecordP256)) != 0) {
            std::fprintf(stderr, "FAIL: DP record mismatch at %zu\n", i);
            return false;
        }
    }

    out_unit_dp_count = dps_ref.size();
    std::printf("  PASS: FIPS 186-4 corners, i128/DpRecord32B, K=64 jump table, 256x64=16,384 bit-exact steps & algebraic invariants (%zu DPs)!\n",
                dps_ref.size());
    return true;
}

std::string utc_now_iso_kang() {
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

std::string detect_cpu_model_kang() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string s = line.substr(pos + 1);
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                return s;
            }
        }
    }
#endif
    return "unknown-cpu";
}

int detect_physical_cores_kang(int hw_threads) {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    std::vector<int> seen_phys;
    int cur_phys = -1;
    int cur_cores = 0;
    int total_cores = 0;
    auto commit_block = [&]() {
        if (cur_cores > 0) {
            int pid = (cur_phys >= 0) ? cur_phys : 0;
            if (std::find(seen_phys.begin(), seen_phys.end(), pid) == seen_phys.end()) {
                seen_phys.push_back(pid);
                total_cores += cur_cores;
            }
        }
        cur_phys = -1;
        cur_cores = 0;
    };
    while (std::getline(f, line)) {
        if (line.empty()) {
            commit_block();
            continue;
        }
        if (line.rfind("physical id", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) cur_phys = std::atoi(line.c_str() + pos + 1);
        } else if (line.rfind("cpu cores", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) cur_cores = std::atoi(line.c_str() + pos + 1);
        }
    }
    commit_block();
    if (total_cores > 0) return total_cores;
#endif
    return hw_threads;
}

std::string compiler_banner_kang() {
    std::ostringstream oss;
#if defined(__clang__)
    oss << "clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
    oss << "g++ " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#else
    oss << "unknown-cxx";
#endif
    return oss.str();
}

std::string json_escape_kang(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string dump_json_path;
    std::string json_path;
    std::string build_flags = "-O3 -march=native -std=c++20";
    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (hw_threads < 1) hw_threads = 1;
    int physical_cores = detect_physical_cores_kang(hw_threads);
    int threads = hw_threads;
    int trials_32 = 50;
    int trials_40 = 5;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dump-json" && i + 1 < argc)        dump_json_path = argv[++i];
        else if (a == "--json" && i + 1 < argc)        json_path = argv[++i];
        else if (a == "--build-flags" && i + 1 < argc) build_flags = argv[++i];
        else if (a == "--threads" && i + 1 < argc)     threads = std::atoi(argv[++i]);
        else if (a == "--trials-32" && i + 1 < argc)   trials_32 = std::atoi(argv[++i]);
        else if (a == "--trials-40" && i + 1 < argc)   trials_40 = std::atoi(argv[++i]);
    }

    std::printf("=== NIST P-256 Z/2 Kangaroo Pure-C++20 CPU Verification Suite (threads=%d) ===\n", threads);

    // 1. Unit tests & bit-exact algebraic invariant check
    std::vector<ec_pt_p256> exported_pts;
    KangarooJumpTable tbl_k64;
    size_t unit_dp_count = 0;
    if (!run_unit_tests(exported_pts, tbl_k64, unit_dp_count)) {
        return 1;
    }

    // 2. Quick 10/10 verification at b=32 with K=64 (verifies default M=64 table + Brent 4-cycle escape)
    std::printf("\n[2/5] Live 10/10 end-to-end 32-bit NIST P-256 Kangaroo solves (K=64 + Brent escape)...\n");
    KangarooAuditStats st64{};
    int ok64 = 0, tw64 = 0, ww64 = 0;
    uint64_t ops64_tot = 0ULL;
    double time64_tot = 0.0;
    {
        KangarooConfig cfg64{};
        cfg64.bits                = 32;
        cfg64.jump_k              = 64u;
        cfg64.n_esc               = 32u;
        cfg64.dp_bits             = 4u;
        cfg64.num_walkers         = 256ULL;
        cfg64.enable_brent_escape = true;

        std::vector<double> r64;
        uint64_t rng = 0x5032353600000064ULL;
        for (int tr = 0; tr < 10; ++tr) {
            uint64_t d_val = (kang_splitmix64(rng) & 0xFFFFFFFFULL);
            if (d_val == 0ULL) d_val = 1ULL;
            CpuSolveResult res = solve_kangaroo_cpu_mt(cfg64, tbl_k64, i128_from_u64(d_val),
                                                       kang_splitmix64(rng), threads, 16);
            if (!res.verified) {
                std::fprintf(stderr, "FAIL: 32-bit K=64 trial %d failed!\n", tr);
                return 1;
            }
            ok64++;
            ops64_tot  += res.ops;
            time64_tot += res.elapsed_s;
            if (res.kind == CollisionKind::TameWild) tw64++;
            else if (res.kind == CollisionKind::WildWildOppSign) ww64++;
            r64.push_back(res.c_ratio);
        }
        st64 = compute_audit_stats(r64);
        std::printf("  PASS: %d/10 solved & verified | K=64 mean c = %.4f * sqrt(W) (sd=%.4f, max=%.3f)\n",
                    ok64, st64.mean_c, st64.sd_c, st64.max_c);
    }

    // 3. Full 50/50 live 32-bit NIST P-256 Kangaroo solves at K=1024
    std::printf("\n[3/5] Live %d/%d end-to-end 32-bit NIST P-256 Kangaroo solves (K=1024)...\n", trials_32, trials_32);
    KangarooConfig cfg32{};
    cfg32.bits                = 32;
    cfg32.jump_k              = 1024u;
    cfg32.n_esc               = 32u;
    cfg32.dp_bits             = 4u;
    cfg32.num_walkers         = 256ULL;
    cfg32.enable_brent_escape = true;
    KangarooJumpTable tbl32   = build_jump_table(cfg32);

    std::vector<CpuSolveResult> res32;
    std::vector<double> ratios32;
    int tw32 = 0, ww32 = 0;
    uint64_t ops32_tot = 0ULL;
    double time32_tot = 0.0;
    uint64_t rng32 = 0x5032353600000032ULL;

    for (int tr = 0; tr < trials_32; ++tr) {
        uint64_t d_val = (kang_splitmix64(rng32) & 0xFFFFFFFFULL);
        if (d_val == 0ULL) d_val = 1ULL;
        CpuSolveResult res = solve_kangaroo_cpu_mt(cfg32, tbl32, i128_from_u64(d_val),
                                                   kang_splitmix64(rng32), threads, 16);
        if (!res.verified) {
            std::fprintf(stderr, "FAIL: 32-bit trial %d failed!\n", tr);
            return 1;
        }
        res32.push_back(res);
        ratios32.push_back(res.c_ratio);
        ops32_tot  += res.ops;
        time32_tot += res.elapsed_s;
        if (res.kind == CollisionKind::TameWild) tw32++;
        else if (res.kind == CollisionKind::WildWildOppSign) ww32++;
    }
    KangarooAuditStats st32 = compute_audit_stats(ratios32);
    std::printf("  PASS: %d/%d solved & verified ([d]G==Q) in %.2f s (%.2f M it/s)\n",
                trials_32, trials_32, time32_tot,
                (time32_tot > 0.0) ? (static_cast<double>(ops32_tot) / (time32_tot * 1e6)) : 0.0);
    std::printf("  32-bit metrics: mean c = %.4f +/- %.4f (95%% boot CI [%.4f, %.4f]), median=%.4f\n",
                st32.mean_c, st32.sd_c, st32.ci95_boot_lo, st32.ci95_boot_hi, st32.median_c);
    std::printf("  Descriptive Rayleigh KS: sd/mean = %.4f (pure Rayleigh 0.5227; scale-mixture >0.5227), KS D = %.4f (p_lilliefors=%.4f, uncal_p=%.4f) | T-W=%d, W+-W-=%d\n",
                st32.sd_over_mean, st32.rayleigh_ks_D, st32.rayleigh_ks_p_lilliefors, st32.rayleigh_ks_p_approx, tw32, ww32);

    // 4. Live 5/5 end-to-end 40-bit NIST P-256 Kangaroo solves (multi-million-step DP collection!)
    std::printf("\n[4/5] Live %d/%d end-to-end 40-bit NIST P-256 Kangaroo solves (K=1024)...\n", trials_40, trials_40);
    KangarooConfig cfg40{};
    cfg40.bits                = 40;
    cfg40.jump_k              = 1024u;
    cfg40.n_esc               = 32u;
    cfg40.dp_bits             = 6u;
    cfg40.num_walkers         = 768ULL; // 32 walkers/thread on 24T -> ~32x batch-inversion speedup!
    cfg40.enable_brent_escape = true;
    KangarooJumpTable tbl40   = build_jump_table(cfg40);

    std::vector<CpuSolveResult> res40;
    std::vector<double> ratios40;
    int tw40 = 0, ww40 = 0;
    uint64_t ops40_tot = 0ULL;
    double time40_tot = 0.0;
    uint64_t rng40 = 0x5032353600000040ULL;

    for (int tr = 0; tr < trials_40; ++tr) {
        uint64_t d_val = (kang_splitmix64(rng40) & ((1ULL << 40) - 1ULL));
        if (d_val == 0ULL) d_val = 1ULL;
        CpuSolveResult res = solve_kangaroo_cpu_mt(cfg40, tbl40, i128_from_u64(d_val),
                                                   kang_splitmix64(rng40), threads, 64);
        if (!res.verified) {
            std::fprintf(stderr, "FAIL: 40-bit trial %d failed!\n", tr);
            return 1;
        }
        res40.push_back(res);
        ratios40.push_back(res.c_ratio);
        ops40_tot  += res.ops;
        time40_tot += res.elapsed_s;
        if (res.kind == CollisionKind::TameWild) tw40++;
        else if (res.kind == CollisionKind::WildWildOppSign) ww40++;
        std::printf("  [40-bit %d/%d] PASS | d=%s | ops=%9llu (c=%.4f*sqrt(W)) | %.2f s (%.2f M it/s) | DPs=%6llu | %s\n",
                    tr + 1, trials_40, i128_to_hex(res.recovered_d).c_str(),
                    static_cast<unsigned long long>(res.ops), res.c_ratio,
                    res.elapsed_s,
                    (res.elapsed_s > 0.0) ? (static_cast<double>(res.ops) / (res.elapsed_s * 1e6)) : 0.0,
                    static_cast<unsigned long long>(res.dps),
                    res.kind == CollisionKind::TameWild ? "T-W" : "W+-W-");
        std::fflush(stdout);
    }
    KangarooAuditStats st40 = compute_audit_stats(ratios40);
    std::printf("  PASS: %d/%d 40-bit solved & verified in %.2f s (%.2f M it/s) | mean c = %.4f * sqrt(W) | T-W=%d, W+-W-=%d\n",
                trials_40, trials_40, time40_tot,
                (time40_tot > 0.0) ? (static_cast<double>(ops40_tot) / (time40_tot * 1e6)) : 0.0,
                st40.mean_c, tw40, ww40);

    // 5. Optional JSON export for independent Python arbitrary-precision NIST P-256 verification
    if (!dump_json_path.empty()) {
        std::printf("\n[5/5] Exporting verification vectors & all recovered keys -> %s\n", dump_json_path.c_str());
        std::ofstream f(dump_json_path);
        f << std::fixed << std::setprecision(6);
        f << "{\n";
        f << "  \"ec_points\": [\n";
        const uint64_t exp_scalars[5] = {1ULL, 2ULL, 3ULL, 123456789ULL, (1ULL << 40) - 17ULL};
        for (size_t i = 0; i < exported_pts.size(); ++i) {
            f << "    {\"k\": " << exp_scalars[i]
              << ", \"x\": \"" << fe_to_hex(exported_pts[i].x) << "\""
              << ", \"y\": \"" << fe_to_hex(exported_pts[i].y) << "\"}"
              << (i + 1 < exported_pts.size() ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"jump_table_k64_sample\": [\n";
        for (size_t i = 0; i < 16; ++i) {
            ec_pt_p256 pstd{fe_from_mont_h(tbl_k64.jump_pts_mont[i].x),
                            fe_from_mont_h(tbl_k64.jump_pts_mont[i].y)};
            f << "    {\"idx\": " << i
              << ", \"s_hex\": \"" << i128_to_hex(tbl_k64.jump_s[i]) << "\""
              << ", \"x\": \"" << fe_to_hex(pstd.x) << "\""
              << ", \"y\": \"" << fe_to_hex(pstd.y) << "\"}"
              << (i + 1 < 16 ? "," : "") << "\n";
        }
        f << "  ],\n";
        auto dump_solves = [&](const char* key, const std::vector<CpuSolveResult>& vec, bool comma) {
            f << "  \"" << key << "\": [\n";
            for (size_t i = 0; i < vec.size(); ++i) {
                const auto& r = vec[i];
                f << "    {\"d_hex\": \"" << i128_to_hex(r.recovered_d) << "\""
                  << ", \"qx\": \"" << fe_to_hex(r.Q_std.x) << "\""
                  << ", \"qy\": \"" << fe_to_hex(r.Q_std.y) << "\""
                  << ", \"ops\": " << r.ops
                  << ", \"c\": " << r.c_ratio
                  << ", \"dps\": " << r.dps << "}"
                  << (i + 1 < vec.size() ? "," : "") << "\n";
            }
            f << "  ]" << (comma ? "," : "") << "\n";
        };
        dump_solves("solves_32bit", res32, true);
        dump_solves("solves_40bit", res40, false);
        f << "}\n";
    }

    // 6. Optional structured AE verification report JSON (--json <path>)
    if (!json_path.empty()) {
        std::ofstream f(json_path);
        if (!f) {
            std::fprintf(stderr, "ERROR: failed to open JSON report '%s'\n", json_path.c_str());
            return 1;
        }
        const double rate64 = (time64_tot > 0.0) ? (static_cast<double>(ops64_tot) / (time64_tot * 1e6)) : 0.0;
        const double rate32 = (time32_tot > 0.0) ? (static_cast<double>(ops32_tot) / (time32_tot * 1e6)) : 0.0;
        const double rate40 = (time40_tot > 0.0) ? (static_cast<double>(ops40_tot) / (time40_tot * 1e6)) : 0.0;
        f << std::fixed;
        f << "{\n"
          << "  \"schema_version\": \"secp256r1-blackwell-rho.kangaroo-cpu-verify.v1\",\n"
          << "  \"captured_utc\": \"" << utc_now_iso_kang() << "\",\n"
          << "  \"overall_status\": \"PASS\",\n"
          << "  \"meta\": {\n"
          << "    \"curve\": \"NIST P-256 (secp256r1, p = 2^256 - 2^224 + 2^192 + 2^96 - 1, a = -3, Aut = Z/2)\",\n"
          << "    \"cpu_model\": \"" << json_escape_kang(detect_cpu_model_kang()) << "\",\n"
          << "    \"physical_cores\": " << physical_cores << ",\n"
          << "    \"hw_threads\": " << hw_threads << ",\n"
          << "    \"threads_used\": " << threads << ",\n"
          << "    \"compiler\": \"" << json_escape_kang(compiler_banner_kang()) << "\",\n"
          << "    \"compiler_flags\": \"" << json_escape_kang(build_flags) << "\"\n"
          << "  },\n"
          << "  \"unit_and_invariant_checks\": {\n"
          << "    \"status\": \"PASS\",\n"
          << "    \"fips186_4_ec_corners\": \"PASS\",\n"
          << "    \"i128_and_dp_record_32b\": \"PASS\",\n"
          << "    \"jump_table_k64_on_curve\": \"PASS\",\n"
          << "    \"batched_vs_scalar_bit_exact\": \"PASS\",\n"
          << "    \"walkers_checked\": 256,\n"
          << "    \"steps_per_walker\": 64,\n"
          << "    \"total_steps_checked\": 16384,\n"
          << "    \"dp_records_matched\": " << unit_dp_count << "\n"
          << "  },\n"
          << "  \"audit_32bit_k64\": {\n"
          << "    \"status\": \"PASS\",\n"
          << "    \"bits\": 32,\n"
          << "    \"K\": 64,\n"
          << "    \"n_esc\": 32,\n"
          << "    \"dp_bits\": 4,\n"
          << "    \"num_walkers\": 256,\n"
          << "    \"enable_brent_escape\": true,\n"
          << "    \"trials_requested\": 10,\n"
          << "    \"trials_solved\": " << ok64 << ",\n"
          << "    \"trials_verified\": " << ok64 << ",\n"
          << "    \"all_keys_verified\": true,\n"
          << "    \"total_ops\": " << ops64_tot << ",\n"
          << "    \"elapsed_s\": " << std::setprecision(4) << time64_tot << ",\n"
          << "    \"raw_Mits_s\": " << std::setprecision(4) << rate64 << ",\n"
          << "    \"mean_c\": " << std::setprecision(6) << st64.mean_c << ",\n"
          << "    \"median_c\": " << std::setprecision(6) << st64.median_c << ",\n"
          << "    \"sd_c\": " << std::setprecision(6) << st64.sd_c << ",\n"
          << "    \"min_c\": " << std::setprecision(6) << st64.min_c << ",\n"
          << "    \"max_c\": " << std::setprecision(6) << st64.max_c << ",\n"
          << "    \"tame_wild_collisions\": " << tw64 << ",\n"
          << "    \"wild_wild_opp_sign_collisions\": " << ww64 << "\n"
          << "  },\n"
          << "  \"audit_32bit_k1024\": {\n"
          << "    \"status\": \"PASS\",\n"
          << "    \"bits\": 32,\n"
          << "    \"K\": 1024,\n"
          << "    \"n_esc\": 32,\n"
          << "    \"dp_bits\": 4,\n"
          << "    \"num_walkers\": 256,\n"
          << "    \"enable_brent_escape\": true,\n"
          << "    \"trials_requested\": " << trials_32 << ",\n"
          << "    \"trials_solved\": " << res32.size() << ",\n"
          << "    \"trials_verified\": " << res32.size() << ",\n"
          << "    \"all_keys_verified\": true,\n"
          << "    \"total_ops\": " << ops32_tot << ",\n"
          << "    \"elapsed_s\": " << std::setprecision(4) << time32_tot << ",\n"
          << "    \"raw_Mits_s\": " << std::setprecision(4) << rate32 << ",\n"
          << "    \"mean_c\": " << std::setprecision(6) << st32.mean_c << ",\n"
          << "    \"median_c\": " << std::setprecision(6) << st32.median_c << ",\n"
          << "    \"sd_c\": " << std::setprecision(6) << st32.sd_c << ",\n"
          << "    \"min_c\": " << std::setprecision(6) << st32.min_c << ",\n"
          << "    \"max_c\": " << std::setprecision(6) << st32.max_c << ",\n"
          << "    \"sd_over_mean\": " << std::setprecision(6) << st32.sd_over_mean << ",\n"
          << "    \"ci95_norm_lo\": " << std::setprecision(6) << st32.ci95_norm_lo << ",\n"
          << "    \"ci95_norm_hi\": " << std::setprecision(6) << st32.ci95_norm_hi << ",\n"
          << "    \"ci95_boot_lo\": " << std::setprecision(6) << st32.ci95_boot_lo << ",\n"
          << "    \"ci95_boot_hi\": " << std::setprecision(6) << st32.ci95_boot_hi << ",\n"
          << "    \"rayleigh_ks_D\": " << std::setprecision(6) << st32.rayleigh_ks_D << ",\n"
          << "    \"rayleigh_ks_p_lilliefors\": " << std::setprecision(6) << st32.rayleigh_ks_p_lilliefors << ",\n"
          << "    \"rayleigh_ks_p_approx\": " << std::setprecision(6) << st32.rayleigh_ks_p_approx << ",\n"
          << "    \"ks_note\": \"" << json_escape_kang(st32.ks_note) << "\",\n"
          << "    \"tame_wild_collisions\": " << tw32 << ",\n"
          << "    \"wild_wild_opp_sign_collisions\": " << ww32 << ",\n"
          << "    \"g_x_hex\": \"" << fe_to_hex(GX_FE) << "\",\n"
          << "    \"g_y_hex\": \"" << fe_to_hex(GY_FE) << "\",\n"
          << "    \"trials\": [\n";
        for (size_t i = 0; i < res32.size(); ++i) {
            const auto& r = res32[i];
            f << "      {\"trial\": " << (i + 1)
              << ", \"d_hex\": \"" << i128_to_hex(r.recovered_d) << "\""
              << ", \"q_x_hex\": \"" << fe_to_hex(r.Q_std.x) << "\""
              << ", \"q_y_hex\": \"" << fe_to_hex(r.Q_std.y) << "\""
              << ", \"verified\": " << (r.verified ? "true" : "false")
              << ", \"ops\": " << r.ops
              << ", \"c\": " << std::setprecision(6) << r.c_ratio
              << ", \"elapsed_s\": " << std::setprecision(4) << r.elapsed_s
              << ", \"dps\": " << r.dps
              << ", \"collision_kind\": \"" << (r.kind == CollisionKind::TameWild ? "T-W" : "W+-W-") << "\"}"
              << (i + 1 < res32.size() ? "," : "") << "\n";
        }
        f << "    ]\n"
          << "  },\n"
          << "  \"audit_40bit_k1024\": {\n"
          << "    \"status\": \"PASS\",\n"
          << "    \"bits\": 40,\n"
          << "    \"K\": 1024,\n"
          << "    \"n_esc\": 32,\n"
          << "    \"dp_bits\": 6,\n"
          << "    \"num_walkers\": 768,\n"
          << "    \"enable_brent_escape\": true,\n"
          << "    \"trials_requested\": " << trials_40 << ",\n"
          << "    \"trials_solved\": " << res40.size() << ",\n"
          << "    \"trials_verified\": " << res40.size() << ",\n"
          << "    \"all_keys_verified\": true,\n"
          << "    \"total_ops\": " << ops40_tot << ",\n"
          << "    \"elapsed_s\": " << std::setprecision(4) << time40_tot << ",\n"
          << "    \"raw_Mits_s\": " << std::setprecision(4) << rate40 << ",\n"
          << "    \"mean_c\": " << std::setprecision(6) << st40.mean_c << ",\n"
          << "    \"median_c\": " << std::setprecision(6) << st40.median_c << ",\n"
          << "    \"sd_c\": " << std::setprecision(6) << st40.sd_c << ",\n"
          << "    \"min_c\": " << std::setprecision(6) << st40.min_c << ",\n"
          << "    \"max_c\": " << std::setprecision(6) << st40.max_c << ",\n"
          << "    \"ci95_boot_lo\": " << std::setprecision(6) << st40.ci95_boot_lo << ",\n"
          << "    \"ci95_boot_hi\": " << std::setprecision(6) << st40.ci95_boot_hi << ",\n"
          << "    \"tame_wild_collisions\": " << tw40 << ",\n"
          << "    \"wild_wild_opp_sign_collisions\": " << ww40 << ",\n"
          << "    \"g_x_hex\": \"" << fe_to_hex(GX_FE) << "\",\n"
          << "    \"g_y_hex\": \"" << fe_to_hex(GY_FE) << "\",\n"
          << "    \"trials\": [\n";
        for (size_t i = 0; i < res40.size(); ++i) {
            const auto& r = res40[i];
            const double r_mits = (r.elapsed_s > 0.0) ? (static_cast<double>(r.ops) / (r.elapsed_s * 1e6)) : 0.0;
            f << "      {\"trial\": " << (i + 1)
              << ", \"d_hex\": \"" << i128_to_hex(r.recovered_d) << "\""
              << ", \"q_x_hex\": \"" << fe_to_hex(r.Q_std.x) << "\""
              << ", \"q_y_hex\": \"" << fe_to_hex(r.Q_std.y) << "\""
              << ", \"qx\": \"" << fe_to_hex(r.Q_std.x) << "\""
              << ", \"qy\": \"" << fe_to_hex(r.Q_std.y) << "\""
              << ", \"verified\": " << (r.verified ? "true" : "false")
              << ", \"ops\": " << r.ops
              << ", \"c\": " << std::setprecision(6) << r.c_ratio
              << ", \"elapsed_s\": " << std::setprecision(4) << r.elapsed_s
              << ", \"raw_Mits_s\": " << std::setprecision(4) << r_mits
              << ", \"dps\": " << r.dps
              << ", \"collision_kind\": \"" << (r.kind == CollisionKind::TameWild ? "T-W" : "W+-W-") << "\"}"
              << (i + 1 < res40.size() ? "," : "") << "\n";
        }
        f << "    ]\n"
          << "  }\n"
          << "}\n";
        std::printf("\nWrote Kangaroo CPU verification JSON to %s\n", json_path.c_str());
    }

    std::printf("\n=== ALL CPU KANGAROO TESTS PASSED ===\n");
    return 0;
}
