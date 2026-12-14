// Comprehensive Bit-Exact Verification Suite for NIST P-256 C++20 CPU Baseline
//
// Validates:
//   1. NIST FIPS 186-4 curve identities (G on curve, [2]G, [3]G, [n]G = O, [n-1]G = -G)
//      in BOTH Special 2^64 Montgomery and FIPS 186-4 Solinas 4x u64 engines,
//      plus independent-scalar seeding parity against fe_p256_cpu.hpp.
//   2. 1,000,000 / 1,000,000 adversarial + random field tests:
//      Special Mont 4x u64 == Solinas 4x u64 == reference fe_p256_cpu.hpp
//      across mul, sqr, to_mont, from_mont, add, sub, neg_norm, norm, and strict < p invariant.
//   3. 10,000 / 10,000 Fermat 255S + 12M inversions (Mont & Solinas 4x u64),
//      checking a * a^{-1} == 1 (mod p), inv(0) == 0, inv(p) == 0, Mont == Solinas,
//      and bit-exact match with fe_p256_cpu.hpp.
//   4. >= 100,000 steps per engine (128 walkers x 782 batches = 100,096 steps each for
//      Mont and Solinas = 200,192 total steps) of Z/2 batched-affine Pollard rho
//      bit-exact against fe_p256_cpu.hpp (including direct unbatched walk_p256_step_cpu
//      parity, adversarial infinity/doubling/inverse corners, and 100% ECC Canary checks).

#define P256_CPU_BENCH_NO_MAIN
#include "cpu_baseline/p256_cpu_bench.cpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace p256;
using namespace p256::cpu64;

namespace {

template <typename Fe>
StepPt ec_add_u64(const StepPt& A, const StepPt& B) {
    if (fe_is_zero(A.x) && fe_is_zero(A.y)) return B;
    if (fe_is_zero(B.x) && fe_is_zero(B.y)) return A;
    if (fe_eq(A.x, B.x)) {
        fe_u64 nx, ny;
        ec_add_special_cold<Fe>(A.x, A.y, B.x, B.y, nx, ny);
        return StepPt{nx, ny};
    }
    fe_u64 dy   = fe_sub(B.y, A.y);
    fe_u64 dx   = fe_sub(B.x, A.x);
    fe_u64 lam  = Fe::mul(dy, Fe::inv(dx));
    fe_u64 lam2 = Fe::sqr(lam);
    fe_u64 nx   = fe_sub(fe_sub(lam2, A.x), B.x);
    fe_u64 ny   = fe_sub(Fe::mul(lam, fe_sub(A.x, nx)), A.y);
    return StepPt{nx, ny};
}

template <typename Fe>
StepPt ec_scal_mul_u64(const fe_u64& k, const StepPt& P) {
    StepPt R{ZERO_U64, ZERO_U64};
    StepPt B = P;
    for (int limb = 0; limb < 4; ++limb) {
        u64 w = k.v[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if ((w >> bit) & 1ULL) R = ec_add_u64<Fe>(R, B);
            fe_u64 dx, dy;
            ec_double_cold<Fe>(B.x, B.y, dx, dy);
            B = StepPt{dx, dy};
        }
    }
    return R;
}

int test_fips186_4_vectors() {
    std::printf("[1/4] Testing NIST FIPS 186-4 curve identities (4x u64 Mont & Solinas)...\n");

    const StepPt G_std{from_host(GX_FE), from_host(GY_FE)};
    const StepPt G_mont{fe_to_mont(G_std.x), fe_to_mont(G_std.y)};
    const fe_u64 N_u64 = from_host(N_FE);
    fe_u64 NM1_u64 = N_u64;
    NM1_u64.v[0] -= 1ULL;

    // Solinas (standard domain)
    fe_u64 g2x_s, g2y_s;
    ec_double_cold<SolinasEngine>(G_std.x, G_std.y, g2x_s, g2y_s);
    StepPt G2_s{g2x_s, g2y_s};
    StepPt G3_s = ec_add_u64<SolinasEngine>(G2_s, G_std);
    if (!fe_eq_h(to_host(G2_s.x), G2X_FE) || !fe_eq_h(to_host(G2_s.y), G2Y_FE) ||
        !fe_eq_h(to_host(G3_s.x), G3X_FE) || !fe_eq_h(to_host(G3_s.y), G3Y_FE)) {
        std::fprintf(stderr, "FAIL: Solinas [2]G or [3]G FIPS 186-4 mismatch!\n");
        return 1;
    }

    // Special Montgomery domain
    fe_u64 g2x_m, g2y_m;
    ec_double_cold<MontEngine>(G_mont.x, G_mont.y, g2x_m, g2y_m);
    StepPt G2_m{g2x_m, g2y_m};
    StepPt G3_m = ec_add_u64<MontEngine>(G2_m, G_mont);
    if (!fe_eq_h(to_host(fe_from_mont(G2_m.x)), G2X_FE) ||
        !fe_eq_h(to_host(fe_from_mont(G2_m.y)), G2Y_FE) ||
        !fe_eq_h(to_host(fe_from_mont(G3_m.x)), G3X_FE) ||
        !fe_eq_h(to_host(fe_from_mont(G3_m.y)), G3Y_FE)) {
        std::fprintf(stderr, "FAIL: Montgomery [2]G or [3]G FIPS 186-4 mismatch!\n");
        return 1;
    }

    // [n]G == O and [n-1]G == -G in BOTH engines
    StepPt nG_m = ec_scal_mul_u64<MontEngine>(N_u64, G_mont);
    StepPt nG_s = ec_scal_mul_u64<SolinasEngine>(N_u64, G_std);
    if (!fe_is_zero(nG_m.x) || !fe_is_zero(nG_m.y) ||
        !fe_is_zero(nG_s.x) || !fe_is_zero(nG_s.y)) {
        std::fprintf(stderr, "FAIL: [n]G != O!\n");
        return 1;
    }

    StepPt nm1G_m = ec_scal_mul_u64<MontEngine>(NM1_u64, G_mont);
    StepPt nm1G_s = ec_scal_mul_u64<SolinasEngine>(NM1_u64, G_std);
    if (!fe_eq(fe_from_mont(nm1G_m.x), G_std.x) ||
        !fe_eq(fe_from_mont(nm1G_m.y), fe_neg_norm(G_std.y)) ||
        !fe_eq(nm1G_s.x, G_std.x) ||
        !fe_eq(nm1G_s.y, fe_neg_norm(G_std.y))) {
        std::fprintf(stderr, "FAIL: [n-1]G != -G!\n");
        return 1;
    }

    // Verify seed_rand_pts matches fe_p256_cpu.hpp ec_scal_mul_G_fast_h bit-for-bit
    std::vector<StepPt> seeded_m, seeded_s;
    seed_rand_pts(seeded_m, nullptr, 64, 2026121401ULL, true,  false, 2);
    seed_rand_pts(seeded_s, nullptr, 64, 2026121401ULL, false, false, 2);
    for (size_t i = 0; i < 64; ++i) {
        u64 st = 2026121401ULL ^ (static_cast<u64>(i) * 0xD1B54A32D192ED03ULL + 0x94D049BB133111EBULL);
        SplitMix64 sm(st);
        u64 w0 = sm.next(), w1 = sm.next(), w2 = sm.next(), w3 = sm.next() & 0x7FFFFFFFFFFFFFFFULL;
        if ((w0 | w1 | w2 | w3) == 0ULL) w0 = 1ULL;
        fe_p256_host kh{{
            static_cast<u32>(w0), static_cast<u32>(w0 >> 32),
            static_cast<u32>(w1), static_cast<u32>(w1 >> 32),
            static_cast<u32>(w2), static_cast<u32>(w2 >> 32),
            static_cast<u32>(w3), static_cast<u32>(w3 >> 32)
        }};
        ec_pt_p256 ref_m = ec_scal_mul_G_fast_h(kh, true);
        ec_pt_p256 ref_s = ec_scal_mul_G_fast_h(kh, false);
        if (!fe_eq_h(to_host(seeded_m[i].x), ref_m.x) || !fe_eq_h(to_host(seeded_m[i].y), ref_m.y) ||
            !fe_eq_h(to_host(seeded_s[i].x), ref_s.x) || !fe_eq_h(to_host(seeded_s[i].y), ref_s.y)) {
            std::fprintf(stderr, "FAIL: seed_rand_pts mismatch at i=%zu!\n", i);
            return 1;
        }
    }

    std::printf("  [PASS] FIPS 186-4 G, [2]G, [3]G, [n]G = O, [n-1]G = -G & seeding parity 100%% exact!\n");
    return 0;
}

int test_field_1m() {
    constexpr long N = 1000000;
    std::printf("[2/4] Testing %ld adversarial + random field ops (Mont 4x64 == Solinas 4x64 == fe_p256_cpu.hpp)...\n", N);

    const fe_u64 edges[] = {
        ZERO_U64,
        ONE_U64,
        P_U64,
        R_MOD_P_U64,
        R2_MOD_P_U64,
        from_host(GX_FE),
        from_host(GY_FE),
        fe_u64{{0xFFFFFFFFFFFFFFFEULL, 0x00000000FFFFFFFFULL, 0x0000000000000000ULL, 0xFFFFFFFF00000001ULL}}, // p-1
        fe_u64{{0x0000000000000000ULL, 0x0000000100000000ULL, 0x0000000000000000ULL, 0xFFFFFFFF00000001ULL}}, // p+1
        fe_u64{{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL}}, // 2^256-1
        fe_u64{{0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL}}, // 2^256-2
        fe_u64{{0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}}, // 2^64-1
        fe_u64{{0x0000000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}}, // 2^64
        fe_u64{{0xFFFFFFFFFFFFFFFFULL, 0x00000000FFFFFFFFULL, 0x0000000000000000ULL, 0x0000000000000000ULL}}, // 2^96-1
        fe_u64{{0x0000000000000000ULL, 0x0000000100000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}}, // 2^96
        fe_u64{{0x0000000000000000ULL, 0x0000000000000000ULL, 0xFFFFFFFF00000000ULL, 0x00000000FFFFFFFFULL}}, // (2^64-1)*2^160
        fe_u64{{0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000100000000ULL, 0x0000000100000000ULL}}, // (2^64+1)*2^160
        fe_u64{{0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL}}, // 2^255
    };
    const int n_edges = static_cast<int>(sizeof(edges) / sizeof(edges[0]));

    SplitMix64 sm(202612141000000ULL);
    long idx = 0;

    auto check_pair = [&](long i, const fe_u64& a, const fe_u64& b) -> int {
        const fe_p256_host ha = to_host(a);
        const fe_p256_host hb = to_host(b);

        // 1. Normalization & sloppy add/sub/neg
        const fe_u64 an = fe_norm(a);
        const fe_u64 bn = fe_norm(b);
        const fe_p256_host han = fe_norm_h(ha);
        const fe_p256_host hbn = fe_norm_h(hb);
        if (!fe_lt(an, P_U64) || !fe_lt(bn, P_U64) ||
            !fe_eq_h(to_host(an), han) || !fe_eq_h(to_host(bn), hbn)) {
            std::fprintf(stderr, "FAIL: norm mismatch at i=%ld\n", i);
            return 1;
        }
        const fe_u64 add_r = fe_add(an, bn);
        const fe_u64 sub_r = fe_sub(an, bn);
        const fe_u64 neg_r = fe_neg_norm(an);
        if (!fe_lt(add_r, P_U64) || !fe_lt(sub_r, P_U64) || !fe_lt(neg_r, P_U64) ||
            !fe_eq_h(to_host(add_r), fe_norm_h(fe_add_h(ha, hb))) ||
            !fe_eq_h(to_host(sub_r), fe_norm_h(fe_sub_h(ha, hb))) ||
            !fe_eq_h(to_host(neg_r), fe_neg_norm_h(han))) {
            std::fprintf(stderr, "FAIL: add/sub/neg mismatch at i=%ld\n", i);
            return 1;
        }

        // 2. Raw sloppy inputs: Mont 4x64 == Mont ref, Solinas 4x64 == Solinas ref
        const fe_u64 mm_raw = fe_norm(fe_mul_mont(a, b));
        const fe_u64 sm_raw = fe_norm(fe_sqr_mont(a));
        const fe_u64 ms_raw = fe_mul_sol(a, b);
        const fe_u64 ss_raw = fe_sqr_sol(a);
        if (!fe_lt(ms_raw, P_U64) || !fe_lt(ss_raw, P_U64)) {
            std::fprintf(stderr, "FAIL: Solinas output >= p at i=%ld\n", i);
            return 1;
        }
        if (!fe_eq_h(to_host(mm_raw), fe_norm_h(fe_mul_mont_h(ha, hb))) ||
            !fe_eq_h(to_host(sm_raw), fe_norm_h(fe_sqr_mont_h(ha))) ||
            !fe_eq_h(to_host(ms_raw), fe_norm_h(fe_mul_sol_h(ha, hb))) ||
            !fe_eq_h(to_host(ss_raw), fe_norm_h(fe_sqr_sol_h(ha)))) {
            std::fprintf(stderr, "FAIL: raw mul/sqr ref mismatch at i=%ld\n", i);
            return 1;
        }

        // 3. Normalized inputs: strict < p output invariant + Mont == Solinas cross-domain equivalence
        const fe_u64 am = fe_to_mont(an);
        const fe_u64 bm = fe_to_mont(bn);
        const fe_u64 mm = fe_mul_mont(am, bm);
        const fe_u64 sm_v = fe_sqr_mont(am);
        if (!fe_lt(am, P_U64) || !fe_lt(mm, P_U64) || !fe_lt(sm_v, P_U64)) {
            std::fprintf(stderr, "FAIL: Mont normalized output >= p at i=%ld\n", i);
            return 1;
        }
        if (!fe_eq(fe_from_mont(am), an) ||
            !fe_eq(fe_from_mont(mm), ms_raw) ||
            !fe_eq(fe_from_mont(sm_v), ss_raw) ||
            !fe_eq(ss_raw, fe_mul_sol(an, an))) {
            std::fprintf(stderr, "FAIL: Mont vs Solinas cross-domain mismatch at i=%ld\n", i);
            return 1;
        }
        return 0;
    };

    for (int i = 0; i < n_edges && idx < N; ++i) {
        for (int j = 0; j < n_edges && idx < N; ++j) {
            if (check_pair(idx, edges[i], edges[j]) != 0) return 1;
            ++idx;
        }
    }
    for (; idx < N; ++idx) {
        fe_u64 a{{sm.next(), sm.next(), sm.next(), sm.next()}};
        fe_u64 b{{sm.next(), sm.next(), sm.next(), sm.next()}};
        if (check_pair(idx, a, b) != 0) return 1;
    }

    std::printf("  [PASS] %ld/%ld field ops bit-exact (Special Mont 4x64 == Solinas 4x64 == fe_p256_cpu.hpp)!\n", N, N);
    return 0;
}

int test_inv_10k() {
    constexpr long N = 10000;
    std::printf("[3/4] Testing %ld Fermat 255S+12M inversions (Mont 4x64 == Solinas 4x64 == ref)...\n", N);

    const fe_u64 edges[] = {
        ZERO_U64, ONE_U64, P_U64, R_MOD_P_U64, R2_MOD_P_U64,
        from_host(GX_FE), from_host(GY_FE),
        fe_u64{{2ULL, 0ULL, 0ULL, 0ULL}},
        fe_u64{{0xFFFFFFFFFFFFFFFEULL, 0x00000000FFFFFFFFULL, 0x0000000000000000ULL, 0xFFFFFFFF00000001ULL}}, // p-1
        fe_u64{{0x0000000000000000ULL, 0x0000000100000000ULL, 0x0000000000000000ULL, 0xFFFFFFFF00000001ULL}}, // p+1
    };
    const long n_edges = static_cast<long>(sizeof(edges) / sizeof(edges[0]));

    SplitMix64 sm(2026121410000ULL);
    for (long i = 0; i < N; ++i) {
        fe_u64 raw = (i < n_edges) ? edges[i] : fe_u64{{sm.next(), sm.next(), sm.next(), sm.next()}};
        fe_u64 a   = fe_norm(raw);
        fe_u64 am  = fe_to_mont(a);
        fe_u64 im  = fe_inv_mont(am);
        fe_u64 is  = fe_inv_sol(a);

        if (!fe_lt(im, P_U64) || !fe_lt(is, P_U64)) {
            std::fprintf(stderr, "FAIL: inv output >= p at i=%ld\n", i);
            return 1;
        }
        if (fe_is_zero(a)) {
            if (!fe_is_zero(im) || !fe_is_zero(is)) {
                std::fprintf(stderr, "FAIL: inv(0) != 0 at i=%ld\n", i);
                return 1;
            }
        } else {
            if (!fe_eq(fe_mul_mont(am, im), R_MOD_P_U64) ||
                !fe_eq(fe_mul_sol(a, is), ONE_U64) ||
                !fe_eq(fe_from_mont(im), is)) {
                std::fprintf(stderr, "FAIL: inv algebraic check failed at i=%ld\n", i);
                return 1;
            }
        }
        // Cross-check first 1,024 inversions directly against fe_p256_cpu.hpp 8x u32 reference
        if (i < 1024) {
            fe_p256_host ref_im = fe_norm_h(fe_inv_mont_h(to_host(am)));
            fe_p256_host ref_is = fe_norm_h(fe_inv_sol_h(to_host(a)));
            if (!fe_eq_h(to_host(im), ref_im) || !fe_eq_h(to_host(is), ref_is)) {
                std::fprintf(stderr, "FAIL: inv ref mismatch at i=%ld\n", i);
                return 1;
            }
        }
    }

    std::printf("  [PASS] %ld/%ld Fermat 255S+12M inversions exact (Mont == Solinas, 1,024 ref cross-checked)!\n", N, N);
    return 0;
}

template <typename Fe>
int verify_walk_100k() {
    constexpr bool IS_MONT = Fe::is_mont;
    constexpr int K = 1024, N_ESC = 32, LOG2DP = 10;
    constexpr u32 dpmask = (1u << LOG2DP) - 1u;

    // Build independent step table
    std::vector<StepPt> tbl_u64;
    seed_rand_pts(tbl_u64, nullptr, K + N_ESC, 20261214333ULL, IS_MONT, false, 2);
    std::vector<fe_p256_host> hGX(K + N_ESC), hGY(K + N_ESC);
    for (int i = 0; i < K + N_ESC; ++i) {
        hGX[static_cast<size_t>(i)] = to_host(tbl_u64[static_cast<size_t>(i)].x);
        hGY[static_cast<size_t>(i)] = to_host(tbl_u64[static_cast<size_t>(i)].y);
    }

    // Part A: Direct unbatched walk_p256_step_cpu<IS_MONT> parity (M=16 x T=256 = 4,096 steps)
    // including adversarial corner cases: infinity, P == G[idx] doubling, P == -G[idx] inverse!
    auto inject_corners = [&](ThreadWalkState& st) {
        // Corner 0: infinity (0, 0)
        st.X[0] = ZERO_U64; st.Y[0] = ZERO_U64; st.Meta[0] = pack_meta(0u, 0u, 0u, 0u);
        // Corner 1: exact doubling P == G[idx] (a = -3)
        for (int idx = 0; idx < K; ++idx) {
            fe_u64 xc, yc; u32 chg;
            canon_neg(tbl_u64[static_cast<size_t>(idx)].x, tbl_u64[static_cast<size_t>(idx)].y, xc, yc, chg);
            if (static_cast<int>(hash_x32(xc) & static_cast<u32>(K - 1)) == idx) {
                st.X[1] = xc; st.Y[1] = yc;
                st.Meta[1] = pack_meta(0u, static_cast<u32>(xc.v[0]) & 0x3FFFFFu, 0u, 0u);
                break;
            }
        }
        // Corner 2: exact inverse P == -G[idx] -> hits infinity
        for (int idx = 0; idx < K; ++idx) {
            fe_u64 ny = fe_neg_norm(tbl_u64[static_cast<size_t>(idx)].y);
            if ((ny.v[0] & 1ULL) == 0ULL &&
                static_cast<int>(hash_x32(tbl_u64[static_cast<size_t>(idx)].x) & static_cast<u32>(K - 1)) == idx) {
                st.X[2] = tbl_u64[static_cast<size_t>(idx)].x;
                st.Y[2] = ny;
                st.Meta[2] = pack_meta(0u, static_cast<u32>(st.X[2].v[0]) & 0x3FFFFFu, 0u, 0u);
                break;
            }
        }
    };

    {
        constexpr int M_A = 16, T_A = 256;
        std::vector<StepPt> pts;
        std::vector<u32> meta;
        seed_rand_pts(pts, &meta, M_A, 20261214444ULL, IS_MONT, true, 1);

        ThreadWalkState st;
        st.init(M_A);
        for (int m = 0; m < M_A; ++m) {
            st.X[static_cast<size_t>(m)] = pts[static_cast<size_t>(m)].x;
            st.Y[static_cast<size_t>(m)] = pts[static_cast<size_t>(m)].y;
            st.Meta[static_cast<size_t>(m)] = meta[static_cast<size_t>(m)];
        }
        inject_corners(st);

        std::vector<WalkerStateP256> ref(M_A);
        for (int m = 0; m < M_A; ++m) {
            ref[static_cast<size_t>(m)] = WalkerStateP256{
                to_host(st.X[static_cast<size_t>(m)]),
                to_host(st.Y[static_cast<size_t>(m)]),
                st.Meta[static_cast<size_t>(m)],
                0u
            };
        }

        walk_p256_neg_batch<Fe>(st, tbl_u64.data(), M_A, K, N_ESC, T_A, dpmask);

        u64 ref_dp = 0;
        for (int t = 0; t < T_A; ++t) {
            for (int m = 0; m < M_A; ++m) {
                if (walk_p256_step_cpu<IS_MONT>(ref[static_cast<size_t>(m)], hGX.data(), hGY.data(), K, N_ESC, dpmask)) {
                    ref_dp++;
                }
            }
        }
        if (st.dp_count != ref_dp) {
            std::fprintf(stderr, "FAIL (%s): unbatched DP mismatch got=%llu exp=%llu\n",
                         Fe::name(), (unsigned long long)st.dp_count, (unsigned long long)ref_dp);
            return 1;
        }
        for (int m = 0; m < M_A; ++m) {
            if (!fe_eq_h(to_host(st.X[static_cast<size_t>(m)]), ref[static_cast<size_t>(m)].x) ||
                !fe_eq_h(to_host(st.Y[static_cast<size_t>(m)]), ref[static_cast<size_t>(m)].y) ||
                st.Meta[static_cast<size_t>(m)] != ref[static_cast<size_t>(m)].meta ||
                st.TrapFlags[static_cast<size_t>(m)] != ref[static_cast<size_t>(m)].trap_flag) {
                std::fprintf(stderr, "FAIL (%s): unbatched step parity mismatch at walker %d!\n", Fe::name(), m);
                return 1;
            }
        }
    }

    // Part B: Full M = 128 walkers x T = 782 batches = 100,096 steps bit-exact with fe_p256_cpu.hpp!
    constexpr int M = 128, T = 782; // 128 * 782 = 100,096 steps (> 100,000!)
    std::vector<StepPt> pts;
    std::vector<u32> meta;
    seed_rand_pts(pts, &meta, M, 20261214555ULL, IS_MONT, true, 1);

    ThreadWalkState st;
    st.init(M);
    for (int m = 0; m < M; ++m) {
        st.X[static_cast<size_t>(m)]    = pts[static_cast<size_t>(m)].x;
        st.Y[static_cast<size_t>(m)]    = pts[static_cast<size_t>(m)].y;
        st.Meta[static_cast<size_t>(m)] = meta[static_cast<size_t>(m)];
    }
    inject_corners(st);

    std::vector<WalkerStateP256> ref(M);
    for (int m = 0; m < M; ++m) {
        ref[static_cast<size_t>(m)] = WalkerStateP256{
            to_host(st.X[static_cast<size_t>(m)]),
            to_host(st.Y[static_cast<size_t>(m)]),
            st.Meta[static_cast<size_t>(m)],
            0u
        };
    }

    walk_p256_neg_batch<Fe>(st, tbl_u64.data(), M, K, N_ESC, T, dpmask);

    // Exact batched fe_p256_cpu.hpp reference (mirroring tests/test_p256.cu)
    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(N_ESC - 1);
    const fe_p256_host one_h = IS_MONT ? R_MOD_P_FE : FE_ONE;
    auto mul_h = [](const fe_p256_host& a, const fe_p256_host& b) {
        return IS_MONT ? fe_mul_mont_h(a, b) : fe_mul_sol_h(a, b);
    };
    auto sqr_h = [](const fe_p256_host& a) {
        return IS_MONT ? fe_sqr_mont_h(a) : fe_sqr_sol_h(a);
    };
    auto inv_h = [](const fe_p256_host& a) {
        return IS_MONT ? fe_inv_mont_h(a) : fe_inv_sol_h(a);
    };

    std::vector<fe_p256_host> pref_h(M), dx_h(M);
    std::vector<int> idx_h(M);
    std::vector<uint8_t> z_h(M);
    u64 ref_dp = 0;

    for (int t = 0; t < T; ++t) {
        fe_p256_host acc = one_h;
        for (int m = 0; m < M; ++m) {
            u32 esc = unpack_esc_h(ref[static_cast<size_t>(m)].meta);
            u32 h   = hash_x32_h(ref[static_cast<size_t>(m)].x);
            int idx = esc ? (K + static_cast<int>((h >> 16) & escmask)) : static_cast<int>(h & kmask);
            idx_h[static_cast<size_t>(m)] = idx;
            fe_p256_host dx = fe_sub_b_norm_h(hGX[static_cast<size_t>(idx)], ref[static_cast<size_t>(m)].x);
            bool z = fe_is_zero_h(dx) || ec_is_inf_h(ec_pt_p256{ref[static_cast<size_t>(m)].x, ref[static_cast<size_t>(m)].y});
            z_h[static_cast<size_t>(m)] = z ? 1u : 0u;
            dx_h[static_cast<size_t>(m)] = z ? one_h : dx;
            acc = (m == 0) ? dx_h[static_cast<size_t>(m)] : mul_h(acc, dx_h[static_cast<size_t>(m)]);
            pref_h[static_cast<size_t>(m)] = acc;
        }
        fe_p256_host inv_all = inv_h(acc);
        for (int m = M - 1; m >= 0; --m) {
            fe_p256_host inv_d = (m == 0) ? inv_all : mul_h(inv_all, pref_h[static_cast<size_t>(m - 1)]);
            if (m > 0 && !z_h[static_cast<size_t>(m)]) inv_all = mul_h(inv_all, dx_h[static_cast<size_t>(m)]);
            int idx = idx_h[static_cast<size_t>(m)];
            ec_pt_p256 nxt{};
            if (!z_h[static_cast<size_t>(m)]) {
                fe_p256_host dy   = fe_sub_b_norm_h(hGY[static_cast<size_t>(idx)], ref[static_cast<size_t>(m)].y);
                fe_p256_host lam  = mul_h(dy, inv_d);
                fe_p256_host lam2 = sqr_h(lam);
                nxt.x = fe_norm_h(fe_sub_b_norm_h(fe_sub_b_norm_h(lam2, ref[static_cast<size_t>(m)].x), hGX[static_cast<size_t>(idx)]));
                nxt.y = fe_norm_h(fe_sub_b_norm_h(mul_h(lam, fe_sub_b_norm_h(ref[static_cast<size_t>(m)].x, nxt.x)), ref[static_cast<size_t>(m)].y));
            } else {
                nxt = ec_add_h<IS_MONT>(ec_pt_p256{ref[static_cast<size_t>(m)].x, ref[static_cast<size_t>(m)].y},
                                        ec_pt_p256{hGX[static_cast<size_t>(idx)], hGY[static_cast<size_t>(idx)]});
            }
            CanonNegResult cr = canon_neg_h(nxt.x, nxt.y);
            u32 esc = unpack_esc_h(ref[static_cast<size_t>(m)].meta);
            u32 h_new = hash_x32_h(cr.xc);
            bool trig = (esc == 0u) && (cr.changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));
            if (trig) {
                ref[static_cast<size_t>(m)].meta |= 1u;
            } else {
                u32 sx = unpack_snap_x22_h(ref[static_cast<size_t>(m)].meta);
                u32 sc = unpack_snap_cnt_h(ref[static_cast<size_t>(m)].meta);
                u32 sl = unpack_snap_lg2_h(ref[static_cast<size_t>(m)].meta);
                u32 cx22 = cr.xc.v[0] & 0x3FFFFFu;
                if (cx22 == sx && sc > 0u) {
                    ref[static_cast<size_t>(m)].trap_flag = 2u;
                    sx = cx22; sc = 0u; sl = 0u;
                } else {
                    sc += 1u;
                    if (sc >= (1u << sl)) {
                        sx = cx22; sc = 0u;
                        if (sl < 5u) sl += 1u;
                    }
                }
                ref[static_cast<size_t>(m)].x = cr.xc;
                ref[static_cast<size_t>(m)].y = cr.yc;
                ref[static_cast<size_t>(m)].meta = pack_meta_h(0u, sx, sc, sl);
                if ((cr.xc.v[0] & dpmask) == 0u && !(fe_is_zero_h(cr.xc) && fe_is_zero_h(cr.yc))) {
                    ref_dp++;
                }
            }
        }
    }

    if (st.dp_count != ref_dp) {
        std::fprintf(stderr, "FAIL (%s): 100k walk DP mismatch got=%llu exp=%llu\n",
                     Fe::name(), (unsigned long long)st.dp_count, (unsigned long long)ref_dp);
        return 1;
    }

    u64 flagged = 0;
    for (int m = 0; m < M; ++m) {
        fe_p256_host gx = to_host(st.X[static_cast<size_t>(m)]);
        fe_p256_host gy = to_host(st.Y[static_cast<size_t>(m)]);
        if (!fe_eq_h(gx, ref[static_cast<size_t>(m)].x) ||
            !fe_eq_h(gy, ref[static_cast<size_t>(m)].y) ||
            st.Meta[static_cast<size_t>(m)] != ref[static_cast<size_t>(m)].meta ||
            st.TrapFlags[static_cast<size_t>(m)] != ref[static_cast<size_t>(m)].trap_flag) {
            std::fprintf(stderr, "FAIL (%s): 100k walk state mismatch at walker %d!\n", Fe::name(), m);
            return 1;
        }
        bool on_curve = IS_MONT ? ec_is_on_curve_mont_h(ec_pt_p256{gx, gy})
                                : ec_is_on_curve_std_h(ec_pt_p256{gx, gy});
        if (!on_curve) {
            std::fprintf(stderr, "FAIL (%s): ECC Canary off-curve at walker %d!\n", Fe::name(), m);
            return 1;
        }
        if (st.TrapFlags[static_cast<size_t>(m)] == 2u) flagged++;
    }

    std::printf("  [PASS] %-7s Z/2 walk: 4,096 unbatched + %d batched = %d steps bit-exact (DPs=%llu, traps=%llu, ECC Canary 0 fail)\n",
                Fe::name(), M * T, 16 * 256 + M * T,
                (unsigned long long)st.dp_count, (unsigned long long)flagged);
    return 0;
}

} // namespace

int main() {
    std::printf("=== NIST P-256 (secp256r1) CPU C++20 Baseline Verification Suite (%s) ===\n",
                P256_CPU_HAS_BMI2_ADX ? "x86_64 BMI2+ADX" : "portable u128");
    int rc = 0;
    rc |= test_fips186_4_vectors();
    rc |= test_field_1m();
    rc |= test_inv_10k();
    std::printf("[4/4] Testing >=100,000 steps/engine Z/2 Pollard rho walk parity vs fe_p256_cpu.hpp...\n");
    rc |= verify_walk_100k<MontEngine>();
    rc |= verify_walk_100k<SolinasEngine>();

    if (rc == 0) {
        std::printf("\nALL NIST P-256 CPU BASELINE TESTS PASSED (0 errors)!\n");
    } else {
        std::fprintf(stderr, "\nNIST P-256 CPU BASELINE TESTS FAILED (rc=%d)!\n", rc);
    }
    return rc;
}
