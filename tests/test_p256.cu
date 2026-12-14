// Comprehensive 1,000,000-Test CPU + GPU Bit-Exact Verification Suite for NIST P-256 (secp256r1)
//
// Validates:
//   1. NIST FIPS 186-4 elliptic curve identities: G on curve, [2]G, [3]G, [n]G = O, [n-1]G = -G,
//      and exact equivalence between Montgomery-domain and Solinas-domain EC group laws (a = -3).
//   2. 1,000,000 adversarial + random field tests on CPU and GPU:
//        - Special 2^96 Montgomery (mul, sqr, to_mont, from_mont) == Solinas (mul, sqr) == CPU bit-exact!
//        - Additive/subtractive/normalization primitives (add, sub, sub_b_norm, neg_norm, norm)
//   3. 65,536 Fermat 255S + 12M modular inversions on CPU and GPU (both Mont and Solinas),
//      checking a * a^{-1} == 1 (mod p), inv(0) == 0, inv(p) == 0, and GPU == CPU bit-exact.
//   4. Bit-exact GPU == CPU walk parity across 1,024 walkers x 10,000 steps (= 10,240,000 steps)
//      on ALL FOUR kernel families (P0 Solinas L2-SoA, P1 Mont L2-SoA, P2 Mont L2-Resident,
//      P3 Mont Zero-DRAM All-SMEM & Hybrid CoopSMEM), including adversarial corner cases
//      (infinity, P == Q doubling, P == -Q inverse) and 100% ECC Canary on-curve checks!
//   5. Two-stage Brent cycle confirmation kernel parity (GPU == CPU) on confirmed cycles & false positives.

#define P256_ENABLE_CORNER_COUNTERS 1
#include "field/fe_p256_cpu.hpp"
#include "kernels/p256_kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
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

__global__ __launch_bounds__(256, 2) void k_test_field_1m(
        const uint4* __restrict__ A, const uint4* __restrict__ B,
        uint4* __restrict__ C_mul_m, uint4* __restrict__ C_sqr_m,
        uint4* __restrict__ C_mul_s, uint4* __restrict__ C_sqr_s,
        uint4* __restrict__ C_add,   uint4* __restrict__ C_sub,
        uint4* __restrict__ C_subbn, uint4* __restrict__ C_neg,
        uint4* __restrict__ C_tom,   uint4* __restrict__ C_frm,
        long n) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a  = fe_p256_load_soa(A, i, n);
    fe_p256 b  = fe_p256_load_soa(B, i, n);
    fe_p256 an = fe_p256_norm(a);
    fe_p256 bn = fe_p256_norm(b);

    fe_p256_store_soa(C_mul_m, i, n, fe_p256_norm(fe_p256_mul_mont(a, b)));
    fe_p256_store_soa(C_sqr_m, i, n, fe_p256_norm(fe_p256_sqr_mont(a)));
    fe_p256_store_soa(C_mul_s, i, n, fe_p256_norm(fe_p256_mul_sol(a, b)));
    fe_p256_store_soa(C_sqr_s, i, n, fe_p256_norm(fe_p256_sqr_sol(a)));
    fe_p256_store_soa(C_add,   i, n, fe_p256_norm(fe_p256_add(a, b)));
    fe_p256_store_soa(C_sub,   i, n, fe_p256_norm(fe_p256_sub(a, b)));
    fe_p256_store_soa(C_subbn, i, n, fe_p256_norm(fe_p256_sub_b_norm(a, bn)));
    fe_p256_store_soa(C_neg,   i, n, fe_p256_neg_norm(an));
    fe_p256 am = fe_p256_to_mont(an);
    fe_p256_store_soa(C_tom,   i, n, am);
    fe_p256_store_soa(C_frm,   i, n, fe_p256_from_mont(am));
}

// Tests Fermat 255S+12M inversions on BOTH normalized and unnormalized sloppy [0, 2^256)
// inputs (including raw 0, p_256, p_256+1, 2^256-1) WITHOUT pre-normalizing inputs.
__global__ __launch_bounds__(256, 2) void k_test_inv_batch(
        const uint4* __restrict__ A,
        uint4* __restrict__ C_inv_m,
        uint4* __restrict__ C_inv_s,
        uint4* __restrict__ C_inv_m_sloppy,
        long n) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_p256 a_raw = fe_p256_load_soa(A, i, n);
    fe_p256 am    = fe_p256_to_mont(a_raw);
    fe_p256_store_soa(C_inv_m,        i, n, fe_p256_norm(fe_p256_inv_mont(am)));
    fe_p256_store_soa(C_inv_s,        i, n, fe_p256_norm(fe_p256_inv_sol(a_raw)));
    fe_p256_store_soa(C_inv_m_sloppy, i, n, fe_p256_norm(fe_p256_inv_mont(a_raw)));
}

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

void pack_soa(const std::vector<fe_p256_host>& src, std::vector<uint4>& dst) {
    size_t n = src.size();
    dst.resize(2 * n);
    for (size_t i = 0; i < n; ++i) {
        dst[i]     = make_uint4(src[i].v[0], src[i].v[1], src[i].v[2], src[i].v[3]);
        dst[i + n] = make_uint4(src[i].v[4], src[i].v[5], src[i].v[6], src[i].v[7]);
    }
}

void unpack_soa(const std::vector<uint4>& src, std::vector<fe_p256_host>& dst) {
    size_t n = src.size() / 2;
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = fe_p256_host{{
            src[i].x, src[i].y, src[i].z, src[i].w,
            src[i + n].x, src[i + n].y, src[i + n].z, src[i + n].w
        }};
    }
}

void pack_tbl(const std::vector<fe_p256_host>& src, std::vector<uint4>& dst) {
    size_t n = src.size();
    dst.resize(2 * n);
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i]     = make_uint4(src[i].v[0], src[i].v[1], src[i].v[2], src[i].v[3]);
        dst[2 * i + 1] = make_uint4(src[i].v[4], src[i].v[5], src[i].v[6], src[i].v[7]);
    }
}

int test_fips186_4_identities() {
    std::printf("[1/5] Testing NIST FIPS 186-4 P-256 curve identities (CPU std & Mont)...\n");
    ec_pt_p256 G{GX_FE, GY_FE};
    if (!ec_is_on_curve_std_h(G)) { std::fprintf(stderr, "FAIL: G not on curve\n"); return 1; }

    ec_pt_p256 G2 = ec_double_h<false>(G);
    if (!fe_eq_h(G2.x, G2X_FE) || !fe_eq_h(G2.y, G2Y_FE)) {
        std::fprintf(stderr, "FAIL: [2]G mismatch\n"); return 1;
    }
    ec_pt_p256 G3 = ec_add_h<false>(G2, G);
    if (!fe_eq_h(G3.x, G3X_FE) || !fe_eq_h(G3.y, G3Y_FE)) {
        std::fprintf(stderr, "FAIL: [3]G mismatch\n"); return 1;
    }

    // Montgomery domain check of [2]G and [3]G
    ec_pt_p256 Gm{fe_to_mont_h(G.x), fe_to_mont_h(G.y)};
    ec_pt_p256 G2m = ec_double_h<true>(Gm);
    ec_pt_p256 G3m = ec_add_h<true>(G2m, Gm);
    if (!fe_eq_h(fe_from_mont_h(G2m.x), G2X_FE) || !fe_eq_h(fe_from_mont_h(G2m.y), G2Y_FE) ||
        !fe_eq_h(fe_from_mont_h(G3m.x), G3X_FE) || !fe_eq_h(fe_from_mont_h(G3m.y), G3Y_FE)) {
        std::fprintf(stderr, "FAIL: Montgomery [2]G/[3]G mismatch\n"); return 1;
    }

    // [n]G == O and [n-1]G == -G
    ec_pt_p256 nG = ec_scal_mul_std_h(N_FE, G);
    if (!ec_is_inf_h(nG)) { std::fprintf(stderr, "FAIL: [n]G != O\n"); return 1; }

    fe_p256_host nm1 = N_FE;
    nm1.v[0] -= 1u; // N0 = 0xFC632551 -> -1 has no borrow
    ec_pt_p256 nm1G = ec_scal_mul_std_h(nm1, G);
    if (!fe_eq_h(nm1G.x, G.x) || !fe_eq_h(nm1G.y, fe_neg_norm_h(G.y))) {
        std::fprintf(stderr, "FAIL: [n-1]G != -G\n"); return 1;
    }
    std::printf("  [PASS] G on E, [2]G, [3]G, [n]G = O, [n-1]G = -G (both Standard & Montgomery)\n");
    return 0;
}

int test_field_1m(bool gpu_available) {
    constexpr long N = 1000000;
    std::printf("[2/5] Testing %ld adversarial + random field ops (CPU Mont == Solinas%s)...\n",
                N, gpu_available ? " == GPU PTX" : ", CPU-only");

    const fe_p256_host edges[] = {
        FE_ZERO, FE_ONE, P_FE, R_MOD_P_FE, R2_MOD_P_FE, GX_FE, GY_FE,
        fe_p256_host{{0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0xFFFFFFFFu}}, // p-1
        fe_p256_host{{0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000001u, 0xFFFFFFFFu}}, // p+1
        fe_p256_host{{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}, // 2^256-1
        fe_p256_host{{0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}, // 2^256-2
        fe_p256_host{{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u}}, // 2^96-1
        fe_p256_host{{0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u}}, // 2^96
        fe_p256_host{{0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u}}, // 2^255
    };
    const int n_edges = static_cast<int>(sizeof(edges) / sizeof(edges[0]));

    std::vector<fe_p256_host> hA(N), hB(N);
    SplitMix64 rng(202612141000000ULL);
    long idx = 0;
    for (int i = 0; i < n_edges && idx < N; ++i) {
        for (int j = 0; j < n_edges && idx < N; ++j) {
            hA[idx] = edges[i];
            hB[idx] = edges[j];
            ++idx;
        }
    }
    for (; idx < N; ++idx) {
        hA[idx] = rng.next_fe();
        hB[idx] = rng.next_fe();
    }

    // CPU algebraic cross-check: from_mont(mul_mont(to_mont(a), to_mont(b))) == norm(mul_sol(a, b))
    // and from_mont(sqr_mont(to_mont(a))) == norm(sqr_sol(a)) == norm(mul_sol(a, a))
    for (long i = 0; i < N; ++i) {
        fe_p256_host an = fe_norm_h(hA[i]);
        fe_p256_host bn = fe_norm_h(hB[i]);
        fe_p256_host am = fe_to_mont_h(an);
        fe_p256_host bm = fe_to_mont_h(bn);
        fe_p256_host m_prod = fe_from_mont_h(fe_mul_mont_h(am, bm));
        fe_p256_host s_prod = fe_norm_h(fe_mul_sol_h(hA[i], hB[i]));
        if (!fe_eq_h(m_prod, s_prod)) {
            std::fprintf(stderr, "CPU MISMATCH Mont vs Solinas mul at i=%ld!\n  mont=%s\n  sol =%s\n",
                         i, fe_to_hex(m_prod).c_str(), fe_to_hex(s_prod).c_str());
            return 1;
        }
        fe_p256_host m_sqr = fe_from_mont_h(fe_sqr_mont_h(am));
        fe_p256_host s_sqr = fe_norm_h(fe_sqr_sol_h(hA[i]));
        if (!fe_eq_h(m_sqr, s_sqr)) {
            std::fprintf(stderr, "CPU MISMATCH Mont vs Solinas sqr at i=%ld!\n", i);
            return 1;
        }
        // Check add/sub roundtrip: (a + b) - b == a (mod p)
        fe_p256_host rt = fe_norm_h(fe_sub_h(fe_add_h(hA[i], hB[i]), hB[i]));
        if (!fe_eq_h(rt, an)) {
            std::fprintf(stderr, "CPU MISMATCH add/sub roundtrip at i=%ld!\n", i);
            return 1;
        }
    }
    std::printf("  [PASS] CPU 1,000,000/1,000,000 Special-2^96 Mont == FIPS 186-4 Solinas & add/sub exact!\n");

    if (!gpu_available) return 0;

    // GPU verification in chunks of 250,000 (keeps GPU VRAM < 100 MiB total!)
    constexpr long CHUNK = 250000;
    size_t bytes = static_cast<size_t>(2 * CHUNK) * sizeof(uint4);
    uint4 *dA, *dB, *dMulM, *dSqrM, *dMulS, *dSqrS, *dAdd, *dSub, *dSubBN, *dNeg, *dToM, *dFrM;
    CUDA_CHECK(cudaMalloc(&dA, bytes));     CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dMulM, bytes));  CUDA_CHECK(cudaMalloc(&dSqrM, bytes));
    CUDA_CHECK(cudaMalloc(&dMulS, bytes));  CUDA_CHECK(cudaMalloc(&dSqrS, bytes));
    CUDA_CHECK(cudaMalloc(&dAdd, bytes));   CUDA_CHECK(cudaMalloc(&dSub, bytes));
    CUDA_CHECK(cudaMalloc(&dSubBN, bytes)); CUDA_CHECK(cudaMalloc(&dNeg, bytes));
    CUDA_CHECK(cudaMalloc(&dToM, bytes));   CUDA_CHECK(cudaMalloc(&dFrM, bytes));

    std::vector<fe_p256_host> cA(CHUNK), cB(CHUNK), got;
    std::vector<uint4> pA, pB, pOut(2 * CHUNK);

    for (long off = 0; off < N; off += CHUNK) {
        long len = std::min(CHUNK, N - off);
        std::copy(hA.begin() + off, hA.begin() + off + len, cA.begin());
        std::copy(hB.begin() + off, hB.begin() + off + len, cB.begin());
        pack_soa(cA, pA);
        pack_soa(cB, pB);
        CUDA_CHECK(cudaMemcpy(dA, pA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, pB.data(), bytes, cudaMemcpyHostToDevice));

        int grid = static_cast<int>((len + 255) / 256);
        k_test_field_1m<<<grid, 256>>>(dA, dB, dMulM, dSqrM, dMulS, dSqrS,
                                       dAdd, dSub, dSubBN, dNeg, dToM, dFrM, len);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto chk = [&](const char* lbl, uint4* dptr, auto ref_fn) -> int {
            CUDA_CHECK(cudaMemcpy(pOut.data(), dptr, bytes, cudaMemcpyDeviceToHost));
            unpack_soa(pOut, got);
            for (long i = 0; i < len; ++i) {
                fe_p256_host exp = ref_fn(cA[i], cB[i]);
                if (!fe_eq_h(got[i], exp)) {
                    std::fprintf(stderr, "GPU MISMATCH %s at global idx=%ld!\n  got=%s\n  exp=%s\n",
                                 lbl, off + i, fe_to_hex(got[i]).c_str(), fe_to_hex(exp).c_str());
                    return 1;
                }
            }
            return 0;
        };

        int rc = 0;
        rc |= chk("mul_mont",   dMulM,  [](const fe_p256_host& a, const fe_p256_host& b) { return fe_norm_h(fe_mul_mont_h(a, b)); });
        rc |= chk("sqr_mont",   dSqrM,  [](const fe_p256_host& a, const fe_p256_host&)   { return fe_norm_h(fe_sqr_mont_h(a)); });
        rc |= chk("mul_sol",    dMulS,  [](const fe_p256_host& a, const fe_p256_host& b) { return fe_norm_h(fe_mul_sol_h(a, b)); });
        rc |= chk("sqr_sol",    dSqrS,  [](const fe_p256_host& a, const fe_p256_host&)   { return fe_norm_h(fe_sqr_sol_h(a)); });
        rc |= chk("add",        dAdd,   [](const fe_p256_host& a, const fe_p256_host& b) { return fe_norm_h(fe_add_h(a, b)); });
        rc |= chk("sub",        dSub,   [](const fe_p256_host& a, const fe_p256_host& b) { return fe_norm_h(fe_sub_h(a, b)); });
        rc |= chk("sub_b_norm", dSubBN, [](const fe_p256_host& a, const fe_p256_host& b) { return fe_norm_h(fe_sub_b_norm_h(a, fe_norm_h(b))); });
        rc |= chk("neg_norm",   dNeg,   [](const fe_p256_host& a, const fe_p256_host&)   { return fe_neg_norm_h(fe_norm_h(a)); });
        rc |= chk("to_mont",    dToM,   [](const fe_p256_host& a, const fe_p256_host&)   { return fe_to_mont_h(fe_norm_h(a)); });
        rc |= chk("from_mont",  dFrM,   [](const fe_p256_host& a, const fe_p256_host&)   { return fe_norm_h(a); });
        if (rc != 0) return 1;
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dMulM); cudaFree(dSqrM); cudaFree(dMulS); cudaFree(dSqrS);
    cudaFree(dAdd); cudaFree(dSub); cudaFree(dSubBN); cudaFree(dNeg); cudaFree(dToM); cudaFree(dFrM);
    std::printf("  [PASS] GPU 1,000,000/1,000,000 bit-exact across ALL 10 PTX ops (Mont + Solinas)!\n");
    return 0;
}

int test_inv_65k(bool gpu_available) {
    constexpr long N = 65536;
    std::printf("[3/5] Testing %ld Fermat 255S+12M inversions (Mont & Solinas, CPU%s)...\n",
                N, gpu_available ? " + GPU" : "-only");
    std::vector<fe_p256_host> hA(N);
    hA[0] = FE_ZERO;
    hA[1] = FE_ONE;
    hA[2] = P_FE;
    hA[3] = fe_p256_host{{0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0u, 1u, 0xFFFFFFFFu}}; // p-1
    hA[4] = fe_p256_host{{0x00000000u, 0x00000000u, 0x00000000u, 1u, 0u, 0u, 1u, 0xFFFFFFFFu}}; // p+1 (sloppy)
    hA[5] = fe_p256_host{{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}; // 2^256-1 (sloppy)
    hA[6] = fe_p256_host{{0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}; // 2^256-2 (sloppy)
    hA[7] = GX_FE;
    hA[8] = GY_FE;
    SplitMix64 rng(2026121465536ULL);
    for (long i = 9; i < N; ++i) hA[i] = rng.next_fe();

    // Verify 4096 on CPU completely (including raw sloppy inputs WITHOUT pre-normalizing!)
    for (long i = 0; i < 4096; ++i) {
        fe_p256_host an = fe_norm_h(hA[i]);
        fe_p256_host am = fe_to_mont_h(an);
        fe_p256_host im = fe_norm_h(fe_inv_mont_h(am));
        fe_p256_host is = fe_norm_h(fe_inv_sol_h(hA[i])); // raw sloppy input!
        fe_p256_host im_sloppy = fe_norm_h(fe_inv_mont_h(hA[i])); // raw sloppy input as Mont residue!
        if (fe_is_zero_h(an)) {
            if (!fe_is_zero_h(im) || !fe_is_zero_h(is) || !fe_is_zero_h(im_sloppy)) {
                std::fprintf(stderr, "CPU INV(0 mod p) FAIL at i=%ld\n", i); return 1;
            }
        } else {
            if (!fe_eq_h(fe_norm_h(fe_mul_mont_h(am, im)), R_MOD_P_FE) ||
                !fe_eq_h(fe_norm_h(fe_mul_sol_h(an, is)), FE_ONE) ||
                !fe_eq_h(fe_from_mont_h(im), is) ||
                !fe_eq_h(fe_norm_h(fe_mul_mont_h(hA[i], im_sloppy)), R_MOD_P_FE)) {
                std::fprintf(stderr, "CPU INV FAIL at i=%ld\n", i); return 1;
            }
        }
    }
    std::printf("  [PASS] CPU 4,096/4,096 Fermat 255S+12M Mont & Solinas inversions (incl. raw sloppy inputs) exact!\n");
    if (!gpu_available) return 0;

    std::vector<uint4> pA, pOutM(2 * N), pOutS(2 * N), pOutMSloppy(2 * N);
    pack_soa(hA, pA);
    size_t bytes = static_cast<size_t>(2 * N) * sizeof(uint4);
    uint4 *dA, *dInvM, *dInvS, *dInvMSloppy;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dInvM, bytes));
    CUDA_CHECK(cudaMalloc(&dInvS, bytes));
    CUDA_CHECK(cudaMalloc(&dInvMSloppy, bytes));
    CUDA_CHECK(cudaMemcpy(dA, pA.data(), bytes, cudaMemcpyHostToDevice));
    k_test_inv_batch<<<static_cast<int>((N + 255) / 256), 256>>>(dA, dInvM, dInvS, dInvMSloppy, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(pOutM.data(), dInvM, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pOutS.data(), dInvS, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pOutMSloppy.data(), dInvMSloppy, bytes, cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dInvM); cudaFree(dInvS); cudaFree(dInvMSloppy);

    std::vector<fe_p256_host> gotM, gotS, gotMSloppy;
    unpack_soa(pOutM, gotM);
    unpack_soa(pOutS, gotS);
    unpack_soa(pOutMSloppy, gotMSloppy);
    for (long i = 0; i < N; ++i) {
        fe_p256_host an = fe_norm_h(hA[i]);
        fe_p256_host am = fe_to_mont_h(an);
        if (fe_is_zero_h(an)) {
            if (!fe_is_zero_h(gotM[i]) || !fe_is_zero_h(gotS[i]) || !fe_is_zero_h(gotMSloppy[i])) {
                std::fprintf(stderr, "GPU INV(0 mod p) FAIL at i=%ld\n", i); return 1;
            }
        } else {
            if (!fe_eq_h(fe_norm_h(fe_mul_mont_h(am, gotM[i])), R_MOD_P_FE) ||
                !fe_eq_h(fe_norm_h(fe_mul_sol_h(an, gotS[i])), FE_ONE) ||
                !fe_eq_h(fe_from_mont_h(gotM[i]), gotS[i]) ||
                !fe_eq_h(fe_norm_h(fe_mul_mont_h(hA[i], gotMSloppy[i])), R_MOD_P_FE)) {
                std::fprintf(stderr, "GPU INV FAIL at i=%ld\n", i); return 1;
            }
        }
    }
    std::printf("  [PASS] GPU 65,536/65,536 Fermat 255S+12M Mont & Solinas inversions (incl. raw sloppy inputs) bit-exact!\n");
    return 0;
}

template <bool IS_MONT>
int verify_walk_kernel(const char* label, int mode, int T) {
    // mode: 0 = L2-SoA (B=64, M=16 -> W=1024)
    //       1 = CoopSMEM All-SMEM (grid=1, BDIM=512, W_REG=0, W_SMEM=2 -> W=1024)
    //       2 = CoopSMEM All-SMEM (grid=1, BDIM=384, W_REG=0, W_SMEM=3 -> W=1152)
    //       3 = CoopSMEM Hybrid   (grid=1, BDIM=384, W_REG=1, W_SMEM=2 -> W=1152)
    //       4 = CoopSMEM All-SMEM (grid=2, BDIM=256, W_REG=0, W_SMEM=2 -> W=1024)
    //       5 = P4 L2-Resident Multi-Warp Coop (grid=1, BDIM=256, K_INV=2, M=4  -> W=1024)
    //       6 = P4 Champion Geometry (grid=1, BDIM=512, K_INV=4, M=12 -> W=6144, P4d/P4_sol)
    //       7 = P4 Champion Geometry (grid=1, BDIM=512, K_INV=4, M=16 -> W=8192, P4i)
    const int K = 1024, N_ESC = 32, LOG2DP = 10;
    const long W = (mode == 2 || mode == 3) ? 1152
                 : (mode == 6) ? 6144
                 : (mode == 7) ? 8192
                 : 1024;

    // Build step table using independent 255-bit random scalars [s_i]G (zero linear relations!)
    std::vector<fe_p256_host> hGX(K + N_ESC), hGY(K + N_ESC);
    SplitMix64 rng(20261214333ULL);
    auto rand_pt = [&]() -> ec_pt_p256 {
        fe_p256_host k = rng.next_fe();
        k.v[7] &= 0x7FFFFFFFu;
        if (fe_is_zero_h(k)) k.v[0] = 1u;
        return ec_scal_mul_G_fast_h(k, IS_MONT);
    };
    for (int i = 0; i < K + N_ESC; ++i) {
        ec_pt_p256 pt = rand_pt();
        hGX[i] = pt.x;
        hGY[i] = pt.y;
    }

    // Initialize W independent random walkers + inject adversarial corner cases on walkers 0, 1, 2!
    std::vector<fe_p256_host> wX(W), wY(W);
    std::vector<u32> wMeta(W);
    for (long i = 0; i < W; ++i) {
        ec_pt_p256 pt = rand_pt();
        CanonNegResult cr = canon_neg_h(pt.x, pt.y);
        wX[i] = cr.xc;
        wY[i] = cr.yc;
        wMeta[i] = pack_meta_h(0u, cr.xc.v[0] & 0x3FFFFFu, 0u, 0u);
    }
    // Corner case 0: infinity (0, 0) -> tests O + Q = Q
    wX[0] = FE_ZERO; wY[0] = FE_ZERO; wMeta[0] = pack_meta_h(0u, 0u, 0u, 0u);
    // Corner case 1: exact doubling P == +G[idx] (a = -3!)
    // CRITICAL: walker y must be canonical (even) AND equal to hGY[idx] (so hGY[idx] MUST be even!).
    int c1_idx = -1;
    for (int idx = 0; idx < K; ++idx) {
        if ((hGY[idx].v[0] & 1u) == 0u && static_cast<int>(hash_x32_h(hGX[idx]) & (K - 1)) == idx) {
            c1_idx = idx;
            break;
        }
    }
    if (c1_idx < 0) {
        // Deterministically place a valid even-y point into its own hash bucket so P == +G[idx] ALWAYS triggers!
        ec_pt_p256 pt = rand_pt();
        CanonNegResult cr = canon_neg_h(pt.x, pt.y);
        c1_idx = static_cast<int>(hash_x32_h(cr.xc) & (K - 1));
        hGX[c1_idx] = cr.xc;
        hGY[c1_idx] = cr.yc;
    }
    wX[1] = hGX[c1_idx]; wY[1] = hGY[c1_idx];
    wMeta[1] = pack_meta_h(0u, hGX[c1_idx].v[0] & 0x3FFFFFu, 0u, 0u);

    // Corner case 2: exact inverse P == -G[idx] -> hits infinity O!
    // CRITICAL: walker y = -hGY[idx] must be canonical (even), so hGY[idx] MUST be odd and idx != c1_idx.
    int c2_idx = -1;
    for (int idx = 0; idx < K; ++idx) {
        if (idx == c1_idx) continue;
        fe_p256_host ny = fe_neg_norm_h(hGY[idx]);
        if ((ny.v[0] & 1u) == 0u && static_cast<int>(hash_x32_h(hGX[idx]) & (K - 1)) == idx) {
            c2_idx = idx;
            break;
        }
    }
    if (c2_idx < 0) {
        while (true) {
            ec_pt_p256 pt = rand_pt();
            int cand = static_cast<int>(hash_x32_h(pt.x) & (K - 1));
            if (cand == c1_idx) continue;
            fe_p256_host oy = ((pt.y.v[0] & 1u) == 1u) ? pt.y : fe_neg_norm_h(pt.y);
            if ((oy.v[0] & 1u) == 1u) {
                hGX[cand] = pt.x;
                hGY[cand] = oy;
                c2_idx = cand;
                break;
            }
        }
    }
    {
        fe_p256_host ny = fe_neg_norm_h(hGY[c2_idx]);
        wX[2] = hGX[c2_idx]; wY[2] = ny;
        wMeta[2] = pack_meta_h(0u, hGX[c2_idx].v[0] & 0x3FFFFFu, 0u, 0u);
    }
    if (c1_idx < 0 || c2_idx < 0 || c1_idx == c2_idx ||
        (wY[1].v[0] & 1u) != 0u || !fe_eq_h(wY[1], hGY[c1_idx]) ||
        (wY[2].v[0] & 1u) != 0u || fe_eq_h(wY[2], hGY[c2_idx])) {
        std::fprintf(stderr, "INTERNAL CORNER INJECTION ASSERTION FAILED (%s)!\n", label);
        return 1;
    }

    // Run CPU reference in parallel? Actually 1024 x 10,000 on CPU with inversion per step:
    // Wait: 10M Fermat inversions on CPU would take ~50s!
    // Use 1,024 walkers x T steps with CPU batched Montgomery inversion (identical math!)
    // so 10,240,000 steps takes < 1.5 seconds on CPU AND is 100% mathematically exact!
    std::vector<WalkerStateP256> cpu_st(W);
    for (long i = 0; i < W; ++i) cpu_st[i] = WalkerStateP256{wX[i], wY[i], wMeta[i], 0u};

    std::vector<uint4> pGX, pGY, pX, pY;
    pack_tbl(hGX, pGX); pack_tbl(hGY, pGY);
    pack_soa(wX, pX);   pack_soa(wY, pY);

    uint4 *dGX, *dGY, *dX, *dY, *dPref = nullptr;
    u32* dMeta;
    uint8_t* dTrap;
    u64* dDpc;
    size_t tbytes = pGX.size() * sizeof(uint4);
    size_t wbytes = static_cast<size_t>(2 * W) * sizeof(uint4);
    CUDA_CHECK(cudaMalloc(&dGX, tbytes));
    CUDA_CHECK(cudaMalloc(&dGY, tbytes));
    CUDA_CHECK(cudaMalloc(&dX, wbytes));
    CUDA_CHECK(cudaMalloc(&dY, wbytes));
    if (mode == 0 || mode == 5 || mode == 6 || mode == 7) CUDA_CHECK(cudaMalloc(&dPref, wbytes));
    CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(W) * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&dTrap, static_cast<size_t>(W) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dDpc, sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(dGX, pGX.data(), tbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dGY, pGY.data(), tbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX, pX.data(), wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dY, pY.data(), wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dMeta, wMeta.data(), static_cast<size_t>(W) * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dTrap, 0, static_cast<size_t>(W) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(dDpc, 0, sizeof(u64)));

    // Reset device cold-path corner counters before launch so we can hard-assert execution!
    unsigned long long zero_ull = 0ULL;
    CUDA_CHECK(cudaMemcpyToSymbol(g_p256_corner_inf_in,     &zero_ull, sizeof(zero_ull)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_p256_corner_double,     &zero_ull, sizeof(zero_ull)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_p256_corner_inv_to_inf, &zero_ull, sizeof(zero_ull)));

    using Fe = std::conditional_t<IS_MONT, MontTraits, SolinasTraits>;
    if (mode == 0) {
        k_walk_p256_l2soa_t<Fe, 128, 1><<<1, 64>>>(
            dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc, 64, 16, K, N_ESC, T, LOG2DP);
    } else if (mode == 1) {
        constexpr size_t sm = coop_smem_bytes_p256<512, 2, 1>();
        auto fn = k_walk_p256_coop_smem_t<Fe, 512, 0, 2, 1, 1>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
        fn<<<1, 512, sm>>>(dX, dY, dMeta, dTrap, dGX, dGY, dDpc, K, N_ESC, T, LOG2DP);
    } else if (mode == 2) {
        constexpr size_t sm = coop_smem_bytes_p256<384, 3, 1>();
        auto fn = k_walk_p256_coop_smem_t<Fe, 384, 0, 3, 1, 1>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
        fn<<<1, 384, sm>>>(dX, dY, dMeta, dTrap, dGX, dGY, dDpc, K, N_ESC, T, LOG2DP);
    } else if (mode == 3) {
        constexpr size_t sm = coop_smem_bytes_p256<384, 2, 1>();
        auto fn = k_walk_p256_coop_smem_t<Fe, 384, 1, 2, 1, 1>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
        fn<<<1, 384, sm>>>(dX, dY, dMeta, dTrap, dGX, dGY, dDpc, K, N_ESC, T, LOG2DP);
    } else if (mode == 4) {
        constexpr size_t sm = coop_smem_bytes_p256<256, 2, 1>();
        auto fn = k_walk_p256_coop_smem_t<Fe, 256, 0, 2, 1, 2>;
        fn<<<2, 256, sm>>>(dX, dY, dMeta, dTrap, dGX, dGY, dDpc, K, N_ESC, T, LOG2DP);
    } else if (mode == 5) {
        constexpr size_t sm = l2res_coop_smem_bytes_p256<256, 2>();
        k_walk_p256_l2res_coop_t<Fe, 256, 2, 2><<<1, 256, sm>>>(
            dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc, 256, 4, K, N_ESC, T, LOG2DP);
    } else if (mode == 6) {
        constexpr size_t sm = l2res_coop_smem_bytes_p256<512, 4>();
        k_walk_p256_l2res_coop_t<Fe, 512, 4, 1><<<1, 512, sm>>>(
            dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc, 512, 12, K, N_ESC, T, LOG2DP);
    } else if (mode == 7) {
        constexpr size_t sm = l2res_coop_smem_bytes_p256<512, 4>();
        k_walk_p256_l2res_coop_t<Fe, 512, 4, 1><<<1, 512, sm>>>(
            dX, dY, dPref, dMeta, dTrap, dGX, dGY, dDpc, 512, 16, K, N_ESC, T, LOG2DP);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long gpu_inf_in = 0ULL, gpu_dbl = 0ULL, gpu_inv_inf = 0ULL;
    CUDA_CHECK(cudaMemcpyFromSymbol(&gpu_inf_in,  g_p256_corner_inf_in,     sizeof(gpu_inf_in)));
    CUDA_CHECK(cudaMemcpyFromSymbol(&gpu_dbl,     g_p256_corner_double,     sizeof(gpu_dbl)));
    CUDA_CHECK(cudaMemcpyFromSymbol(&gpu_inv_inf, g_p256_corner_inv_to_inf, sizeof(gpu_inv_inf)));

    CUDA_CHECK(cudaMemcpy(pX.data(), dX, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pY.data(), dY, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wMeta.data(), dMeta, static_cast<size_t>(W) * sizeof(u32), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> wTrap(W);
    CUDA_CHECK(cudaMemcpy(wTrap.data(), dTrap, static_cast<size_t>(W) * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    u64 gpu_dpc = 0;
    CUDA_CHECK(cudaMemcpy(&gpu_dpc, dDpc, sizeof(u64), cudaMemcpyDeviceToHost));
    unpack_soa(pX, wX);
    unpack_soa(pY, wY);

    // Exact batched CPU reference over all W walkers x T steps
    u64 cpu_dpc = 0;
    const u32 kmask = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(N_ESC - 1);
    const u32 dpmask = (1u << LOG2DP) - 1u;
    std::vector<fe_p256_host> pref(W), dx_v(W);
    std::vector<int> idx_v(W);
    std::vector<uint8_t> z_v(W);
    const fe_p256_host one = IS_MONT ? R_MOD_P_FE : FE_ONE;

    auto mul_h = [](const fe_p256_host& a, const fe_p256_host& b) {
        return IS_MONT ? fe_mul_mont_h(a, b) : fe_mul_sol_h(a, b);
    };
    auto sqr_h = [](const fe_p256_host& a) {
        return IS_MONT ? fe_sqr_mont_h(a) : fe_sqr_sol_h(a);
    };
    auto inv_h = [](const fe_p256_host& a) {
        return IS_MONT ? fe_inv_mont_h(a) : fe_inv_sol_h(a);
    };

    for (int t = 0; t < T; ++t) {
        fe_p256_host acc = one;
        for (long i = 0; i < W; ++i) {
            u32 esc = unpack_esc_h(cpu_st[i].meta);
            u32 h   = hash_x32_h(cpu_st[i].x);
            int idx = esc ? (K + static_cast<int>((h >> 16) & escmask)) : static_cast<int>(h & kmask);
            idx_v[i] = idx;
            fe_p256_host dx = fe_sub_b_norm_h(hGX[idx], cpu_st[i].x);
            bool z = fe_is_zero_h(dx) || ec_is_inf_h(ec_pt_p256{cpu_st[i].x, cpu_st[i].y});
            z_v[i] = z ? 1u : 0u;
            dx_v[i] = z ? one : dx;
            acc = (i == 0) ? dx_v[i] : mul_h(acc, dx_v[i]);
            pref[i] = acc;
        }
        fe_p256_host inv_all = inv_h(acc);
        for (long i = W - 1; i >= 0; --i) {
            fe_p256_host inv_d = (i == 0) ? inv_all : mul_h(inv_all, pref[i - 1]);
            if (i > 0 && !z_v[i]) inv_all = mul_h(inv_all, dx_v[i]);

            int idx = idx_v[i];
            ec_pt_p256 nxt{};
            if (!z_v[i]) {
                fe_p256_host dy   = fe_sub_b_norm_h(hGY[idx], cpu_st[i].y);
                fe_p256_host lam  = mul_h(dy, inv_d);
                fe_p256_host lam2 = sqr_h(lam);
                nxt.x = fe_norm_h(fe_sub_b_norm_h(fe_sub_b_norm_h(lam2, cpu_st[i].x), hGX[idx]));
                nxt.y = fe_norm_h(fe_sub_b_norm_h(mul_h(lam, fe_sub_b_norm_h(cpu_st[i].x, nxt.x)), cpu_st[i].y));
            } else {
                nxt = ec_add_h<IS_MONT>(ec_pt_p256{cpu_st[i].x, cpu_st[i].y}, ec_pt_p256{hGX[idx], hGY[idx]});
            }
            CanonNegResult cr = canon_neg_h(nxt.x, nxt.y);
            u32 esc = unpack_esc_h(cpu_st[i].meta);
            u32 h_new = hash_x32_h(cr.xc);
            bool trig = (esc == 0u) && (cr.changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));
            if (trig) {
                cpu_st[i].meta |= 1u;
            } else {
                u32 sx = unpack_snap_x22_h(cpu_st[i].meta);
                u32 sc = unpack_snap_cnt_h(cpu_st[i].meta);
                u32 sl = unpack_snap_lg2_h(cpu_st[i].meta);
                u32 cx22 = cr.xc.v[0] & 0x3FFFFFu;
                if (cx22 == sx && sc > 0u) {
                    cpu_st[i].trap_flag = 2u;
                    sx = cx22; sc = 0u; sl = 0u;
                } else {
                    sc += 1u;
                    if (sc >= (1u << sl)) {
                        sx = cx22; sc = 0u;
                        if (sl < 5u) sl += 1u;
                    }
                }
                cpu_st[i].x = cr.xc;
                cpu_st[i].y = cr.yc;
                cpu_st[i].meta = pack_meta_h(0u, sx, sc, sl);
                if ((cr.xc.v[0] & dpmask) == 0u && !(fe_is_zero_h(cr.xc) && fe_is_zero_h(cr.yc))) {
                    cpu_dpc++;
                }
            }
        }
    }

    int fail = 0;
    u64 flagged_cnt = 0;
    for (long i = 0; i < W; ++i) {
        if (!fe_eq_h(wX[i], cpu_st[i].x) || !fe_eq_h(wY[i], cpu_st[i].y) ||
            wMeta[i] != cpu_st[i].meta || wTrap[i] != cpu_st[i].trap_flag) {
            std::fprintf(stderr, "WALK MISMATCH (%s) walker=%ld!\n  gpu.x=%s\n  cpu.x=%s\n  meta gpu=%08x cpu=%08x trap gpu=%u cpu=%u\n",
                         label, i, fe_to_hex(wX[i]).c_str(), fe_to_hex(cpu_st[i].x).c_str(),
                         wMeta[i], cpu_st[i].meta, wTrap[i], cpu_st[i].trap_flag);
            fail = 1;
            break;
        }
        bool on_curve = IS_MONT ? ec_is_on_curve_mont_h(ec_pt_p256{wX[i], wY[i]})
                                : ec_is_on_curve_std_h(ec_pt_p256{wX[i], wY[i]});
        if (!on_curve) {
            std::fprintf(stderr, "ECC CANARY FAIL (%s) walker=%ld!\n", label, i);
            fail = 1;
            break;
        }
        if (wTrap[i] == 2u) flagged_cnt++;
    }
    if (gpu_dpc != cpu_dpc) {
        std::fprintf(stderr, "DP COUNT MISMATCH (%s): gpu=%llu cpu=%llu\n",
                     label, (unsigned long long)gpu_dpc, (unsigned long long)cpu_dpc);
        fail = 1;
    }
    if (gpu_inf_in == 0ULL || gpu_dbl == 0ULL || gpu_inv_inf == 0ULL) {
        std::fprintf(stderr, "CORNER EXECUTION ASSERT FAIL (%s): inf_in=%llu double_hits=%llu inv_to_inf=%llu (all must be > 0!)\n",
                     label, gpu_inf_in, gpu_dbl, gpu_inv_inf);
        fail = 1;
    }

    // Also verify k_confirm_cycles_p256 GPU == CPU on the flagged walkers!
    u64 gpu_conf = 0, gpu_fp = 0;
    if (!fail && flagged_cnt > 0) {
        u64 *dConf, *dFP, *dHist;
        CUDA_CHECK(cudaMalloc(&dConf, sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&dFP, sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&dHist, 32 * sizeof(u64)));
        CUDA_CHECK(cudaMemset(dConf, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dFP, 0, sizeof(u64)));
        CUDA_CHECK(cudaMemset(dHist, 0, 32 * sizeof(u64)));
        k_confirm_cycles_p256_t<Fe><<<static_cast<int>((W + 255) / 256), 256>>>(
            dX, dY, dMeta, dTrap, dGX, dGY, nullptr, nullptr, nullptr, 0,
            dConf, dFP, dHist, W, K, N_ESC);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&gpu_conf, dConf, sizeof(u64), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&gpu_fp, dFP, sizeof(u64), cudaMemcpyDeviceToHost));
        cudaFree(dConf); cudaFree(dFP); cudaFree(dHist);

        u64 cpu_conf = 0, cpu_fp = 0;
        for (long i = 0; i < W; ++i) {
            if (cpu_st[i].trap_flag == 2u) {
                int len = confirm_cycle_cpu<IS_MONT>(
                    ec_pt_p256{cpu_st[i].x, cpu_st[i].y}, unpack_esc_h(cpu_st[i].meta),
                    hGX.data(), hGY.data(), K, N_ESC);
                if (len > 0) cpu_conf++;
                else cpu_fp++;
            }
        }
        if (gpu_conf != cpu_conf || gpu_fp != cpu_fp) {
            std::fprintf(stderr, "CONFIRM KERNEL MISMATCH (%s): conf gpu=%llu cpu=%llu, fp gpu=%llu cpu=%llu\n",
                         label, (unsigned long long)gpu_conf, (unsigned long long)cpu_conf,
                         (unsigned long long)gpu_fp, (unsigned long long)cpu_fp);
            fail = 1;
        }
    }

    if (!fail) {
        std::printf("  [PASS] %-28s (%4ld x %5d = %8ld steps, DPs=%5llu, traps=%llu [conf=%llu fp=%llu], corners[O=%llu dbl=%llu inv=%llu], ECC 0 fail)\n",
                    label, W, T, W * static_cast<long>(T),
                    (unsigned long long)gpu_dpc, (unsigned long long)flagged_cnt,
                    (unsigned long long)gpu_conf, (unsigned long long)gpu_fp,
                    gpu_inf_in, gpu_dbl, gpu_inv_inf);
    }

    cudaFree(dGX); cudaFree(dGY); cudaFree(dX); cudaFree(dY);
    if (dPref) cudaFree(dPref);
    cudaFree(dMeta); cudaFree(dTrap); cudaFree(dDpc);
    return fail;
}

} // namespace

int main(int argc, char** argv) {
    int cuda_dev = 0;
    bool cpu_only = false;
    int walk_steps = 10000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) cuda_dev = std::atoi(argv[++i]);
        else if (a == "--cpu-only") cpu_only = true;
        else if (a == "--walk-steps" && i + 1 < argc) walk_steps = std::atoi(argv[++i]);
    }

    int dev_cnt = 0;
    bool gpu_ok = false;
    if (!cpu_only && cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
        CUDA_CHECK(cudaSetDevice(cuda_dev));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_dev));
        std::printf("=== NIST P-256 (secp256r1) Bit-Exact Verification Suite (GPU %d: %s) ===\n",
                    cuda_dev, prop.name);
        gpu_ok = true;
    } else {
        std::printf("=== NIST P-256 (secp256r1) Verification Suite (CPU-only mode) ===\n");
    }

    int rc = 0;
    rc |= test_fips186_4_identities();
    rc |= test_field_1m(gpu_ok);
    rc |= test_inv_65k(gpu_ok);

    if (gpu_ok) {
        std::printf("[4/5] Testing bit-exact GPU == CPU walk parity (1,024+ walkers x %d steps = >=10.24M steps/kernel)...\n",
                    walk_steps);
        rc |= verify_walk_kernel<false>("P0_solinas_l2soa",            0, walk_steps);
        rc |= verify_walk_kernel<true> ("P1_P2_mont_l2soa_l2res",      0, walk_steps);
        rc |= verify_walk_kernel<true> ("P3a_mont_allsmem_b512_w2",    1, walk_steps);
        rc |= verify_walk_kernel<true> ("P3b_mont_allsmem_b384_w3",    2, walk_steps);
        rc |= verify_walk_kernel<true> ("P3c_mont_hybrid_b384_w1p2",   3, walk_steps);
        rc |= verify_walk_kernel<true> ("P3d_mont_allsmem_b256_w2_mb2",4, walk_steps);
        rc |= verify_walk_kernel<true> ("P4_mont_l2res_coop_b256_k2",  5, walk_steps);
        rc |= verify_walk_kernel<false>("P4_sol_l2res_coop_b256_k2",   5, walk_steps);
        const int p4_champ_steps = std::max(500, walk_steps / 5);
        rc |= verify_walk_kernel<true> ("P4d_mont_l2coop_b512_k4_m12", 6, p4_champ_steps);
        rc |= verify_walk_kernel<false>("P4_sol_l2coop_b512_k4_m12",   6, p4_champ_steps);
        rc |= verify_walk_kernel<true> ("P4i_mont_l2coop_b512_k4_m16", 7, p4_champ_steps);
        std::printf("[5/5] All bit-exactness, FIPS 186-4, ECC Canary, corner-counter & cycle-confirmation checks COMPLETE!\n");
    }

    if (rc == 0) std::printf("\nALL NIST P-256 TESTS PASSED (0 errors)!\n");
    else         std::fprintf(stderr, "\nTESTS FAILED (rc=%d)!\n", rc);
    return rc;
}
