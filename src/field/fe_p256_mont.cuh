#pragma once

#include "field/fe_p256_common.cuh"

namespace p256 {

#ifdef __CUDACC__

// ===========================================================================
// Engine 1: NIST P-256 Special 2^96 Zero-IMAD Montgomery Reduction (8x u32 PTX)
//
// Exploits -p_{256}^{-1} === 1 (mod 2^96) via 3-step 96-96-64 block folding:
//   Step 1: reduce 96 bits t[0..2]  -> shift right 3 limbs (22 PTX, 0 IMAD)
//   Step 2: reduce 96 bits t[3..5]  -> shift right 3 limbs (19 PTX, 0 IMAD)
//   Step 3: reduce 64 bits t[6..7]  -> shift right 2 limbs (11 PTX, 0 IMAD)
//   Step 4: fold 1-bit top carry ct*(2^256 - p) into [0, 2^256) (10 PTX, 0 IMAD)
// Total: 62 pure add/sub PTX instructions, ZERO IMAD/MUL, ZERO branches/loops!
// ===========================================================================
__device__ __forceinline__ fe_p256 fe_p256_mont_red512(
        u32 t0, u32 t1, u32 t2, u32 t3, u32 t4, u32 t5, u32 t6, u32 t7,
        u32 t8, u32 t9, u32 t10, u32 t11, u32 t12, u32 t13, u32 t14, u32 t15) {
    asm(
        "{\n\t"
        ".reg .u32 d0, d1, d2, d3, ct, m, m2;\n\t"

        // --- Step 1: reduce 96-bit block Q1 = (t0, t1, t2) ---
        // D = (0, q0, q1, q2) - (q0, q1, q2, 0) >= 0 (borrow-free)
        "sub.cc.u32  d0,  0,   %13;\n\t"
        "subc.cc.u32 d1,  %13, %14;\n\t"
        "subc.cc.u32 d2,  %14, %15;\n\t"
        "subc.u32    d3,  %15, 0;\n\t"
        // S[4..7] = D + (q1, q2, 0, 0) < 2^128 (carry-free)
        "add.cc.u32  d0,  d0,  %14;\n\t"
        "addc.cc.u32 d1,  d1,  %15;\n\t"
        "addc.cc.u32 d2,  d2,  0;\n\t"
        "addc.u32    d3,  d3,  0;\n\t"
        // Add (q0, q1, q2, q0, d0, d1, d2, d3) to t[3..10] and propagate to t[11..15], ct
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t"
        "addc.cc.u32 %3,  %3,  %13;\n\t"
        "addc.cc.u32 %4,  %4,  d0;\n\t"
        "addc.cc.u32 %5,  %5,  d1;\n\t"
        "addc.cc.u32 %6,  %6,  d2;\n\t"
        "addc.cc.u32 %7,  %7,  d3;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.u32    ct,  0,   0;\n\t"

        // --- Step 2: reduce 96-bit block Q2 = (t3, t4, t5) = (%0, %1, %2) ---
        "sub.cc.u32  d0,  0,   %0;\n\t"
        "subc.cc.u32 d1,  %0,  %1;\n\t"
        "subc.cc.u32 d2,  %1,  %2;\n\t"
        "subc.u32    d3,  %2,  0;\n\t"
        "add.cc.u32  d0,  d0,  %1;\n\t"
        "addc.cc.u32 d1,  d1,  %2;\n\t"
        "addc.cc.u32 d2,  d2,  0;\n\t"
        "addc.u32    d3,  d3,  0;\n\t"
        // Add (q0, q1, q2, q0, d0, d1, d2, d3) to t[6..13] = (%3..%10) and propagate to t[14..15], ct
        "add.cc.u32  %3,  %3,  %0;\n\t"
        "addc.cc.u32 %4,  %4,  %1;\n\t"
        "addc.cc.u32 %5,  %5,  %2;\n\t"
        "addc.cc.u32 %6,  %6,  %0;\n\t"
        "addc.cc.u32 %7,  %7,  d0;\n\t"
        "addc.cc.u32 %8,  %8,  d1;\n\t"
        "addc.cc.u32 %9,  %9,  d2;\n\t"
        "addc.cc.u32 %10, %10, d3;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.u32    ct,  ct,  0;\n\t"

        // --- Step 3: reduce final 64-bit block Q3 = (t6, t7) = (%3, %4) ---
        // (s5, s6, s7) = (q1, q0, q1) - (q0, q1, 0) >= 0 (borrow-free)
        "sub.cc.u32  d1,  %4,  %3;\n\t"
        "subc.cc.u32 d2,  %3,  %4;\n\t"
        "subc.u32    d3,  %4,  0;\n\t"
        // Add (0, q0, q1, 0, q0, d1, d2, d3) to t[8..15] = (%5..%12), skip %5+0!
        "add.cc.u32  %6,  %6,  %3;\n\t"
        "addc.cc.u32 %7,  %7,  %4;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  %3;\n\t"
        "addc.cc.u32 %10, %10, d1;\n\t"
        "addc.cc.u32 %11, %11, d2;\n\t"
        "addc.cc.u32 %12, %12, d3;\n\t"
        "addc.u32    ct,  ct,  0;\n\t"

        // --- Step 4: carry-free fold of ct * (2^256 - p), ct in {0, 1} ---
        "sub.u32     m,   0,   ct;\n\t"
        "add.u32     m2,  m,   m;\n\t"
        "add.cc.u32  %5,  %5,  ct;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  m;\n\t"
        "addc.cc.u32 %9,  %9,  m;\n\t"
        "addc.cc.u32 %10, %10, m;\n\t"
        "addc.cc.u32 %11, %11, m2;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        "}\n\t"
        : "+&r"(t3),  "+&r"(t4),  "+&r"(t5),  "+&r"(t6),  "+&r"(t7),
          "+&r"(t8),  "+&r"(t9),  "+&r"(t10), "+&r"(t11), "+&r"(t12),
          "+&r"(t13), "+&r"(t14), "+&r"(t15)
        : "r"(t0), "r"(t1), "r"(t2)
    );
    return fe_p256{t8, t9, t10, t11, t12, t13, t14, t15};
}

__device__ __forceinline__ fe_p256 fe_p256_mul_mont(fe_p256 a, fe_p256 b) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7;
    u32 t8, t9, t10, t11, t12, t13, t14, t15;
    fe_p256_mul512_ptx(a, b, t0, t1, t2, t3, t4, t5, t6, t7,
                       t8, t9, t10, t11, t12, t13, t14, t15);
    return fe_p256_mont_red512(t0, t1, t2, t3, t4, t5, t6, t7,
                               t8, t9, t10, t11, t12, t13, t14, t15);
}

__device__ __forceinline__ fe_p256 fe_p256_sqr_mont(fe_p256 a) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7;
    u32 t8, t9, t10, t11, t12, t13, t14, t15;
    fe_p256_sqr512_ptx(a, t0, t1, t2, t3, t4, t5, t6, t7,
                       t8, t9, t10, t11, t12, t13, t14, t15);
    return fe_p256_mont_red512(t0, t1, t2, t3, t4, t5, t6, t7,
                               t8, t9, t10, t11, t12, t13, t14, t15);
}

__device__ __forceinline__ fe_p256 fe_p256_sqr_n_mont(fe_p256 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        a = fe_p256_sqr_mont(a);
    }
    return a;
}

// Shortest-known 255S + 12M Fermat addition chain for NIST P-256 directly in Montgomery domain:
// Computes MontPow(a*R, p - 2) === a^{-1} * R (mod p) in sloppy [0, 2^256) with ZERO R^3 fixups!
// For a === 0 (mod p), satisfies fe_p256_norm(fe_p256_inv_mont(a)) == 0
// (raw sloppy output is 0 for a == 0 and p_256 for a == p_256).
__device__ __forceinline__ fe_p256 fe_p256_inv_mont(fe_p256 a) {
    fe_p256 x2  = fe_p256_mul_mont(fe_p256_sqr_mont(a), a);            // 2^2 - 1  (1S, 1M)
    fe_p256 x3  = fe_p256_mul_mont(fe_p256_sqr_mont(x2), a);           // 2^3 - 1  (1S, 1M)
    fe_p256 x5  = fe_p256_mul_mont(fe_p256_sqr_n_mont(x3, 2), x2);     // 2^5 - 1  (2S, 1M)
    fe_p256 x10 = fe_p256_mul_mont(fe_p256_sqr_n_mont(x5, 5), x5);     // 2^10 - 1 (5S, 1M)
    fe_p256 x15 = fe_p256_mul_mont(fe_p256_sqr_n_mont(x10, 5), x5);    // 2^15 - 1 (5S, 1M)
    fe_p256 x30 = fe_p256_mul_mont(fe_p256_sqr_n_mont(x15, 15), x15);  // 2^30 - 1 (15S, 1M)
    fe_p256 x32 = fe_p256_mul_mont(fe_p256_sqr_n_mont(x30, 2), x2);    // 2^32 - 1 (2S, 1M)
    fe_p256 t   = fe_p256_mul_mont(fe_p256_sqr_n_mont(x32, 32), a);    // (32S, 1M)
    t           = fe_p256_mul_mont(fe_p256_sqr_n_mont(t, 128), x32);   // (128S, 1M)
    t           = fe_p256_mul_mont(fe_p256_sqr_n_mont(t, 32), x32);    // (32S, 1M)
    t           = fe_p256_mul_mont(fe_p256_sqr_n_mont(t, 30), x30);    // (30S, 1M)
    t           = fe_p256_mul_mont(fe_p256_sqr_n_mont(t, 2), a);       // (2S, 1M) -> 255S + 12M
    return t;
}

__device__ __forceinline__ fe_p256 fe_p256_to_mont(fe_p256 a) {
    fe_p256 r2{R2_0_P256, R2_1_P256, R2_2_P256, R2_3_P256,
               R2_4_P256, R2_5_P256, R2_6_P256, R2_7_P256};
    return fe_p256_norm(fe_p256_mul_mont(a, r2));
}

__device__ __forceinline__ fe_p256 fe_p256_from_mont(fe_p256 a) {
    return fe_p256_norm(fe_p256_mont_red512(
        a.v0, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6, a.v7,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u));
}

// Traits adapter for templated P0..P3 Pollard rho kernels
struct MontTraits {
    static constexpr bool is_mont = true;
    __device__ __forceinline__ static fe_p256 one() {
        return fe_p256{R0_P256, R1_P256, R2_P256, R3_P256,
                       R4_P256, R5_P256, R6_P256, R7_P256};
    }
    __device__ __forceinline__ static fe_p256 mul(fe_p256 a, fe_p256 b) { return fe_p256_mul_mont(a, b); }
    __device__ __forceinline__ static fe_p256 sqr(fe_p256 a)            { return fe_p256_sqr_mont(a); }
    __device__ __forceinline__ static fe_p256 inv(fe_p256 a)            { return fe_p256_inv_mont(a); }
};

#endif // __CUDACC__

} // namespace p256
