#pragma once

#include "field/fe_p256_common.cuh"

namespace p256 {

#ifdef __CUDACC__

// ===========================================================================
// Engine 2 (Control): FIPS 186-4 Solinas Reduction for NIST P-256 (8x u32 PTX)
//
// Standard domain: T = c[0..15] -> T0 + 2*S1 + 2*S2 + S3 + S4 + 4*p - D1 - D2 - D3 - D4
// Completely branchless signed-carry fold (106 PTX: 51 Block 1 + 55 Block 2, 0 IMAD,
// 0 branches/loops) so comparison against Special 2^96 Montgomery (62 PTX) on
// Blackwell sm_120 is strictly controlled.
// ===========================================================================
__device__ __forceinline__ fe_p256 fe_p256_sol_red512(
        u32 c0, u32 c1, u32 c2, u32 c3, u32 c4, u32 c5, u32 c6, u32 c7,
        u32 c8, u32 c9, u32 c10, u32 c11, u32 c12, u32 c13, u32 c14, u32 c15) {
    u32 r0 = c0, r1 = c1, r2 = c2, r3 = c3, r4 = c4, r5 = c5, r6 = c6, r7 = c7;
    u32 k;
    // Block 1: compute r = 2*(S1 + S2) + T0 + S3 + S4 + 4*p (17 operands)
    asm(
        "{\n\t"
        ".reg .u32 s3, s4, s5, s6, s7;\n\t"
        // S1 + S2 on limbs [3..7] (limbs [0..2] are zero)
        "add.cc.u32  s3, %12, %13;\n\t"   // c11 + c12
        "addc.cc.u32 s4, %13, %14;\n\t"   // c12 + c13
        "addc.cc.u32 s5, %14, %15;\n\t"   // c13 + c14
        "addc.cc.u32 s6, %15, %16;\n\t"   // c14 + c15
        "addc.cc.u32 s7, %16, 0;\n\t"     // c15 + 0
        "addc.u32    %8, 0,   0;\n\t"
        // Double: 2*(S1 + S2)
        "add.cc.u32  s3, s3,  s3;\n\t"
        "addc.cc.u32 s4, s4,  s4;\n\t"
        "addc.cc.u32 s5, s5,  s5;\n\t"
        "addc.cc.u32 s6, s6,  s6;\n\t"
        "addc.cc.u32 s7, s7,  s7;\n\t"
        "addc.u32    %8, %8,  %8;\n\t"
        // + T0 (r0..r2 unchanged, add s3..s7 to r3..r7)
        "add.cc.u32  %3, %3,  s3;\n\t"
        "addc.cc.u32 %4, %4,  s4;\n\t"
        "addc.cc.u32 %5, %5,  s5;\n\t"
        "addc.cc.u32 %6, %6,  s6;\n\t"
        "addc.cc.u32 %7, %7,  s7;\n\t"
        "addc.u32    %8, %8,  0;\n\t"
        // + S3 = (c8, c9, c10, 0, 0, 0, c14, c15)
        "add.cc.u32  %0, %0,  %9;\n\t"
        "addc.cc.u32 %1, %1,  %10;\n\t"
        "addc.cc.u32 %2, %2,  %11;\n\t"
        "addc.cc.u32 %3, %3,  0;\n\t"
        "addc.cc.u32 %4, %4,  0;\n\t"
        "addc.cc.u32 %5, %5,  0;\n\t"
        "addc.cc.u32 %6, %6,  %15;\n\t"
        "addc.cc.u32 %7, %7,  %16;\n\t"
        "addc.u32    %8, %8,  0;\n\t"
        // + S4 = (c9, c10, c11, c13, c14, c15, c13, c8)
        "add.cc.u32  %0, %0,  %10;\n\t"
        "addc.cc.u32 %1, %1,  %11;\n\t"
        "addc.cc.u32 %2, %2,  %12;\n\t"
        "addc.cc.u32 %3, %3,  %14;\n\t"
        "addc.cc.u32 %4, %4,  %15;\n\t"
        "addc.cc.u32 %5, %5,  %16;\n\t"
        "addc.cc.u32 %6, %6,  %14;\n\t"
        "addc.cc.u32 %7, %7,  %9;\n\t"
        "addc.u32    %8, %8,  0;\n\t"
        // + 4*p = (0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFF, 3, 0, 0, 4, 0xFFFFFFFC) + 3*2^256
        "add.cc.u32  %0, %0,  0xFFFFFFFC;\n\t"
        "addc.cc.u32 %1, %1,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %2, %2,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %3, %3,  3;\n\t"
        "addc.cc.u32 %4, %4,  0;\n\t"
        "addc.cc.u32 %5, %5,  0;\n\t"
        "addc.cc.u32 %6, %6,  4;\n\t"
        "addc.cc.u32 %7, %7,  0xFFFFFFFC;\n\t"
        "addc.u32    %8, %8,  3;\n\t"
        "}\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7), "=&r"(k)
        : "r"(c8), "r"(c9), "r"(c10), "r"(c11), "r"(c12), "r"(c13), "r"(c14), "r"(c15)
    );

    // Block 2: subtract D1, D2, D3, D4 and fold k * (2^256 - p) into [0, 2^256) (17 operands)
    asm(
        "{\n\t"
        ".reg .pred pnz;\n\t"
        ".reg .u32 m, m2, f3, f6, f7, c2;\n\t"
        // - D1 = (c11, c12, c13, 0, 0, 0, c8, c10)
        "sub.cc.u32  %0, %0,  %12;\n\t"
        "subc.cc.u32 %1, %1,  %13;\n\t"
        "subc.cc.u32 %2, %2,  %14;\n\t"
        "subc.cc.u32 %3, %3,  0;\n\t"
        "subc.cc.u32 %4, %4,  0;\n\t"
        "subc.cc.u32 %5, %5,  0;\n\t"
        "subc.cc.u32 %6, %6,  %9;\n\t"
        "subc.cc.u32 %7, %7,  %11;\n\t"
        "subc.u32    %8, %8,  0;\n\t"
        // - D2 = (c12, c13, c14, c15, 0, 0, c9, c11)
        "sub.cc.u32  %0, %0,  %13;\n\t"
        "subc.cc.u32 %1, %1,  %14;\n\t"
        "subc.cc.u32 %2, %2,  %15;\n\t"
        "subc.cc.u32 %3, %3,  %16;\n\t"
        "subc.cc.u32 %4, %4,  0;\n\t"
        "subc.cc.u32 %5, %5,  0;\n\t"
        "subc.cc.u32 %6, %6,  %10;\n\t"
        "subc.cc.u32 %7, %7,  %12;\n\t"
        "subc.u32    %8, %8,  0;\n\t"
        // - D3 = (c13, c14, c15, c8, c9, c10, 0, c12)
        "sub.cc.u32  %0, %0,  %14;\n\t"
        "subc.cc.u32 %1, %1,  %15;\n\t"
        "subc.cc.u32 %2, %2,  %16;\n\t"
        "subc.cc.u32 %3, %3,  %9;\n\t"
        "subc.cc.u32 %4, %4,  %10;\n\t"
        "subc.cc.u32 %5, %5,  %11;\n\t"
        "subc.cc.u32 %6, %6,  0;\n\t"
        "subc.cc.u32 %7, %7,  %13;\n\t"
        "subc.u32    %8, %8,  0;\n\t"
        // - D4 = (c14, c15, 0, c9, c10, c11, 0, c13)
        "sub.cc.u32  %0, %0,  %15;\n\t"
        "subc.cc.u32 %1, %1,  %16;\n\t"
        "subc.cc.u32 %2, %2,  0;\n\t"
        "subc.cc.u32 %3, %3,  %10;\n\t"
        "subc.cc.u32 %4, %4,  %11;\n\t"
        "subc.cc.u32 %5, %5,  %12;\n\t"
        "subc.cc.u32 %6, %6,  0;\n\t"
        "subc.cc.u32 %7, %7,  %14;\n\t"
        "subc.u32    %8, %8,  0;\n\t"

        // Branchless fold of k * (2^256 - p), exact range k in [0, 8]
        "setp.ne.u32 pnz, %8, 0;\n\t"
        "selp.u32    m,   0xFFFFFFFF, 0, pnz;\n\t"
        "sub.u32     f3,  0,  %8;\n\t"
        "sub.u32     f6,  m,  %8;\n\t"
        "sub.u32     f7,  %8, 1;\n\t"
        "and.b32     f7,  f7, m;\n\t"
        "add.cc.u32  %0,  %0, %8;\n\t"
        "addc.cc.u32 %1,  %1, 0;\n\t"
        "addc.cc.u32 %2,  %2, 0;\n\t"
        "addc.cc.u32 %3,  %3, f3;\n\t"
        "addc.cc.u32 %4,  %4, m;\n\t"
        "addc.cc.u32 %5,  %5, m;\n\t"
        "addc.cc.u32 %6,  %6, f6;\n\t"
        "addc.cc.u32 %7,  %7, f7;\n\t"
        "addc.u32    c2,  0,  0;\n\t"

        // Final carry-free fold of c2 * (2^256 - p), c2 in {0, 1}
        "sub.u32     m,   0,  c2;\n\t"
        "add.u32     m2,  m,  m;\n\t"
        "add.cc.u32  %0,  %0, c2;\n\t"
        "addc.cc.u32 %1,  %1, 0;\n\t"
        "addc.cc.u32 %2,  %2, 0;\n\t"
        "addc.cc.u32 %3,  %3, m;\n\t"
        "addc.cc.u32 %4,  %4, m;\n\t"
        "addc.cc.u32 %5,  %5, m;\n\t"
        "addc.cc.u32 %6,  %6, m2;\n\t"
        "addc.u32    %7,  %7, 0;\n\t"
        "}\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7), "+&r"(k)
        : "r"(c8), "r"(c9), "r"(c10), "r"(c11), "r"(c12), "r"(c13), "r"(c14), "r"(c15)
    );
    return fe_p256{r0, r1, r2, r3, r4, r5, r6, r7};
}

__device__ __forceinline__ fe_p256 fe_p256_mul_sol(fe_p256 a, fe_p256 b) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7;
    u32 t8, t9, t10, t11, t12, t13, t14, t15;
    fe_p256_mul512_ptx(a, b, t0, t1, t2, t3, t4, t5, t6, t7,
                       t8, t9, t10, t11, t12, t13, t14, t15);
    return fe_p256_sol_red512(t0, t1, t2, t3, t4, t5, t6, t7,
                              t8, t9, t10, t11, t12, t13, t14, t15);
}

__device__ __forceinline__ fe_p256 fe_p256_sqr_sol(fe_p256 a) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7;
    u32 t8, t9, t10, t11, t12, t13, t14, t15;
    fe_p256_sqr512_ptx(a, t0, t1, t2, t3, t4, t5, t6, t7,
                       t8, t9, t10, t11, t12, t13, t14, t15);
    return fe_p256_sol_red512(t0, t1, t2, t3, t4, t5, t6, t7,
                              t8, t9, t10, t11, t12, t13, t14, t15);
}

__device__ __forceinline__ fe_p256 fe_p256_sqr_n_sol(fe_p256 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        a = fe_p256_sqr_sol(a);
    }
    return a;
}

// Identical shortest-known 255S + 12M Fermat addition chain in standard domain.
// For a === 0 (mod p), satisfies fe_p256_norm(fe_p256_inv_sol(a)) == 0
// (raw sloppy output is p_256 for a == 0 or a == p_256 since sol_red512(0) == p_256).
__device__ __forceinline__ fe_p256 fe_p256_inv_sol(fe_p256 a) {
    fe_p256 x2  = fe_p256_mul_sol(fe_p256_sqr_sol(a), a);
    fe_p256 x3  = fe_p256_mul_sol(fe_p256_sqr_sol(x2), a);
    fe_p256 x5  = fe_p256_mul_sol(fe_p256_sqr_n_sol(x3, 2), x2);
    fe_p256 x10 = fe_p256_mul_sol(fe_p256_sqr_n_sol(x5, 5), x5);
    fe_p256 x15 = fe_p256_mul_sol(fe_p256_sqr_n_sol(x10, 5), x5);
    fe_p256 x30 = fe_p256_mul_sol(fe_p256_sqr_n_sol(x15, 15), x15);
    fe_p256 x32 = fe_p256_mul_sol(fe_p256_sqr_n_sol(x30, 2), x2);
    fe_p256 t   = fe_p256_mul_sol(fe_p256_sqr_n_sol(x32, 32), a);
    t           = fe_p256_mul_sol(fe_p256_sqr_n_sol(t, 128), x32);
    t           = fe_p256_mul_sol(fe_p256_sqr_n_sol(t, 32), x32);
    t           = fe_p256_mul_sol(fe_p256_sqr_n_sol(t, 30), x30);
    t           = fe_p256_mul_sol(fe_p256_sqr_n_sol(t, 2), a);
    return t;
}

struct SolinasTraits {
    static constexpr bool is_mont = false;
    __device__ __forceinline__ static fe_p256 one() {
        return fe_p256{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    }
    __device__ __forceinline__ static fe_p256 mul(fe_p256 a, fe_p256 b) { return fe_p256_mul_sol(a, b); }
    __device__ __forceinline__ static fe_p256 sqr(fe_p256 a)            { return fe_p256_sqr_sol(a); }
    __device__ __forceinline__ static fe_p256 inv(fe_p256 a)            { return fe_p256_inv_sol(a); }
};

#endif // __CUDACC__

} // namespace p256
