// NIST P-256 (secp256r1) Multithreaded C++20 CPU Baseline for Pollard Rho (Z/2)
//
// Implements two symmetric 4x u64 field engines on x86-64 (BMI2+ADX fast paths
// with portable C++20 __uint128_t fallbacks):
//   1. Special 2^64 Montgomery (-p^{-1} === 1 mod 2^64):
//        - 4-round zero-multiply CIOS (Gueron & Krasnov 2014) for fe_mul_mont
//        - Dedicated 10-product sqr512_u64x4 + 4-round zero-multiply mont_red512
//        - Shortest-known 255S + 12M Fermat addition chain directly in Montgomery domain
//   2. FIPS 186-4 Solinas Control (4x u64):
//        - Matching 16-product mul512_u64x4 & 10-product sqr512_u64x4
//        - Optimized signed-column FIPS 186-4 Solinas reduction + 1-pass fold
//        - Matching 255S + 12M Fermat addition chain in standard domain
//
// Batched-affine Pollard rho (Z/2 negation canonicalization, stateless deferred
// 2-cycle escape, 22-bit Brent trap filter, Teske step table, Murmur3 fmix32)
// is 100% bit-exact with src/field/fe_p256_cpu.hpp and src/kernels/p256_kernels.cuh.

#include "field/fe_p256_cpu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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

#if defined(__x86_64__) && defined(__BMI2__) && defined(__ADX__) && defined(__GNUC__)
#define P256_CPU_HAS_BMI2_ADX 1
#else
#define P256_CPU_HAS_BMI2_ADX 0
#endif

namespace p256 {
namespace cpu64 {

using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
#if defined(__SIZEOF_INT128__)
using u128 = unsigned __int128;
#endif

struct alignas(32) fe_u64 {
    u64 v[4];
};

// ===========================================================================
// Exact NIST P-256 (secp256r1) 4x u64 Little-Endian Constants
//   p = 2^256 - 2^224 + 2^192 + 2^96 - 1
//   -p^{-1} === 1 (mod 2^96) => -p^{-1} === 1 (mod 2^64)
// ===========================================================================
inline constexpr fe_u64 P_U64{{
    0xFFFFFFFFFFFFFFFFULL,
    0x00000000FFFFFFFFULL,
    0x0000000000000000ULL,
    0xFFFFFFFF00000001ULL
}};

// R mod p = 2^256 - p
inline constexpr fe_u64 R_MOD_P_U64{{
    0x0000000000000001ULL,
    0xFFFFFFFF00000000ULL,
    0xFFFFFFFFFFFFFFFFULL,
    0x00000000FFFFFFFEULL
}};

// R^2 mod p = 2^512 mod p
inline constexpr fe_u64 R2_MOD_P_U64{{
    0x0000000000000003ULL,
    0xFFFFFFFBFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFEULL,
    0x00000004FFFFFFFDULL
}};

inline constexpr fe_u64 ZERO_U64{{0ULL, 0ULL, 0ULL, 0ULL}};
inline constexpr fe_u64 ONE_U64 {{1ULL, 0ULL, 0ULL, 0ULL}};

// ===========================================================================
// Conversion & Comparison Helpers
// ===========================================================================
inline constexpr fe_u64 from_host(const fe_p256_host& h) noexcept {
    return fe_u64{{
        static_cast<u64>(h.v[0]) | (static_cast<u64>(h.v[1]) << 32),
        static_cast<u64>(h.v[2]) | (static_cast<u64>(h.v[3]) << 32),
        static_cast<u64>(h.v[4]) | (static_cast<u64>(h.v[5]) << 32),
        static_cast<u64>(h.v[6]) | (static_cast<u64>(h.v[7]) << 32)
    }};
}

inline constexpr fe_p256_host to_host(const fe_u64& a) noexcept {
    return fe_p256_host{{
        static_cast<u32>(a.v[0]), static_cast<u32>(a.v[0] >> 32),
        static_cast<u32>(a.v[1]), static_cast<u32>(a.v[1] >> 32),
        static_cast<u32>(a.v[2]), static_cast<u32>(a.v[2] >> 32),
        static_cast<u32>(a.v[3]), static_cast<u32>(a.v[3] >> 32)
    }};
}

inline constexpr bool fe_is_zero(const fe_u64& a) noexcept {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL;
}

inline constexpr bool fe_eq(const fe_u64& a, const fe_u64& b) noexcept {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) |
            (a.v[2] ^ b.v[2]) | (a.v[3] ^ b.v[3])) == 0ULL;
}

inline constexpr bool fe_lt(const fe_u64& a, const fe_u64& b) noexcept {
    for (int i = 3; i >= 0; --i) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

inline constexpr fe_u64 fe_sel(bool cond, const fe_u64& a, const fe_u64& b) noexcept {
    u64 m = cond ? ~0ULL : 0ULL;
    return fe_u64{{
        (a.v[0] & m) | (b.v[0] & ~m),
        (a.v[1] & m) | (b.v[1] & ~m),
        (a.v[2] & m) | (b.v[2] & ~m),
        (a.v[3] & m) | (b.v[3] & ~m)
    }};
}

// ===========================================================================
// Low-Level Carry/Borrow Primitives
// ===========================================================================
#if defined(__SIZEOF_INT128__)
inline u64 add_c(u64 a, u64 b, u64& carry) noexcept {
    u128 s = static_cast<u128>(a) + b + carry;
    carry = static_cast<u64>(s >> 64);
    return static_cast<u64>(s);
}

inline u64 sub_b(u64 a, u64 b, u64& borrow) noexcept {
    u128 sub = static_cast<u128>(b) + borrow;
    u64 d = static_cast<u64>(static_cast<u128>(a) - sub);
    borrow = (static_cast<u128>(a) < sub) ? 1ULL : 0ULL;
    return d;
}
#else
inline u64 add_c(u64 a, u64 b, u64& carry) noexcept {
    u64 s1 = a + b;
    u64 c1 = (s1 < a) ? 1ULL : 0ULL;
    u64 s2 = s1 + carry;
    u64 c2 = (s2 < s1) ? 1ULL : 0ULL;
    carry = c1 + c2;
    return s2;
}

inline u64 sub_b(u64 a, u64 b, u64& borrow) noexcept {
    u64 d1 = a - b;
    u64 b1 = (a < b) ? 1ULL : 0ULL;
    u64 d2 = d1 - borrow;
    u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
    borrow = b1 + b2;
    return d2;
}
#endif

// ===========================================================================
// Branchless Normalization, Addition, Subtraction, and Negation (4x u64)
// ===========================================================================

// Branchless conditional subtraction of p: maps [0, 2^256) -> [0, p).
inline fe_u64 fe_norm(const fe_u64& a) noexcept {
    u64 bw = 0;
    u64 t0 = sub_b(a.v[0], P_U64.v[0], bw);
    u64 t1 = sub_b(a.v[1], P_U64.v[1], bw);
    u64 t2 = sub_b(a.v[2], P_U64.v[2], bw);
    u64 t3 = sub_b(a.v[3], P_U64.v[3], bw);
    u64 m = bw ? ~0ULL : 0ULL; // if borrow (a < p), pick a; else pick a - p
    return fe_u64{{
        (a.v[0] & m) | (t0 & ~m),
        (a.v[1] & m) | (t1 & ~m),
        (a.v[2] & m) | (t2 & ~m),
        (a.v[3] & m) | (t3 & ~m)
    }};
}

// Fast modular addition for normalized inputs: a, b in [0, p) -> [0, p).
inline fe_u64 fe_add(const fe_u64& a, const fe_u64& b) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 s0 = a.v[0], s1 = a.v[1], s2 = a.v[2], s3 = a.v[3];
    u64 d0, d1, d2, d3, c;
    asm(
        "addq   %9,  %0\n\t"
        "adcq   %10, %1\n\t"
        "adcq   %11, %2\n\t"
        "adcq   %12, %3\n\t"
        "setc   %b8\n\t"
        "movzbq %b8, %8\n\t"
        "movq   %0, %4\n\t"
        "movq   %1, %5\n\t"
        "movq   %2, %6\n\t"
        "movq   %3, %7\n\t"
        "subq   $-1, %4\n\t"
        "sbbq   %13, %5\n\t"
        "sbbq   $0,  %6\n\t"
        "sbbq   %14, %7\n\t"
        "sbbq   $0,  %8\n\t"
        "cmovcq %0, %4\n\t"
        "cmovcq %1, %5\n\t"
        "cmovcq %2, %6\n\t"
        "cmovcq %3, %7\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3),
          "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&q"(c)
        : "rm"(b.v[0]), "rm"(b.v[1]), "rm"(b.v[2]), "rm"(b.v[3]),
          "r"(P_U64.v[1]), "r"(P_U64.v[3])
        : "cc"
    );
    return fe_u64{{d0, d1, d2, d3}};
#else
    u64 c = 0;
    u64 s0 = add_c(a.v[0], b.v[0], c);
    u64 s1 = add_c(a.v[1], b.v[1], c);
    u64 s2 = add_c(a.v[2], b.v[2], c);
    u64 s3 = add_c(a.v[3], b.v[3], c);
    u64 bw = 0;
    u64 d0 = sub_b(s0, P_U64.v[0], bw);
    u64 d1 = sub_b(s1, P_U64.v[1], bw);
    u64 d2 = sub_b(s2, P_U64.v[2], bw);
    u64 d3 = sub_b(s3, P_U64.v[3], bw);
    // Keep s if (c == 0 && bw == 1), i.e., c < bw
    u64 m = (c < bw) ? ~0ULL : 0ULL;
    return fe_u64{{
        (s0 & m) | (d0 & ~m),
        (s1 & m) | (d1 & ~m),
        (s2 & m) | (d2 & ~m),
        (s3 & m) | (d3 & ~m)
    }};
#endif
}

// Fast modular subtraction for normalized inputs: a, b in [0, p) -> [0, p).
inline fe_u64 fe_sub(const fe_u64& a, const fe_u64& b) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 d0 = a.v[0], d1 = a.v[1], d2 = a.v[2], d3 = a.v[3];
    u64 p0, p1, p2, p3;
    asm(
        "subq   %8,  %0\n\t"
        "sbbq   %9,  %1\n\t"
        "sbbq   %10, %2\n\t"
        "sbbq   %11, %3\n\t"
        "sbbq   %4,  %4\n\t"   // p0 = borrow ? 0xFFFFFFFFFFFFFFFF : 0
        "movq   %12, %5\n\t"
        "andq   %4,  %5\n\t"   // p1 = borrow ? P1 : 0
        "xorq   %6,  %6\n\t"   // p2 = 0
        "movq   %13, %7\n\t"
        "andq   %4,  %7\n\t"   // p3 = borrow ? P3 : 0
        "addq   %4,  %0\n\t"
        "adcq   %5,  %1\n\t"
        "adcq   %6,  %2\n\t"
        "adcq   %7,  %3\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3),
          "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3)
        : "rm"(b.v[0]), "rm"(b.v[1]), "rm"(b.v[2]), "rm"(b.v[3]),
          "r"(P_U64.v[1]), "r"(P_U64.v[3])
        : "cc"
    );
    return fe_u64{{d0, d1, d2, d3}};
#else
    u64 bw = 0;
    u64 d0 = sub_b(a.v[0], b.v[0], bw);
    u64 d1 = sub_b(a.v[1], b.v[1], bw);
    u64 d2 = sub_b(a.v[2], b.v[2], bw);
    u64 d3 = sub_b(a.v[3], b.v[3], bw);
    u64 m = bw ? ~0ULL : 0ULL;
    u64 c = 0;
    d0 = add_c(d0, P_U64.v[0] & m, c);
    d1 = add_c(d1, P_U64.v[1] & m, c);
    d2 = add_c(d2, 0ULL, c);
    d3 = add_c(d3, P_U64.v[3] & m, c);
    return fe_u64{{d0, d1, d2, d3}};
#endif
}

// General modular addition for arbitrary 256-bit inputs: a, b in [0, 2^256) -> [0, p).
inline fe_u64 fe_add_gen(const fe_u64& a, const fe_u64& b) noexcept {
    return fe_add(fe_norm(a), fe_norm(b));
}

// General modular subtraction for arbitrary 256-bit inputs: a, b in [0, 2^256) -> [0, p).
inline fe_u64 fe_sub_gen(const fe_u64& a, const fe_u64& b) noexcept {
    return fe_sub(fe_norm(a), fe_norm(b));
}

// Exact branchless negation for normalized a in [0, p) -> [0, p).
inline fe_u64 fe_neg_norm(const fe_u64& a) noexcept {
    u64 nz = ((a.v[0] | a.v[1] | a.v[2] | a.v[3]) != 0ULL) ? ~0ULL : 0ULL;
    u64 bw = 0;
    u64 d0 = sub_b(P_U64.v[0], a.v[0], bw);
    u64 d1 = sub_b(P_U64.v[1], a.v[1], bw);
    u64 d2 = sub_b(P_U64.v[2], a.v[2], bw);
    u64 d3 = sub_b(P_U64.v[3], a.v[3], bw);
    return fe_u64{{d0 & nz, d1 & nz, d2 & nz, d3 & nz}};
}

// ===========================================================================
// Shared Raw 512-bit Multiplication (16 muls) and Dedicated Squaring (10 muls)
// ===========================================================================
inline void mul512_u64x4(const fe_u64& a, const fe_u64& b,
                         u64& t0, u64& t1, u64& t2, u64& t3,
                         u64& t4, u64& t5, u64& t6, u64& t7) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 lo, hi;
    asm(
        // Row 0: a[0] * b[0..3] -> (t0..t4)
        "movq  0(%10), %%rdx\n\t"
        "mulx  0(%11),  %0, %1\n\t"
        "mulx  8(%11),  %8, %2\n\t"
        "addq  %8, %1\n\t"
        "mulx  16(%11), %8, %3\n\t"
        "adcq  %8, %2\n\t"
        "mulx  24(%11), %8, %4\n\t"
        "adcq  %8, %3\n\t"
        "adcq  $0, %4\n\t"

        // Row 1: += a[1] * b[0..3] -> (t1..t5)
        "xorq  %5, %5\n\t"
        "movq  8(%10), %%rdx\n\t"
        "mulx  0(%11),  %8, %9\n\t"
        "adcxq %8, %1\n\t"
        "adoxq %9, %2\n\t"
        "mulx  8(%11),  %8, %9\n\t"
        "adcxq %8, %2\n\t"
        "adoxq %9, %3\n\t"
        "mulx  16(%11), %8, %9\n\t"
        "adcxq %8, %3\n\t"
        "adoxq %9, %4\n\t"
        "mulx  24(%11), %8, %9\n\t"
        "adcxq %8, %4\n\t"
        "adoxq %9, %5\n\t"
        "movl  $0, %k8\n\t"
        "adcxq %8, %5\n\t"

        // Row 2: += a[2] * b[0..3] -> (t2..t6)
        "xorq  %6, %6\n\t"
        "movq  16(%10), %%rdx\n\t"
        "mulx  0(%11),  %8, %9\n\t"
        "adcxq %8, %2\n\t"
        "adoxq %9, %3\n\t"
        "mulx  8(%11),  %8, %9\n\t"
        "adcxq %8, %3\n\t"
        "adoxq %9, %4\n\t"
        "mulx  16(%11), %8, %9\n\t"
        "adcxq %8, %4\n\t"
        "adoxq %9, %5\n\t"
        "mulx  24(%11), %8, %9\n\t"
        "adcxq %8, %5\n\t"
        "adoxq %9, %6\n\t"
        "movl  $0, %k8\n\t"
        "adcxq %8, %6\n\t"

        // Row 3: += a[3] * b[0..3] -> (t3..t7)
        "xorq  %7, %7\n\t"
        "movq  24(%10), %%rdx\n\t"
        "mulx  0(%11),  %8, %9\n\t"
        "adcxq %8, %3\n\t"
        "adoxq %9, %4\n\t"
        "mulx  8(%11),  %8, %9\n\t"
        "adcxq %8, %4\n\t"
        "adoxq %9, %5\n\t"
        "mulx  16(%11), %8, %9\n\t"
        "adcxq %8, %5\n\t"
        "adoxq %9, %6\n\t"
        "mulx  24(%11), %8, %9\n\t"
        "adcxq %8, %6\n\t"
        "adoxq %9, %7\n\t"
        "movl  $0, %k8\n\t"
        "adcxq %8, %7\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7),
          "=&r"(lo), "=&r"(hi)
        : "r"(a.v), "r"(b.v), "m"(a), "m"(b)
        : "rdx", "cc"
    );
#elif defined(__SIZEOF_INT128__)
    u128 c = 0;
    u128 p;
    p = static_cast<u128>(a.v[0]) * b.v[0];          t0 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[0]) * b.v[1] + c;      t1 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[0]) * b.v[2] + c;      t2 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[0]) * b.v[3] + c;      t3 = static_cast<u64>(p); t4 = static_cast<u64>(p >> 64);

    p = static_cast<u128>(a.v[1]) * b.v[0] + t1;     t1 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[1]) * b.v[1] + t2 + c; t2 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[1]) * b.v[2] + t3 + c; t3 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[1]) * b.v[3] + t4 + c; t4 = static_cast<u64>(p); t5 = static_cast<u64>(p >> 64);

    p = static_cast<u128>(a.v[2]) * b.v[0] + t2;     t2 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[2]) * b.v[1] + t3 + c; t3 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[2]) * b.v[2] + t4 + c; t4 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[2]) * b.v[3] + t5 + c; t5 = static_cast<u64>(p); t6 = static_cast<u64>(p >> 64);

    p = static_cast<u128>(a.v[3]) * b.v[0] + t3;     t3 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[3]) * b.v[1] + t4 + c; t4 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[3]) * b.v[2] + t5 + c; t5 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[3]) * b.v[3] + t6 + c; t6 = static_cast<u64>(p); t7 = static_cast<u64>(p >> 64);
#else
    u32 t32[16];
    mul512_h(to_host(a), to_host(b), t32);
    t0 = static_cast<u64>(t32[0])  | (static_cast<u64>(t32[1])  << 32);
    t1 = static_cast<u64>(t32[2])  | (static_cast<u64>(t32[3])  << 32);
    t2 = static_cast<u64>(t32[4])  | (static_cast<u64>(t32[5])  << 32);
    t3 = static_cast<u64>(t32[6])  | (static_cast<u64>(t32[7])  << 32);
    t4 = static_cast<u64>(t32[8])  | (static_cast<u64>(t32[9])  << 32);
    t5 = static_cast<u64>(t32[10]) | (static_cast<u64>(t32[11]) << 32);
    t6 = static_cast<u64>(t32[12]) | (static_cast<u64>(t32[13]) << 32);
    t7 = static_cast<u64>(t32[14]) | (static_cast<u64>(t32[15]) << 32);
#endif
}

// Dedicated 10-product 4x u64 squaring (6 cross + double + 4 diagonal squares).
inline void sqr512_u64x4(const fe_u64& a,
                         u64& t0, u64& t1, u64& t2, u64& t3,
                         u64& t4, u64& t5, u64& t6, u64& t7) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 lo, hi;
    asm(
        // Cross products row 0: a[0] * a[1..3] -> (t1..t4)
        "movq  0(%10), %%rdx\n\t"
        "mulx  8(%10),  %1, %2\n\t"
        "mulx  16(%10), %8, %3\n\t"
        "addq  %8, %2\n\t"
        "mulx  24(%10), %8, %4\n\t"
        "adcq  %8, %3\n\t"
        "adcq  $0, %4\n\t"

        // Cross products row 1: a[1] * a[2..3] -> += (t3..t5)
        "xorq  %5, %5\n\t"
        "movq  8(%10), %%rdx\n\t"
        "mulx  16(%10), %8, %9\n\t"
        "adcxq %8, %3\n\t"
        "adoxq %9, %4\n\t"
        "mulx  24(%10), %8, %9\n\t"
        "adcxq %8, %4\n\t"
        "adoxq %9, %5\n\t"
        "movl  $0, %k8\n\t"
        "adcxq %8, %5\n\t"

        // Cross product row 2: a[2] * a[3] -> += (t5..t6)
        "movq  16(%10), %%rdx\n\t"
        "mulx  24(%10), %8, %6\n\t"
        "addq  %8, %5\n\t"
        "adcq  $0, %6\n\t"

        // Double cross-products: t[1..7] = 2 * t[1..6]
        "xorq  %7, %7\n\t"
        "addq  %1, %1\n\t"
        "adcq  %2, %2\n\t"
        "adcq  %3, %3\n\t"
        "adcq  %4, %4\n\t"
        "adcq  %5, %5\n\t"
        "adcq  %6, %6\n\t"
        "adcq  $0, %7\n\t"

        // Add diagonal squares a[0..3]^2 into t[0..7]
        "movq  0(%10), %%rdx\n\t"
        "mulx  %%rdx, %0, %9\n\t"
        "addq  %9, %1\n\t"
        "movq  8(%10), %%rdx\n\t"
        "mulx  %%rdx, %8, %9\n\t"
        "adcq  %8, %2\n\t"
        "adcq  %9, %3\n\t"
        "movq  16(%10), %%rdx\n\t"
        "mulx  %%rdx, %8, %9\n\t"
        "adcq  %8, %4\n\t"
        "adcq  %9, %5\n\t"
        "movq  24(%10), %%rdx\n\t"
        "mulx  %%rdx, %8, %9\n\t"
        "adcq  %8, %6\n\t"
        "adcq  %9, %7\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7),
          "=&r"(lo), "=&r"(hi)
        : "r"(a.v), "m"(a)
        : "rdx", "cc"
    );
#elif defined(__SIZEOF_INT128__)
    u128 p, c;
    p = static_cast<u128>(a.v[0]) * a.v[1];          u64 s1 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[0]) * a.v[2] + c;      u64 s2 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[0]) * a.v[3] + c;      u64 s3 = static_cast<u64>(p); u64 s4 = static_cast<u64>(p >> 64);

    p = static_cast<u128>(a.v[1]) * a.v[2] + s3;     s3 = static_cast<u64>(p); c = p >> 64;
    p = static_cast<u128>(a.v[1]) * a.v[3] + s4 + c; s4 = static_cast<u64>(p); u64 s5 = static_cast<u64>(p >> 64);

    p = static_cast<u128>(a.v[2]) * a.v[3] + s5;     s5 = static_cast<u64>(p); u64 s6 = static_cast<u64>(p >> 64);

    u64 s7 = s6 >> 63;
    s6 = (s6 << 1) | (s5 >> 63);
    s5 = (s5 << 1) | (s4 >> 63);
    s4 = (s4 << 1) | (s3 >> 63);
    s3 = (s3 << 1) | (s2 >> 63);
    s2 = (s2 << 1) | (s1 >> 63);
    s1 = (s1 << 1);

    u64 cy = 0;
    p = static_cast<u128>(a.v[0]) * a.v[0];
    t0 = static_cast<u64>(p);
    t1 = add_c(s1, static_cast<u64>(p >> 64), cy);

    p = static_cast<u128>(a.v[1]) * a.v[1];
    t2 = add_c(s2, static_cast<u64>(p), cy);
    t3 = add_c(s3, static_cast<u64>(p >> 64), cy);

    p = static_cast<u128>(a.v[2]) * a.v[2];
    t4 = add_c(s4, static_cast<u64>(p), cy);
    t5 = add_c(s5, static_cast<u64>(p >> 64), cy);

    p = static_cast<u128>(a.v[3]) * a.v[3];
    t6 = add_c(s6, static_cast<u64>(p), cy);
    t7 = s7 + static_cast<u64>(p >> 64) + cy;
#else
    u32 t32[16];
    sqr512_h(to_host(a), t32);
    t0 = static_cast<u64>(t32[0])  | (static_cast<u64>(t32[1])  << 32);
    t1 = static_cast<u64>(t32[2])  | (static_cast<u64>(t32[3])  << 32);
    t2 = static_cast<u64>(t32[4])  | (static_cast<u64>(t32[5])  << 32);
    t3 = static_cast<u64>(t32[6])  | (static_cast<u64>(t32[7])  << 32);
    t4 = static_cast<u64>(t32[8])  | (static_cast<u64>(t32[9])  << 32);
    t5 = static_cast<u64>(t32[10]) | (static_cast<u64>(t32[11]) << 32);
    t6 = static_cast<u64>(t32[12]) | (static_cast<u64>(t32[13]) << 32);
    t7 = static_cast<u64>(t32[14]) | (static_cast<u64>(t32[15]) << 32);
#endif
}

// ===========================================================================
// Engine 1: Special 2^64 Zero-Multiply Montgomery (Gueron & Krasnov 2014)
//
// Exploits -p_{256}^{-1} === 1 (mod 2^64) and (q*p + q)/2^64 =
//   (q<<32) + (q>>32)*2^64 + (q - (q<<32))*2^128 + (q - (q>>32) - b)*2^192
// Zero multiplications in every reduction round!
// ===========================================================================

// Final branchless reduction after Montgomery sum R = (r0..r3) + c_top * 2^256.
// - For normalized inputs a, b in [0, p): R < 2p => returns strictly normalized [0, p).
// - For sloppy inputs a, b in [0, 2^256): R <= 2^256 + p - 2 => returns exact [0, 2^256).
inline fe_u64 mont_final_sub(u64 r0, u64 r1, u64 r2, u64 r3, u64 c_top) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 d0 = r0, d1 = r1, d2 = r2, d3 = r3;
    asm(
        "subq   $-1, %0\n\t"
        "sbbq   %9,  %1\n\t"
        "sbbq   $0,  %2\n\t"
        "sbbq   %10, %3\n\t"
        "sbbq   $0,  %4\n\t"
        "cmovcq %5,  %0\n\t"
        "cmovcq %6,  %1\n\t"
        "cmovcq %7,  %2\n\t"
        "cmovcq %8,  %3\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(c_top)
        : "r"(r0), "r"(r1), "r"(r2), "r"(r3),
          "r"(P_U64.v[1]), "r"(P_U64.v[3])
        : "cc"
    );
    return fe_u64{{d0, d1, d2, d3}};
#else
    u64 bw = 0;
    u64 d0 = sub_b(r0, P_U64.v[0], bw);
    u64 d1 = sub_b(r1, P_U64.v[1], bw);
    u64 d2 = sub_b(r2, P_U64.v[2], bw);
    u64 d3 = sub_b(r3, P_U64.v[3], bw);
    u64 m = (c_top < bw) ? ~0ULL : 0ULL; // keep r iff c_top == 0 && bw == 1
    return fe_u64{{
        (r0 & m) | (d0 & ~m),
        (r1 & m) | (d1 & ~m),
        (r2 & m) | (d2 & ~m),
        (r3 & m) | (d3 & ~m)
    }};
#endif
}

// Decoupled 4-round zero-multiply Montgomery reduction on 512-bit (t0..t7):
// Phase 1 reduces (t0..t3) in 4 carry-free 256-bit rounds (U^{(i)} < 2^256 always!).
// Phase 2 adds (t4..t7) and performs 1 branchless conditional subtraction of p.
inline fe_u64 fe_mont_red512_u64(u64 t0, u64 t1, u64 t2, u64 t3,
                                 u64 t4, u64 t5, u64 t6, u64 t7) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 u0 = t0, u1 = t1, u2 = t2, u3 = t3;
    u64 lo, hi, tmp, c_top;
    asm(
        // Round 0: reduce u0 -> logical (u1, u2, u3, u0)
        "movq  %0, %4\n\t"
        "shlq  $32, %4\n\t"
        "movq  %0, %5\n\t"
        "shrq  $32, %5\n\t"
        "movq  %0, %6\n\t"
        "subq  %4, %6\n\t"
        "sbbq  %5, %0\n\t"
        "addq  %4, %1\n\t"
        "adcq  %5, %2\n\t"
        "adcq  %6, %3\n\t"
        "adcq  $0, %0\n\t"

        // Round 1: reduce u1 -> logical (u2, u3, u0, u1)
        "movq  %1, %4\n\t"
        "shlq  $32, %4\n\t"
        "movq  %1, %5\n\t"
        "shrq  $32, %5\n\t"
        "movq  %1, %6\n\t"
        "subq  %4, %6\n\t"
        "sbbq  %5, %1\n\t"
        "addq  %4, %2\n\t"
        "adcq  %5, %3\n\t"
        "adcq  %6, %0\n\t"
        "adcq  $0, %1\n\t"

        // Round 2: reduce u2 -> logical (u3, u0, u1, u2)
        "movq  %2, %4\n\t"
        "shlq  $32, %4\n\t"
        "movq  %2, %5\n\t"
        "shrq  $32, %5\n\t"
        "movq  %2, %6\n\t"
        "subq  %4, %6\n\t"
        "sbbq  %5, %2\n\t"
        "addq  %4, %3\n\t"
        "adcq  %5, %0\n\t"
        "adcq  %6, %1\n\t"
        "adcq  $0, %2\n\t"

        // Round 3: reduce u3 -> logical (u0, u1, u2, u3)
        "movq  %3, %4\n\t"
        "shlq  $32, %4\n\t"
        "movq  %3, %5\n\t"
        "shrq  $32, %5\n\t"
        "movq  %3, %6\n\t"
        "subq  %4, %6\n\t"
        "sbbq  %5, %3\n\t"
        "addq  %4, %0\n\t"
        "adcq  %5, %1\n\t"
        "adcq  %6, %2\n\t"
        "adcq  $0, %3\n\t"

        // Add high half (t4..t7)
        "xorq  %7, %7\n\t"
        "addq  %8,  %0\n\t"
        "adcq  %9,  %1\n\t"
        "adcq  %10, %2\n\t"
        "adcq  %11, %3\n\t"
        "adcq  $0,  %7\n\t"
        : "+&r"(u0), "+&r"(u1), "+&r"(u2), "+&r"(u3),
          "=&r"(lo), "=&r"(hi), "=&r"(tmp), "=&r"(c_top)
        : "rm"(t4), "rm"(t5), "rm"(t6), "rm"(t7)
        : "cc"
    );
    return mont_final_sub(u0, u1, u2, u3, c_top);
#else
    u64 u0 = t0, u1 = t1, u2 = t2, u3 = t3;
    for (int i = 0; i < 4; ++i) {
        u64 q  = u0;
        u64 w0 = q << 32;
        u64 w1 = q >> 32;
        u64 b  = (q < w0) ? 1ULL : 0ULL;
        u64 w2 = q - w0;
        u64 w3 = q - w1 - b;
        u64 c  = 0;
        u0 = add_c(u1, w0, c);
        u1 = add_c(u2, w1, c);
        u2 = add_c(u3, w2, c);
        u3 = w3 + c; // proven carry-free (< 2^256)
    }
    u64 c_top = 0;
    u0 = add_c(u0, t4, c_top);
    u1 = add_c(u1, t5, c_top);
    u2 = add_c(u2, t6, c_top);
    u3 = add_c(u3, t7, c_top);
    return mont_final_sub(u0, u1, u2, u3, c_top);
#endif
}

// 4-round zero-multiply CIOS Montgomery multiplication (Gueron & Krasnov 2014).
inline fe_u64 fe_mul_mont(const fe_u64& a, const fe_u64& b) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 r0, r1, r2, r3, r4, r5;
    u64 lo, hi, tmp;
    asm(
        // --- Round 0: a[0] * b[0..3] -> (r0..r4), reduce r0 -> (r1..r5) ---
        "movq  0(%9), %%rdx\n\t"
        "mulx  0(%10),  %0, %1\n\t"
        "mulx  8(%10),  %6, %2\n\t"
        "addq  %6, %1\n\t"
        "mulx  16(%10), %6, %3\n\t"
        "adcq  %6, %2\n\t"
        "mulx  24(%10), %6, %4\n\t"
        "adcq  %6, %3\n\t"
        "adcq  $0, %4\n\t"
        "xorq  %5, %5\n\t"

        "movq  %0, %6\n\t"
        "shlq  $32, %6\n\t"
        "movq  %0, %7\n\t"
        "shrq  $32, %7\n\t"
        "movq  %0, %8\n\t"
        "subq  %6, %8\n\t"
        "sbbq  %7, %0\n\t"
        "addq  %6, %1\n\t"
        "adcq  %7, %2\n\t"
        "adcq  %8, %3\n\t"
        "adcq  %0, %4\n\t"
        "adcq  $0, %5\n\t"

        // --- Round 1: += a[1] * b[0..3] on (r1..r5, r0), reduce r1 -> (r2..r5, r0) ---
        "xorq  %0, %0\n\t"
        "movq  8(%9), %%rdx\n\t"
        "mulx  0(%10),  %6, %7\n\t"
        "adcxq %6, %1\n\t"
        "adoxq %7, %2\n\t"
        "mulx  8(%10),  %6, %7\n\t"
        "adcxq %6, %2\n\t"
        "adoxq %7, %3\n\t"
        "mulx  16(%10), %6, %7\n\t"
        "adcxq %6, %3\n\t"
        "adoxq %7, %4\n\t"
        "mulx  24(%10), %6, %7\n\t"
        "adcxq %6, %4\n\t"
        "adoxq %7, %5\n\t"
        "movl  $0, %k6\n\t"
        "adcxq %6, %5\n\t"
        "adoxq %6, %0\n\t"
        "adcxq %6, %0\n\t"

        "movq  %1, %6\n\t"
        "shlq  $32, %6\n\t"
        "movq  %1, %7\n\t"
        "shrq  $32, %7\n\t"
        "movq  %1, %8\n\t"
        "subq  %6, %8\n\t"
        "sbbq  %7, %1\n\t"
        "addq  %6, %2\n\t"
        "adcq  %7, %3\n\t"
        "adcq  %8, %4\n\t"
        "adcq  %1, %5\n\t"
        "adcq  $0, %0\n\t"

        // --- Round 2: += a[2] * b[0..3] on (r2..r5, r0, r1), reduce r2 -> (r3..r5, r0, r1) ---
        "xorq  %1, %1\n\t"
        "movq  16(%9), %%rdx\n\t"
        "mulx  0(%10),  %6, %7\n\t"
        "adcxq %6, %2\n\t"
        "adoxq %7, %3\n\t"
        "mulx  8(%10),  %6, %7\n\t"
        "adcxq %6, %3\n\t"
        "adoxq %7, %4\n\t"
        "mulx  16(%10), %6, %7\n\t"
        "adcxq %6, %4\n\t"
        "adoxq %7, %5\n\t"
        "mulx  24(%10), %6, %7\n\t"
        "adcxq %6, %5\n\t"
        "adoxq %7, %0\n\t"
        "movl  $0, %k6\n\t"
        "adcxq %6, %0\n\t"
        "adoxq %6, %1\n\t"
        "adcxq %6, %1\n\t"

        "movq  %2, %6\n\t"
        "shlq  $32, %6\n\t"
        "movq  %2, %7\n\t"
        "shrq  $32, %7\n\t"
        "movq  %2, %8\n\t"
        "subq  %6, %8\n\t"
        "sbbq  %7, %2\n\t"
        "addq  %6, %3\n\t"
        "adcq  %7, %4\n\t"
        "adcq  %8, %5\n\t"
        "adcq  %2, %0\n\t"
        "adcq  $0, %1\n\t"

        // --- Round 3: += a[3] * b[0..3] on (r3..r5, r0, r1, r2), reduce r3 -> (r4, r5, r0, r1; c_top=r2) ---
        "xorq  %2, %2\n\t"
        "movq  24(%9), %%rdx\n\t"
        "mulx  0(%10),  %6, %7\n\t"
        "adcxq %6, %3\n\t"
        "adoxq %7, %4\n\t"
        "mulx  8(%10),  %6, %7\n\t"
        "adcxq %6, %4\n\t"
        "adoxq %7, %5\n\t"
        "mulx  16(%10), %6, %7\n\t"
        "adcxq %6, %5\n\t"
        "adoxq %7, %0\n\t"
        "mulx  24(%10), %6, %7\n\t"
        "adcxq %6, %0\n\t"
        "adoxq %7, %1\n\t"
        "movl  $0, %k6\n\t"
        "adcxq %6, %1\n\t"
        "adoxq %6, %2\n\t"
        "adcxq %6, %2\n\t"

        "movq  %3, %6\n\t"
        "shlq  $32, %6\n\t"
        "movq  %3, %7\n\t"
        "shrq  $32, %7\n\t"
        "movq  %3, %8\n\t"
        "subq  %6, %8\n\t"
        "sbbq  %7, %3\n\t"
        "addq  %6, %4\n\t"
        "adcq  %7, %5\n\t"
        "adcq  %8, %0\n\t"
        "adcq  %3, %1\n\t"
        "adcq  $0, %2\n\t"
        : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3),
          "=&r"(r4), "=&r"(r5), "=&r"(lo), "=&r"(hi), "=&r"(tmp)
        : "r"(a.v), "r"(b.v), "m"(a), "m"(b)
        : "rdx", "cc"
    );
    return mont_final_sub(r4, r5, r0, r1, r2);
#elif defined(__SIZEOF_INT128__)
    u64 r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;
    for (int i = 0; i < 4; ++i) {
        u128 ai = a.v[i];
        u128 p;
        p = ai * b.v[0] + r0;             r0 = static_cast<u64>(p); u128 c = p >> 64;
        p = ai * b.v[1] + r1 + c;         r1 = static_cast<u64>(p); c = p >> 64;
        p = ai * b.v[2] + r2 + c;         r2 = static_cast<u64>(p); c = p >> 64;
        p = ai * b.v[3] + r3 + c;         r3 = static_cast<u64>(p); c = p >> 64;
        p = static_cast<u128>(r4) + c;    r4 = static_cast<u64>(p); u64 r5 = static_cast<u64>(p >> 64);

        u64 q  = r0;
        u64 w0 = q << 32;
        u64 w1 = q >> 32;
        u64 bw = (q < w0) ? 1ULL : 0ULL;
        u64 w2 = q - w0;
        u64 w3 = q - w1 - bw;

        u64 cy = 0;
        r0 = add_c(r1, w0, cy);
        r1 = add_c(r2, w1, cy);
        r2 = add_c(r3, w2, cy);
        r3 = add_c(r4, w3, cy);
        r4 = r5 + cy;
    }
    return mont_final_sub(r0, r1, r2, r3, r4);
#else
    u64 t0, t1, t2, t3, t4, t5, t6, t7;
    mul512_u64x4(a, b, t0, t1, t2, t3, t4, t5, t6, t7);
    return fe_mont_red512_u64(t0, t1, t2, t3, t4, t5, t6, t7);
#endif
}

inline fe_u64 fe_sqr_mont(const fe_u64& a) noexcept {
    u64 t0, t1, t2, t3, t4, t5, t6, t7;
    sqr512_u64x4(a, t0, t1, t2, t3, t4, t5, t6, t7);
    return fe_mont_red512_u64(t0, t1, t2, t3, t4, t5, t6, t7);
}

inline fe_u64 fe_sqr_n_mont(const fe_u64& a_in, int n) noexcept {
    fe_u64 a = a_in;
    for (int i = 0; i < n; ++i) a = fe_sqr_mont(a);
    return a;
}

// Shortest-known 255S + 12M Fermat addition chain in Montgomery domain:
// Computes MontPow(a*R, p - 2) = a^{-1} * R (mod p) with zero R^3 fixups.
inline fe_u64 fe_inv_mont(const fe_u64& a) noexcept {
    fe_u64 x2  = fe_mul_mont(fe_sqr_mont(a), a);            // 1S, 1M
    fe_u64 x3  = fe_mul_mont(fe_sqr_mont(x2), a);           // 1S, 1M
    fe_u64 x5  = fe_mul_mont(fe_sqr_n_mont(x3, 2), x2);     // 2S, 1M
    fe_u64 x10 = fe_mul_mont(fe_sqr_n_mont(x5, 5), x5);     // 5S, 1M
    fe_u64 x15 = fe_mul_mont(fe_sqr_n_mont(x10, 5), x5);    // 5S, 1M
    fe_u64 x30 = fe_mul_mont(fe_sqr_n_mont(x15, 15), x15);  // 15S, 1M
    fe_u64 x32 = fe_mul_mont(fe_sqr_n_mont(x30, 2), x2);    // 2S, 1M
    fe_u64 t   = fe_mul_mont(fe_sqr_n_mont(x32, 32), a);    // 32S, 1M
    t          = fe_mul_mont(fe_sqr_n_mont(t, 128), x32);   // 128S, 1M
    t          = fe_mul_mont(fe_sqr_n_mont(t, 32), x32);    // 32S, 1M
    t          = fe_mul_mont(fe_sqr_n_mont(t, 30), x30);    // 30S, 1M
    t          = fe_mul_mont(fe_sqr_n_mont(t, 2), a);       // 2S, 1M -> 255S + 12M
    return fe_norm(t);
}

inline fe_u64 fe_to_mont(const fe_u64& a) noexcept {
    return fe_norm(fe_mul_mont(a, R2_MOD_P_U64));
}

inline fe_u64 fe_from_mont(const fe_u64& a) noexcept {
    return fe_norm(fe_mont_red512_u64(a.v[0], a.v[1], a.v[2], a.v[3], 0ULL, 0ULL, 0ULL, 0ULL));
}

// ===========================================================================
// Engine 2 (Control): Zero-Spill 4x u64 FIPS 186-4 Solinas Reduction
//
// Evaluates T0 + 2*(S1 + S2) + S3 + S4 + 4*p - D1 - D2 - D3 - D4 directly in
// 4x u64 registers (zero stack spills on x86-64, exact carry k in [0, 10]),
// folds k*(2^256 - p) branchlessly in 4x u64, and finishes with 1 branchless
// conditional subtraction of p (proven < 2p for all 512-bit inputs).
// ===========================================================================
inline fe_u64 fe_sol_red512_u64(u64 t0, u64 t1, u64 t2, u64 t3,
                                u64 t4, u64 t5, u64 t6, u64 t7) noexcept {
#if P256_CPU_HAS_BMI2_ADX
    u64 r0 = t0, r1 = t1, r2 = t2, r3 = t3;
    u64 k, a, b, c, d;
    asm(
        // Step 1: (a, b, c, k) = S1 + S2
        "movq   %9,  %5\n\t"
        "shrq   $32, %5\n\t"
        "shlq   $32, %5\n\t"       // a = c11 << 32
        "movq   %10, %4\n\t"
        "shlq   $32, %4\n\t"       // k(tmp) = c12 << 32
        "movq   %10, %6\n\t"
        "shrdq  $32, %11, %6\n\t"  // b = (c14<<32)|c13 = pde
        "movq   %11, %7\n\t"
        "shrq   $32, %7\n\t"       // c = c15
        "addq   %4,  %5\n\t"
        "adcq   %10, %6\n\t"
        "adcq   %11, %7\n\t"
        "setc   %b4\n\t"
        "movzbq %b4, %4\n\t"

        // Step 2: 2*(S1 + S2)
        "addq   %5, %5\n\t"
        "adcq   %6, %6\n\t"
        "adcq   %7, %7\n\t"
        "adcq   %4, %4\n\t"

        // Step 3: + T0
        "addq   %5, %1\n\t"
        "adcq   %6, %2\n\t"
        "adcq   %7, %3\n\t"
        "adcq   $0, %4\n\t"

        // Step 4: + S3 = {t4, c10, 0, t7}
        "movl   %k9, %k5\n\t"
        "addq   %8,  %0\n\t"
        "adcq   %5,  %1\n\t"
        "adcq   $0,  %2\n\t"
        "adcq   %11, %3\n\t"
        "adcq   $0,  %4\n\t"

        // Step 5: + S4 = {p9a, (c13<<32)|c11, t7, (c8<<32)|c13}
        "movq   %8,  %5\n\t"
        "shrdq  $32, %9, %5\n\t"   // a = p9a = (c10<<32)|c9
        "movq   %10, %6\n\t"
        "shrq   $32, %6\n\t"
        "shlq   $32, %6\n\t"       // b = c13 << 32
        "movq   %9,  %7\n\t"
        "shrq   $32, %7\n\t"       // c = c11
        "orq    %7,  %6\n\t"       // b = (c13<<32)|c11
        "movq   %10, %7\n\t"
        "shrdq  $32, %8, %7\n\t"   // c = (c8<<32)|c13
        "addq   %5,  %0\n\t"
        "adcq   %6,  %1\n\t"
        "adcq   %11, %2\n\t"
        "adcq   %7,  %3\n\t"
        "adcq   $0,  %4\n\t"

        // Step 6: + 4*p
        "movabsq $0x00000003FFFFFFFF, %6\n\t"
        "movabsq $0xFFFFFFFC00000004, %7\n\t"
        "addq   $-4, %0\n\t"
        "adcq   %6,  %1\n\t"
        "adcq   $0,  %2\n\t"
        "adcq   %7,  %3\n\t"
        "adcq   $3,  %4\n\t"

        // Step 7: - D1 = {pbc, c13, 0, (c10<<32)|c8}
        "movq   %9,  %7\n\t"
        "shlq   $32, %7\n\t"       // c = c10 << 32
        "movl   %k8, %k6\n\t"      // b = c8
        "orq    %6,  %7\n\t"       // c = (c10<<32)|c8
        "movq   %9,  %5\n\t"
        "shrdq  $32, %10, %5\n\t"  // a = pbc = (c12<<32)|c11
        "movq   %10, %6\n\t"
        "shrq   $32, %6\n\t"       // b = c13
        "subq   %5,  %0\n\t"
        "sbbq   %6,  %1\n\t"
        "sbbq   $0,  %2\n\t"
        "sbbq   %7,  %3\n\t"
        "sbbq   $0,  %4\n\t"

        // Step 8: - D2 = {t6, t7, 0, (c11<<32)|c9}
        "movq   %9,  %7\n\t"
        "shrq   $32, %7\n\t"
        "shlq   $32, %7\n\t"       // c = c11 << 32
        "movq   %8,  %6\n\t"
        "shrq   $32, %6\n\t"       // b = c9
        "orq    %6,  %7\n\t"       // c = (c11<<32)|c9
        "subq   %10, %0\n\t"
        "sbbq   %11, %1\n\t"
        "sbbq   $0,  %2\n\t"
        "sbbq   %7,  %3\n\t"
        "sbbq   $0,  %4\n\t"

        // Step 9: - D3 = {pde, (c8<<32)|c15, p9a, c12<<32}
        "movq   %10, %5\n\t"
        "shrdq  $32, %11, %5\n\t"  // a = pde = (c14<<32)|c13
        "movq   %11, %6\n\t"
        "shrdq  $32, %8,  %6\n\t"  // b = (c8<<32)|c15
        "movq   %8,  %7\n\t"
        "shrdq  $32, %9,  %7\n\t"  // c = p9a = (c10<<32)|c9
        "movq   %10, %12\n\t"
        "shlq   $32, %12\n\t"      // d = c12 << 32
        "subq   %5,  %0\n\t"
        "sbbq   %6,  %1\n\t"
        "sbbq   %7,  %2\n\t"
        "sbbq   %12, %3\n\t"
        "sbbq   $0,  %4\n\t"

        // Step 10: - D4 = {t7, c9<<32, t5, c13<<32}
        "movq   %8,  %5\n\t"
        "shrq   $32, %5\n\t"
        "shlq   $32, %5\n\t"       // a = c9 << 32
        "movq   %10, %6\n\t"
        "shrq   $32, %6\n\t"
        "shlq   $32, %6\n\t"       // b = c13 << 32
        "subq   %11, %0\n\t"
        "sbbq   %5,  %1\n\t"
        "sbbq   %9,  %2\n\t"
        "sbbq   %6,  %3\n\t"
        "sbbq   $0,  %4\n\t"

        // Step 11: Fold k * (2^256 - p)
        "movq   %4,  %5\n\t"
        "negq   %5\n\t"
        "sbbq   %6,  %6\n\t"       // b = m
        "shlq   $32, %5\n\t"       // a = f1 = (-k) << 32
        "movq   %4,  %7\n\t"
        "shlq   $32, %7\n\t"
        "subq   %4,  %7\n\t"
        "decq   %7\n\t"
        "andq   %6,  %7\n\t"       // c = f3
        "addq   %4,  %0\n\t"
        "adcq   %5,  %1\n\t"
        "adcq   %6,  %2\n\t"
        "adcq   %7,  %3\n\t"
        "setc   %b4\n\t"
        "movzbq %b4, %4\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "=&q"(k), "=&r"(a), "=&r"(b), "=&r"(c),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=&r"(d)
        :
        : "cc"
    );
    return mont_final_sub(r0, r1, r2, r3, k);
#else
    const u64 c8  = t4 & 0xFFFFFFFFULL;
    const u64 c9  = t4 >> 32;
    const u64 c10 = t5 & 0xFFFFFFFFULL;
    const u64 c11 = t5 >> 32;
    const u64 c12 = t6 & 0xFFFFFFFFULL;
    const u64 c13 = t6 >> 32;
    const u64 c15 = t7 >> 32;

    const u64 p9a = (c10 << 32) | c9;   // (c10, c9)
    const u64 pbc = (c12 << 32) | c11;  // (c12, c11)
    const u64 pde = (t7 << 32)  | c13;  // (c14, c13)

    // 1. S1 + S2 on limbs [1..3] (limb 0 is 0):
    u64 cy = 0;
    u64 s1 = add_c(c11 << 32, c12 << 32, cy);
    u64 s2 = add_c(t6,        pde,       cy);
    u64 s3 = add_c(t7,        c15,       cy);
    u64 k  = cy;

    // 2. Double: 2*(S1 + S2)
    cy = 0;
    s1 = add_c(s1, s1, cy);
    s2 = add_c(s2, s2, cy);
    s3 = add_c(s3, s3, cy);
    k  = (k << 1) + cy;

    // 3. + T0 = {t0, t1, t2, t3}
    cy = 0;
    u64 r0 = t0;
    u64 r1 = add_c(t1, s1, cy);
    u64 r2 = add_c(t2, s2, cy);
    u64 r3 = add_c(t3, s3, cy);
    k += cy;

    // 4. + S3 = {t4, c10, 0, t7}
    cy = 0;
    r0 = add_c(r0, t4,   cy);
    r1 = add_c(r1, c10,  cy);
    r2 = add_c(r2, 0ULL, cy);
    r3 = add_c(r3, t7,   cy);
    k += cy;

    // 5. + S4 = {p9a, (c13<<32)|c11, t7, (c8<<32)|c13}
    cy = 0;
    r0 = add_c(r0, p9a,                 cy);
    r1 = add_c(r1, (c13 << 32) | c11,   cy);
    r2 = add_c(r2, t7,                  cy);
    r3 = add_c(r3, (c8 << 32) | c13,    cy);
    k += cy;

    // 6. + 4*p
    cy = 0;
    r0 = add_c(r0, 0xFFFFFFFFFFFFFFFCULL, cy);
    r1 = add_c(r1, 0x00000003FFFFFFFFULL, cy);
    r2 = add_c(r2, 0ULL,                  cy);
    r3 = add_c(r3, 0xFFFFFFFC00000004ULL, cy);
    k += 3ULL + cy;

    // 7. - D1 = {pbc, c13, 0, (c10<<32)|c8}
    u64 bw = 0;
    r0 = sub_b(r0, pbc,               bw);
    r1 = sub_b(r1, c13,               bw);
    r2 = sub_b(r2, 0ULL,              bw);
    r3 = sub_b(r3, (c10 << 32) | c8,  bw);
    k -= bw;

    // 8. - D2 = {t6, t7, 0, (c11<<32)|c9}
    bw = 0;
    r0 = sub_b(r0, t6,                bw);
    r1 = sub_b(r1, t7,                bw);
    r2 = sub_b(r2, 0ULL,              bw);
    r3 = sub_b(r3, (c11 << 32) | c9,  bw);
    k -= bw;

    // 9. - D3 = {pde, (c8<<32)|c15, p9a, c12<<32}
    bw = 0;
    r0 = sub_b(r0, pde,               bw);
    r1 = sub_b(r1, (c8 << 32) | c15,  bw);
    r2 = sub_b(r2, p9a,               bw);
    r3 = sub_b(r3, c12 << 32,         bw);
    k -= bw;

    // 10. - D4 = {t7, c9<<32, t5, c13<<32}
    bw = 0;
    r0 = sub_b(r0, t7,        bw);
    r1 = sub_b(r1, c9 << 32,  bw);
    r2 = sub_b(r2, t5,        bw);
    r3 = sub_b(r3, c13 << 32, bw);
    k -= bw;

    // 11. Branchless fold of k * (2^256 - p) into 4x u64; sum is proven < 2*p
    const u64 m  = (k != 0ULL) ? ~0ULL : 0ULL;
    const u64 f0 = k;
    const u64 f1 = (0ULL - k) << 32;
    const u64 f2 = m;
    const u64 f3 = ((k << 32) - k - 1ULL) & m;

    cy = 0;
    r0 = add_c(r0, f0, cy);
    r1 = add_c(r1, f1, cy);
    r2 = add_c(r2, f2, cy);
    r3 = add_c(r3, f3, cy);

    return mont_final_sub(r0, r1, r2, r3, cy);
#endif
}

inline fe_u64 fe_mul_sol(const fe_u64& a, const fe_u64& b) noexcept {
    u64 t0, t1, t2, t3, t4, t5, t6, t7;
    mul512_u64x4(a, b, t0, t1, t2, t3, t4, t5, t6, t7);
    return fe_sol_red512_u64(t0, t1, t2, t3, t4, t5, t6, t7);
}

inline fe_u64 fe_sqr_sol(const fe_u64& a) noexcept {
    u64 t0, t1, t2, t3, t4, t5, t6, t7;
    sqr512_u64x4(a, t0, t1, t2, t3, t4, t5, t6, t7);
    return fe_sol_red512_u64(t0, t1, t2, t3, t4, t5, t6, t7);
}

inline fe_u64 fe_sqr_n_sol(const fe_u64& a_in, int n) noexcept {
    fe_u64 a = a_in;
    for (int i = 0; i < n; ++i) a = fe_sqr_sol(a);
    return a;
}

// Matching shortest-known 255S + 12M Fermat addition chain in standard domain.
inline fe_u64 fe_inv_sol(const fe_u64& a) noexcept {
    fe_u64 x2  = fe_mul_sol(fe_sqr_sol(a), a);
    fe_u64 x3  = fe_mul_sol(fe_sqr_sol(x2), a);
    fe_u64 x5  = fe_mul_sol(fe_sqr_n_sol(x3, 2), x2);
    fe_u64 x10 = fe_mul_sol(fe_sqr_n_sol(x5, 5), x5);
    fe_u64 x15 = fe_mul_sol(fe_sqr_n_sol(x10, 5), x5);
    fe_u64 x30 = fe_mul_sol(fe_sqr_n_sol(x15, 15), x15);
    fe_u64 x32 = fe_mul_sol(fe_sqr_n_sol(x30, 2), x2);
    fe_u64 t   = fe_mul_sol(fe_sqr_n_sol(x32, 32), a);
    t          = fe_mul_sol(fe_sqr_n_sol(t, 128), x32);
    t          = fe_mul_sol(fe_sqr_n_sol(t, 32), x32);
    t          = fe_mul_sol(fe_sqr_n_sol(t, 30), x30);
    t          = fe_mul_sol(fe_sqr_n_sol(t, 2), a);
    return fe_norm(t);
}

// ===========================================================================
// Field Engine Traits for Templated EC & Batched-Affine Pollard Rho
// ===========================================================================
struct MontEngine {
    static constexpr bool is_mont = true;
    static constexpr const char* name() noexcept { return "mont"; }
    static constexpr const char* label() noexcept { return "special_mont_2p64_cios"; }
    static constexpr fe_u64 one() noexcept { return R_MOD_P_U64; }
    static fe_u64 mul(const fe_u64& a, const fe_u64& b) noexcept { return fe_mul_mont(a, b); }
    static fe_u64 sqr(const fe_u64& a) noexcept { return fe_sqr_mont(a); }
    static fe_u64 inv(const fe_u64& a) noexcept { return fe_inv_mont(a); }
};

struct SolinasEngine {
    static constexpr bool is_mont = false;
    static constexpr const char* name() noexcept { return "solinas"; }
    static constexpr const char* label() noexcept { return "fips186_4_solinas_u64x4"; }
    static constexpr fe_u64 one() noexcept { return ONE_U64; }
    static fe_u64 mul(const fe_u64& a, const fe_u64& b) noexcept { return fe_mul_sol(a, b); }
    static fe_u64 sqr(const fe_u64& a) noexcept { return fe_sqr_sol(a); }
    static fe_u64 inv(const fe_u64& a) noexcept { return fe_inv_sol(a); }
};

// ===========================================================================
// Exact Z/2 Canonicalization, Murmur3 fmix32 Hash, and Metadata Helpers
// Bit-exact match with fe_p256_cpu.hpp and p256_kernels.cuh!
// ===========================================================================
inline u32 hash_x32(const fe_u64& x) noexcept {
    u32 v0 = static_cast<u32>(x.v[0]);
    u32 v1 = static_cast<u32>(x.v[0] >> 32);
    u32 v2 = static_cast<u32>(x.v[1]);
    u32 v3 = static_cast<u32>(x.v[1] >> 32);
    u32 h = v0 ^ (v1 * 0x9E3779B1u) ^ (v2 * 0x85EBCA77u) ^ (v3 * 0xC2B2AE3Du);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

inline void canon_neg(const fe_u64& x, const fe_u64& y,
                      fe_u64& xc, fe_u64& yc, u32& changed) noexcept {
    xc = x;
    u32 odd = static_cast<u32>(y.v[0]) & 1u;
    yc = odd ? fe_neg_norm(y) : y;
    changed = odd;
}

inline constexpr u32 pack_meta(u32 esc, u32 snap_x22, u32 snap_cnt, u32 snap_lg2) noexcept {
    return (esc & 1u)
         | ((snap_x22 & 0x3FFFFFu) << 1)
         | ((snap_cnt & 0x3Fu) << 23)
         | ((snap_lg2 & 0x7u) << 29);
}

inline constexpr u32 unpack_esc(u32 m) noexcept      { return m & 1u; }
inline constexpr u32 unpack_snap_x22(u32 m) noexcept { return (m >> 1) & 0x3FFFFFu; }
inline constexpr u32 unpack_snap_cnt(u32 m) noexcept { return (m >> 23) & 0x3Fu; }
inline constexpr u32 unpack_snap_lg2(u32 m) noexcept { return (m >> 29) & 0x7u; }

struct alignas(64) StepPt {
    fe_u64 x;
    fe_u64 y;
};

// Cold-path exact affine doubling (a = -3) and special point addition.
template <typename Fe>
inline void ec_double_cold(const fe_u64& x, const fe_u64& y, fe_u64& nx, fe_u64& ny) noexcept {
    if ((fe_is_zero(x) && fe_is_zero(y)) || fe_is_zero(y)) {
        nx = ZERO_U64;
        ny = ZERO_U64;
        return;
    }
    fe_u64 x2m1 = fe_sub(Fe::sqr(x), Fe::one());
    fe_u64 num  = fe_add(fe_add(x2m1, x2m1), x2m1);
    fe_u64 den  = fe_add(y, y);
    fe_u64 lam  = Fe::mul(num, Fe::inv(den));
    fe_u64 x2s  = fe_add(x, x);
    nx = fe_sub(Fe::sqr(lam), x2s);
    ny = fe_sub(Fe::mul(lam, fe_sub(x, nx)), y);
}

template <typename Fe>
inline void ec_add_special_cold(
        const fe_u64& x, const fe_u64& y,
        const fe_u64& qx, const fe_u64& qy,
        fe_u64& nx, fe_u64& ny) noexcept {
    if (fe_is_zero(x) && fe_is_zero(y)) {
        nx = qx;
        ny = qy;
    } else if (fe_eq(y, qy) && !fe_is_zero(y)) {
        ec_double_cold<Fe>(x, y, nx, ny);
    } else {
        nx = ZERO_U64;
        ny = ZERO_U64;
    }
}

// ===========================================================================
// Fast Deterministic Independent-Scalar Point Seeding (matches k_seed_rand_pts_p256)
// ===========================================================================
struct SplitMix64 {
    u64 s;
    explicit SplitMix64(u64 seed) noexcept : s(seed) {}
    u64 next() noexcept {
        u64 z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

struct JacMont {
    fe_u64 X, Y, Z;
    bool inf;
};

inline JacMont jac_double_mont(const JacMont& P) noexcept {
    if (P.inf || fe_is_zero(P.Y)) return JacMont{ZERO_U64, ZERO_U64, ZERO_U64, true};
    fe_u64 Z2   = fe_sqr_mont(P.Z);
    fe_u64 t1   = fe_sub(P.X, Z2);
    fe_u64 t2   = fe_add(P.X, Z2);
    fe_u64 M1   = fe_mul_mont(t1, t2);
    fe_u64 M    = fe_add(fe_add(M1, M1), M1);
    fe_u64 Y2   = fe_sqr_mont(P.Y);
    fe_u64 S2   = fe_add(P.X, P.X);
    fe_u64 S    = fe_mul_mont(fe_add(S2, S2), Y2);
    fe_u64 X3   = fe_sub(fe_sqr_mont(M), fe_add(S, S));
    fe_u64 Y4   = fe_sqr_mont(Y2);
    fe_u64 Y4_2 = fe_add(Y4, Y4);
    fe_u64 Y4_4 = fe_add(Y4_2, Y4_2);
    fe_u64 Y4_8 = fe_add(Y4_4, Y4_4);
    fe_u64 Y3   = fe_sub(fe_mul_mont(M, fe_sub(S, X3)), Y4_8);
    fe_u64 Z3   = fe_mul_mont(fe_add(P.Y, P.Y), P.Z);
    return JacMont{X3, Y3, Z3, false};
}

inline JacMont jac_add_mixed_mont(const JacMont& P, const StepPt& Qm) noexcept {
    if (fe_is_zero(Qm.x) && fe_is_zero(Qm.y)) return P;
    if (P.inf) return JacMont{Qm.x, Qm.y, R_MOD_P_U64, false};
    fe_u64 Z2 = fe_sqr_mont(P.Z);
    fe_u64 U2 = fe_mul_mont(Qm.x, Z2);
    fe_u64 S2 = fe_mul_mont(Qm.y, fe_mul_mont(Z2, P.Z));
    fe_u64 H  = fe_sub(U2, P.X);
    fe_u64 R  = fe_sub(S2, P.Y);
    if (fe_is_zero(H)) {
        if (fe_is_zero(R)) return jac_double_mont(P);
        return JacMont{ZERO_U64, ZERO_U64, ZERO_U64, true};
    }
    fe_u64 H2   = fe_sqr_mont(H);
    fe_u64 H3   = fe_mul_mont(H2, H);
    fe_u64 U1H2 = fe_mul_mont(P.X, H2);
    fe_u64 X3   = fe_sub(fe_sub(fe_sqr_mont(R), H3), fe_add(U1H2, U1H2));
    fe_u64 Y3   = fe_sub(fe_mul_mont(R, fe_sub(U1H2, X3)), fe_mul_mont(P.Y, H3));
    fe_u64 Z3   = fe_mul_mont(P.Z, H);
    return JacMont{X3, Y3, Z3, false};
}

inline const std::array<StepPt, 256>& get_G_pow2_mont_u64() {
    static const std::array<StepPt, 256> tbl = []() {
        const auto& ref = get_G_pow2_mont_table();
        std::array<StepPt, 256> out{};
        for (int i = 0; i < 256; ++i) {
            out[i] = StepPt{from_host(ref[i].x), from_host(ref[i].y)};
        }
        return out;
    }();
    return tbl;
}

// Seeds `count` independent P-256 points [s_i]G matching k_seed_rand_pts_p256 bit-for-bit,
// using Montgomery batch inversion across chunks of 256 points for fast startup.
inline void seed_rand_pts(
        std::vector<StepPt>& out,
        std::vector<u32>* out_meta,
        size_t count, u64 seed,
        bool out_mont, bool canonicalize_neg,
        int n_threads = 1) {
    out.resize(count);
    if (out_meta) out_meta->resize(count);
    const auto& pow2 = get_G_pow2_mont_u64();

    auto worker = [&](size_t beg, size_t end) {
        constexpr size_t CHUNK = 256;
        std::array<JacMont, CHUNK> jac{};
        std::array<fe_u64, CHUNK> pref{};
        for (size_t base = beg; base < end; base += CHUNK) {
            size_t len = std::min(CHUNK, end - base);
            fe_u64 acc = R_MOD_P_U64;
            for (size_t j = 0; j < len; ++j) {
                u64 idx = static_cast<u64>(base + j);
                u64 st = seed ^ (idx * 0xD1B54A32D192ED03ULL + 0x94D049BB133111EBULL);
                SplitMix64 sm(st);
                u64 w[4] = {sm.next(), sm.next(), sm.next(), sm.next() & 0x7FFFFFFFFFFFFFFFULL};
                if ((w[0] | w[1] | w[2] | w[3]) == 0ULL) w[0] = 1ULL;
                JacMont cur{ZERO_U64, ZERO_U64, ZERO_U64, true};
                for (int limb = 0; limb < 4; ++limb) {
                    u64 wl = w[limb];
                    while (wl) {
                        int b = __builtin_ctzll(wl);
                        cur = jac_add_mixed_mont(cur, pow2[static_cast<size_t>(limb * 64 + b)]);
                        wl &= (wl - 1ULL);
                    }
                }
                jac[j] = cur;
                fe_u64 ze = (cur.inf || fe_is_zero(cur.Z)) ? R_MOD_P_U64 : cur.Z;
                acc = (j == 0) ? ze : fe_mul_mont(acc, ze);
                pref[j] = acc;
            }
            fe_u64 inv_all = fe_inv_mont(acc);
            for (size_t jj = len; jj > 0; --jj) {
                size_t j = jj - 1;
                fe_u64 zinv = (j == 0) ? inv_all : fe_mul_mont(inv_all, pref[j - 1]);
                bool is_inf = jac[j].inf || fe_is_zero(jac[j].Z);
                if (j > 0 && !is_inf) inv_all = fe_mul_mont(inv_all, jac[j].Z);
                fe_u64 ax = ZERO_U64, ay = ZERO_U64;
                if (!is_inf) {
                    fe_u64 zinv2 = fe_sqr_mont(zinv);
                    fe_u64 zinv3 = fe_mul_mont(zinv2, zinv);
                    ax = fe_norm(fe_mul_mont(jac[j].X, zinv2));
                    ay = fe_norm(fe_mul_mont(jac[j].Y, zinv3));
                    if (!out_mont) {
                        ax = fe_from_mont(ax);
                        ay = fe_from_mont(ay);
                    }
                    if (canonicalize_neg) {
                        fe_u64 xc, yc;
                        u32 chg;
                        canon_neg(ax, ay, xc, yc, chg);
                        ax = xc;
                        ay = yc;
                    }
                }
                out[base + j] = StepPt{ax, ay};
                if (out_meta) {
                    (*out_meta)[base + j] = pack_meta(0u, static_cast<u32>(ax.v[0]) & 0x3FFFFFu, 0u, 0u);
                }
            }
        }
    };

    int nt = std::max(1, std::min(n_threads, static_cast<int>((count + 255) / 256)));
    if (nt <= 1) {
        worker(0, count);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nt));
        size_t chunk = (count + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
        for (int t = 0; t < nt; ++t) {
            size_t b = static_cast<size_t>(t) * chunk;
            size_t e = std::min(count, b + chunk);
            if (b < e) pool.emplace_back(worker, b, e);
        }
        for (auto& th : pool) th.join();
    }
}

// ===========================================================================
// Per-Thread Cache-Aligned Batched-Affine Pollard Rho (Z/2) Walker Engine
//   - M walkers per thread (default M = 128, ~17 KiB workspace -> L1d resident!)
//   - 100% bit-exact with fe_p256_cpu.hpp and GPU kernels (P0..P4)
// ===========================================================================
struct alignas(64) ThreadWalkState {
    std::vector<fe_u64> X;
    std::vector<fe_u64> Y;
    std::vector<fe_u64> Pref;
    std::vector<fe_u64> Dx;
    std::vector<fe_u64> Qx;
    std::vector<fe_u64> Qy;
    std::vector<u32> Meta;
    std::vector<int> Idx;
    std::vector<uint8_t> ZFlag;
    std::vector<uint8_t> TrapFlags;
    u64 dp_count = 0;
    u64 trap_events = 0;
    u64 total_steps = 0;

    void init(size_t M) {
        X.resize(M);
        Y.resize(M);
        Pref.resize(M);
        Dx.resize(M);
        Qx.resize(M);
        Qy.resize(M);
        Meta.resize(M, 0u);
        Idx.resize(M, 0);
        ZFlag.resize(M, 0u);
        TrapFlags.resize(M, 0u);
        dp_count = 0;
        trap_events = 0;
        total_steps = 0;
    }
};

template <typename Fe>
inline void finish_one_walker(
        fe_u64& Xm, fe_u64& Ym, u32& Metam, uint8_t& TFm,
        const fe_u64& nx, const fe_u64& ny, int idx,
        u32 kmask, u32 dpmask, u64& local_dp, u64& local_traps) noexcept {
    fe_u64 xc, yc;
    u32 changed;
    canon_neg(nx, ny, xc, yc, changed);

    const u32 meta = Metam;
    const u32 esc = unpack_esc(meta);
    const u32 h_new = hash_x32(xc);
    const bool trigger_esc = (esc == 0u) && (changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));

    if (trigger_esc) {
        Metam = meta | 1u;
    } else {
        u32 snap_x22 = unpack_snap_x22(meta);
        u32 snap_cnt = unpack_snap_cnt(meta);
        u32 snap_lg2 = unpack_snap_lg2(meta);
        const u32 cur_x22 = static_cast<u32>(xc.v[0]) & 0x3FFFFFu;

        if (cur_x22 == snap_x22 && snap_cnt > 0u) {
            TFm = 2u;
            local_traps++;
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

        Xm    = xc;
        Ym    = yc;
        Metam = pack_meta(0u, snap_x22, snap_cnt, snap_lg2);

        if ((static_cast<u32>(xc.v[0]) & dpmask) == 0u && !(fe_is_zero(xc) && fe_is_zero(yc))) {
            local_dp++;
        }
    }
}

template <typename Fe>
inline void walk_p256_neg_batch(
        ThreadWalkState& st,
        const StepPt* __restrict__ G,
        int M, int K, int n_esc, int T, u32 dpmask) noexcept {
    const u32 kmask   = static_cast<u32>(K - 1);
    const u32 escmask = static_cast<u32>(n_esc - 1);
    fe_u64* __restrict__ X    = st.X.data();
    fe_u64* __restrict__ Y    = st.Y.data();
    fe_u64* __restrict__ Pref = st.Pref.data();
    fe_u64* __restrict__ Dx   = st.Dx.data();
    fe_u64* __restrict__ Qx   = st.Qx.data();
    fe_u64* __restrict__ Qy   = st.Qy.data();
    u32* __restrict__ Meta    = st.Meta.data();
    int* __restrict__ Idx     = st.Idx.data();
    uint8_t* __restrict__ ZF  = st.ZFlag.data();
    uint8_t* __restrict__ TF  = st.TrapFlags.data();

    u64 local_dp = 0;
    u64 local_traps = 0;

    if (M >= 8 && (M & 3) == 0) {
        // 4-way ILP-interleaved batched-affine Pollard rho (still 1 inversion per M walkers,
        // 100% bit-exact with single-chain reference, 4x MLP on Teske table + L1d Qx/Qy caching).
        const int M4 = M >> 2;
        for (int t = 0; t < T; ++t) {
            // Precompute all M step indices first so table lookups overlap via hardware prefetch + MLP
            for (int m = 0; m < M; ++m) {
                const u32 esc = unpack_esc(Meta[m]);
                const u32 h   = hash_x32(X[m]);
                Idx[m] = esc ? (K + static_cast<int>((h >> 16) & escmask))
                             : static_cast<int>(h & kmask);
            }

            fe_u64 acc0 = Fe::one(), acc1 = Fe::one(), acc2 = Fe::one(), acc3 = Fe::one();
            for (int j = 0; j < M4; ++j) {
                const int b = j << 2;
                if (j + 2 < M4) {
                    const int pb = (j + 2) << 2;
                    __builtin_prefetch(&G[Idx[pb + 0]], 0, 1);
                    __builtin_prefetch(&G[Idx[pb + 1]], 0, 1);
                    __builtin_prefetch(&G[Idx[pb + 2]], 0, 1);
                    __builtin_prefetch(&G[Idx[pb + 3]], 0, 1);
                }

                fe_u64 de[4];
                for (int lane = 0; lane < 4; ++lane) {
                    const int m = b + lane;
                    const StepPt pt = G[Idx[m]];
                    Qx[m] = pt.x;
                    Qy[m] = pt.y;
                    const fe_u64 x = X[m];
                    const fe_u64 dx = fe_sub(pt.x, x);
                    const bool z = fe_is_zero(dx) || (fe_is_zero(x) && fe_is_zero(Y[m]));
                    ZF[m] = z ? 1u : 0u;
                    de[lane] = z ? Fe::one() : dx;
                    Dx[m] = de[lane];
                }

                if (j == 0) {
                    acc0 = de[0]; acc1 = de[1]; acc2 = de[2]; acc3 = de[3];
                } else {
                    acc0 = Fe::mul(acc0, de[0]);
                    acc1 = Fe::mul(acc1, de[1]);
                    acc2 = Fe::mul(acc2, de[2]);
                    acc3 = Fe::mul(acc3, de[3]);
                }
                Pref[b + 0] = acc0;
                Pref[b + 1] = acc1;
                Pref[b + 2] = acc2;
                Pref[b + 3] = acc3;
            }

            // Combine 4 chains into 1 Fermat 255S + 12M inversion, then split back into 4 inverse chains
            const fe_u64 acc01   = Fe::mul(acc0, acc1);
            const fe_u64 acc23   = Fe::mul(acc2, acc3);
            const fe_u64 acc_all = Fe::mul(acc01, acc23);
            const fe_u64 inv_all = Fe::inv(acc_all);
            const fe_u64 inv01   = Fe::mul(inv_all, acc23);
            const fe_u64 inv23   = Fe::mul(inv_all, acc01);
            fe_u64 inv0 = Fe::mul(inv01, acc1);
            fe_u64 inv1 = Fe::mul(inv01, acc0);
            fe_u64 inv2 = Fe::mul(inv23, acc3);
            fe_u64 inv3 = Fe::mul(inv23, acc2);

            // Backward 4-way interleaved unwind + affine point updates (0 L2/L3 misses!)
            for (int j = M4 - 1; j >= 0; --j) {
                const int b = j << 2;
                fe_u64 inv_d0, inv_d1, inv_d2, inv_d3;
                if (j == 0) {
                    inv_d0 = inv0; inv_d1 = inv1; inv_d2 = inv2; inv_d3 = inv3;
                } else {
                    const int pb = (j - 1) << 2;
                    inv_d0 = Fe::mul(inv0, Pref[pb + 0]);
                    inv_d1 = Fe::mul(inv1, Pref[pb + 1]);
                    inv_d2 = Fe::mul(inv2, Pref[pb + 2]);
                    inv_d3 = Fe::mul(inv3, Pref[pb + 3]);
                    if (!ZF[b + 0]) inv0 = Fe::mul(inv0, Dx[b + 0]);
                    if (!ZF[b + 1]) inv1 = Fe::mul(inv1, Dx[b + 1]);
                    if (!ZF[b + 2]) inv2 = Fe::mul(inv2, Dx[b + 2]);
                    if (!ZF[b + 3]) inv3 = Fe::mul(inv3, Dx[b + 3]);
                }

                if ((ZF[b + 0] | ZF[b + 1] | ZF[b + 2] | ZF[b + 3]) == 0u) {
                    const fe_u64 dy0 = fe_sub(Qy[b + 0], Y[b + 0]);
                    const fe_u64 dy1 = fe_sub(Qy[b + 1], Y[b + 1]);
                    const fe_u64 dy2 = fe_sub(Qy[b + 2], Y[b + 2]);
                    const fe_u64 dy3 = fe_sub(Qy[b + 3], Y[b + 3]);

                    const fe_u64 lam0 = Fe::mul(dy0, inv_d0);
                    const fe_u64 lam1 = Fe::mul(dy1, inv_d1);
                    const fe_u64 lam2 = Fe::mul(dy2, inv_d2);
                    const fe_u64 lam3 = Fe::mul(dy3, inv_d3);

                    const fe_u64 l2_0 = Fe::sqr(lam0);
                    const fe_u64 l2_1 = Fe::sqr(lam1);
                    const fe_u64 l2_2 = Fe::sqr(lam2);
                    const fe_u64 l2_3 = Fe::sqr(lam3);

                    const fe_u64 nx0 = fe_sub(fe_sub(l2_0, X[b + 0]), Qx[b + 0]);
                    const fe_u64 nx1 = fe_sub(fe_sub(l2_1, X[b + 1]), Qx[b + 1]);
                    const fe_u64 nx2 = fe_sub(fe_sub(l2_2, X[b + 2]), Qx[b + 2]);
                    const fe_u64 nx3 = fe_sub(fe_sub(l2_3, X[b + 3]), Qx[b + 3]);

                    const fe_u64 ny0 = fe_sub(Fe::mul(lam0, fe_sub(X[b + 0], nx0)), Y[b + 0]);
                    const fe_u64 ny1 = fe_sub(Fe::mul(lam1, fe_sub(X[b + 1], nx1)), Y[b + 1]);
                    const fe_u64 ny2 = fe_sub(Fe::mul(lam2, fe_sub(X[b + 2], nx2)), Y[b + 2]);
                    const fe_u64 ny3 = fe_sub(Fe::mul(lam3, fe_sub(X[b + 3], nx3)), Y[b + 3]);

                    finish_one_walker<Fe>(X[b + 0], Y[b + 0], Meta[b + 0], TF[b + 0], nx0, ny0, Idx[b + 0], kmask, dpmask, local_dp, local_traps);
                    finish_one_walker<Fe>(X[b + 1], Y[b + 1], Meta[b + 1], TF[b + 1], nx1, ny1, Idx[b + 1], kmask, dpmask, local_dp, local_traps);
                    finish_one_walker<Fe>(X[b + 2], Y[b + 2], Meta[b + 2], TF[b + 2], nx2, ny2, Idx[b + 2], kmask, dpmask, local_dp, local_traps);
                    finish_one_walker<Fe>(X[b + 3], Y[b + 3], Meta[b + 3], TF[b + 3], nx3, ny3, Idx[b + 3], kmask, dpmask, local_dp, local_traps);
                } else {
                    const fe_u64 inv_d[4] = {inv_d0, inv_d1, inv_d2, inv_d3};
                    for (int lane = 0; lane < 4; ++lane) {
                        const int m = b + lane;
                        fe_u64 nx, ny;
                        if (!ZF[m]) {
                            const fe_u64 dy   = fe_sub(Qy[m], Y[m]);
                            const fe_u64 lam  = Fe::mul(dy, inv_d[lane]);
                            const fe_u64 lam2 = Fe::sqr(lam);
                            nx = fe_sub(fe_sub(lam2, X[m]), Qx[m]);
                            ny = fe_sub(Fe::mul(lam, fe_sub(X[m], nx)), Y[m]);
                        } else {
                            ec_add_special_cold<Fe>(X[m], Y[m], Qx[m], Qy[m], nx, ny);
                        }
                        finish_one_walker<Fe>(X[m], Y[m], Meta[m], TF[m], nx, ny, Idx[m], kmask, dpmask, local_dp, local_traps);
                    }
                }
            }
        }
    } else {
        // Generic M fallback (any M >= 1)
        for (int t = 0; t < T; ++t) {
            fe_u64 acc = Fe::one();
            for (int m = 0; m < M; ++m) {
                const fe_u64 x = X[m];
                const fe_u64 y = Y[m];
                const u32 esc  = unpack_esc(Meta[m]);
                const u32 h    = hash_x32(x);
                const int idx  = esc ? (K + static_cast<int>((h >> 16) & escmask))
                                     : static_cast<int>(h & kmask);
                Idx[m] = idx;
                const StepPt pt = G[idx];
                Qx[m] = pt.x;
                Qy[m] = pt.y;
                const fe_u64 dx = fe_sub(pt.x, x);
                const bool z = fe_is_zero(dx) || (fe_is_zero(x) && fe_is_zero(y));
                ZF[m] = z ? 1u : 0u;
                const fe_u64 de = z ? Fe::one() : dx;
                Dx[m] = de;
                acc = (m == 0) ? de : Fe::mul(acc, de);
                Pref[m] = acc;
            }

            fe_u64 inv_all = Fe::inv(acc);

            for (int m = M - 1; m >= 0; --m) {
                const fe_u64 inv_d = (m == 0) ? inv_all : Fe::mul(inv_all, Pref[m - 1]);
                const bool z = (ZF[m] != 0u);
                if (m > 0 && !z) {
                    inv_all = Fe::mul(inv_all, Dx[m]);
                }
                fe_u64 nx, ny;
                if (!z) {
                    const fe_u64 dy   = fe_sub(Qy[m], Y[m]);
                    const fe_u64 lam  = Fe::mul(dy, inv_d);
                    const fe_u64 lam2 = Fe::sqr(lam);
                    nx = fe_sub(fe_sub(lam2, X[m]), Qx[m]);
                    ny = fe_sub(Fe::mul(lam, fe_sub(X[m], nx)), Y[m]);
                } else {
                    ec_add_special_cold<Fe>(X[m], Y[m], Qx[m], Qy[m], nx, ny);
                }
                finish_one_walker<Fe>(X[m], Y[m], Meta[m], TF[m], nx, ny, Idx[m], kmask, dpmask, local_dp, local_traps);
            }
        }
    }

    st.dp_count    += local_dp;
    st.trap_events += local_traps;
    st.total_steps += static_cast<u64>(M) * static_cast<u64>(T);
}

} // namespace cpu64
} // namespace p256

#ifndef P256_CPU_BENCH_NO_MAIN

namespace {

using namespace p256;
using namespace p256::cpu64;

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

std::string detect_cpu_model() {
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

int detect_physical_cores(int hw_threads) {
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

std::string default_build_flags() {
    std::ostringstream oss;
#if defined(__OPTIMIZE__)
    oss << "-O3";
#else
    oss << "-O0";
#endif
#if __cplusplus >= 202002L
    oss << " -std=c++20";
#elif __cplusplus >= 201703L
    oss << " -std=c++17";
#endif
#if P256_CPU_HAS_BMI2_ADX
    oss << " -mbmi2 -madx";
#endif
    return oss.str();
}

std::string compiler_banner() {
    std::ostringstream oss;
#if defined(__clang__)
    oss << "clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
    oss << "g++ " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#else
    oss << "unknown-cxx";
#endif
    oss << " (" << (P256_CPU_HAS_BMI2_ADX ? "x86_64 BMI2+ADX" : "portable u128") << ")";
    return oss.str();
}

std::string json_escape(const std::string& s) {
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

std::vector<int> parse_threads_list(const std::string& spec, int hw_threads) {
    std::vector<int> res;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        int v = std::atoi(tok.c_str());
        if (v > 0) res.push_back(v);
    }
    if (res.empty()) {
        res.push_back(1);
        if (hw_threads >= 4 && (hw_threads % 2) == 0) res.push_back(hw_threads / 2);
        if (hw_threads > 1) res.push_back(hw_threads);
    }
    return res;
}

// Prevent dead-code elimination cleanly across threads
volatile u64 g_sink_u64 = 0;

struct FieldBenchResult {
    std::string engine;
    int threads = 1;
    double elapsed_s_mul = 0.0, mops_mul = 0.0, ns_per_mul_1t = 0.0;
    double elapsed_s_sqr = 0.0, mops_sqr = 0.0, ns_per_sqr_1t = 0.0;
    double elapsed_s_inv = 0.0, kinv_s   = 0.0, ns_per_inv_1t = 0.0;
};

template <typename Fe>
FieldBenchResult bench_field_ops(int n_threads, double seconds) {
    FieldBenchResult out{};
    out.engine = Fe::name();
    out.threads = n_threads;

    auto run_parallel = [&](auto op_chunk_fn, u64 ops_per_chunk, double& elapsed_s) -> u64 {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<bool> stop{false};
        std::vector<u64> counts(static_cast<size_t>(n_threads), 0ULL);
        std::vector<u64> sinks(static_cast<size_t>(n_threads), 0ULL);
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads));

        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                SplitMix64 sm(20261214000ULL + static_cast<u64>(t) * 0x9E3779B97F4A7C15ULL);
                fe_u64 a = fe_norm(fe_u64{{sm.next(), sm.next(), sm.next(), sm.next()}});
                fe_u64 b = fe_norm(fe_u64{{sm.next(), sm.next(), sm.next(), sm.next()}});
                if (fe_is_zero(a)) a = Fe::one();
                if (fe_is_zero(b)) b = Fe::one();
                if constexpr (Fe::is_mont) {
                    a = fe_to_mont(a);
                    b = fe_to_mont(b);
                }
                // Warmup 1 chunk
                u64 acc = op_chunk_fn(a, b);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                u64 chunks = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    acc ^= op_chunk_fn(a, b);
                    chunks++;
                }
                counts[static_cast<size_t>(t)] = chunks * ops_per_chunk;
                sinks[static_cast<size_t>(t)] = acc;
            });
        }

        while (ready.load(std::memory_order_acquire) < n_threads) {
            std::this_thread::yield();
        }
        auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        stop.store(true, std::memory_order_relaxed);
        for (auto& th : pool) th.join();
        auto t1 = std::chrono::steady_clock::now();
        elapsed_s = std::chrono::duration<double>(t1 - t0).count();

        u64 total = 0, xsink = 0;
        for (int t = 0; t < n_threads; ++t) {
            total += counts[static_cast<size_t>(t)];
            xsink ^= sinks[static_cast<size_t>(t)];
        }
        g_sink_u64 ^= xsink;
        return total;
    };

    // 4-way independent chains hide execution latency cleanly (symmetric with GPU bench_p256)
    constexpr u64 MUL_REPS = 4096;
    u64 mul_ops = run_parallel([](fe_u64& a, const fe_u64& b) -> u64 {
        fe_u64 c0 = a;
        fe_u64 c1 = fe_add(a, Fe::one());
        fe_u64 c2 = fe_add(c1, Fe::one());
        fe_u64 c3 = fe_add(c2, Fe::one());
        for (u64 i = 0; i < MUL_REPS; ++i) {
            c0 = Fe::mul(c0, b);
            c1 = Fe::mul(c1, b);
            c2 = Fe::mul(c2, b);
            c3 = Fe::mul(c3, b);
        }
        a = c0;
        return c0.v[0] ^ c1.v[1] ^ c2.v[2] ^ c3.v[3];
    }, MUL_REPS * 4ULL, out.elapsed_s_mul);
    out.mops_mul = static_cast<double>(mul_ops) / (out.elapsed_s_mul * 1e6);
    out.ns_per_mul_1t = (out.elapsed_s_mul * 1e9 * static_cast<double>(n_threads)) / static_cast<double>(mul_ops);

    constexpr u64 SQR_REPS = 4096;
    u64 sqr_ops = run_parallel([](fe_u64& a, const fe_u64&) -> u64 {
        fe_u64 c0 = a;
        fe_u64 c1 = fe_add(a, Fe::one());
        fe_u64 c2 = fe_add(c1, Fe::one());
        fe_u64 c3 = fe_add(c2, Fe::one());
        for (u64 i = 0; i < SQR_REPS; ++i) {
            c0 = Fe::sqr(c0);
            c1 = Fe::sqr(c1);
            c2 = Fe::sqr(c2);
            c3 = Fe::sqr(c3);
        }
        a = c0;
        return c0.v[0] ^ c1.v[1] ^ c2.v[2] ^ c3.v[3];
    }, SQR_REPS * 4ULL, out.elapsed_s_sqr);
    out.mops_sqr = static_cast<double>(sqr_ops) / (out.elapsed_s_sqr * 1e6);
    out.ns_per_sqr_1t = (out.elapsed_s_sqr * 1e9 * static_cast<double>(n_threads)) / static_cast<double>(sqr_ops);

    constexpr u64 INV_REPS = 128;
    u64 inv_ops = run_parallel([](fe_u64& a, const fe_u64& b) -> u64 {
        fe_u64 c0 = a;
        for (u64 i = 0; i < INV_REPS; ++i) {
            c0 = Fe::inv(c0);
            c0 = fe_add(c0, b);
        }
        a = c0;
        return c0.v[0];
    }, INV_REPS, out.elapsed_s_inv);
    out.kinv_s = static_cast<double>(inv_ops) / (out.elapsed_s_inv * 1e3);
    out.ns_per_inv_1t = (out.elapsed_s_inv * 1e9 * static_cast<double>(n_threads)) / static_cast<double>(inv_ops);

    return out;
}

struct WalkBenchResult {
    std::string engine;
    std::string engine_label;
    int threads = 1;
    int batch_M = 128;
    int K = 16384;
    int n_esc = 32;
    int log2dp = 28;
    double elapsed_s = 0.0;
    u64 total_steps = 0;
    double mits_s = 0.0;
    double ns_per_it_1t = 0.0;
    u64 total_dps = 0;
    u64 total_traps = 0;
};

template <typename Fe>
WalkBenchResult bench_walk(
        const std::vector<StepPt>& table_G,
        int n_threads, int M, int K, int n_esc, int log2dp, double seconds) {
    WalkBenchResult res{};
    res.engine = Fe::name();
    res.engine_label = Fe::label();
    res.threads = n_threads;
    res.batch_M = M;
    res.K = K;
    res.n_esc = n_esc;
    res.log2dp = log2dp;

    const size_t total_walkers = static_cast<size_t>(n_threads) * static_cast<size_t>(M);
    std::vector<StepPt> init_pts;
    std::vector<u32> init_meta;
    seed_rand_pts(init_pts, &init_meta, total_walkers, 2026121499ULL, Fe::is_mont, true, n_threads);

    std::vector<ThreadWalkState> states(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        states[static_cast<size_t>(t)].init(static_cast<size_t>(M));
        size_t base = static_cast<size_t>(t) * static_cast<size_t>(M);
        for (int m = 0; m < M; ++m) {
            states[static_cast<size_t>(t)].X[static_cast<size_t>(m)]    = init_pts[base + static_cast<size_t>(m)].x;
            states[static_cast<size_t>(t)].Y[static_cast<size_t>(m)]    = init_pts[base + static_cast<size_t>(m)].y;
            states[static_cast<size_t>(t)].Meta[static_cast<size_t>(m)] = init_meta[base + static_cast<size_t>(m)];
        }
    }

    const u32 dpmask = (log2dp >= 32) ? 0xFFFFFFFFu : ((1u << log2dp) - 1u);
    constexpr int T_CHUNK = 32; // 32 * 128 = 4096 steps/chunk (~0.2 ms/chunk -> crisp stop granularity)

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<bool> stop{false};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));

    for (int t = 0; t < n_threads; ++t) {
        pool.emplace_back([&, t]() {
            ThreadWalkState& st = states[static_cast<size_t>(t)];
            // Warmup 4 batches before timing barrier
            walk_p256_neg_batch<Fe>(st, table_G.data(), M, K, n_esc, 4, dpmask);
            st.dp_count = 0;
            st.trap_events = 0;
            st.total_steps = 0;
            std::fill(st.TrapFlags.begin(), st.TrapFlags.end(), 0u);

            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            while (!stop.load(std::memory_order_relaxed)) {
                walk_p256_neg_batch<Fe>(st, table_G.data(), M, K, n_esc, T_CHUNK, dpmask);
            }
        });
    }

    while (ready.load(std::memory_order_acquire) < n_threads) {
        std::this_thread::yield();
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : pool) th.join();
    auto t1 = std::chrono::steady_clock::now();

    res.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    u64 xsink = 0;
    for (int t = 0; t < n_threads; ++t) {
        const auto& st = states[static_cast<size_t>(t)];
        res.total_steps += st.total_steps;
        res.total_dps   += st.dp_count;
        res.total_traps += st.trap_events;
        xsink ^= st.X[0].v[0];
    }
    g_sink_u64 ^= xsink;
    res.mits_s = static_cast<double>(res.total_steps) / (res.elapsed_s * 1e6);
    res.ns_per_it_1t = (res.elapsed_s * 1e9 * static_cast<double>(n_threads)) / static_cast<double>(res.total_steps);
    return res;
}

// Built-in quick self-verification (--verify) checking FIPS 186-4 vectors,
// field ops (Mont vs Solinas vs fe_p256_cpu.hpp), Fermat inversions, and bit-exact walk parity.
int run_builtin_verify() {
    std::printf("[verify] Checking FIPS 186-4 vectors, 4x u64 field engines, inversions, and Z/2 walk parity...\n");

    // 1. Field cross-check (10,000 random + edge vectors)
    SplitMix64 sm(20261214777ULL);
    for (int i = 0; i < 10000; ++i) {
        fe_u64 a{{sm.next(), sm.next(), sm.next(), sm.next()}};
        fe_u64 b{{sm.next(), sm.next(), sm.next(), sm.next()}};
        if (i == 0) { a = ZERO_U64; b = P_U64; }
        if (i == 1) { a = fe_u64{{~0ULL, ~0ULL, ~0ULL, ~0ULL}}; b = a; }
        fe_p256_host ha = to_host(a), hb = to_host(b);
        fe_u64 mm = fe_norm(fe_mul_mont(a, b));
        fe_u64 ms = fe_norm(fe_mul_sol(a, b));
        fe_u64 sm_m = fe_norm(fe_sqr_mont(a));
        fe_u64 sm_s = fe_norm(fe_sqr_sol(a));
        if (!fe_eq_h(to_host(mm), fe_norm_h(fe_mul_mont_h(ha, hb))) ||
            !fe_eq_h(to_host(ms), fe_norm_h(fe_mul_sol_h(ha, hb))) ||
            !fe_eq_h(to_host(sm_m), fe_norm_h(fe_sqr_mont_h(ha))) ||
            !fe_eq_h(to_host(sm_s), fe_norm_h(fe_sqr_sol_h(ha)))) {
            std::fprintf(stderr, "FAIL: field mismatch at i=%d\n", i);
            return 1;
        }
        fe_u64 an = fe_norm(a), bn = fe_norm(b);
        fe_u64 am = fe_to_mont(an), bm = fe_to_mont(bn);
        if (!fe_eq(fe_from_mont(fe_mul_mont(am, bm)), ms)) {
            std::fprintf(stderr, "FAIL: Mont vs Solinas mismatch at i=%d\n", i);
            return 1;
        }
    }

    // 2. Inversion check (256 random + edge cases)
    for (int i = 0; i < 256; ++i) {
        fe_u64 a = (i == 0) ? ZERO_U64 : (i == 1 ? ONE_U64 : fe_norm(fe_u64{{sm.next(), sm.next(), sm.next(), sm.next()}}));
        fe_u64 am = fe_to_mont(a);
        fe_u64 im = fe_inv_mont(am);
        fe_u64 is = fe_inv_sol(a);
        if (fe_is_zero(a)) {
            if (!fe_is_zero(im) || !fe_is_zero(is)) {
                std::fprintf(stderr, "FAIL: inv(0) != 0\n");
                return 1;
            }
        } else {
            if (!fe_eq(fe_mul_mont(am, im), R_MOD_P_U64) ||
                !fe_eq(fe_mul_sol(a, is), ONE_U64) ||
                !fe_eq(fe_from_mont(im), is)) {
                std::fprintf(stderr, "FAIL: inv mismatch at i=%d\n", i);
                return 1;
            }
        }
    }

    // 3. Bit-exact Z/2 batched-affine walk parity (both Mont & Solinas) vs fe_p256_cpu.hpp
    auto verify_engine = [](auto tag_mont) -> int {
        constexpr bool IS_MONT = decltype(tag_mont)::value;
        using Fe = std::conditional_t<IS_MONT, MontEngine, SolinasEngine>;
        constexpr int K = 1024, N_ESC = 32, M = 128, T = 64, LOG2DP = 10;
        const u32 dpmask = (1u << LOG2DP) - 1u;

        std::vector<StepPt> tbl_u64;
        seed_rand_pts(tbl_u64, nullptr, K + N_ESC, 20261214333ULL, IS_MONT, false, 1);
        std::vector<fe_p256_host> hGX(K + N_ESC), hGY(K + N_ESC);
        for (int i = 0; i < K + N_ESC; ++i) {
            hGX[static_cast<size_t>(i)] = to_host(tbl_u64[static_cast<size_t>(i)].x);
            hGY[static_cast<size_t>(i)] = to_host(tbl_u64[static_cast<size_t>(i)].y);
        }

        std::vector<StepPt> init_pts;
        std::vector<u32> init_meta;
        seed_rand_pts(init_pts, &init_meta, M, 20261214555ULL, IS_MONT, true, 1);

        ThreadWalkState st;
        st.init(M);
        std::vector<WalkerStateP256> ref(M);
        for (int m = 0; m < M; ++m) {
            st.X[static_cast<size_t>(m)]    = init_pts[static_cast<size_t>(m)].x;
            st.Y[static_cast<size_t>(m)]    = init_pts[static_cast<size_t>(m)].y;
            st.Meta[static_cast<size_t>(m)] = init_meta[static_cast<size_t>(m)];
            ref[static_cast<size_t>(m)] = WalkerStateP256{
                to_host(init_pts[static_cast<size_t>(m)].x),
                to_host(init_pts[static_cast<size_t>(m)].y),
                init_meta[static_cast<size_t>(m)],
                0u
            };
        }

        walk_p256_neg_batch<Fe>(st, tbl_u64.data(), M, K, N_ESC, T, dpmask);
        u64 ref_dp = 0;
        for (int t = 0; t < T; ++t) {
            for (int m = 0; m < M; ++m) {
                if (walk_p256_step_cpu<IS_MONT>(ref[static_cast<size_t>(m)], hGX.data(), hGY.data(), K, N_ESC, dpmask)) {
                    ref_dp++;
                }
            }
        }
        if (st.dp_count != ref_dp) {
            std::fprintf(stderr, "FAIL: DP count mismatch (%s): got=%llu exp=%llu\n",
                         Fe::name(), (unsigned long long)st.dp_count, (unsigned long long)ref_dp);
            return 1;
        }
        for (int m = 0; m < M; ++m) {
            if (!fe_eq_h(to_host(st.X[static_cast<size_t>(m)]), ref[static_cast<size_t>(m)].x) ||
                !fe_eq_h(to_host(st.Y[static_cast<size_t>(m)]), ref[static_cast<size_t>(m)].y) ||
                st.Meta[static_cast<size_t>(m)] != ref[static_cast<size_t>(m)].meta ||
                st.TrapFlags[static_cast<size_t>(m)] != ref[static_cast<size_t>(m)].trap_flag) {
                std::fprintf(stderr, "FAIL: walk parity mismatch (%s) at walker %d\n", Fe::name(), m);
                return 1;
            }
        }
        return 0;
    };

    if (verify_engine(std::true_type{}) != 0) return 1;
    if (verify_engine(std::false_type{}) != 0) return 1;
    std::printf("[verify] PASS: 100%% bit-exact with fe_p256_cpu.hpp (Mont + Solinas, 16,384 walk steps)!\n");
    return 0;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --threads T1,T2,...   Comma-separated thread counts (default: 1,hw/2,hw)\n"
        "  --seconds S           Measurement duration per config in seconds (default: 3.0)\n"
        "  --engine E            Field engine: mont | solinas | both (default: both)\n"
        "  --batch M             Batched-affine walkers per thread (default: 128)\n"
        "  --K K                 Teske step table size, power of 2 (default: 16384)\n"
        "  --n-esc E             Escape table size, power of 2 (default: 32)\n"
        "  --log2dp D            Distinguished-point mask bits (default: 28)\n"
        "  --no-field            Skip isolated mul/sqr/inv microbenchmarks\n"
        "  --verify              Run built-in bit-exact self-verification before benchmarking\n"
        "  --verify-only         Run built-in bit-exact self-verification and exit\n"
        "  --build-flags <str>   Optional sanitized compiler-flags metadata string for JSON\n"
        "  --json <path>         Write structured JSON benchmark report\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (hw_threads <= 0) hw_threads = 1;
    int physical_cores = detect_physical_cores(hw_threads);

    std::string threads_spec;
    std::string engine = "both";
    std::string json_path;
    std::string build_flags = default_build_flags();
    double seconds = 3.0;
    int batch_M = 128;
    int K = 16384;
    int n_esc = 32;
    int log2dp = 28;
    bool run_field = true;
    bool do_verify = false;
    bool verify_only = false;
    bool verify_passed = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads_spec = argv[++i];
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--engine" && i + 1 < argc) engine = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch_M = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--n-esc" && i + 1 < argc) n_esc = std::atoi(argv[++i]);
        else if (a == "--log2dp" && i + 1 < argc) log2dp = std::atoi(argv[++i]);
        else if (a == "--no-field") run_field = false;
        else if (a == "--verify") do_verify = true;
        else if (a == "--verify-only") { do_verify = true; verify_only = true; }
        else if (a == "--build-flags" && i + 1 < argc) build_flags = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (engine != "mont" && engine != "solinas" && engine != "both") {
        std::fprintf(stderr, "Invalid --engine '%s' (expected mont, solinas, or both)\n", engine.c_str());
        return 1;
    }
    if (batch_M < 1 || K < 2 || (K & (K - 1)) != 0 || n_esc < 1 || (n_esc & (n_esc - 1)) != 0) {
        std::fprintf(stderr, "Invalid parameters: batch=%d, K=%d, n_esc=%d\n", batch_M, K, n_esc);
        return 1;
    }

    std::string cpu_model = detect_cpu_model();
    std::string comp = compiler_banner();
    std::printf("=== NIST P-256 (secp256r1) C++20 CPU Baseline Benchmark ===\n");
    std::printf("  CPU      : %s (%d cores / %d hardware threads)\n", cpu_model.c_str(), physical_cores, hw_threads);
    std::printf("  Build    : %s [%s]\n", comp.c_str(), build_flags.c_str());
    std::printf("  Walk cfg : Z/2 batched-affine, M=%d/thread, K=%d, n_esc=%d, log2dp=%d, %.1fs/config\n",
                batch_M, K, n_esc, log2dp, seconds);
    std::fflush(stdout);

    if (do_verify) {
        if (run_builtin_verify() != 0) return 1;
        verify_passed = true;
        if (verify_only) return 0;
    }

    std::vector<int> thread_list = parse_threads_list(threads_spec, hw_threads);
    int max_threads = *std::max_element(thread_list.begin(), thread_list.end());
    bool do_mont = (engine == "mont" || engine == "both");
    bool do_sol  = (engine == "solinas" || engine == "both");

    std::vector<FieldBenchResult> field_rows;
    if (run_field) {
        std::printf("\n--- Isolated 4x u64 Field Microbenchmarks (%.1fs/op) ---\n", seconds);
        for (int nt : thread_list) {
            FieldBenchResult fm{}, fs{};
            if (do_mont) {
                fm = bench_field_ops<MontEngine>(nt, seconds);
                field_rows.push_back(fm);
                std::printf("  [mont   ] %2dT | mul: %8.2f M/s (%5.2f ns/T) | sqr: %8.2f M/s (%5.2f ns/T) | inv: %7.2f k/s (%7.1f ns/T)\n",
                            nt, fm.mops_mul, fm.ns_per_mul_1t, fm.mops_sqr, fm.ns_per_sqr_1t, fm.kinv_s, fm.ns_per_inv_1t);
                std::fflush(stdout);
            }
            if (do_sol) {
                fs = bench_field_ops<SolinasEngine>(nt, seconds);
                field_rows.push_back(fs);
                std::printf("  [solinas] %2dT | mul: %8.2f M/s (%5.2f ns/T) | sqr: %8.2f M/s (%5.2f ns/T) | inv: %7.2f k/s (%7.1f ns/T)\n",
                            nt, fs.mops_mul, fs.ns_per_mul_1t, fs.mops_sqr, fs.ns_per_sqr_1t, fs.kinv_s, fs.ns_per_inv_1t);
                std::fflush(stdout);
            }
            if (do_mont && do_sol) {
                std::printf("  >> %2dT Mont/Solinas speedup: mul=%.3fx, sqr=%.3fx, inv=%.3fx\n",
                            nt, fm.mops_mul / fs.mops_mul, fm.mops_sqr / fs.mops_sqr, fm.kinv_s / fs.kinv_s);
                std::fflush(stdout);
            }
        }
    }

    // Seed Teske step tables (exact same independent-scalar seed as GPU bench_p256.cu!)
    std::printf("\n--- Seeding Teske Step Tables (K=%d, n_esc=%d, independent 255-bit scalars) ---\n", K, n_esc);
    std::fflush(stdout);
    std::vector<StepPt> tbl_mont, tbl_sol;
    if (do_mont) seed_rand_pts(tbl_mont, nullptr, static_cast<size_t>(K + n_esc), 2026121401ULL, true, false, max_threads);
    if (do_sol)  seed_rand_pts(tbl_sol,  nullptr, static_cast<size_t>(K + n_esc), 2026121401ULL, false, false, max_threads);

    std::printf("\n--- Batched-Affine Pollard Rho Z/2 Walk (walk_p256_neg, M=%d/thread, %.1fs/config) ---\n",
                batch_M, seconds);
    std::vector<WalkBenchResult> walk_rows;
    for (int nt : thread_list) {
        WalkBenchResult wm{}, ws{};
        if (do_mont) {
            wm = bench_walk<MontEngine>(tbl_mont, nt, batch_M, K, n_esc, log2dp, seconds);
            walk_rows.push_back(wm);
            std::printf("  [mont   ] %2dT (W=%5d) | %8.3f M it/s | %6.2f ns/it/T | steps=%11llu | DPs=%llu | traps=%llu\n",
                        nt, nt * batch_M, wm.mits_s, wm.ns_per_it_1t,
                        (unsigned long long)wm.total_steps,
                        (unsigned long long)wm.total_dps,
                        (unsigned long long)wm.total_traps);
            std::fflush(stdout);
        }
        if (do_sol) {
            ws = bench_walk<SolinasEngine>(tbl_sol, nt, batch_M, K, n_esc, log2dp, seconds);
            walk_rows.push_back(ws);
            std::printf("  [solinas] %2dT (W=%5d) | %8.3f M it/s | %6.2f ns/it/T | steps=%11llu | DPs=%llu | traps=%llu\n",
                        nt, nt * batch_M, ws.mits_s, ws.ns_per_it_1t,
                        (unsigned long long)ws.total_steps,
                        (unsigned long long)ws.total_dps,
                        (unsigned long long)ws.total_traps);
            std::fflush(stdout);
        }
        if (do_mont && do_sol) {
            std::printf("  >> %2dT walk_p256_neg Mont/Solinas speedup: %.3fx\n",
                        nt, wm.mits_s / ws.mits_s);
            std::fflush(stdout);
        }
    }

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        if (!f) {
            std::fprintf(stderr, "ERROR: failed to open JSON output '%s'\n", json_path.c_str());
            return 1;
        }
        f << "{\n"
          << "  \"schema_version\": \"secp256r1-blackwell-rho.cpu-baseline.v1\",\n"
          << "  \"captured_utc\": \"" << utc_now_iso() << "\",\n"
          << "  \"meta\": {\n"
          << "    \"curve\": \"NIST P-256 (secp256r1, p = 2^256 - 2^224 + 2^192 + 2^96 - 1, a = -3, Aut = Z/2)\",\n"
          << "    \"cpu_model\": \"" << json_escape(cpu_model) << "\",\n"
          << "    \"physical_cores\": " << physical_cores << ",\n"
          << "    \"hw_threads\": " << hw_threads << ",\n"
          << "    \"compiler\": \"" << json_escape(comp) << "\",\n"
          << "    \"compiler_flags\": \"" << json_escape(build_flags) << "\",\n"
          << "    \"bmi2_adx_asm\": " << (P256_CPU_HAS_BMI2_ADX ? "true" : "false") << ",\n"
          << "    \"verify_status\": \"" << (verify_passed ? "PASS" : "SKIPPED") << "\",\n"
          << "    \"batch_M\": " << batch_M << ",\n"
          << "    \"K\": " << K << ",\n"
          << "    \"n_esc\": " << n_esc << ",\n"
          << "    \"log2dp\": " << log2dp << ",\n"
          << "    \"seconds_per_config\": " << std::fixed << std::setprecision(2) << seconds << "\n"
          << "  },\n"
          << "  \"field_microbenchmarks\": [\n";
        for (size_t i = 0; i < field_rows.size(); ++i) {
            const auto& r = field_rows[i];
            f << "    {\n"
              << "      \"engine\": \"" << r.engine << "\",\n"
              << "      \"threads\": " << r.threads << ",\n"
              << "      \"mul_Mops_s\": " << std::setprecision(4) << r.mops_mul << ",\n"
              << "      \"mul_ns_per_op_1t\": " << std::setprecision(3) << r.ns_per_mul_1t << ",\n"
              << "      \"sqr_Mops_s\": " << std::setprecision(4) << r.mops_sqr << ",\n"
              << "      \"sqr_ns_per_op_1t\": " << std::setprecision(3) << r.ns_per_sqr_1t << ",\n"
              << "      \"inv_kinv_s\": " << std::setprecision(4) << r.kinv_s << ",\n"
              << "      \"inv_ns_per_op_1t\": " << std::setprecision(2) << r.ns_per_inv_1t << "\n"
              << "    }" << (i + 1 < field_rows.size() ? "," : "") << "\n";
        }
        f << "  ],\n"
          << "  \"walk_benchmarks\": [\n";
        for (size_t i = 0; i < walk_rows.size(); ++i) {
            const auto& r = walk_rows[i];
            double ns_wall = (r.mits_s > 0.0) ? (1000.0 / r.mits_s) : 0.0;
            f << "    {\n"
              << "      \"engine\": \"" << r.engine << "\",\n"
              << "      \"engine_label\": \"" << r.engine_label << "\",\n"
              << "      \"threads\": " << r.threads << ",\n"
              << "      \"batch_M\": " << r.batch_M << ",\n"
              << "      \"total_walkers\": " << (r.threads * r.batch_M) << ",\n"
              << "      \"elapsed_s\": " << std::setprecision(4) << r.elapsed_s << ",\n"
              << "      \"total_steps\": " << r.total_steps << ",\n"
              << "      \"raw_Mits_s\": " << std::setprecision(4) << r.mits_s << ",\n"
              << "      \"raw_Gits_s\": " << std::setprecision(6) << (r.mits_s / 1000.0) << ",\n"
              << "      \"ns_per_it_wall\": " << std::setprecision(3) << ns_wall << ",\n"
              << "      \"ns_per_it_1t\": " << std::setprecision(3) << r.ns_per_it_1t << ",\n"
              << "      \"total_dps\": " << r.total_dps << ",\n"
              << "      \"total_traps\": " << r.total_traps << "\n"
              << "    }" << (i + 1 < walk_rows.size() ? "," : "") << "\n";
        }
        f << "  ]";
        if (do_mont && do_sol) {
            f << ",\n  \"speedup_summary\": [\n";
            for (size_t ti = 0; ti < thread_list.size(); ++ti) {
                int nt = thread_list[ti];
                const FieldBenchResult* fm = nullptr;
                const FieldBenchResult* fs = nullptr;
                for (const auto& fr : field_rows) {
                    if (fr.threads == nt && fr.engine == "mont") fm = &fr;
                    if (fr.threads == nt && fr.engine == "solinas") fs = &fr;
                }
                const WalkBenchResult* wm = nullptr;
                const WalkBenchResult* ws = nullptr;
                for (const auto& wr : walk_rows) {
                    if (wr.threads == nt && wr.engine == "mont") wm = &wr;
                    if (wr.threads == nt && wr.engine == "solinas") ws = &wr;
                }
                double mul_r = (fm && fs && fs->mops_mul > 0.0) ? (fm->mops_mul / fs->mops_mul) : 0.0;
                double sqr_r = (fm && fs && fs->mops_sqr > 0.0) ? (fm->mops_sqr / fs->mops_sqr) : 0.0;
                double inv_r = (fm && fs && fs->kinv_s   > 0.0) ? (fm->kinv_s   / fs->kinv_s)   : 0.0;
                double wlk_r = (wm && ws && ws->mits_s   > 0.0) ? (wm->mits_s   / ws->mits_s)   : 0.0;
                f << "    {\n"
                  << "      \"threads\": " << nt << ",\n"
                  << "      \"mul_mont_over_sol\": " << std::setprecision(4) << mul_r << ",\n"
                  << "      \"sqr_mont_over_sol\": " << std::setprecision(4) << sqr_r << ",\n"
                  << "      \"inv_mont_over_sol\": " << std::setprecision(4) << inv_r << ",\n"
                  << "      \"walk_mont_over_sol\": " << std::setprecision(4) << wlk_r << ",\n"
                  << "      \"walk_mont_Mits_s\": " << std::setprecision(4) << (wm ? wm->mits_s : 0.0) << ",\n"
                  << "      \"walk_solinas_Mits_s\": " << std::setprecision(4) << (ws ? ws->mits_s : 0.0) << "\n"
                  << "    }" << (ti + 1 < thread_list.size() ? "," : "") << "\n";
            }
            f << "  ]\n";
        } else {
            f << "\n";
        }
        f << "}\n";
        std::printf("\nWrote CPU baseline JSON to %s\n", json_path.c_str());
    }

    return 0;
}

#endif // P256_CPU_BENCH_NO_MAIN
