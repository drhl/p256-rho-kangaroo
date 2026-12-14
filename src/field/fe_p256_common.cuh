#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace p256 {

using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;

// 256-bit NIST P-256 (secp256r1) field element in 8x u32 little-endian limbs.
// Sloppy invariant: 0 <= v < 2^256; normalized invariant: 0 <= v < p.
// Prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1
//         = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
struct fe_p256 {
    u32 v0, v1, v2, v3, v4, v5, v6, v7;
};

inline constexpr u32 P0_P256 = 0xFFFFFFFFu;
inline constexpr u32 P1_P256 = 0xFFFFFFFFu;
inline constexpr u32 P2_P256 = 0xFFFFFFFFu;
inline constexpr u32 P3_P256 = 0x00000000u;
inline constexpr u32 P4_P256 = 0x00000000u;
inline constexpr u32 P5_P256 = 0x00000000u;
inline constexpr u32 P6_P256 = 0x00000001u;
inline constexpr u32 P7_P256 = 0xFFFFFFFFu;

// R mod p = 2^256 - p = 0x00000000FFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFF000000000000000000000001
inline constexpr u32 R0_P256 = 0x00000001u;
inline constexpr u32 R1_P256 = 0x00000000u;
inline constexpr u32 R2_P256 = 0x00000000u;
inline constexpr u32 R3_P256 = 0xFFFFFFFFu;
inline constexpr u32 R4_P256 = 0xFFFFFFFFu;
inline constexpr u32 R5_P256 = 0xFFFFFFFFu;
inline constexpr u32 R6_P256 = 0xFFFFFFFEu;
inline constexpr u32 R7_P256 = 0x00000000u;

// R^2 mod p = 2^512 mod p
inline constexpr u32 R2_0_P256 = 0x00000003u;
inline constexpr u32 R2_1_P256 = 0x00000000u;
inline constexpr u32 R2_2_P256 = 0xFFFFFFFFu;
inline constexpr u32 R2_3_P256 = 0xFFFFFFFBu;
inline constexpr u32 R2_4_P256 = 0xFFFFFFFEu;
inline constexpr u32 R2_5_P256 = 0xFFFFFFFFu;
inline constexpr u32 R2_6_P256 = 0xFFFFFFFDu;
inline constexpr u32 R2_7_P256 = 0x00000004u;

#ifdef __CUDACC__

// Coalesced split-SoA 256-bit load/store (two 128-bit vector transactions per fe_p256).
__device__ __forceinline__ fe_p256 fe_p256_load_soa(const uint4* __restrict__ ptr, long wid, long stride) {
    uint4 lo = ptr[wid];
    uint4 hi = ptr[wid + stride];
    return fe_p256{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
}

__device__ __forceinline__ void fe_p256_store_soa(uint4* __restrict__ ptr, long wid, long stride, fe_p256 a) {
    ptr[wid]          = make_uint4(a.v0, a.v1, a.v2, a.v3);
    ptr[wid + stride] = make_uint4(a.v4, a.v5, a.v6, a.v7);
}

// Shared-memory split-SoA load/store with 0 bank conflicts (stride = BDIM, two uint4 per element).
__device__ __forceinline__ fe_p256 fe_p256_load_smem(const uint4* __restrict__ base, int slot, int stride) {
    uint4 lo = base[slot];
    uint4 hi = base[slot + stride];
    return fe_p256{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
}

__device__ __forceinline__ void fe_p256_store_smem(uint4* __restrict__ base, int slot, int stride, fe_p256 a) {
    base[slot]          = make_uint4(a.v0, a.v1, a.v2, a.v3);
    base[slot + stride] = make_uint4(a.v4, a.v5, a.v6, a.v7);
}

// Read-only cached table load (contiguous uint4 pair -> single 32 B L2/L1 sector).
__device__ __forceinline__ fe_p256 fe_p256_ldg_tbl(const uint4* __restrict__ tbl, int idx) {
    uint4 lo = __ldg(tbl + (static_cast<long>(idx) << 1));
    uint4 hi = __ldg(tbl + (static_cast<long>(idx) << 1) + 1);
    return fe_p256{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
}

__device__ __forceinline__ bool fe_p256_is_zero(fe_p256 a) {
    return (a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5 | a.v6 | a.v7) == 0u;
}

__device__ __forceinline__ bool fe_p256_eq(fe_p256 a, fe_p256 b) {
    return ((a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) | (a.v3 ^ b.v3) |
            (a.v4 ^ b.v4) | (a.v5 ^ b.v5) | (a.v6 ^ b.v6) | (a.v7 ^ b.v7)) == 0u;
}

__device__ __forceinline__ fe_p256 fe_p256_sel(bool c, fe_p256 a, fe_p256 b) {
    u32 m = c ? 0xFFFFFFFFu : 0u;
    return fe_p256{
        (a.v0 & m) | (b.v0 & ~m), (a.v1 & m) | (b.v1 & ~m),
        (a.v2 & m) | (b.v2 & ~m), (a.v3 & m) | (b.v3 & ~m),
        (a.v4 & m) | (b.v4 & ~m), (a.v5 & m) | (b.v5 & ~m),
        (a.v6 & m) | (b.v6 & ~m), (a.v7 & m) | (b.v7 & ~m)
    };
}

// Branchless normalization: [0, 2^256) -> [0, p).
// Computes t = a - p; if borrow == 0 (a >= p), returns t, else returns a.
__device__ __forceinline__ fe_p256 fe_p256_norm(fe_p256 a) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7, bw;
    asm(
        "sub.cc.u32  %0, %9,  0xFFFFFFFF;\n\t"
        "subc.cc.u32 %1, %10, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2, %11, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %3, %12, 0;\n\t"
        "subc.cc.u32 %4, %13, 0;\n\t"
        "subc.cc.u32 %5, %14, 0;\n\t"
        "subc.cc.u32 %6, %15, 1;\n\t"
        "subc.cc.u32 %7, %16, 0xFFFFFFFF;\n\t"
        "subc.u32    %8, 0,   0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7)
    );
    return fe_p256{
        (a.v0 & bw) | (t0 & ~bw), (a.v1 & bw) | (t1 & ~bw),
        (a.v2 & bw) | (t2 & ~bw), (a.v3 & bw) | (t3 & ~bw),
        (a.v4 & bw) | (t4 & ~bw), (a.v5 & bw) | (t5 & ~bw),
        (a.v6 & bw) | (t6 & ~bw), (a.v7 & bw) | (t7 & ~bw)
    };
}

// Sloppy addition: a, b in [0, 2^256) -> [0, 2^256).
// Folds carry c*(2^256 - p) twice; second fold is mathematically carry-free.
__device__ __forceinline__ fe_p256 fe_p256_add(fe_p256 a, fe_p256 b) {
    u32 s0, s1, s2, s3, s4, s5, s6, s7, c;
    asm(
        "add.cc.u32  %0, %9,  %17;\n\t"
        "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t"
        "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t"
        "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t"
        "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3),
          "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7), "=&r"(c)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7)
    );
    asm(
        "{\n\t"
        ".reg .u32 m, m2, c2;\n\t"
        "sub.u32     m,  0, %8;\n\t"
        "add.u32     m2, m, m;\n\t"
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, m;\n\t"
        "addc.cc.u32 %4, %4, m;\n\t"
        "addc.cc.u32 %5, %5, m;\n\t"
        "addc.cc.u32 %6, %6, m2;\n\t"
        "addc.cc.u32 %7, %7, 0;\n\t"
        "addc.u32    c2, 0,  0;\n\t"
        "sub.u32     m,  0, c2;\n\t"
        "add.u32     m2, m, m;\n\t"
        "add.cc.u32  %0, %0, c2;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, m;\n\t"
        "addc.cc.u32 %4, %4, m;\n\t"
        "addc.cc.u32 %5, %5, m;\n\t"
        "addc.cc.u32 %6, %6, m2;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "}\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3),
          "+&r"(s4), "+&r"(s5), "+&r"(s6), "+&r"(s7)
        : "r"(c)
    );
    return fe_p256{s0, s1, s2, s3, s4, s5, s6, s7};
}

// Fast 1-pass subtraction for normalized b: a in [0, 2^256), b in [0, p) -> [0, 2^256).
// On borrow (bw == 0xFFFFFFFF), adds (p & bw) mod 2^256 in 1 pass (exact, borrow-free).
__device__ __forceinline__ fe_p256 fe_p256_sub_b_norm(fe_p256 a, fe_p256 b) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, bw;
    asm(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
          "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7)
    );
    asm(
        "{\n\t"
        ".reg .u32 c0;\n\t"
        "and.b32     c0, %8, 1;\n\t"
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %8;\n\t"
        "addc.cc.u32 %2, %2, %8;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, c0;\n\t"
        "addc.u32    %7, %7, %8;\n\t"
        "}\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3),
          "+&r"(d4), "+&r"(d5), "+&r"(d6), "+&r"(d7)
        : "r"(bw)
    );
    return fe_p256{d0, d1, d2, d3, d4, d5, d6, d7};
}

// General sloppy subtraction: a, b in [0, 2^256) -> [0, 2^256).
__device__ __forceinline__ fe_p256 fe_p256_sub(fe_p256 a, fe_p256 b) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, bw;
    asm(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
          "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7)
    );
    asm(
        "{\n\t"
        ".reg .u32 c0, m2, bw2;\n\t"
        "and.b32     c0, %8, 1;\n\t"
        "add.u32     m2, %8, %8;\n\t"
        "sub.cc.u32  %0, %0, c0;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, %8;\n\t"
        "subc.cc.u32 %4, %4, %8;\n\t"
        "subc.cc.u32 %5, %5, %8;\n\t"
        "subc.cc.u32 %6, %6, m2;\n\t"
        "subc.cc.u32 %7, %7, 0;\n\t"
        "subc.u32    bw2, 0, 0;\n\t"
        "and.b32     c0, bw2, 1;\n\t"
        "add.u32     m2, bw2, bw2;\n\t"
        "sub.cc.u32  %0, %0, c0;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, bw2;\n\t"
        "subc.cc.u32 %4, %4, bw2;\n\t"
        "subc.cc.u32 %5, %5, bw2;\n\t"
        "subc.cc.u32 %6, %6, m2;\n\t"
        "subc.u32    %7, %7, 0;\n\t"
        "}\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3),
          "+&r"(d4), "+&r"(d5), "+&r"(d6), "+&r"(d7)
        : "r"(bw)
    );
    return fe_p256{d0, d1, d2, d3, d4, d5, d6, d7};
}

// Exact negation for normalized a in [0, p) -> [0, p).
__device__ __forceinline__ fe_p256 fe_p256_neg_norm(fe_p256 a) {
    u32 nz = ((a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5 | a.v6 | a.v7) != 0u) ? 0xFFFFFFFFu : 0u;
    u32 d0, d1, d2, d3, d4, d5, d6, d7;
    asm(
        "sub.cc.u32  %0, 0xFFFFFFFF, %8;\n\t"
        "subc.cc.u32 %1, 0xFFFFFFFF, %9;\n\t"
        "subc.cc.u32 %2, 0xFFFFFFFF, %10;\n\t"
        "subc.cc.u32 %3, 0,          %11;\n\t"
        "subc.cc.u32 %4, 0,          %12;\n\t"
        "subc.cc.u32 %5, 0,          %13;\n\t"
        "subc.cc.u32 %6, 1,          %14;\n\t"
        "subc.u32    %7, 0xFFFFFFFF, %15;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
          "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7)
    );
    return fe_p256{
        d0 & nz, d1 & nz, d2 & nz, d3 & nz,
        d4 & nz, d5 & nz, d6 & nz, d7 & nz
    };
}

// Negation-only (Z/2) canonicalization: xc = x, yc = even(y).
// Valid in BOTH standard and Montgomery domains since p is odd!
__device__ __forceinline__ void canon_neg_p256(
        fe_p256 x, fe_p256 y, fe_p256& xc, fe_p256& yc, u32& changed) {
    xc = x;
    u32 odd = y.v0 & 1u;
    yc = fe_p256_sel(odd != 0u, fe_p256_neg_norm(y), y);
    changed = odd;
}

// Fast 32-bit Murmur3 fmix32 over low 128 bits of x.
__device__ __forceinline__ u32 hash_x32_p256(fe_p256 x) {
    u32 h = x.v0 ^ (x.v1 * 0x9E3779B1u) ^ (x.v2 * 0x85EBCA77u) ^ (x.v3 * 0xC2B2AE3Du);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// ---------------------------------------------------------------------------
// Shared raw 512-bit 8x32 inline PTX multiplication (64 products, 136 PTX)
// and dedicated 36-product 8x32 squaring (28 cross + 8 diag, 93 PTX).
// Explicit early-clobber constraints (+&r / =&r) prevent register aliasing.
// ---------------------------------------------------------------------------
#define P256_MUL_ROW_(r0, r1, r2, r3, r4, r5, r6, r7, r8, ai, b) \
    asm( \
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" \
        "madc.lo.cc.u32 %1, %9, %11, %1;\n\t" \
        "madc.lo.cc.u32 %2, %9, %12, %2;\n\t" \
        "madc.lo.cc.u32 %3, %9, %13, %3;\n\t" \
        "madc.lo.cc.u32 %4, %9, %14, %4;\n\t" \
        "madc.lo.cc.u32 %5, %9, %15, %5;\n\t" \
        "madc.lo.cc.u32 %6, %9, %16, %6;\n\t" \
        "madc.lo.cc.u32 %7, %9, %17, %7;\n\t" \
        "addc.u32       %8, 0,  0;\n\t" \
        "mad.hi.cc.u32  %1, %9, %10, %1;\n\t" \
        "madc.hi.cc.u32 %2, %9, %11, %2;\n\t" \
        "madc.hi.cc.u32 %3, %9, %12, %3;\n\t" \
        "madc.hi.cc.u32 %4, %9, %13, %4;\n\t" \
        "madc.hi.cc.u32 %5, %9, %14, %5;\n\t" \
        "madc.hi.cc.u32 %6, %9, %15, %6;\n\t" \
        "madc.hi.cc.u32 %7, %9, %16, %7;\n\t" \
        "madc.hi.u32    %8, %9, %17, %8;\n\t" \
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), \
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7), "=&r"(r8) \
        : "r"(ai), \
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), \
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7) \
    )

__device__ __forceinline__ void fe_p256_mul512_ptx(
        fe_p256 a, fe_p256 b,
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5, u32& t6, u32& t7,
        u32& t8, u32& t9, u32& t10, u32& t11, u32& t12, u32& t13, u32& t14, u32& t15) {
    asm(
        "mul.lo.u32     %0, %9, %10;\n\t"
        "mul.hi.u32     %1, %9, %10;\n\t"
        "mul.hi.u32     %2, %9, %11;\n\t"
        "mul.hi.u32     %3, %9, %12;\n\t"
        "mul.hi.u32     %4, %9, %13;\n\t"
        "mul.hi.u32     %5, %9, %14;\n\t"
        "mul.hi.u32     %6, %9, %15;\n\t"
        "mul.hi.u32     %7, %9, %16;\n\t"
        "mul.hi.u32     %8, %9, %17;\n\t"
        "mad.lo.cc.u32  %1, %9, %11, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %12, %2;\n\t"
        "madc.lo.cc.u32 %3, %9, %13, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %14, %4;\n\t"
        "madc.lo.cc.u32 %5, %9, %15, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %16, %6;\n\t"
        "madc.lo.cc.u32 %7, %9, %17, %7;\n\t"
        "addc.u32       %8, %8, 0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(t8)
        : "r"(a.v0),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7)
    );
    P256_MUL_ROW_(t1, t2, t3, t4, t5, t6, t7, t8,  t9,  a.v1, b);
    P256_MUL_ROW_(t2, t3, t4, t5, t6, t7, t8, t9,  t10, a.v2, b);
    P256_MUL_ROW_(t3, t4, t5, t6, t7, t8, t9, t10, t11, a.v3, b);
    P256_MUL_ROW_(t4, t5, t6, t7, t8, t9, t10, t11, t12, a.v4, b);
    P256_MUL_ROW_(t5, t6, t7, t8, t9, t10, t11, t12, t13, a.v5, b);
    P256_MUL_ROW_(t6, t7, t8, t9, t10, t11, t12, t13, t14, a.v6, b);
    P256_MUL_ROW_(t7, t8, t9, t10, t11, t12, t13, t14, t15, a.v7, b);
}

#undef P256_MUL_ROW_

__device__ __forceinline__ void fe_p256_sqr512_ptx(
        fe_p256 a,
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5, u32& t6, u32& t7,
        u32& t8, u32& t9, u32& t10, u32& t11, u32& t12, u32& t13, u32& t14, u32& t15) {
    asm(
        // Cross-product row 0: a0 * a[1..7] -> t[1..8]
        "mul.lo.u32     %1,  %16, %17;\n\t"
        "mul.hi.u32     %2,  %16, %17;\n\t"
        "mul.hi.u32     %3,  %16, %18;\n\t"
        "mul.hi.u32     %4,  %16, %19;\n\t"
        "mul.hi.u32     %5,  %16, %20;\n\t"
        "mul.hi.u32     %6,  %16, %21;\n\t"
        "mul.hi.u32     %7,  %16, %22;\n\t"
        "mul.hi.u32     %8,  %16, %23;\n\t"
        "mad.lo.cc.u32  %2,  %16, %18, %2;\n\t"
        "madc.lo.cc.u32 %3,  %16, %19, %3;\n\t"
        "madc.lo.cc.u32 %4,  %16, %20, %4;\n\t"
        "madc.lo.cc.u32 %5,  %16, %21, %5;\n\t"
        "madc.lo.cc.u32 %6,  %16, %22, %6;\n\t"
        "madc.lo.cc.u32 %7,  %16, %23, %7;\n\t"
        "addc.u32       %8,  %8,  0;\n\t"

        // Row 1: a1 * a[2..7] -> t[3..9]
        "mad.lo.cc.u32  %3,  %17, %18, %3;\n\t"
        "madc.lo.cc.u32 %4,  %17, %19, %4;\n\t"
        "madc.lo.cc.u32 %5,  %17, %20, %5;\n\t"
        "madc.lo.cc.u32 %6,  %17, %21, %6;\n\t"
        "madc.lo.cc.u32 %7,  %17, %22, %7;\n\t"
        "madc.lo.cc.u32 %8,  %17, %23, %8;\n\t"
        "addc.u32       %9,  0,   0;\n\t"
        "mad.hi.cc.u32  %4,  %17, %18, %4;\n\t"
        "madc.hi.cc.u32 %5,  %17, %19, %5;\n\t"
        "madc.hi.cc.u32 %6,  %17, %20, %6;\n\t"
        "madc.hi.cc.u32 %7,  %17, %21, %7;\n\t"
        "madc.hi.cc.u32 %8,  %17, %22, %8;\n\t"
        "madc.hi.u32    %9,  %17, %23, %9;\n\t"

        // Row 2: a2 * a[3..7] -> t[5..10]
        "mad.lo.cc.u32  %5,  %18, %19, %5;\n\t"
        "madc.lo.cc.u32 %6,  %18, %20, %6;\n\t"
        "madc.lo.cc.u32 %7,  %18, %21, %7;\n\t"
        "madc.lo.cc.u32 %8,  %18, %22, %8;\n\t"
        "madc.lo.cc.u32 %9,  %18, %23, %9;\n\t"
        "addc.u32       %10, 0,   0;\n\t"
        "mad.hi.cc.u32  %6,  %18, %19, %6;\n\t"
        "madc.hi.cc.u32 %7,  %18, %20, %7;\n\t"
        "madc.hi.cc.u32 %8,  %18, %21, %8;\n\t"
        "madc.hi.cc.u32 %9,  %18, %22, %9;\n\t"
        "madc.hi.u32    %10, %18, %23, %10;\n\t"

        // Row 3: a3 * a[4..7] -> t[7..11]
        "mad.lo.cc.u32  %7,  %19, %20, %7;\n\t"
        "madc.lo.cc.u32 %8,  %19, %21, %8;\n\t"
        "madc.lo.cc.u32 %9,  %19, %22, %9;\n\t"
        "madc.lo.cc.u32 %10, %19, %23, %10;\n\t"
        "addc.u32       %11, 0,   0;\n\t"
        "mad.hi.cc.u32  %8,  %19, %20, %8;\n\t"
        "madc.hi.cc.u32 %9,  %19, %21, %9;\n\t"
        "madc.hi.cc.u32 %10, %19, %22, %10;\n\t"
        "madc.hi.u32    %11, %19, %23, %11;\n\t"

        // Row 4: a4 * a[5..7] -> t[9..12]
        "mad.lo.cc.u32  %9,  %20, %21, %9;\n\t"
        "madc.lo.cc.u32 %10, %20, %22, %10;\n\t"
        "madc.lo.cc.u32 %11, %20, %23, %11;\n\t"
        "addc.u32       %12, 0,   0;\n\t"
        "mad.hi.cc.u32  %10, %20, %21, %10;\n\t"
        "madc.hi.cc.u32 %11, %20, %22, %11;\n\t"
        "madc.hi.u32    %12, %20, %23, %12;\n\t"

        // Row 5: a5 * a[6..7] -> t[11..13]
        "mad.lo.cc.u32  %11, %21, %22, %11;\n\t"
        "madc.lo.cc.u32 %12, %21, %23, %12;\n\t"
        "addc.u32       %13, 0,   0;\n\t"
        "mad.hi.cc.u32  %12, %21, %22, %12;\n\t"
        "madc.hi.u32    %13, %21, %23, %13;\n\t"

        // Row 6: a6 * a7 -> t[13..14]
        "mad.lo.cc.u32  %13, %22, %23, %13;\n\t"
        "madc.hi.u32    %14, %22, %23, 0;\n\t"

        // Double cross-products: t[1..15] = 2 * t[1..14]
        "add.cc.u32     %1,  %1,  %1;\n\t"
        "addc.cc.u32    %2,  %2,  %2;\n\t"
        "addc.cc.u32    %3,  %3,  %3;\n\t"
        "addc.cc.u32    %4,  %4,  %4;\n\t"
        "addc.cc.u32    %5,  %5,  %5;\n\t"
        "addc.cc.u32    %6,  %6,  %6;\n\t"
        "addc.cc.u32    %7,  %7,  %7;\n\t"
        "addc.cc.u32    %8,  %8,  %8;\n\t"
        "addc.cc.u32    %9,  %9,  %9;\n\t"
        "addc.cc.u32    %10, %10, %10;\n\t"
        "addc.cc.u32    %11, %11, %11;\n\t"
        "addc.cc.u32    %12, %12, %12;\n\t"
        "addc.cc.u32    %13, %13, %13;\n\t"
        "addc.cc.u32    %14, %14, %14;\n\t"
        "addc.u32       %15, 0,   0;\n\t"

        // Add diagonal squares a[i]^2 into t[0..15]
        "mul.lo.u32     %0,  %16, %16;\n\t"
        "mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2,  %17, %17, %2;\n\t"
        "madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %18, %18, %4;\n\t"
        "madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %19, %19, %6;\n\t"
        "madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %20, %20, %8;\n\t"
        "madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t"
        "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t"
        "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t"
        "madc.hi.u32    %15, %23, %23, %15;\n\t"
        : "=&r"(t0),  "=&r"(t1),  "=&r"(t2),  "=&r"(t3),
          "=&r"(t4),  "=&r"(t5),  "=&r"(t6),  "=&r"(t7),
          "=&r"(t8),  "=&r"(t9),  "=&r"(t10), "=&r"(t11),
          "=&r"(t12), "=&r"(t13), "=&r"(t14), "=&r"(t15)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7)
    );
}

#endif // __CUDACC__

} // namespace p256
