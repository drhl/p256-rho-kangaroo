#pragma once

// ===========================================================================
// NIST P-256 (secp256r1) Z/2 Equivalence-Class Pollard Kangaroo Common Header
//
// Shared between pure C++20 host code (field/fe_p256_cpu.hpp) and CUDA
// host+device code (field/fe_p256_mont.cuh).
//
// Mathematical formulation (Galbraith-Ruprai PKC 2010 / Z/2 Equivalence-Class
// Kangaroo with canonical even-y Montgomery representatives):
//   Target: Q = d * G with unknown d in [a, a + W), W = 2^b.
//   Midpoint shift: M0 = a + W/2, Q' = Q - M0 * G = k * G, k in [-W/2, W/2).
//   Every walker maintains a normalized Montgomery point P = (x, y) with
//   canonical even y (y.v0 & 1 == 0) and exact linear relation:
//     - Tame walker (is_wild = 0, sigma = 0):   P = delta * G
//     - Wild walker (is_wild = 1, sigma = +/-1): P = sigma * Q' + delta * G
//   where delta is a signed 120-bit integer (packed into 128-bit i128_p256).
//   Tame walkers start stratified across [1, W/2 - 1]; Wild walkers start
//   stratified across [-W/4, +W/4] around Q'.
//   On each step:
//     1. idx = esc ? (K + ((h >> 24) & escmask)) : (h & kmask), h = hash_x32(x)
//     2. P' = P + J[idx] (where J[idx] = s[idx] * G), delta' = delta + s[idx]
//     3. Z/2 canonicalization: if y(P') is odd, P' <- -P', delta' <- -delta',
//        and for Wild walkers sigma' <- -sigma'.
//     4. Stateless deferred 2-cycle escape (identical to P4 Pollard rho):
//        if (esc == 0 && changed && (hash_x32(xc) & kmask) == idx), defer to
//        escape table without modifying (x, y, delta, sigma).
//     5. 22-bit Brent cycle detector (optional instant 1-step escape on hit).
//     6. Distinguished Point (DP): (xc.v0 & dpmask) == 0 && !is_inf(xc, yc)
//        emits a 32-byte DpRecordP256 with 96-bit x tag + 120-bit signed delta.
//   Collision on canonical x yields:
//     - Tame vs Wild: k = sigma_W * (delta_T - delta_W)
//     - Wild vs Wild (sigma_1 == -sigma_2): k = sigma_1 * (delta_2 - delta_1) / 2
//   Every candidate d = M0 + k is independently verified via exact [d]G == Q.
// ===========================================================================

#include "field/fe_p256_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define P256_KANG_HD __host__ __device__ __forceinline__
#else
#define P256_KANG_HD inline
#endif

namespace p256 {
namespace kangaroo {

// Domain-separated default seed ("P256KANG" in ASCII)
inline constexpr uint64_t KANG_DOMAIN_SEED    = 0x503235364B414E47ULL;
inline constexpr uint32_t KANG_DEFAULT_JUMP_K = 64u;
inline constexpr uint32_t KANG_DEFAULT_N_ESC  = 32u;

// DpRecordP256 & walker DistFlags flag bits (packed into top 8 bits of dist_hi_flags)
inline constexpr uint32_t KANG_FLAG_WILD      = 1u << 0; // 0 = Tame, 1 = Wild
inline constexpr uint32_t KANG_FLAG_SIGMA_NEG = 1u << 1; // For Wild: 0 => +Q', 1 => -Q'
inline constexpr uint32_t KANG_FLAG_Y_NEGATED = 1u << 2; // Last step negated y (diagnostic)
inline constexpr uint32_t KANG_FLAG_BRENT_ESC = 1u << 3; // Escaped via Brent filter (diagnostic)
inline constexpr uint32_t KANG_FLAG_RHO_DP    = 1u << 4; // Emitted by Pollard rho DP-writer

// ===========================================================================
// 1. Portable Signed 128-bit Integer (Host C++20 + CUDA Device Bit-Exact)
// ===========================================================================
struct i128_p256 {
    uint64_t lo;
    int64_t  hi;
};

P256_KANG_HD i128_p256 i128_zero() {
    return i128_p256{0ULL, 0LL};
}

P256_KANG_HD i128_p256 i128_from_i64(int64_t v) {
    return i128_p256{static_cast<uint64_t>(v), (v < 0) ? -1LL : 0LL};
}

P256_KANG_HD i128_p256 i128_from_u64(uint64_t v) {
    return i128_p256{v, 0LL};
}

P256_KANG_HD i128_p256 i128_pow2(int b) {
    if (b < 0 || b >= 127) return i128_zero();
    if (b < 64) return i128_p256{1ULL << b, 0LL};
    return i128_p256{0ULL, static_cast<int64_t>(1ULL << (b - 64))};
}

P256_KANG_HD bool i128_is_zero(i128_p256 a) {
    return (a.lo == 0ULL) && (a.hi == 0LL);
}

P256_KANG_HD bool i128_is_neg(i128_p256 a) {
    return a.hi < 0;
}

P256_KANG_HD bool i128_is_even(i128_p256 a) {
    return (a.lo & 1ULL) == 0ULL;
}

P256_KANG_HD bool i128_eq(i128_p256 a, i128_p256 b) {
    return (a.lo == b.lo) && (a.hi == b.hi);
}

P256_KANG_HD bool i128_lt(i128_p256 a, i128_p256 b) {
    if (a.hi != b.hi) return a.hi < b.hi;
    return a.lo < b.lo;
}

P256_KANG_HD i128_p256 i128_add(i128_p256 a, i128_p256 b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t cy = (lo < a.lo) ? 1ULL : 0ULL;
    uint64_t hi = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + cy;
    return i128_p256{lo, static_cast<int64_t>(hi)};
}

P256_KANG_HD i128_p256 i128_sub(i128_p256 a, i128_p256 b) {
    uint64_t lo = a.lo - b.lo;
    uint64_t bw = (a.lo < b.lo) ? 1ULL : 0ULL;
    uint64_t hi = static_cast<uint64_t>(a.hi) - static_cast<uint64_t>(b.hi) - bw;
    return i128_p256{lo, static_cast<int64_t>(hi)};
}

P256_KANG_HD i128_p256 i128_neg(i128_p256 a) {
    uint64_t lo = 0ULL - a.lo;
    uint64_t bw = (a.lo != 0ULL) ? 1ULL : 0ULL;
    uint64_t hi = 0ULL - static_cast<uint64_t>(a.hi) - bw;
    return i128_p256{lo, static_cast<int64_t>(hi)};
}

P256_KANG_HD i128_p256 i128_div2(i128_p256 a) {
    uint64_t lo = (a.lo >> 1) | (static_cast<uint64_t>(a.hi) << 63);
    int64_t  hi = a.hi >> 1; // Arithmetic right shift (standard in C++20)
    return i128_p256{lo, hi};
}

P256_KANG_HD i128_p256 i128_abs(i128_p256 a, bool& was_neg) {
    was_neg = (a.hi < 0);
    return was_neg ? i128_neg(a) : a;
}

P256_KANG_HD double i128_to_double(i128_p256 a) {
    bool neg = false;
    i128_p256 mag = i128_abs(a, neg);
    double v = static_cast<double>(static_cast<uint64_t>(mag.hi)) * 18446744073709551616.0
             + static_cast<double>(mag.lo);
    return neg ? -v : v;
}

P256_KANG_HD i128_p256 i128_from_nonneg_double(double v) {
    if (v <= 0.0) return i128_zero();
    constexpr double TWO64 = 18446744073709551616.0;
    double hi_d = std::floor(v / TWO64);
    uint64_t hi_u = (hi_d >= 9.223372036854775e18)
                  ? 0x7FFFFFFFFFFFFFFFULL
                  : static_cast<uint64_t>(hi_d);
    double rem = v - static_cast<double>(hi_u) * TWO64;
    if (rem < 0.0) rem = 0.0;
    uint64_t lo_u = (rem >= TWO64) ? 0xFFFFFFFFFFFFFFFFULL : static_cast<uint64_t>(rem);
    return i128_p256{lo_u, static_cast<int64_t>(hi_u)};
}

// Multiply non-negative 128-bit integer by 64-bit integer and take >> 64 (for uniform sampling in [0, bound))
P256_KANG_HD i128_p256 i128_mul_u64_shr64(i128_p256 bound, uint64_t r) {
    // bound = (hi << 64) + lo, bound >= 0.
    // Result = floor((bound * r) / 2^64) = hi * r + floor((lo * r) / 2^64).
    // Split 64x64 -> 128 portably without relying on __uint128_t in device code.
    auto mul64_hi_lo = [](uint64_t a, uint64_t b, uint64_t& hi_out, uint64_t& lo_out) {
        uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
        uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
        uint64_t p00 = a0 * b0;
        uint64_t p01 = a0 * b1;
        uint64_t p10 = a1 * b0;
        uint64_t p11 = a1 * b1;
        uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32);
        hi_out = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    };
    uint64_t lo_hi = 0ULL, lo_lo = 0ULL;
    mul64_hi_lo(bound.lo, r, lo_hi, lo_lo);
    (void)lo_lo;
    uint64_t hi_hi = 0ULL, hi_lo = 0ULL;
    mul64_hi_lo(static_cast<uint64_t>(bound.hi), r, hi_hi, hi_lo);
    uint64_t res_lo = hi_lo + lo_hi;
    uint64_t cy = (res_lo < hi_lo) ? 1ULL : 0ULL;
    uint64_t res_hi = hi_hi + cy;
    return i128_p256{res_lo, static_cast<int64_t>(res_hi)};
}

// Pack 56-bit signed dist_hi (giving 120-bit signed distance in [-2^119, 2^119 - 1])
// together with 8-bit flags into one 64-bit word.
P256_KANG_HD uint64_t pack_dist_hi_flags(int64_t dist_hi, uint32_t flags) {
    return (static_cast<uint64_t>(dist_hi) & 0x00FFFFFFFFFFFFFFULL)
         | (static_cast<uint64_t>(flags & 0xFFu) << 56);
}

P256_KANG_HD int64_t unpack_dist_hi(uint64_t packed) {
    return static_cast<int64_t>(packed << 8) >> 8;
}

P256_KANG_HD uint32_t unpack_dist_flags(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 56);
}

inline std::string i128_to_hex(i128_p256 a) {
    bool neg = false;
    i128_p256 mag = i128_abs(a, neg);
    std::ostringstream oss;
    if (neg) oss << "-";
    oss << "0x" << std::hex << std::setfill('0');
    if (mag.hi != 0) {
        oss << static_cast<uint64_t>(mag.hi) << std::setw(16) << mag.lo;
    } else {
        oss << mag.lo;
    }
    return oss.str();
}

// ===========================================================================
// 2. 32-Byte Aligned Distinguished Point Record (Host + GPU Coalesced)
// ===========================================================================
// Exact 32-byte layout (two 128-bit GPU STG.E.128 transactions):
//   - x_hi         : top 64 bits of canonical Mont x (v6 | (v7 << 32))
//   - dist_lo      : bits [63:0] of signed 120-bit distance delta (or Rho step cnt)
//   - dist_hi_flags: bits [55:0] signed dist_hi, bits [63:56] flags
//   - x_lo_hash    : 32-bit Murmur3-finalized mix of v0..v5 -> 96-bit x tag!
//   - walker_id    : 32-bit global walker ID
struct alignas(32) DpRecordP256 {
    uint64_t x_hi;
    uint64_t dist_lo;
    uint64_t dist_hi_flags;
    uint32_t x_lo_hash;
    uint32_t walker_id;

    P256_KANG_HD i128_p256 dist() const {
        return i128_p256{dist_lo, unpack_dist_hi(dist_hi_flags)};
    }
    P256_KANG_HD uint32_t flags() const {
        return unpack_dist_flags(dist_hi_flags);
    }
    P256_KANG_HD bool is_wild() const {
        return (flags() & KANG_FLAG_WILD) != 0u;
    }
    P256_KANG_HD int sigma() const {
        if (!is_wild()) return 0;
        return ((flags() & KANG_FLAG_SIGMA_NEG) != 0u) ? -1 : 1;
    }
};

static_assert(sizeof(DpRecordP256) == 32, "DpRecordP256 must be exactly 32 bytes");
static_assert(alignof(DpRecordP256) == 32, "DpRecordP256 must be 32-byte aligned");

P256_KANG_HD uint32_t dp_x_lo_hash(
        uint32_t v0, uint32_t v1, uint32_t v2,
        uint32_t v3, uint32_t v4, uint32_t v5) {
    uint32_t h = v0
               ^ (v1 * 0x9E3779B1u)
               ^ (v2 * 0x85EBCA77u)
               ^ (v3 * 0xC2B2AE3Du)
               ^ (v4 * 0x27D4EB2Fu)
               ^ (v5 * 0x165667B1u);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

P256_KANG_HD DpRecordP256 make_dp_record_limbs(
        uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
        uint32_t v4, uint32_t v5, uint32_t v6, uint32_t v7,
        i128_p256 dist, uint32_t flags, uint32_t walker_id) {
    DpRecordP256 r{};
    r.x_hi          = static_cast<uint64_t>(v6) | (static_cast<uint64_t>(v7) << 32);
    r.dist_lo       = dist.lo;
    r.dist_hi_flags = pack_dist_hi_flags(dist.hi, flags);
    r.x_lo_hash     = dp_x_lo_hash(v0, v1, v2, v3, v4, v5);
    r.walker_id     = walker_id;
    return r;
}

// ===========================================================================
// 3. Deterministic SplitMix64 (Identical on Host and CUDA Device)
// ===========================================================================
P256_KANG_HD uint64_t kang_splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministic stratified initial scalar for walker `wid` in [0, num_walkers).
// Bit-exact identical between CPU init and GPU k_init_kangaroo_walkers_p256!
//   - Tame (wid < n_tame): u in [1, W/2 - 1]
//   - Wild (wid >= n_tame): v in [-W/4, +W/4]
P256_KANG_HD void kang_initial_offset(
        int bits, uint64_t num_walkers, uint64_t trial_seed, uint64_t wid,
        bool& is_wild_out, i128_p256& offset_out) {
    const uint64_t n_tame = num_walkers / 2ULL;
    const uint64_t n_wild = num_walkers - n_tame;
    const i128_p256 half_W    = i128_pow2(bits - 1); // W / 2
    const i128_p256 quarter_W = i128_pow2(bits - 2); // W / 4

    uint64_t st = trial_seed
                ^ (wid * 0xD1B54A32D192ED03ULL + 0x94D049BB133111EBULL)
                ^ (static_cast<uint64_t>(bits) * 0x9E3779B97F4A7C15ULL);
    uint64_t r_jit = kang_splitmix64(st);

    if (wid < n_tame) {
        is_wild_out = false;
        // Stratified cell [wid / n_tame, (wid + 1) / n_tame) inside [0, W/2)
        // Compute exact 64-bit fraction f = floor(((wid + u01) / n_tame) * 2^64)
        // using simple split-precision arithmetic (100% deterministic integer ops):
        //   cell_q = floor(2^64 / n_tame) -> frac = wid * cell_q + (r_jit % cell_q)
        uint64_t cell_q = (n_tame > 1ULL) ? (0xFFFFFFFFFFFFFFFFULL / n_tame) : 0xFFFFFFFFFFFFFFFFULL;
        uint64_t frac64 = wid * cell_q + ((cell_q > 0ULL) ? (r_jit % cell_q) : 0ULL);
        i128_p256 u = i128_mul_u64_shr64(half_W, frac64);
        if (bits > 65) {
            uint64_t r_lo = kang_splitmix64(st);
            u.lo |= (r_lo & ((1ULL << (bits - 65)) - 1ULL));
        }
        if (i128_is_zero(u)) u = i128_from_u64(1ULL);
        offset_out = u;
    } else {
        is_wild_out = true;
        uint64_t j = wid - n_tame;
        uint64_t cell_q = (n_wild > 1ULL) ? (0xFFFFFFFFFFFFFFFFULL / n_wild) : 0xFFFFFFFFFFFFFFFFULL;
        uint64_t frac64 = j * cell_q + ((cell_q > 0ULL) ? (r_jit % cell_q) : 0ULL);
        // Uniform in [0, W/2), then shift by -W/4 => [-W/4, +W/4)
        i128_p256 v_pos = i128_mul_u64_shr64(half_W, frac64);
        if (bits > 65) {
            uint64_t r_lo = kang_splitmix64(st);
            v_pos.lo |= (r_lo & ((1ULL << (bits - 65)) - 1ULL));
        }
        offset_out = i128_sub(v_pos, quarter_W);
    }
}

// ===========================================================================
// 4. Host Elliptic Curve Helpers (Signed 128-bit Scalar Mul & Key Verification)
// ===========================================================================
inline fe_p256_host i128_nonneg_to_fe_scalar(i128_p256 k) {
    fe_p256_host s = FE_ZERO;
    s.v[0] = static_cast<u32>(k.lo);
    s.v[1] = static_cast<u32>(k.lo >> 32);
    uint64_t hi = static_cast<uint64_t>(k.hi);
    s.v[2] = static_cast<u32>(hi);
    s.v[3] = static_cast<u32>(hi >> 32);
    return s;
}

// Exact [k]G in Montgomery domain for signed 128-bit k.
inline ec_pt_p256 ec_scal_mul_signed_G_mont_h(i128_p256 k) {
    if (i128_is_zero(k)) return ec_pt_p256{FE_ZERO, FE_ZERO};
    bool neg = false;
    i128_p256 mag = i128_abs(k, neg);
    fe_p256_host sc = i128_nonneg_to_fe_scalar(mag);
    ec_pt_p256 pm = ec_scal_mul_G_fast_h(sc, true);
    if (neg && !ec_is_inf_h(pm)) {
        pm.y = fe_neg_norm_h(pm.y);
    }
    return pm;
}

// Independent exact verification of recovered scalar d against target Q (standard domain).
inline bool ec_verify_key_i128_std_h(i128_p256 d, const ec_pt_p256& Q_std) {
    if (i128_is_neg(d) || i128_is_zero(d)) {
        return i128_is_zero(d) && ec_is_inf_h(Q_std);
    }
    fe_p256_host sc = i128_nonneg_to_fe_scalar(d);
    ec_pt_p256 cand = ec_scal_mul_G_fast_h(sc, false);
    return fe_eq_h(cand.x, Q_std.x) && fe_eq_h(cand.y, Q_std.y);
}

// ===========================================================================
// 5. Kangaroo Configuration & Cryptographically Derived Jump Table
// ===========================================================================
struct KangarooConfig {
    int      bits                 = 32;
    uint32_t jump_k               = KANG_DEFAULT_JUMP_K; // power of 2 in [64, 16384]
    uint32_t n_esc                = KANG_DEFAULT_N_ESC;  // power of 2 in [8, 64]
    uint32_t dp_bits              = 0u;                  // 0 => auto-select
    uint64_t num_walkers          = 256ULL;              // total m (50% Tame, 50% Wild)
    double   diff_frac            = 0.10;                // target diffusion radius / W
    uint64_t table_seed           = KANG_DOMAIN_SEED;
    bool     enable_brent_escape  = true;
};

inline bool is_power_of_two_u32(uint32_t x) {
    return (x != 0u) && ((x & (x - 1u)) == 0u);
}

// Compute mean jump size s_bar tuned to Z/2 equivalence-class diffusion:
//   expected steps/walker t_exp = max(1, 1.25 * sqrt(W) / m)
//   diffusion radius sqrt(t_exp) * s_bar = diff_frac * W  (default diff_frac = 0.10)
// Clamped to [64, W/16] so jumps are large enough to eliminate small-integer self-loops
// while keeping walkers smoothly distributed inside [0, W/2] and [-W/4, +W/4].
inline i128_p256 compute_mean_jump_s(int bits, uint64_t num_walkers, double diff_frac = 0.10) {
    const double W_d     = std::ldexp(1.0, bits);
    const double sqrtW_d = std::ldexp(1.0, bits / 2) * ((bits & 1) ? 1.4142135623730951 : 1.0);
    const double m_d     = static_cast<double>(std::max<uint64_t>(num_walkers, 2ULL));
    const double t_exp   = std::max(1.0, (1.25 * sqrtW_d) / m_d);
    double ms_d          = (diff_frac * W_d) / std::sqrt(t_exp);
    const double max_ms  = std::max(64.0, W_d / 16.0);
    if (ms_d < 64.0) ms_d = 64.0;
    if (ms_d > max_ms) ms_d = max_ms;
    i128_p256 ms = i128_from_nonneg_double(ms_d);
    if (i128_lt(ms, i128_from_u64(64ULL))) ms = i128_from_u64(64ULL);
    return ms;
}

// Auto-select DP bits d so DP tail (m * 2^d) <= 0.10 * sqrt(W) while avoiding excessive DPs.
inline uint32_t auto_select_dp_bits(int bits, uint64_t num_walkers) {
    const double sqrtW_d = std::ldexp(1.0, bits / 2) * ((bits & 1) ? 1.4142135623730951 : 1.0);
    const double m_d     = static_cast<double>(std::max<uint64_t>(num_walkers, 2ULL));
    // Target tail m * 2^d <= 0.08 * sqrt(W)
    double max_inv_theta = (0.08 * sqrtW_d) / m_d;
    int d = (max_inv_theta >= 4.0) ? static_cast<int>(std::floor(std::log2(max_inv_theta))) : 2;
    // Also ensure total expected DPs ~ 1.3 * sqrt(W) / 2^d <= 4,000,000 (keeps host RAM modest)
    int d_min_ram = 2;
    if (1.3 * sqrtW_d > 4.0e6) {
        d_min_ram = static_cast<int>(std::ceil(std::log2((1.3 * sqrtW_d) / 4.0e6)));
    }
    if (d < d_min_ram) d = d_min_ram;
    if (d < 2) d = 2;
    if (d > 28) d = 28;
    return static_cast<uint32_t>(d);
}

struct KangarooJumpTable {
    uint32_t K     = KANG_DEFAULT_JUMP_K;
    uint32_t n_esc = KANG_DEFAULT_N_ESC;
    i128_p256 mean_s{};
    std::vector<i128_p256>  jump_s;        // length K + n_esc
    std::vector<ec_pt_p256> jump_pts_mont; // length K + n_esc, normalized Montgomery domain
};

inline KangarooJumpTable build_jump_table(const KangarooConfig& cfg) {
    KangarooJumpTable tbl{};
    tbl.K      = is_power_of_two_u32(cfg.jump_k) ? cfg.jump_k : KANG_DEFAULT_JUMP_K;
    tbl.n_esc  = is_power_of_two_u32(cfg.n_esc)  ? cfg.n_esc  : KANG_DEFAULT_N_ESC;
    tbl.mean_s = compute_mean_jump_s(cfg.bits, cfg.num_walkers, cfg.diff_frac);

    const uint32_t total = tbl.K + tbl.n_esc;
    tbl.jump_s.resize(total);
    tbl.jump_pts_mont.resize(total);

    // 2 * mean_s upper bound for uniform pseudo-random jumps in [1, 2*mean_s]
    const i128_p256 two_mean_s = i128_add(tbl.mean_s, tbl.mean_s);

    uint64_t st = cfg.table_seed
                ^ (static_cast<uint64_t>(cfg.bits) * 0x9E3779B97F4A7C15ULL)
                ^ (static_cast<uint64_t>(tbl.K) << 32)
                ^ static_cast<uint64_t>(tbl.n_esc);

    for (uint32_t i = 0; i < total; ++i) {
        // Domain-separated per-index derivation ensuring strictly positive, distinct jumps
        uint64_t r = kang_splitmix64(st);
        i128_p256 s = i128_add(i128_mul_u64_shr64(two_mean_s, r), i128_from_u64(1ULL));
        if (two_mean_s.hi > 0LL) {
            // Fill low sub-64-bit entropy if 2*mean_s exceeds 2^64
            uint64_t r_lo = kang_splitmix64(st);
            int extra_bits = 0;
            uint64_t tmp_hi = static_cast<uint64_t>(two_mean_s.hi);
            while (tmp_hi > 0ULL && extra_bits < 63) { tmp_hi >>= 1; extra_bits++; }
            if (extra_bits > 0) {
                i128_p256 jitter = i128_from_u64(r_lo & ((1ULL << extra_bits) - 1ULL));
                i128_p256 cand = i128_add(s, jitter);
                if (i128_lt(cand, i128_add(two_mean_s, i128_from_u64(1ULL)))) s = cand;
            }
        }
        // Guarantee uniqueness against prior entries
        for (uint32_t attempt = 0; attempt < 16u; ++attempt) {
            bool dup = false;
            for (uint32_t j = 0; j < i; ++j) {
                if (i128_eq(tbl.jump_s[j], s)) { dup = true; break; }
            }
            if (!dup) break;
            s = i128_add(s, i128_from_u64(1ULL));
        }
        tbl.jump_s[i]        = s;
        tbl.jump_pts_mont[i] = ec_scal_mul_signed_G_mont_h(s);
    }
    return tbl;
}

// ===========================================================================
// 6. Bit-Exact CPU Reference Walker State & Step (Mirrors GPU P4 Kangaroo)
// ===========================================================================
struct KangarooWalkerCpu {
    fe_p256_host x;
    fe_p256_host y;
    u32          meta;
    i128_p256    dist;
    uint32_t     flags;
    uint32_t     walker_id;
    uint8_t      trap_flag;
};

inline ec_pt_p256 compute_shifted_target_mont_h(
        const ec_pt_p256& Q_std, i128_p256 base_a, int bits, i128_p256& midpoint_out) {
    midpoint_out = i128_add(base_a, i128_pow2(bits - 1));
    ec_pt_p256 Q_mont{fe_to_mont_h(Q_std.x), fe_to_mont_h(Q_std.y)};
    ec_pt_p256 neg_M0_G = ec_scal_mul_signed_G_mont_h(i128_neg(midpoint_out));
    return ec_add_h<true>(Q_mont, neg_M0_G);
}

inline void init_kangaroo_walkers_cpu(
        const KangarooConfig& cfg,
        const ec_pt_p256& Q_shifted_mont,
        uint64_t trial_seed,
        std::vector<KangarooWalkerCpu>& out) {
    out.resize(static_cast<size_t>(cfg.num_walkers));
    for (uint64_t wid = 0; wid < cfg.num_walkers; ++wid) {
        bool is_wild = false;
        i128_p256 off{};
        kang_initial_offset(cfg.bits, cfg.num_walkers, trial_seed, wid, is_wild, off);

        ec_pt_p256 pt = ec_scal_mul_signed_G_mont_h(off);
        if (is_wild) {
            pt = ec_add_h<true>(Q_shifted_mont, pt);
        }

        CanonNegResult cr = canon_neg_h(pt.x, pt.y);
        i128_p256 dist = off;
        uint32_t flags = is_wild ? KANG_FLAG_WILD : 0u;
        if (cr.changed != 0u) {
            dist = i128_neg(dist);
            if (is_wild) flags |= KANG_FLAG_SIGMA_NEG;
        }

        KangarooWalkerCpu w{};
        w.x         = cr.xc;
        w.y         = cr.yc;
        w.meta      = pack_meta_h(0u, cr.xc.v[0] & 0x3FFFFFu, 0u, 0u);
        w.dist      = dist;
        w.flags     = flags;
        w.walker_id = static_cast<uint32_t>(wid);
        w.trap_flag = 0u;
        out[static_cast<size_t>(wid)] = w;
    }
}

// Single step of Z/2 equivalence-class Kangaroo on CPU (bit-exact mirror of GPU kernel).
// Returns true and populates `dp_out` iff a Distinguished Point is emitted on this step.
inline bool kangaroo_step_cpu(
        KangarooWalkerCpu& w,
        const KangarooJumpTable& tbl,
        u32 dpmask,
        bool enable_brent_escape,
        DpRecordP256& dp_out) {
    const u32 kmask   = tbl.K - 1u;
    const u32 escmask = tbl.n_esc - 1u;
    const u32 esc     = unpack_esc_h(w.meta);
    const u32 h       = hash_x32_h(w.x);
    const u32 idx     = esc ? (tbl.K + ((h >> 24) & escmask)) : (h & kmask);

    const ec_pt_p256 nxt = ec_add_h<true>(ec_pt_p256{w.x, w.y}, tbl.jump_pts_mont[idx]);
    const CanonNegResult cr = canon_neg_h(nxt.x, nxt.y);

    const u32 h_new = hash_x32_h(cr.xc);
    const bool trigger_esc = (esc == 0u) && (cr.changed != 0u) && ((h_new & kmask) == idx);

    if (trigger_esc) {
        w.meta |= 1u;
        return false;
    }

    // Update signed 128-bit distance and Z/2 Wild sign sigma
    i128_p256 ndist = i128_add(w.dist, tbl.jump_s[idx]);
    uint32_t nflags = w.flags & (KANG_FLAG_WILD | KANG_FLAG_SIGMA_NEG);
    if (cr.changed != 0u) {
        ndist = i128_neg(ndist);
        if ((nflags & KANG_FLAG_WILD) != 0u) {
            nflags ^= KANG_FLAG_SIGMA_NEG;
        }
    }

    // 22-bit Brent cycle detector (identical to P4; optional 1-step escape on hit)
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
        dp_out = make_dp_record_limbs(
            cr.xc.v[0], cr.xc.v[1], cr.xc.v[2], cr.xc.v[3],
            cr.xc.v[4], cr.xc.v[5], cr.xc.v[6], cr.xc.v[7],
            ndist, rec_flags, w.walker_id);
        return true;
    }
    return false;
}

// ===========================================================================
// 7. Fast Open-Addressing Host DP Hash Table & Z/2 Collision Resolver
// ===========================================================================
enum class CollisionKind : uint8_t {
    None = 0,
    TameWild = 1,
    WildWildOppSign = 2
};

struct DpResolveResult {
    bool          solved                       = false;
    CollisionKind kind                         = CollisionKind::None;
    i128_p256     recovered_d                  = i128_zero();
    uint64_t      total_dps_seen               = 0ULL;
    uint64_t      unique_dps_stored            = 0ULL;
    uint64_t      same_herd_collisions         = 0ULL;
    uint64_t      tame_wild_checks             = 0ULL;
    uint64_t      wild_wild_opp_sign_checks    = 0ULL;
    uint64_t      false_tag_rejections         = 0ULL;
};

class DpCollectorP256 {
public:
    DpCollectorP256(
            const ec_pt_p256& Q_std,
            i128_p256 base_a,
            int bits,
            size_t initial_pow2_cap = (1u << 16))
        : Q_std_(Q_std),
          base_a_(base_a),
          bits_(bits),
          midpoint_(i128_add(base_a, i128_pow2(bits - 1))),
          upper_bound_(i128_add(base_a, i128_pow2(bits))) {
        size_t cap = 1024;
        while (cap < initial_pow2_cap) cap <<= 1;
        slots_.resize(cap);
        occupied_.assign(cap, 0u);
        mask_ = cap - 1;
    }

    // Insert a single DP record and attempt Z/2 collision resolution.
    // Returns true iff the exact private key d was recovered and verified via [d]G == Q.
    bool insert_and_resolve(const DpRecordP256& rec) {
        res_.total_dps_seen++;
        if (res_.solved) return true;

        // Grow open-addressing table at >65% load factor
        if ((res_.unique_dps_stored + 1ULL) * 10ULL >= slots_.size() * 65ULL / 10ULL) {
            rehash(slots_.size() << 1);
        }

        size_t idx = hash_key(rec.x_hi, rec.x_lo_hash) & mask_;
        while (occupied_[idx] != 0u) {
            const DpRecordP256& ex = slots_[idx];
            if (ex.x_hi == rec.x_hi && ex.x_lo_hash == rec.x_lo_hash) {
                if (try_resolve_pair(rec, ex)) {
                    return true;
                }
                // Keep existing representative (both walkers share the same canonical point;
                // replacing Tame with Wild or vice versa is unnecessary since we already checked them).
                return false;
            }
            idx = (idx + 1) & mask_;
        }

        slots_[idx]    = rec;
        occupied_[idx] = 1u;
        res_.unique_dps_stored++;
        return false;
    }

    bool insert_batch(const DpRecordP256* recs, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            if (insert_and_resolve(recs[i])) return true;
        }
        return false;
    }

    const DpResolveResult& result() const { return res_; }
    size_t table_capacity() const { return slots_.size(); }

private:
    static inline uint64_t hash_key(uint64_t x_hi, uint32_t x_lo_hash) {
        uint64_t h = x_hi ^ (static_cast<uint64_t>(x_lo_hash) * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    }

    void rehash(size_t new_cap) {
        std::vector<DpRecordP256> old_slots = std::move(slots_);
        std::vector<uint8_t> old_occ = std::move(occupied_);
        slots_.assign(new_cap, DpRecordP256{});
        occupied_.assign(new_cap, 0u);
        mask_ = new_cap - 1;
        for (size_t i = 0; i < old_slots.size(); ++i) {
            if (old_occ[i] == 0u) continue;
            size_t idx = hash_key(old_slots[i].x_hi, old_slots[i].x_lo_hash) & mask_;
            while (occupied_[idx] != 0u) idx = (idx + 1) & mask_;
            slots_[idx] = old_slots[i];
            occupied_[idx] = 1u;
        }
    }

    bool check_candidate_k(i128_p256 cand_k, CollisionKind kind) {
        // Test d = midpoint + cand_k (and midpoint - cand_k as defense-in-depth)
        const i128_p256 candidates[2] = {
            i128_add(midpoint_, cand_k),
            i128_sub(midpoint_, cand_k)
        };
        for (int c = 0; c < 2; ++c) {
            const i128_p256 d = candidates[c];
            if (!i128_lt(d, base_a_) && i128_lt(d, upper_bound_)) {
                if (ec_verify_key_i128_std_h(d, Q_std_)) {
                    res_.solved      = true;
                    res_.kind        = kind;
                    res_.recovered_d = d;
                    return true;
                }
            }
        }
        return false;
    }

    bool try_resolve_pair(const DpRecordP256& a, const DpRecordP256& b) {
        const bool wa = a.is_wild();
        const bool wb = b.is_wild();
        const i128_p256 da = a.dist();
        const i128_p256 db = b.dist();

        if (wa != wb) {
            // Tame vs Wild:
            //   delta_T * G = sigma_W * Q' + delta_W * G
            //   => k = sigma_W * (delta_T - delta_W)
            res_.tame_wild_checks++;
            const int sig_w      = wa ? a.sigma() : b.sigma();
            const i128_p256 d_t  = wa ? db : da;
            const i128_p256 d_w  = wa ? da : db;
            i128_p256 diff       = i128_sub(d_t, d_w);
            i128_p256 cand_k     = (sig_w < 0) ? i128_neg(diff) : diff;
            if (check_candidate_k(cand_k, CollisionKind::TameWild)) {
                return true;
            }
            res_.false_tag_rejections++;
            return false;
        }

        if (wa && wb) {
            const int sa = a.sigma();
            const int sb = b.sigma();
            if (sa == -sb) {
                // Wild vs Wild with opposite Q' sign:
                //   sa * Q' + da * G = -sa * Q' + db * G
                //   => 2 * sa * k = db - da  =>  k = sa * (db - da) / 2
                res_.wild_wild_opp_sign_checks++;
                i128_p256 diff = i128_sub(db, da);
                if (i128_is_even(diff)) {
                    i128_p256 half   = i128_div2(diff);
                    i128_p256 cand_k = (sa < 0) ? i128_neg(half) : half;
                    if (check_candidate_k(cand_k, CollisionKind::WildWildOppSign)) {
                        return true;
                    }
                }
                res_.false_tag_rejections++;
                return false;
            }
        }

        res_.same_herd_collisions++;
        return false;
    }

    ec_pt_p256 Q_std_;
    i128_p256  base_a_;
    int        bits_;
    i128_p256  midpoint_;
    i128_p256  upper_bound_;
    std::vector<DpRecordP256> slots_;
    std::vector<uint8_t>      occupied_;
    size_t                    mask_ = 0;
    DpResolveResult           res_{};
};

// ===========================================================================
// 8. Empirical Audit Statistics (Mean, SD, 95% Bootstrap CI, Rayleigh KS / Lilliefors)
// ===========================================================================
// NOTE ON DISTRIBUTION & LILLIEFORS CALIBRATION:
//   (1) Testing empirical ratios against a Rayleigh CDF whose scale is estimated
//       from the same sample mean is a descriptive goodness-of-fit diagnostic
//       subject to Lilliefors estimation bias (the fixed-parameter asymptotic
//       Kolmogorov p-value `rayleigh_ks_p_approx` is anti-conservative). We
//       therefore compute a deterministic 2000-trial parametric Lilliefors
//       Monte Carlo p-value (`rayleigh_ks_p_lilliefors`) by re-estimating the
//       sample mean inside every synthetic Rayleigh replicate.
//   (2) Parallel Z/2 Kangaroo over uniformly random keys d in [0, W) is NOT a
//       pure fixed-scale Rayleigh distribution: the overlap between Tame
//       [0, W/2] and Wild [k - W/4, k + W/4] varies with |k| in [0, W/2],
//       producing a scale-mixture (plus finite DP tail m*2^d and batch
//       quantization) whose expected sd/mean sits slightly above 0.5227.
inline constexpr const char* KANG_KS_METHOD_NOTE =
    "Descriptive goodness-of-fit check against a mean-matched Rayleigh CDF: "
    "rayleigh_ks_p_approx uses the fixed-parameter Kolmogorov survival formula "
    "(subject to Lilliefors estimation bias when mean_c is estimated from the sample); "
    "rayleigh_ks_p_lilliefors provides a 2000-trial parametric Lilliefors Monte Carlo "
    "p-value. Parallel Z/2 Kangaroo over uniform keys d in [0, W) also exhibits "
    "scale-mixture dispersion over |k| in [0, W/2] plus finite DP-tail/batch "
    "quantization, so empirical sd/mean is expected slightly above pure Rayleigh (0.5227).";

struct KangarooAuditStats {
    size_t n                     = 0;
    double mean_c                = 0.0;
    double median_c              = 0.0;
    double sd_c                  = 0.0;
    double min_c                 = 0.0;
    double max_c                 = 0.0;
    double sd_over_mean          = 0.0; // Pure fixed-scale Rayleigh = sqrt(4/pi - 1) = 0.522723
    double ci95_norm_lo          = 0.0;
    double ci95_norm_hi          = 0.0;
    double ci95_boot_lo          = 0.0;
    double ci95_boot_hi          = 0.0;
    double rayleigh_ks_D         = 0.0;
    double rayleigh_ks_p_approx  = 0.0; // Uncalibrated fixed-parameter Kolmogorov formula (descriptive only)
    double rayleigh_ks_p_lilliefors = 1.0; // 2000-trial parametric Lilliefors Monte Carlo p-value
    const char* ks_note          = KANG_KS_METHOD_NOTE;
};

inline double rayleigh_ks_stat_mean_matched(const std::vector<double>& sorted_pos, double mean_val) {
    constexpr double PI_OVER_4 = 0.78539816339744830962;
    const size_t n = sorted_pos.size();
    if (n == 0 || mean_val <= 0.0) return 0.0;
    double maxD = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n);
    const double inv_m = 1.0 / mean_val;
    for (size_t i = 0; i < n; ++i) {
        double x = sorted_pos[i] * inv_m;
        double cdf = 1.0 - std::exp(-PI_OVER_4 * x * x);
        double emp_hi = static_cast<double>(i + 1) * inv_n;
        double emp_lo = static_cast<double>(i) * inv_n;
        double d1 = std::fabs(emp_hi - cdf);
        double d2 = std::fabs(cdf - emp_lo);
        if (d1 > maxD) maxD = d1;
        if (d2 > maxD) maxD = d2;
    }
    return maxD;
}

inline KangarooAuditStats compute_audit_stats(const std::vector<double>& ratios) {
    KangarooAuditStats st{};
    const size_t n = ratios.size();
    st.n = n;
    st.ks_note = KANG_KS_METHOD_NOTE;
    if (n == 0) return st;

    std::vector<double> sorted = ratios;
    std::sort(sorted.begin(), sorted.end());
    st.min_c    = sorted.front();
    st.max_c    = sorted.back();
    st.median_c = (n & 1u) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);

    double sum = 0.0;
    for (double v : ratios) sum += v;
    st.mean_c = sum / static_cast<double>(n);

    if (n > 1) {
        double sq = 0.0;
        for (double v : ratios) {
            double d = v - st.mean_c;
            sq += d * d;
        }
        st.sd_c = std::sqrt(sq / static_cast<double>(n - 1));
    }
    st.sd_over_mean = (st.mean_c > 0.0) ? (st.sd_c / st.mean_c) : 0.0;

    const double se = (n > 1) ? (st.sd_c / std::sqrt(static_cast<double>(n))) : 0.0;
    st.ci95_norm_lo = st.mean_c - 1.959964 * se;
    st.ci95_norm_hi = st.mean_c + 1.959964 * se;

    // Deterministic 2000-resample percentile bootstrap 95% CI
    constexpr int B = 2000;
    std::vector<double> bmeans(B);
    uint64_t rng = 0xB007572A9000256ULL ^ static_cast<uint64_t>(n);
    for (int b = 0; b < B; ++b) {
        double bs = 0.0;
        for (size_t i = 0; i < n; ++i) {
            size_t pick = static_cast<size_t>(kang_splitmix64(rng) % n);
            bs += ratios[pick];
        }
        bmeans[b] = bs / static_cast<double>(n);
    }
    std::sort(bmeans.begin(), bmeans.end());
    st.ci95_boot_lo = bmeans[static_cast<size_t>(0.025 * B)];
    st.ci95_boot_hi = bmeans[static_cast<size_t>(0.975 * B)];

    // Descriptive one-sample KS statistic against Rayleigh CDF with scale matched to sample mean:
    //   F(x) = 1 - exp(-(pi / 4) * (x / mean_c)^2)
    const double maxD = rayleigh_ks_stat_mean_matched(sorted, st.mean_c);
    st.rayleigh_ks_D = maxD;
    // Fixed-parameter asymptotic Kolmogorov survival approximation (subject to Lilliefors bias)
    const double sqn = std::sqrt(static_cast<double>(n));
    const double lam = (sqn + 0.12 + 0.11 / sqn) * maxD;
    double p_ks = 0.0;
    for (int k = 1; k <= 10; ++k) {
        double term = 2.0 * std::exp(-2.0 * static_cast<double>(k * k) * lam * lam);
        p_ks += (k & 1) ? term : -term;
    }
    if (p_ks < 0.0) p_ks = 0.0;
    if (p_ks > 1.0) p_ks = 1.0;
    st.rayleigh_ks_p_approx = p_ks;

    // Empirical Lilliefors-calibrated parametric Monte Carlo p-value (2000 synthetic Rayleigh draws)
    if (n >= 2 && st.mean_c > 0.0) {
        constexpr int L_TRIALS = 2000;
        std::vector<double> syn(n);
        uint64_t lrng = 0x1111EF025A256ULL ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
        int exceed = 0;
        for (int t = 0; t < L_TRIALS; ++t) {
            double s_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double u = (static_cast<double>(kang_splitmix64(lrng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double x = std::sqrt(-2.0 * std::log(u));
                syn[i] = x;
                s_sum += x;
            }
            std::sort(syn.begin(), syn.end());
            double d_syn = rayleigh_ks_stat_mean_matched(syn, s_sum / static_cast<double>(n));
            if (d_syn >= maxD) exceed++;
        }
        st.rayleigh_ks_p_lilliefors = static_cast<double>(exceed + 1) / static_cast<double>(L_TRIALS + 1);
    } else {
        st.rayleigh_ks_p_lilliefors = 1.0;
    }
    return st;
}

} // namespace kangaroo
} // namespace p256
