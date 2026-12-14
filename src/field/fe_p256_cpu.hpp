#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>

namespace p256 {

using u32 = uint32_t;
using u64 = uint64_t;

struct fe_p256_host {
    u32 v[8];
};

// ===========================================================================
// Exact NIST P-256 (secp256r1 / prime256v1) FIPS 186-4 Constants (LE 8x u32)
//   E: y^2 = x^3 - 3x + b (mod p)
//   p = 2^256 - 2^224 + 2^192 + 2^96 - 1
//   -p^{-1} === 1 (mod 2^96)
// ===========================================================================
inline constexpr fe_p256_host P_FE{{
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000001u, 0xFFFFFFFFu
}};

inline constexpr fe_p256_host N_FE{{
    0xFC632551u, 0xF3B9CAC2u, 0xA7179E84u, 0xBCE6FAADu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu
}};

inline constexpr fe_p256_host B_FE{{
    0x27D2604Bu, 0x3BCE3C3Eu, 0xCC53B0F6u, 0x651D06B0u,
    0x769886BCu, 0xB3EBBD55u, 0xAA3A93E7u, 0x5AC635D8u
}};

inline constexpr fe_p256_host GX_FE{{
    0xD898C296u, 0xF4A13945u, 0x2DEB33A0u, 0x77037D81u,
    0x63A440F2u, 0xF8BCE6E5u, 0xE12C4247u, 0x6B17D1F2u
}};

inline constexpr fe_p256_host GY_FE{{
    0x37BF51F5u, 0xCBB64068u, 0x6B315ECEu, 0x2BCE3357u,
    0x7C0F9E16u, 0x8EE7EB4Au, 0xFE1A7F9Bu, 0x4FE342E2u
}};

// Reference [2]G and [3]G verified against NIST P-256 FIPS 186-4
inline constexpr fe_p256_host G2X_FE{{
    0x47669978u, 0xA60B48FCu, 0x77F21B35u, 0xC08969E2u,
    0x04B51AC3u, 0x8A523803u, 0x8D034F7Eu, 0x7CF27B18u
}};

inline constexpr fe_p256_host G2Y_FE{{
    0x227873D1u, 0x9E04B79Du, 0x3CE98229u, 0xBA7DADE6u,
    0x9F7430DBu, 0x293D9AC6u, 0xDB8ED040u, 0x07775510u
}};

inline constexpr fe_p256_host G3X_FE{{
    0xC6E7FD6Cu, 0xFB41661Bu, 0xEFADA985u, 0xE6C6B721u,
    0x1D4BF165u, 0xC8F7EF95u, 0xA6330A44u, 0x5ECBE4D1u
}};

inline constexpr fe_p256_host G3Y_FE{{
    0xA27D5032u, 0x9A79B127u, 0x384FB83Du, 0xD82AB036u,
    0x1A64A2ECu, 0x374B06CEu, 0x4998FF7Eu, 0x8734640Cu
}};

// Montgomery domain constants: R = 2^256 mod p, R^2 = 2^512 mod p
inline constexpr fe_p256_host R_MOD_P_FE{{
    0x00000001u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu, 0x00000000u
}};

inline constexpr fe_p256_host R2_MOD_P_FE{{
    0x00000003u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFBu,
    0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFDu, 0x00000004u
}};

inline constexpr fe_p256_host FE_ZERO{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
inline constexpr fe_p256_host FE_ONE {{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};

// ---------------------------------------------------------------------------
// Basic helpers & formatting
// ---------------------------------------------------------------------------
inline constexpr bool fe_is_zero_h(const fe_p256_host& a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] |
            a.v[4] | a.v[5] | a.v[6] | a.v[7]) == 0u;
}

inline constexpr bool fe_eq_h(const fe_p256_host& a, const fe_p256_host& b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) | (a.v[3] ^ b.v[3]) |
            (a.v[4] ^ b.v[4]) | (a.v[5] ^ b.v[5]) | (a.v[6] ^ b.v[6]) | (a.v[7] ^ b.v[7])) == 0u;
}

inline constexpr bool fe_lt_h(const fe_p256_host& a, const fe_p256_host& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

inline std::string fe_to_hex(const fe_p256_host& a) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill('0');
    for (int i = 7; i >= 0; --i) {
        oss << std::setw(8) << a.v[i];
    }
    return oss.str();
}

// ---------------------------------------------------------------------------
// Shared additive/normalization primitives (bit-exact mirror of GPU PTX)
// ---------------------------------------------------------------------------
inline fe_p256_host fe_norm_h(const fe_p256_host& a) {
    u32 t[8];
    u64 bw = 0;
    for (int i = 0; i < 8; ++i) {
        u64 av = a.v[i];
        u64 pv = static_cast<u64>(P_FE.v[i]) + bw;
        t[i] = static_cast<u32>(av - pv);
        bw = (av < pv) ? 1ULL : 0ULL;
    }
    u32 m = bw ? 0xFFFFFFFFu : 0u; // if a < p (borrow), pick a; else pick t = a - p
    fe_p256_host r{};
    for (int i = 0; i < 8; ++i) r.v[i] = (a.v[i] & m) | (t[i] & ~m);
    return r;
}

inline fe_p256_host fe_add_h(const fe_p256_host& a, const fe_p256_host& b) {
    fe_p256_host r{};
    u64 c = 0;
    for (int i = 0; i < 8; ++i) {
        u64 s = static_cast<u64>(a.v[i]) + b.v[i] + c;
        r.v[i] = static_cast<u32>(s);
        c = s >> 32;
    }
    if (c) {
        u64 c2 = 0;
        for (int i = 0; i < 8; ++i) {
            u64 s = static_cast<u64>(r.v[i]) + R_MOD_P_FE.v[i] + c2;
            r.v[i] = static_cast<u32>(s);
            c2 = s >> 32;
        }
        if (c2) {
            u64 c3 = 0;
            for (int i = 0; i < 8; ++i) {
                u64 s = static_cast<u64>(r.v[i]) + R_MOD_P_FE.v[i] + c3;
                r.v[i] = static_cast<u32>(s);
                c3 = s >> 32;
            }
        }
    }
    return r;
}

// Fast subtraction: a in [0, 2^256), b in [0, p) -> [0, 2^256).
// On borrow, adds p mod 2^256 (guaranteed borrow-free equivalent to d - (2^256 - p)).
inline fe_p256_host fe_sub_b_norm_h(const fe_p256_host& a, const fe_p256_host& b) {
    fe_p256_host r{};
    u64 bw = 0;
    for (int i = 0; i < 8; ++i) {
        u64 av = a.v[i];
        u64 bv = static_cast<u64>(b.v[i]) + bw;
        r.v[i] = static_cast<u32>(av - bv);
        bw = (av < bv) ? 1ULL : 0ULL;
    }
    if (bw) {
        u64 c = 0;
        for (int i = 0; i < 8; ++i) {
            u64 s = static_cast<u64>(r.v[i]) + P_FE.v[i] + c;
            r.v[i] = static_cast<u32>(s);
            c = s >> 32;
        }
    }
    return r;
}

// General sloppy subtraction: a, b in [0, 2^256) -> [0, 2^256).
inline fe_p256_host fe_sub_h(const fe_p256_host& a, const fe_p256_host& b) {
    fe_p256_host r{};
    u64 bw = 0;
    for (int i = 0; i < 8; ++i) {
        u64 av = a.v[i];
        u64 bv = static_cast<u64>(b.v[i]) + bw;
        r.v[i] = static_cast<u32>(av - bv);
        bw = (av < bv) ? 1ULL : 0ULL;
    }
    if (bw) {
        u64 bw2 = 0;
        for (int i = 0; i < 8; ++i) {
            u64 av = r.v[i];
            u64 fv = static_cast<u64>(R_MOD_P_FE.v[i]) + bw2;
            r.v[i] = static_cast<u32>(av - fv);
            bw2 = (av < fv) ? 1ULL : 0ULL;
        }
        if (bw2) {
            u64 bw3 = 0;
            for (int i = 0; i < 8; ++i) {
                u64 av = r.v[i];
                u64 fv = static_cast<u64>(R_MOD_P_FE.v[i]) + bw3;
                r.v[i] = static_cast<u32>(av - fv);
                bw3 = (av < fv) ? 1ULL : 0ULL;
            }
        }
    }
    return r;
}

inline fe_p256_host fe_neg_norm_h(const fe_p256_host& a) {
    if (fe_is_zero_h(a)) return FE_ZERO;
    fe_p256_host r{};
    u64 bw = 0;
    for (int i = 0; i < 8; ++i) {
        u64 pv = P_FE.v[i];
        u64 av = static_cast<u64>(a.v[i]) + bw;
        r.v[i] = static_cast<u32>(pv - av);
        bw = (pv < av) ? 1ULL : 0ULL;
    }
    return r;
}

// Raw 512-bit product helpers (8x32 schoolbook and 36-product squaring)
inline void mul512_h(const fe_p256_host& a, const fe_p256_host& b, u32 t[16]) {
    std::memset(t, 0, 16 * sizeof(u32));
#if defined(__SIZEOF_INT128__)
    using u128 = unsigned __int128;
    u64 A[4], B[4], P[8] = {};
    for (int i = 0; i < 4; ++i) {
        A[i] = static_cast<u64>(a.v[2 * i]) | (static_cast<u64>(a.v[2 * i + 1]) << 32);
        B[i] = static_cast<u64>(b.v[2 * i]) | (static_cast<u64>(b.v[2 * i + 1]) << 32);
    }
    for (int i = 0; i < 4; ++i) {
        u128 c = 0;
        for (int j = 0; j < 4; ++j) {
            u128 cur = static_cast<u128>(A[i]) * B[j] + P[i + j] + c;
            P[i + j] = static_cast<u64>(cur);
            c = cur >> 64;
        }
        P[i + 4] = static_cast<u64>(c);
    }
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = static_cast<u32>(P[i]);
        t[2 * i + 1] = static_cast<u32>(P[i] >> 32);
    }
#else
    for (int i = 0; i < 8; ++i) {
        u64 c = 0;
        for (int j = 0; j < 8; ++j) {
            u64 cur = static_cast<u64>(a.v[i]) * b.v[j] + t[i + j] + c;
            t[i + j] = static_cast<u32>(cur);
            c = cur >> 32;
        }
        t[i + 8] = static_cast<u32>(c);
    }
#endif
}

inline void sqr512_h(const fe_p256_host& a, u32 t[16]) {
    std::memset(t, 0, 16 * sizeof(u32));
    for (int i = 0; i < 7; ++i) {
        u64 c = 0;
        for (int j = i + 1; j < 8; ++j) {
            u64 cur = static_cast<u64>(a.v[i]) * a.v[j] + t[i + j] + c;
            t[i + j] = static_cast<u32>(cur);
            c = cur >> 32;
        }
        t[i + 8] = static_cast<u32>(c);
    }
    u64 c = 0;
    for (int k = 1; k < 15; ++k) {
        u64 s = (static_cast<u64>(t[k]) << 1) + c;
        t[k] = static_cast<u32>(s);
        c = s >> 32;
    }
    t[15] = static_cast<u32>(c);
    c = 0;
    for (int i = 0; i < 8; ++i) {
        u64 sq = static_cast<u64>(a.v[i]) * a.v[i];
        u64 s0 = static_cast<u64>(t[2 * i]) + static_cast<u32>(sq) + c;
        t[2 * i] = static_cast<u32>(s0);
        c = s0 >> 32;
        u64 s1 = static_cast<u64>(t[2 * i + 1]) + static_cast<u32>(sq >> 32) + c;
        t[2 * i + 1] = static_cast<u32>(s1);
        c = s1 >> 32;
    }
}

// ---------------------------------------------------------------------------
// Engine 1 (Host Mirror): Special 2^96 Zero-IMAD Montgomery Reduction
// Exploits -p^{-1} === 1 (mod 2^96) via 3-step 96-96-64 block reduction.
// Exact bit-for-bit mirror of fe_p256_mont_red512() in fe_p256_mont.cuh.
// ---------------------------------------------------------------------------
inline fe_p256_host fe_mont_red512_h(const u32 t_in[16]) {
    u32 t[16];
    for (int i = 0; i < 16; ++i) t[i] = t_in[i];
    u32 c_top = 0u;

    auto step96 = [&](int base) {
        u32 q0 = t[base], q1 = t[base + 1], q2 = t[base + 2];
        u64 bw = 0;
        auto sub_step = [&](u32 a, u32 b) -> u32 {
            u64 bv = static_cast<u64>(b) + bw;
            u32 d = static_cast<u32>(static_cast<u64>(a) - bv);
            bw = (static_cast<u64>(a) < bv) ? 1ULL : 0ULL;
            return d;
        };
        u32 d0 = sub_step(0u, q0);
        u32 d1 = sub_step(q0, q1);
        u32 d2 = sub_step(q1, q2);
        u32 d3 = sub_step(q2, 0u);

        u64 c = 0;
        u64 s = static_cast<u64>(d0) + q1;       u32 s4 = static_cast<u32>(s); c = s >> 32;
        s     = static_cast<u64>(d1) + q2 + c;   u32 s5 = static_cast<u32>(s); c = s >> 32;
        s     = static_cast<u64>(d2) + c;        u32 s6 = static_cast<u32>(s); c = s >> 32;
        u32 s7 = static_cast<u32>(static_cast<u64>(d3) + c);

        const u32 addv[8] = {q0, q1, q2, q0, s4, s5, s6, s7};
        c = 0;
        for (int i = 0; i < 8; ++i) {
            u64 v = static_cast<u64>(t[base + 3 + i]) + addv[i] + c;
            t[base + 3 + i] = static_cast<u32>(v);
            c = v >> 32;
        }
        for (int i = base + 11; i < 16; ++i) {
            u64 v = static_cast<u64>(t[i]) + c;
            t[i] = static_cast<u32>(v);
            c = v >> 32;
        }
        c_top += static_cast<u32>(c);
    };

    step96(0);
    step96(3);

    // Step 3: reduce final 64 bits t[6..7] -> shift right 2 limbs
    {
        u32 q0 = t[6], q1 = t[7];
        u64 bw = 0;
        auto sub_step = [&](u32 a, u32 b) -> u32 {
            u64 bv = static_cast<u64>(b) + bw;
            u32 d = static_cast<u32>(static_cast<u64>(a) - bv);
            bw = (static_cast<u64>(a) < bv) ? 1ULL : 0ULL;
            return d;
        };
        u32 s5 = sub_step(q1, q0);
        u32 s6 = sub_step(q0, q1);
        u32 s7 = sub_step(q1, 0u);
        const u32 add3[7] = {q0, q1, 0u, q0, s5, s6, s7};
        u64 c = 0;
        for (int i = 0; i < 7; ++i) {
            u64 v = static_cast<u64>(t[9 + i]) + add3[i] + c;
            t[9 + i] = static_cast<u32>(v);
            c = v >> 32;
        }
        c_top += static_cast<u32>(c);
    }

    fe_p256_host r{};
    for (int i = 0; i < 8; ++i) r.v[i] = t[8 + i];
    if (c_top) {
        u64 c = 0;
        for (int i = 0; i < 8; ++i) {
            u64 v = static_cast<u64>(r.v[i]) + R_MOD_P_FE.v[i] + c;
            r.v[i] = static_cast<u32>(v);
            c = v >> 32;
        }
    }
    return r;
}

inline fe_p256_host fe_mul_mont_h(const fe_p256_host& a, const fe_p256_host& b) {
    u32 t[16];
    mul512_h(a, b, t);
    return fe_mont_red512_h(t);
}

inline fe_p256_host fe_sqr_mont_h(const fe_p256_host& a) {
    u32 t[16];
    sqr512_h(a, t);
    return fe_mont_red512_h(t);
}

inline fe_p256_host fe_sqr_n_mont_h(fe_p256_host a, int n) {
    for (int i = 0; i < n; ++i) a = fe_sqr_mont_h(a);
    return a;
}

// Shortest-known 255S + 12M Fermat addition chain directly in Montgomery domain:
// Computes MontPow(a*R, p - 2) = a^{-1} * R (mod p), zero R^3 fixups!
inline fe_p256_host fe_inv_mont_h(const fe_p256_host& a) {
    fe_p256_host x2  = fe_mul_mont_h(fe_sqr_mont_h(a), a);          // 1S, 1M
    fe_p256_host x3  = fe_mul_mont_h(fe_sqr_mont_h(x2), a);         // 1S, 1M
    fe_p256_host x5  = fe_mul_mont_h(fe_sqr_n_mont_h(x3, 2), x2);   // 2S, 1M
    fe_p256_host x10 = fe_mul_mont_h(fe_sqr_n_mont_h(x5, 5), x5);   // 5S, 1M
    fe_p256_host x15 = fe_mul_mont_h(fe_sqr_n_mont_h(x10, 5), x5);  // 5S, 1M
    fe_p256_host x30 = fe_mul_mont_h(fe_sqr_n_mont_h(x15, 15), x15);// 15S, 1M
    fe_p256_host x32 = fe_mul_mont_h(fe_sqr_n_mont_h(x30, 2), x2);  // 2S, 1M
    fe_p256_host t   = fe_mul_mont_h(fe_sqr_n_mont_h(x32, 32), a);  // 32S, 1M
    t                = fe_mul_mont_h(fe_sqr_n_mont_h(t, 128), x32); // 128S, 1M
    t                = fe_mul_mont_h(fe_sqr_n_mont_h(t, 32), x32);  // 32S, 1M
    t                = fe_mul_mont_h(fe_sqr_n_mont_h(t, 30), x30);  // 30S, 1M
    t                = fe_mul_mont_h(fe_sqr_n_mont_h(t, 2), a);     // 2S, 1M -> Total: 255S + 12M
    return t;
}

inline fe_p256_host fe_to_mont_h(const fe_p256_host& a) {
    return fe_norm_h(fe_mul_mont_h(a, R2_MOD_P_FE));
}

inline fe_p256_host fe_from_mont_h(const fe_p256_host& a) {
    u32 t[16] = {};
    for (int i = 0; i < 8; ++i) t[i] = a.v[i];
    return fe_norm_h(fe_mont_red512_h(t));
}

// ---------------------------------------------------------------------------
// Engine 2 (Host Mirror): FIPS 186-4 Solinas Reduction (Standard Domain)
// Exact bit-for-bit mirror of fe_p256_sol_red512() in fe_p256_solinas.cuh.
// ---------------------------------------------------------------------------
inline fe_p256_host fe_sol_red512_h(const u32 c[16]) {
    const u32 S1[8] = {0u, 0u, 0u, c[11], c[12], c[13], c[14], c[15]};
    const u32 S2[8] = {0u, 0u, 0u, c[12], c[13], c[14], c[15], 0u};
    const u32 S3[8] = {c[8], c[9], c[10], 0u, 0u, 0u, c[14], c[15]};
    const u32 S4[8] = {c[9], c[10], c[11], c[13], c[14], c[15], c[13], c[8]};
    const u32 D1[8] = {c[11], c[12], c[13], 0u, 0u, 0u, c[8], c[10]};
    const u32 D2[8] = {c[12], c[13], c[14], c[15], 0u, 0u, c[9], c[11]};
    const u32 D3[8] = {c[13], c[14], c[15], c[8], c[9], c[10], 0u, c[12]};
    const u32 D4[8] = {c[14], c[15], 0u, c[9], c[10], c[11], 0u, c[13]};
    const u32 P4[8] = {0xFFFFFFFCu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000003u,
                       0x00000000u, 0x00000000u, 0x00000004u, 0xFFFFFFFCu};

    u32 r[8] = {};
    u32 k = 0u;
    auto add_arr = [&](const u32 x[8], u32 extra_k) {
        u64 cy = 0;
        for (int i = 0; i < 8; ++i) {
            u64 s = static_cast<u64>(r[i]) + x[i] + cy;
            r[i] = static_cast<u32>(s);
            cy = s >> 32;
        }
        k += extra_k + static_cast<u32>(cy);
    };
    auto sub_arr = [&](const u32 x[8]) {
        u64 bw = 0;
        for (int i = 0; i < 8; ++i) {
            u64 av = r[i];
            u64 bv = static_cast<u64>(x[i]) + bw;
            r[i] = static_cast<u32>(av - bv);
            bw = (av < bv) ? 1ULL : 0ULL;
        }
        k -= static_cast<u32>(bw);
    };

    // r = 2*(S1 + S2) + T0 + S3 + S4 + 4*p - D1 - D2 - D3 - D4
    add_arr(S1, 0u);
    add_arr(S2, 0u);
    {
        u64 cy = 0;
        for (int i = 0; i < 8; ++i) {
            u64 s = (static_cast<u64>(r[i]) << 1) + cy;
            r[i] = static_cast<u32>(s);
            cy = s >> 32;
        }
        k = (k << 1) + static_cast<u32>(cy);
    }
    add_arr(c, 0u);
    add_arr(S3, 0u);
    add_arr(S4, 0u);
    add_arr(P4, 3u);
    sub_arr(D1);
    sub_arr(D2);
    sub_arr(D3);
    sub_arr(D4);

    // Branchless fold of k * (2^256 - p)
    u32 m  = (k != 0u) ? 0xFFFFFFFFu : 0u;
    u32 f3 = 0u - k;
    u32 f6 = m - k;
    u32 f7 = (k - 1u) & m;
    const u32 fold[8] = {k, 0u, 0u, f3, m, m, f6, f7};
    u64 cy = 0;
    for (int i = 0; i < 8; ++i) {
        u64 s = static_cast<u64>(r[i]) + fold[i] + cy;
        r[i] = static_cast<u32>(s);
        cy = s >> 32;
    }
    if (cy) {
        u64 cy2 = 0;
        for (int i = 0; i < 8; ++i) {
            u64 s = static_cast<u64>(r[i]) + R_MOD_P_FE.v[i] + cy2;
            r[i] = static_cast<u32>(s);
            cy2 = s >> 32;
        }
    }
    fe_p256_host out{};
    for (int i = 0; i < 8; ++i) out.v[i] = r[i];
    return out;
}

inline fe_p256_host fe_mul_sol_h(const fe_p256_host& a, const fe_p256_host& b) {
    u32 t[16];
    mul512_h(a, b, t);
    return fe_sol_red512_h(t);
}

inline fe_p256_host fe_sqr_sol_h(const fe_p256_host& a) {
    u32 t[16];
    sqr512_h(a, t);
    return fe_sol_red512_h(t);
}

inline fe_p256_host fe_sqr_n_sol_h(fe_p256_host a, int n) {
    for (int i = 0; i < n; ++i) a = fe_sqr_sol_h(a);
    return a;
}

inline fe_p256_host fe_inv_sol_h(const fe_p256_host& a) {
    fe_p256_host x2  = fe_mul_sol_h(fe_sqr_sol_h(a), a);
    fe_p256_host x3  = fe_mul_sol_h(fe_sqr_sol_h(x2), a);
    fe_p256_host x5  = fe_mul_sol_h(fe_sqr_n_sol_h(x3, 2), x2);
    fe_p256_host x10 = fe_mul_sol_h(fe_sqr_n_sol_h(x5, 5), x5);
    fe_p256_host x15 = fe_mul_sol_h(fe_sqr_n_sol_h(x10, 5), x5);
    fe_p256_host x30 = fe_mul_sol_h(fe_sqr_n_sol_h(x15, 15), x15);
    fe_p256_host x32 = fe_mul_sol_h(fe_sqr_n_sol_h(x30, 2), x2);
    fe_p256_host t   = fe_mul_sol_h(fe_sqr_n_sol_h(x32, 32), a);
    t                = fe_mul_sol_h(fe_sqr_n_sol_h(t, 128), x32);
    t                = fe_mul_sol_h(fe_sqr_n_sol_h(t, 32), x32);
    t                = fe_mul_sol_h(fe_sqr_n_sol_h(t, 30), x30);
    t                = fe_mul_sol_h(fe_sqr_n_sol_h(t, 2), a);
    return t;
}

// ---------------------------------------------------------------------------
// Z/2 Negation Canonicalization, Hash, and Exact Affine P-256 EC Operations
// ---------------------------------------------------------------------------
struct CanonNegResult {
    fe_p256_host xc;
    fe_p256_host yc;
    u32 changed;
};

inline CanonNegResult canon_neg_h(const fe_p256_host& x, const fe_p256_host& y) {
    u32 odd = y.v[0] & 1u;
    fe_p256_host yc = odd ? fe_neg_norm_h(y) : y;
    return CanonNegResult{x, yc, odd};
}

inline u32 hash_x32_h(const fe_p256_host& x) {
    u32 h = x.v[0] ^ (x.v[1] * 0x9E3779B1u) ^ (x.v[2] * 0x85EBCA77u) ^ (x.v[3] * 0xC2B2AE3Du);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

struct ec_pt_p256 {
    fe_p256_host x;
    fe_p256_host y;
};

inline bool ec_is_inf_h(const ec_pt_p256& P) {
    return fe_is_zero_h(P.x) && fe_is_zero_h(P.y);
}

inline bool ec_is_on_curve_std_h(const ec_pt_p256& P) {
    if (ec_is_inf_h(P)) return true;
    if (!fe_lt_h(P.x, P_FE) || !fe_lt_h(P.y, P_FE)) return false;
    fe_p256_host lhs = fe_norm_h(fe_sqr_sol_h(P.y));
    fe_p256_host x2  = fe_sqr_sol_h(P.x);
    fe_p256_host x3  = fe_mul_sol_h(x2, P.x);
    fe_p256_host x3_m3x = fe_sub_b_norm_h(fe_sub_b_norm_h(fe_sub_b_norm_h(x3, P.x), P.x), P.x);
    fe_p256_host rhs = fe_norm_h(fe_add_h(x3_m3x, B_FE));
    return fe_eq_h(lhs, rhs);
}

inline bool ec_is_on_curve_mont_h(const ec_pt_p256& Pm) {
    if (ec_is_inf_h(Pm)) return true;
    return ec_is_on_curve_std_h(ec_pt_p256{fe_from_mont_h(Pm.x), fe_from_mont_h(Pm.y)});
}

template <bool IS_MONT>
inline ec_pt_p256 ec_double_h(const ec_pt_p256& P) {
    if (ec_is_inf_h(P) || fe_is_zero_h(P.y)) return ec_pt_p256{FE_ZERO, FE_ZERO};
    auto mul = [](const fe_p256_host& a, const fe_p256_host& b) {
        return IS_MONT ? fe_mul_mont_h(a, b) : fe_mul_sol_h(a, b);
    };
    auto sqr = [](const fe_p256_host& a) {
        return IS_MONT ? fe_sqr_mont_h(a) : fe_sqr_sol_h(a);
    };
    auto inv = [](const fe_p256_host& a) {
        return IS_MONT ? fe_inv_mont_h(a) : fe_inv_sol_h(a);
    };
    const fe_p256_host one = IS_MONT ? R_MOD_P_FE : FE_ONE;
    // a = -3: 3x^2 - 3 = 3*(x^2 - 1)
    fe_p256_host x2m1 = fe_sub_b_norm_h(sqr(P.x), one);
    fe_p256_host num  = fe_add_h(fe_add_h(x2m1, x2m1), x2m1);
    fe_p256_host den  = fe_norm_h(fe_add_h(P.y, P.y));
    fe_p256_host lam  = mul(num, inv(den));
    fe_p256_host x2s  = fe_norm_h(fe_add_h(P.x, P.x));
    fe_p256_host nx   = fe_norm_h(fe_sub_b_norm_h(sqr(lam), x2s));
    fe_p256_host ny   = fe_norm_h(fe_sub_b_norm_h(mul(lam, fe_sub_b_norm_h(P.x, nx)), P.y));
    return ec_pt_p256{nx, ny};
}

template <bool IS_MONT>
inline ec_pt_p256 ec_add_h(const ec_pt_p256& A, const ec_pt_p256& B) {
    if (ec_is_inf_h(A)) return B;
    if (ec_is_inf_h(B)) return A;
    if (fe_eq_h(A.x, B.x)) {
        if (fe_eq_h(A.y, B.y) && !fe_is_zero_h(A.y)) return ec_double_h<IS_MONT>(A);
        return ec_pt_p256{FE_ZERO, FE_ZERO};
    }
    auto mul = [](const fe_p256_host& a, const fe_p256_host& b) {
        return IS_MONT ? fe_mul_mont_h(a, b) : fe_mul_sol_h(a, b);
    };
    auto sqr = [](const fe_p256_host& a) {
        return IS_MONT ? fe_sqr_mont_h(a) : fe_sqr_sol_h(a);
    };
    auto inv = [](const fe_p256_host& a) {
        return IS_MONT ? fe_inv_mont_h(a) : fe_inv_sol_h(a);
    };
    fe_p256_host dy  = fe_sub_b_norm_h(B.y, A.y);
    fe_p256_host dx  = fe_sub_b_norm_h(B.x, A.x);
    fe_p256_host lam = mul(dy, inv(dx));
    fe_p256_host nx  = fe_norm_h(fe_sub_b_norm_h(fe_sub_b_norm_h(sqr(lam), A.x), B.x));
    fe_p256_host ny  = fe_norm_h(fe_sub_b_norm_h(mul(lam, fe_sub_b_norm_h(A.x, nx)), A.y));
    return ec_pt_p256{nx, ny};
}

inline ec_pt_p256 ec_scal_mul_std_h(const fe_p256_host& k, const ec_pt_p256& P) {
    ec_pt_p256 R{FE_ZERO, FE_ZERO};
    ec_pt_p256 B = P;
    for (int limb = 0; limb < 8; ++limb) {
        u32 w = k.v[limb];
        for (int bit = 0; bit < 32; ++bit) {
            if ((w >> bit) & 1u) R = ec_add_h<false>(R, B);
            B = ec_double_h<false>(B);
        }
    }
    return R;
}

// Fast Montgomery-domain Jacobian mixed addition + 256-bit precomputed base table [2^b]G
// for generating independent pseudorandom P-256 points (eliminates arithmetic-progression
// linear relations G[a] - G[b] + G[c] - G[d] == 0 in step tables!).
struct ec_jac_mont {
    fe_p256_host X, Y, Z;
    bool inf;
};

inline ec_jac_mont ec_jac_double_mont_h(const ec_jac_mont& P) {
    if (P.inf || fe_is_zero_h(P.Y)) return ec_jac_mont{FE_ZERO, FE_ZERO, FE_ZERO, true};
    // a = -3 shortcut: M = 3*(X - Z^2)*(X + Z^2)
    fe_p256_host Z2  = fe_sqr_mont_h(P.Z);
    fe_p256_host t1  = fe_sub_b_norm_h(P.X, fe_norm_h(Z2));
    fe_p256_host t2  = fe_add_h(P.X, Z2);
    fe_p256_host M1  = fe_mul_mont_h(t1, t2);
    fe_p256_host M   = fe_add_h(fe_add_h(M1, M1), M1);
    fe_p256_host Y2  = fe_sqr_mont_h(P.Y);
    fe_p256_host S2  = fe_add_h(P.X, P.X);
    fe_p256_host S   = fe_mul_mont_h(fe_add_h(S2, S2), Y2); // 4*X*Y^2
    fe_p256_host X3  = fe_norm_h(fe_sub_b_norm_h(fe_sqr_mont_h(M), fe_norm_h(fe_add_h(S, S))));
    fe_p256_host Y4  = fe_sqr_mont_h(Y2);
    fe_p256_host Y4_2 = fe_add_h(Y4, Y4);
    fe_p256_host Y4_4 = fe_add_h(Y4_2, Y4_2);
    fe_p256_host Y4_8 = fe_norm_h(fe_add_h(Y4_4, Y4_4));
    fe_p256_host Y3  = fe_norm_h(fe_sub_b_norm_h(fe_mul_mont_h(M, fe_sub_b_norm_h(S, X3)), Y4_8));
    fe_p256_host Z3  = fe_norm_h(fe_mul_mont_h(fe_add_h(P.Y, P.Y), P.Z));
    return ec_jac_mont{X3, Y3, Z3, false};
}

inline ec_jac_mont ec_jac_add_mixed_mont_h(const ec_jac_mont& P, const ec_pt_p256& Qm) {
    if (ec_is_inf_h(Qm)) return P;
    if (P.inf) return ec_jac_mont{Qm.x, Qm.y, R_MOD_P_FE, false};
    fe_p256_host Z2  = fe_sqr_mont_h(P.Z);
    fe_p256_host U2  = fe_mul_mont_h(Qm.x, Z2);
    fe_p256_host S2  = fe_mul_mont_h(Qm.y, fe_mul_mont_h(Z2, P.Z));
    fe_p256_host H   = fe_norm_h(fe_sub_b_norm_h(U2, fe_norm_h(P.X)));
    fe_p256_host R   = fe_norm_h(fe_sub_b_norm_h(S2, fe_norm_h(P.Y)));
    if (fe_is_zero_h(H)) {
        if (fe_is_zero_h(R)) return ec_jac_double_mont_h(P);
        return ec_jac_mont{FE_ZERO, FE_ZERO, FE_ZERO, true};
    }
    fe_p256_host H2  = fe_sqr_mont_h(H);
    fe_p256_host H3  = fe_mul_mont_h(H2, H);
    fe_p256_host U1H2 = fe_norm_h(fe_mul_mont_h(P.X, H2));
    fe_p256_host X3  = fe_norm_h(fe_sub_b_norm_h(
                           fe_sub_b_norm_h(fe_sqr_mont_h(R), fe_norm_h(H3)),
                           fe_norm_h(fe_add_h(U1H2, U1H2))));
    fe_p256_host Y3  = fe_norm_h(fe_sub_b_norm_h(
                           fe_mul_mont_h(R, fe_sub_b_norm_h(U1H2, X3)),
                           fe_norm_h(fe_mul_mont_h(P.Y, H3))));
    fe_p256_host Z3  = fe_norm_h(fe_mul_mont_h(P.Z, H));
    return ec_jac_mont{X3, Y3, Z3, false};
}

inline ec_pt_p256 ec_jac_to_affine_mont_h(const ec_jac_mont& P) {
    if (P.inf || fe_is_zero_h(P.Z)) return ec_pt_p256{FE_ZERO, FE_ZERO};
    fe_p256_host zinv  = fe_inv_mont_h(P.Z);
    fe_p256_host zinv2 = fe_sqr_mont_h(zinv);
    fe_p256_host zinv3 = fe_mul_mont_h(zinv2, zinv);
    return ec_pt_p256{fe_norm_h(fe_mul_mont_h(P.X, zinv2)),
                      fe_norm_h(fe_mul_mont_h(P.Y, zinv3))};
}

inline const std::array<ec_pt_p256, 256>& get_G_pow2_mont_table() {
    static const std::array<ec_pt_p256, 256> tbl = []() {
        std::array<ec_pt_p256, 256> t{};
        ec_pt_p256 cur{fe_to_mont_h(GX_FE), fe_to_mont_h(GY_FE)};
        for (int i = 0; i < 256; ++i) {
            t[i] = cur;
            cur = ec_double_h<true>(cur);
        }
        return t;
    }();
    return tbl;
}

// Fast exact [k]G returning affine point in Montgomery (IS_MONT=true) or Standard domain.
inline ec_pt_p256 ec_scal_mul_G_fast_h(const fe_p256_host& k, bool is_mont) {
    const auto& tbl = get_G_pow2_mont_table();
    ec_jac_mont acc{FE_ZERO, FE_ZERO, FE_ZERO, true};
    for (int limb = 0; limb < 8; ++limb) {
        u32 w = k.v[limb];
        for (int bit = 0; bit < 32; ++bit) {
            if ((w >> bit) & 1u) {
                acc = ec_jac_add_mixed_mont_h(acc, tbl[limb * 32 + bit]);
            }
        }
    }
    ec_pt_p256 pm = ec_jac_to_affine_mont_h(acc);
    if (is_mont) return pm;
    return ec_pt_p256{fe_from_mont_h(pm.x), fe_from_mont_h(pm.y)};
}

// ---------------------------------------------------------------------------
// 32-bit walk metadata & exact bit-for-bit CPU Z/2 step reference
//   bit  [0]    : esc (1 bit)
//   bits [22:1] : snap_x22 (22 bits)
//   bits [28:23]: snap_cnt (6 bits)
//   bits [31:29]: snap_lg2 (3 bits)
// Two-stage Brent confirmation:
//   When cur_x22 == snap_x22 && snap_cnt > 0, sets trap_flag = 2 (no hot-loop reset)
//   and advances the Brent snapshot window cleanly; exact cycle verification runs
//   in the post-batch confirmation pass with zero false positives!
// ---------------------------------------------------------------------------
inline constexpr u32 pack_meta_h(u32 esc, u32 snap_x22, u32 snap_cnt, u32 snap_lg2) {
    return (esc & 1u)
         | ((snap_x22 & 0x3FFFFFu) << 1)
         | ((snap_cnt & 0x3Fu) << 23)
         | ((snap_lg2 & 0x7u) << 29);
}

inline constexpr u32 unpack_esc_h(u32 m)      { return m & 1u; }
inline constexpr u32 unpack_snap_x22_h(u32 m) { return (m >> 1) & 0x3FFFFFu; }
inline constexpr u32 unpack_snap_cnt_h(u32 m) { return (m >> 23) & 0x3Fu; }
inline constexpr u32 unpack_snap_lg2_h(u32 m) { return (m >> 29) & 0x7u; }

struct WalkerStateP256 {
    fe_p256_host x;
    fe_p256_host y;
    u32 meta;
    uint8_t trap_flag;
};

template <bool IS_MONT>
inline bool walk_p256_step_cpu(
        WalkerStateP256& st,
        const fe_p256_host* GX, const fe_p256_host* GY,
        int K, int n_esc, u32 dpmask,
        u32* out_y_negated = nullptr) {
    u32 kmask   = static_cast<u32>(K - 1);
    u32 escmask = static_cast<u32>(n_esc - 1);
    u32 esc     = unpack_esc_h(st.meta);
    u32 h       = hash_x32_h(st.x);
    int idx     = esc ? (K + static_cast<int>((h >> 16) & escmask)) : static_cast<int>(h & kmask);

    ec_pt_p256 nxt = ec_add_h<IS_MONT>(ec_pt_p256{st.x, st.y}, ec_pt_p256{GX[idx], GY[idx]});
    CanonNegResult cr = canon_neg_h(nxt.x, nxt.y);
    if (out_y_negated != nullptr) *out_y_negated = cr.changed;

    u32 h_new = hash_x32_h(cr.xc);
    bool trigger_esc = (esc == 0u) && (cr.changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));
    if (trigger_esc) {
        st.meta |= 1u;
        return false;
    }

    u32 snap_x22 = unpack_snap_x22_h(st.meta);
    u32 snap_cnt = unpack_snap_cnt_h(st.meta);
    u32 snap_lg2 = unpack_snap_lg2_h(st.meta);
    u32 cur_x22  = cr.xc.v[0] & 0x3FFFFFu;

    if (cur_x22 == snap_x22 && snap_cnt > 0u) {
        st.trap_flag = 2u;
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

    st.x = cr.xc;
    st.y = cr.yc;
    st.meta = pack_meta_h(0u, snap_x22, snap_cnt, snap_lg2);
    return ((cr.xc.v[0] & dpmask) == 0u) && !(fe_is_zero_h(cr.xc) && fe_is_zero_h(cr.yc));
}

// Exact <=32-move cycle confirmation on CPU (mirrors GPU k_confirm_cycles_p256).
// Returns cycle length (in moves) if confirmed, else 0.
template <bool IS_MONT>
inline int confirm_cycle_cpu(
        const ec_pt_p256& start, u32 start_esc,
        const fe_p256_host* GX, const fe_p256_host* GY,
        int K, int n_esc) {
    u32 kmask   = static_cast<u32>(K - 1);
    u32 escmask = static_cast<u32>(n_esc - 1);
    ec_pt_p256 cur = start;
    u32 esc = start_esc & 1u;
    int moves = 0;
    for (int s = 0; s < 64 && moves < 32; ++s) {
        u32 h = hash_x32_h(cur.x);
        int idx = esc ? (K + static_cast<int>((h >> 16) & escmask))
                      : static_cast<int>(h & kmask);
        ec_pt_p256 nxt = ec_add_h<IS_MONT>(cur, ec_pt_p256{GX[idx], GY[idx]});
        CanonNegResult cr = canon_neg_h(nxt.x, nxt.y);
        u32 h_new = hash_x32_h(cr.xc);
        bool trig = (esc == 0u) && (cr.changed != 0u) && ((h_new & kmask) == static_cast<u32>(idx));
        if (trig) {
            esc = 1u;
        } else {
            cur.x = cr.xc;
            cur.y = cr.yc;
            esc = 0u;
            ++moves;
            if (fe_eq_h(cur.x, start.x) && fe_eq_h(cur.y, start.y)) {
                return moves;
            }
        }
    }
    return 0;
}

} // namespace p256
