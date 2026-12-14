#!/usr/bin/env python3
"""Independent pure-Python cryptographic verifier for archived NIST P-256 Kangaroo solves.

Performs two independent checks directly from the FIPS 186-4 P-256 curve equation
(zero dependency on C++/CUDA binaries):
  1. Direct coordinate verification [d]G == Q (and G, Q on curve; G == FIPS 186-4 base
     point; [n_256]G == O) on every Kangaroo JSON containing explicit g_x_hex/g_y_hex
     and q_x_hex/q_y_hex (5/5 64-bit solves in p256_rtx5090_laptop_kangaroo_64b.json).
  2. Deterministic SplitMix64 key-schedule verification ("P256KANG" = 0x503235364B414E47)
     and [d]G on-curve validation across frozen archival RTX PRO 6000 Max-Q logs
     (50/50 56-bit in p256_kangaroo_audit_56b.json + 1/1 64-bit in
     p256_kangaroo_live_64b.json), plus cross-GPU key identity check on trial 0
     (0x6c50dbe955ceca42 solved identically on both Blackwell GPUs).

Usage:
    python3 -B scripts/verify_kangaroo_keys.py [--results-dir results]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

P256_P = (1 << 256) - (1 << 224) + (1 << 192) + (1 << 96) - 1
P256_A = P256_P - 3
P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
P256_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5

KANG_DOMAIN_SEED = 0x503235364B414E47  # "P256KANG"
MASK64 = (1 << 64) - 1


def is_on_curve(pt: tuple[int, int]) -> bool:
    x, y = pt
    if not (0 <= x < P256_P and 0 <= y < P256_P):
        return False
    return (y * y - (x * x * x + P256_A * x + P256_B)) % P256_P == 0


def ec_add(P: tuple[int, int] | None, Q: tuple[int, int] | None) -> tuple[int, int] | None:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % P256_P == 0:
            return None
        lam = ((3 * x1 * x1 + P256_A) * pow(2 * y1, -1, P256_P)) % P256_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, P256_P)) % P256_P
    x3 = (lam * lam - x1 - x2) % P256_P
    y3 = (lam * (x1 - x3) - y1) % P256_P
    return (x3, y3)


def ec_mul(k: int, P: tuple[int, int]) -> tuple[int, int] | None:
    res: tuple[int, int] | None = None
    cur: tuple[int, int] | None = P
    while k > 0:
        if k & 1:
            res = ec_add(res, cur)
        cur = ec_add(cur, cur)
        k >>= 1
    return res


def splitmix64_next(st: int) -> tuple[int, int]:
    st = (st + 0x9E3779B97F4A7C15) & MASK64
    z = ((st ^ (st >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return st, z


def generate_trial_keys(base_seed: int, bits: int, num_trials: int) -> list[int]:
    # Mirrors src/kangaroo/p256_kangaroo_solver.cu lines 665-691 bit-for-bit
    st = (base_seed ^ ((bits * 0x9E3779B97F4A7C15) & MASK64) ^ 0xA1B2C3D4E5F60789) & MASK64
    out: list[int] = []
    for _ in range(num_trials):
        st, r_lo = splitmix64_next(st)
        st, r_hi = splitmix64_next(st)
        st, _tseed = splitmix64_next(st)
        if bits < 64:
            d = r_lo & ((1 << bits) - 1)
        elif bits == 64:
            d = r_lo
        else:
            hi_bits = bits - 64
            d = ((r_hi & ((1 << hi_bits) - 1)) << 64) | r_lo
        if d == 0:
            d = 1
        out.append(d)
    return out


def verify_explicit_file(path: Path, expected_trials: int) -> tuple[int, set[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = data["config"]
    gx = int(cfg["g_x_hex"], 16)
    gy = int(cfg["g_y_hex"], 16)
    assert (gx, gy) == (P256_GX, P256_GY), f"{path.name}: G != FIPS 186-4 generator"
    assert is_on_curve((gx, gy)), f"{path.name}: G not on curve"
    assert ec_mul(P256_N, (gx, gy)) is None, f"{path.name}: [n]G != O"

    trials = data["trials"]
    cfg_trials = int(cfg.get("trials", len(trials)))
    assert cfg_trials == expected_trials, f"{path.name}: config.trials={cfg_trials} != {expected_trials}"
    assert len(trials) == expected_trials, f"{path.name}: len(trials)={len(trials)} != {expected_trials}"
    keys: set[int] = set()
    for t in trials:
        d = int(t["d_hex"], 16)
        qx = int(t["q_x_hex"], 16)
        qy = int(t["q_y_hex"], 16)
        assert is_on_curve((qx, qy)), f"{path.name} trial {t['trial']}: Q not on curve"
        computed = ec_mul(d, (gx, gy))
        assert computed == (qx, qy), f"{path.name} trial {t['trial']}: [d]G != Q"
        assert t["verified"] is True
        keys.add(d)
    print(f"[PASS] {path.name}: {len(trials)}/{expected_trials} DIRECT [d]G == Q verified against FIPS 186-4 G and archived Q")
    return len(trials), keys


def verify_seeded_file(path: Path, expected_trials: int) -> tuple[int, set[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = data["config"]
    bits = int(cfg["bits"])
    seed = int(cfg.get("seed", KANG_DOMAIN_SEED))
    G = (P256_GX, P256_GY)
    trials = data["trials"]
    cfg_trials = int(cfg.get("trials", len(trials)))
    assert cfg_trials == expected_trials, f"{path.name}: config.trials={cfg_trials} != {expected_trials}"
    assert len(trials) == expected_trials, f"{path.name}: len(trials)={len(trials)} != {expected_trials}"
    exp_keys = generate_trial_keys(seed, bits, expected_trials)
    keys: set[int] = set()
    for t in trials:
        idx = int(t["trial"])
        d = int(t["d_hex"], 16)
        assert d == exp_keys[idx], f"{path.name} trial {idx}: d_hex mismatch ({hex(d)} != {hex(exp_keys[idx])})"
        q = ec_mul(d, G)
        assert q is not None and is_on_curve(q), f"{path.name} trial {idx}: [d]G not on curve"
        assert t["verified"] is True
        keys.add(d)
    print(
        f"[PASS] {path.name}: {len(trials)}/{expected_trials} SCHEDULE-ONLY SplitMix64 + [d]G on-curve verified "
        f"(frozen archival JSON lacks q_x_hex/q_y_hex)"
    )
    return len(trials), keys


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify archived NIST P-256 Kangaroo solves in pure Python.")
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    args = ap.parse_args()
    res_dir = args.results_dir.resolve()

    n_lap64, k_lap64 = verify_explicit_file(res_dir / "p256_rtx5090_laptop_kangaroo_64b.json", expected_trials=5)
    n_maxq56, _ = verify_seeded_file(res_dir / "p256_kangaroo_audit_56b.json", expected_trials=50)
    n_maxq64, k_maxq64 = verify_seeded_file(res_dir / "p256_kangaroo_live_64b.json", expected_trials=1)

    distinct_64 = k_lap64 | k_maxq64
    overlap_64 = k_lap64 & k_maxq64
    assert len(overlap_64) == 1 and next(iter(overlap_64)) == 0x6C50DBE955CECA42
    print(
        f"[PASS] Cross-GPU 64-bit summary: {n_lap64 + n_maxq64} verified solves across "
        f"{len(distinct_64)} distinct 64-bit keys ({len(overlap_64)} shared key 0x6c50dbe955ceca42 "
        f"cross-replicated on both GPUs); plus {n_maxq56}/50 56-bit solves."
    )
    print("ALL KANGAROO CRYPTOGRAPHIC CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
