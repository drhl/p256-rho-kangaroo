#!/usr/bin/env python3
"""Independent JSON-to-paper table consistency verifier (zero LaTeX/matplotlib deps).

Recomputes all headline empirical metrics, statistical tests (Pearson chi^2, exact
two-sided Poisson p, inverse-variance weighted Poisson trend, Spearman rank
correlation, Student-t CIs), and security projections directly from the 15
archived raw JSON files in results/ and checks exact consistency with Tables I-VI
and Supplemental Tables S-II..S-III of the manuscript.

Usage:
    python3 -B scripts/verify_paper_tables.py
    python3 -B scripts/verify_paper_tables.py --results-dir /path/to/results
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N_256 = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
SEC_PER_YEAR = 365.2425 * 86400.0
SOLAR_LUMINOSITY_W = 3.828e26

# Exact two-sided Student-t 95% critical values t_{0.975, df}
T_CRIT_95 = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
}


def check_close(label: str, actual: float, expected: float, tol: float, failures: list[str]) -> None:
    if abs(actual - expected) > tol:
        failures.append(f"{label}: actual={actual:.6g} != expected={expected:.6g} (tol={tol})")


def check_eq(label: str, actual: object, expected: object, failures: list[str]) -> None:
    if actual != expected:
        failures.append(f"{label}: actual={actual!r} != expected={expected!r}")


def chi2_df4_sf(x: float) -> float:
    """Exact survival function P(X >= x) for chi^2 with df=4: (1 + x/2)*exp(-x/2)."""
    return (1.0 + 0.5 * x) * math.exp(-0.5 * x)


def exact_poisson_two_sided_p(k_obs: int, lam: float) -> float:
    """Exact two-sided Poisson p-value (sum of probs <= P(X=k_obs))."""
    def log_pmf(k: int) -> float:
        return k * math.log(lam) - lam - math.lgamma(k + 1)

    p_obs = math.exp(log_pmf(k_obs))
    lo = max(0, int(lam - 10.0 * math.sqrt(max(lam, 1.0))))
    hi = int(lam + 10.0 * math.sqrt(max(lam, 1.0))) + 20
    total = 0.0
    for k in range(lo, hi + 1):
        pk = math.exp(log_pmf(k))
        if pk <= p_obs * (1.0 + 1e-12):
            total += pk
    return min(1.0, total)


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    assert n == len(ys) and n >= 2

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for idx in range(i, j + 1):
                r[order[idx]] = avg_rank
            i = j + 1
        return r

    rx = ranks(xs)
    ry = ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den


def load_json(results_dir: Path, name: str) -> dict:
    return json.loads((results_dir / name).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify manuscript tables against archived JSON datasets.")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Path to results/ directory")
    args = ap.parse_args()
    rdir: Path = args.results_dir

    failures: list[str] = []

    # ------------------------------------------------------------------
    # Table I: Isolated GPU field microbenchmarks & sm_120 SASS/ptxas
    # ------------------------------------------------------------------
    abl = load_json(rdir, "p256_ablation.json")
    sass = load_json(rdir, "p256_ptxas_sass_audit.json")
    fm = abl["field_microbenchmarks"]
    check_close("Tab.I mul_mont", fm["fe_p256_mul_mont_Gops_s"], 76.025, 0.002, failures)
    check_close("Tab.I mul_sol", fm["fe_p256_mul_sol_Gops_s"], 70.409, 0.002, failures)
    check_close("Tab.I sqr_mont", fm["fe_p256_sqr_mont_Gops_s"], 124.098, 0.002, failures)
    check_close("Tab.I sqr_sol", fm["fe_p256_sqr_sol_Gops_s"], 105.144, 0.002, failures)
    check_close("Tab.I inv_mont", fm["fe_p256_inv_mont_Ginv_s"], 0.468, 0.002, failures)
    check_close("Tab.I inv_sol", fm["fe_p256_inv_sol_Ginv_s"], 0.385, 0.002, failures)
    check_close("Tab.I mul_speedup", fm["fe_p256_mul_mont_Gops_s"] / fm["fe_p256_mul_sol_Gops_s"], 1.080, 0.002, failures)
    check_close("Tab.I sqr_speedup", fm["fe_p256_sqr_mont_Gops_s"] / fm["fe_p256_sqr_sol_Gops_s"], 1.180, 0.002, failures)
    check_close("Tab.I inv_speedup", fm["fe_p256_inv_mont_Ginv_s"] / fm["fe_p256_inv_sol_Ginv_s"], 1.216, 0.002, failures)

    fs = sass["sm120_field_sass"]
    check_eq("Tab.I SASS mul_mont", fs["k_bench_p256_mul_mont"]["total_sass"], 784, failures)
    check_eq("Tab.I SASS mul_sol", fs["k_bench_p256_mul_sol"]["total_sass"], 808, failures)
    check_eq("Tab.I IADD mul_mont", fs["k_bench_p256_mul_mont"]["IADD"], 348, failures)
    check_eq("Tab.I IADD mul_sol", fs["k_bench_p256_mul_sol"]["IADD"], 426, failures)
    check_eq("Tab.I IMAD mul_mont", fs["k_bench_p256_mul_mont"]["IMAD"], 254, failures)
    check_eq("Tab.I IMAD mul_sol", fs["k_bench_p256_mul_sol"]["IMAD"], 256, failures)
    check_eq("Tab.I SASS sqr_mont", fs["k_bench_p256_sqr_mont"]["total_sass"], 488, failures)
    check_eq("Tab.I SASS sqr_sol", fs["k_bench_p256_sqr_sol"]["total_sass"], 552, failures)
    check_eq("Tab.I IADD sqr_mont", fs["k_bench_p256_sqr_mont"]["IADD"], 232, failures)
    check_eq("Tab.I IADD sqr_sol", fs["k_bench_p256_sqr_sol"]["IADD"], 310, failures)
    check_eq("Tab.I SASS inv_mont", fs["k_bench_p256_inv_mont"]["total_sass"], 6200, failures)
    check_eq("Tab.I SASS inv_sol", fs["k_bench_p256_inv_sol"]["total_sass"], 7232, failures)
    check_eq("Tab.I IADD inv_mont", fs["k_bench_p256_inv_mont"]["IADD"], 3424, failures)
    check_eq("Tab.I IADD inv_sol", fs["k_bench_p256_inv_sol"]["IADD"], 4360, failures)
    check_eq("Tab.I total_spills_all_archs", sass["total_spill_bytes_all_archs"], 0, failures)
    check_eq("Tab.I ptxas_all_archs_count", sass["ptxas_all_archs_count"], 102, failures)
    print("[PASS] Table I   (GPU field rates, sm_120 SASS/IADD/IMAD, 0 B spills across 102 entries)")

    # ------------------------------------------------------------------
    # Table II: Controlled 34-variant ablation & 8 s steady NVML runs
    # ------------------------------------------------------------------
    steady = load_json(rdir, "p256_steady_power.json")
    smap = {row["name"]: row for row in steady["steady_runs"]}
    amap = {row["name"]: row for row in abl["ablation_walks"]}
    check_eq("Tab.II 34 ablation rows", len(amap), 34, failures)
    p4i_s = smap["P4i_mont_l2coop_b512_1blk_k4_m16"]
    p4d_s = smap["P4d_mont_l2coop_b512_1blk_k4_m12"]
    p4sol_s = smap["P4_sol_l2coop_b512_1blk_k4_m12"]
    p3c_s = smap["P3c_mont_hybrid_b384_w1p2_k1"]
    check_close("Tab.II P4i 8s Gops/s", p4i_s["raw_Gops_s"], 5.523, 0.002, failures)
    check_close("Tab.II P4i 8s Power", p4i_s["mean_power_W"], 275.1, 0.2, failures)
    check_close("Tab.II P4i 8s M/s/W", p4i_s["mops_per_W"], 20.07, 0.02, failures)
    check_close("Tab.II P4d 8s Gops/s", p4d_s["raw_Gops_s"], 5.365, 0.002, failures)
    check_close("Tab.II P4_sol 8s Gops/s", p4sol_s["raw_Gops_s"], 4.755, 0.002, failures)
    check_close("Tab.II P4d/P4_sol gain %", 100.0 * (p4d_s["raw_Gops_s"] / p4sol_s["raw_Gops_s"] - 1.0), 12.83, 0.1, failures)
    check_close("Tab.II P3c 8s Gops/s", p3c_s["raw_Gops_s"], 2.641, 0.002, failures)
    check_close("Tab.II P4i 2s Gops/s", amap["P4i_mont_l2coop_b512_1blk_k4_m16"]["raw_Gops_s"], 5.581, 0.002, failures)
    check_eq("Tab.II max ECC DBE", max(r["ecc_dbe"] for r in steady["steady_runs"]), 0, failures)
    print(f"[PASS] Table II  (34 ablation rows + 7 steady 8 s runs: P4i={p4i_s['raw_Gops_s']:.3f} G/s, P4d/P4_sol=+{(p4d_s['raw_Gops_s']/p4sol_s['raw_Gops_s']-1)*100:.1f}%, P3c={p3c_s['raw_Gops_s']:.3f})")

    # ------------------------------------------------------------------
    # Table III: Nsight Compute Roofline (6 kernels)
    # ------------------------------------------------------------------
    ncu = load_json(rdir, "p256_ncu_roofline.json")
    nmap = {k["label"]: k for k in ncu["kernels"]}
    check_eq("Tab.III kernel count", len(nmap), 6, failures)
    check_close("Tab.III P1 mem%", nmap["P1_mont_l2soa_m64"]["memory_throughput_pct"], 93.54, 0.02, failures)
    check_close("Tab.III P1 DRAM B/op", nmap["P1_mont_l2soa_m64"]["dram_bytes_per_op"], 251.24, 0.05, failures)
    check_close("Tab.III P3c barrier%", nmap["P3c_mont_hybrid_b384_w1p2_k1"]["warp_stalls_pct"]["barrier"], 74.75, 0.02, failures)
    check_close("Tab.III P3c SM%", nmap["P3c_mont_hybrid_b384_w1p2_k1"]["compute_sm_throughput_pct"], 20.89, 0.02, failures)
    check_close("Tab.III P3c DRAM B/op", nmap["P3c_mont_hybrid_b384_w1p2_k1"]["dram_bytes_per_op"], 0.58, 0.02, failures)
    check_close("Tab.III P4d SM%", nmap["P4d_mont_l2coop_b512_1blk_k4_m12"]["compute_sm_throughput_pct"], 55.85, 0.02, failures)
    check_close("Tab.III P4i SM%", nmap["P4i_mont_l2coop_b512_1blk_k4_m16"]["compute_sm_throughput_pct"], 55.44, 0.02, failures)
    check_eq("Tab.III local_spill_requests", sum(k["local_spill_requests"] for k in ncu["kernels"]), 0, failures)
    print("[PASS] Table III (ncu Roofline: P1 93.54% mem, P3c 74.75% barrier / 20.89% SM, P4d/P4i 55.85%/55.44% SM, 0 spills)")

    # ------------------------------------------------------------------
    # Table IV: Z/2 4-cycle K-sweep (455.67 B steps, chi^2, Poisson, trend)
    # ------------------------------------------------------------------
    ks = load_json(rdir, "p256_k_sweep.json")
    rows = ks["sweep"]
    tot_steps = sum(r["total_ops"] for r in rows)
    tot_len3 = sum(r["confirmed_len3"] for r in rows)
    tot_fp = sum(r["false_positives_filtered"] for r in rows)
    check_eq("Tab.IV total_steps", tot_steps, 455_671_283_712, failures)
    check_eq("Tab.IV total_len3", tot_len3, 0, failures)
    check_eq("Tab.IV total_fp", tot_fp, 105_056, failures)

    chi2_asymp = 0.0
    chi2_fink = 0.0
    xs_logk: list[float] = []
    ys_a: list[float] = []
    ws_a: list[float] = []
    for r in rows:
        K = r["K"]
        N = r["total_ops"]
        obs = r["confirmed_len4"]
        lam_a = N / (4.0 * K * K)
        lam_f = N * (2.0 * K / (2.0 * K + 1.0)) * (1.0 - 1.0 / K) / (4.0 * K * K)
        chi2_asymp += (obs - lam_a) ** 2 / lam_a
        chi2_fink += (obs - lam_f) ** 2 / lam_f
        xs_logk.append(math.log2(K))
        ys_a.append(obs / lam_a - 1.0)
        ws_a.append(lam_a)  # inverse variance of (obs/lam - 1) under H0 is lam
        if K == 1024:
            p_pois_a = exact_poisson_two_sided_p(obs, lam_a)
            p_pois_f = exact_poisson_two_sided_p(obs, lam_f)
            check_close("Tab.IV K=1024 exact Poisson p (asymp)", p_pois_a, 0.0551, 0.001, failures)
            check_close("Tab.IV K=1024 exact Poisson p (fin-K)", p_pois_f, 0.0713, 0.001, failures)

    p_chi2_a = chi2_df4_sf(chi2_asymp)
    p_chi2_f = chi2_df4_sf(chi2_fink)
    check_close("Tab.IV chi2_asymp", chi2_asymp, 5.4907, 0.005, failures)
    check_close("Tab.IV p_chi2_asymp", p_chi2_a, 0.2406, 0.002, failures)
    check_close("Tab.IV chi2_finK", chi2_fink, 5.0785, 0.005, failures)
    check_close("Tab.IV p_chi2_finK", p_chi2_f, 0.2793, 0.002, failures)

    # Inverse-variance weighted linear regression trend test of c4 vs log2(K)
    w_sum = sum(ws_a)
    x_bar = sum(w * x for w, x in zip(ws_a, xs_logk)) / w_sum
    sxx = sum(w * (x - x_bar) ** 2 for w, x in zip(ws_a, xs_logk))
    z_trend = sum(w * (x - x_bar) * y for w, x, y in zip(ws_a, xs_logk, ys_a)) / math.sqrt(sxx)
    p_trend = math.erfc(abs(z_trend) / math.sqrt(2.0))
    check_close("Tab.IV weighted trend z", z_trend, 1.667, 0.01, failures)
    check_close("Tab.IV weighted trend p", p_trend, 0.0956, 0.002, failures)
    print(f"[PASS] Table IV  (455.67 B steps, 0 3-cycles, chi2={chi2_asymp:.2f} p={p_chi2_a:.3f}, fin-K p={p_chi2_f:.3f}, trend z=+{z_trend:.2f} p={p_trend:.3f})")

    # ------------------------------------------------------------------
    # Table V: 300 s burn-in, 1:1 aburan28, & 56/64-bit GPU Kangaroo
    # ------------------------------------------------------------------
    bi = load_json(rdir, "p256_dp_burnin_300s.json")
    bn = load_json(rdir, "p256_buran_1to1.json")
    k56 = load_json(rdir, "p256_kangaroo_audit_56b.json")
    k64 = load_json(rdir, "p256_kangaroo_live_64b.json")

    st_a = bi["stages"]["stage_a_dpwriter_confirm"]
    st_b = bi["stages"]["stage_b_counter_confirm"]
    st_c = bi["stages"]["stage_c_counter_bare"]
    rate_a = st_a["total_ops"] / st_a["elapsed_s"] / 1e9
    rate_b = st_b["total_ops"] / st_b["elapsed_s"] / 1e9
    rate_c = st_c["total_ops"] / st_c["elapsed_s"] / 1e9
    oh_tot = 100.0 * (rate_c - rate_a) / rate_c
    check_close("Tab.V Stage A G it/s", rate_a, 5.096, 0.002, failures)
    check_close("Tab.V Stage B G it/s", rate_b, 5.097, 0.002, failures)
    check_close("Tab.V Stage C G it/s", rate_c, 5.349, 0.002, failures)
    check_close("Tab.V total overhead %", oh_tot, 4.738, 0.01, failures)
    check_close("Tab.V Stage A power W", st_a["steady_mean_power_W"], 300.0, 0.1, failures)
    check_eq("Tab.V Stage A ECC DBE", st_a["max_ecc_dbe"], 0, failures)

    bn_rate = bn["measurement"]["mean_Gops_s"]
    bn_pwr = bn["measurement"]["steady_mean_power_W"]
    bn_dps = bn["measurement"]["observed_dps"]
    speedup_1to1 = rate_a / bn_rate
    check_close("Tab.V aburan28 Gstep/s", bn_rate, 1.183, 0.002, failures)
    check_close("Tab.V aburan28 power W", bn_pwr, 299.9, 0.1, failures)
    check_eq("Tab.V aburan28 DPs", bn_dps, 6094, failures)
    check_close("Tab.V same-GPU speedup", speedup_1to1, 4.308, 0.005, failures)

    c56 = [t["c"] for t in k56["trials"]]
    check_eq("Tab.V 56-bit trials", len(c56), 50, failures)
    check_close("Tab.V 56-bit mean c", statistics.mean(c56), 1.518, 0.002, failures)
    check_close("Tab.V 56-bit sd c", statistics.stdev(c56), 0.858, 0.002, failures)
    check_eq("Tab.V 64-bit Max-Q trials", len(k64["trials"]), 1, failures)
    check_close("Tab.V 64-bit Max-Q c", k64["trials"][0]["c"], 1.123, 0.002, failures)
    check_close("Tab.V 64-bit Max-Q time", k64["trials"][0]["elapsed_s"], 1.409, 0.002, failures)
    print(f"[PASS] Table V   (300 s P4i_dp={rate_a:.3f} G/s, 1:1 aburan28={bn_rate:.3f} -> {speedup_1to1:.2f}x, 56b c={statistics.mean(c56):.3f}, 64b={k64['trials'][0]['elapsed_s']:.3f} s)")

    # ------------------------------------------------------------------
    # Cross-GPU Replication (RTX 5090 Laptop: 34 variants, 6-round CI, 5x64b)
    # ------------------------------------------------------------------
    lap_abl = load_json(rdir, "p256_rtx5090_laptop_ablation.json")
    lap_bi = load_json(rdir, "p256_rtx5090_laptop_burnin_interleaved.json")
    lap_k64 = load_json(rdir, "p256_rtx5090_laptop_kangaroo_64b.json")

    lmap = {row["name"]: row for row in lap_abl["ablation_walks"]}
    common = sorted(set(amap.keys()) & set(lmap.keys()))
    check_eq("Cross-GPU matched variants", len(common), 34, failures)
    rho = spearman_rho([amap[n]["raw_Gops_s"] for n in common], [lmap[n]["raw_Gops_s"] for n in common])
    check_close("Cross-GPU Spearman rho", rho, 0.9719, 0.001, failures)
    check_close("Cross-GPU P4i G it/s", lmap["P4i_mont_l2coop_b512_1blk_k4_m16"]["raw_Gops_s"], 2.103, 0.002, failures)
    check_close("Cross-GPU P3c G it/s", lmap["P3c_mont_hybrid_b384_w1p2_k1"]["raw_Gops_s"], 1.055, 0.002, failures)

    rds = lap_bi["interleaved_rounds"]
    check_eq("Cross-GPU interleaved rounds", len(rds), 6, failures)
    check_eq("Cross-GPU 6 unique permutations", len({r["order"] for r in rds}), 6, failures)
    dp_ohs = [r["dp_write_oh_pct"] for r in rds]
    m_dp = statistics.mean(dp_ohs)
    sd_dp = statistics.stdev(dp_ohs)
    half_dp = T_CRIT_95[len(dp_ohs) - 1] * sd_dp / math.sqrt(len(dp_ohs))
    check_close("Cross-GPU DP-write mean %", m_dp, 0.950, 0.005, failures)
    check_close("Cross-GPU DP-write CI lo %", m_dp - half_dp, -1.420, 0.01, failures)
    check_close("Cross-GPU DP-write CI hi %", m_dp + half_dp, 3.320, 0.01, failures)
    os_lap = lap_bi["overhead_summary"]
    check_eq("Cross-GPU DP replay verified", os_lap["replayed_dp_verified"], 64, failures)
    check_eq("Cross-GPU DP memcmp 32B pass", os_lap["replayed_dp_memcmp_32b_pass"], 64, failures)
    check_eq("Cross-GPU DP malformed", os_lap["replayed_dp_malformed"], 0, failures)
    check_eq("Cross-GPU DP replay gate", os_lap["dp_replay_gate_passed"], True, failures)

    c64_lap = [t["c"] for t in lap_k64["trials"]]
    m64 = statistics.mean(c64_lap)
    sd64 = statistics.stdev(c64_lap)
    half64 = T_CRIT_95[len(c64_lap) - 1] * sd64 / math.sqrt(len(c64_lap))
    check_eq("Cross-GPU 64-bit trials", len(c64_lap), 5, failures)
    check_close("Cross-GPU 64-bit mean c", m64, 1.249, 0.002, failures)
    check_close("Cross-GPU 64-bit Student-t lo", m64 - half64, 0.687, 0.003, failures)
    check_close("Cross-GPU 64-bit Student-t hi", m64 + half64, 1.812, 0.003, failures)
    print(f"[PASS] Cross-GPU (34 variants rho={rho:.4f}, 6-round DP CI=[{m_dp-half_dp:+.2f}%, {m_dp+half_dp:+.2f}%], 64/64 memcmp PASS, 5x64b c={m64:.3f})")

    # ------------------------------------------------------------------
    # Table VI & Table S-III: Security projections
    # ------------------------------------------------------------------
    e_ops_full = math.sqrt(math.pi * N_256 / 4.0)
    gpu_yr_8s = e_ops_full / (p4i_s["raw_Gops_s"] * 1e9 * SEC_PER_YEAR)
    gpu_yr_300s = e_ops_full / (rate_a * 1e9 * SEC_PER_YEAR)
    energy_j_8s = (e_ops_full / (p4i_s["raw_Gops_s"] * 1e9)) * p4i_s["mean_power_W"]
    solar_h = energy_j_8s / (SOLAR_LUMINOSITY_W * 3600.0)
    check_close("Tab.S-III log2(E[ops])", math.log2(e_ops_full), 127.83, 0.01, failures)
    check_close("Tab.S-III 8s GPU-yr (x1e21)", gpu_yr_8s / 1e21, 1.730, 0.01, failures)
    check_close("Tab.S-III 300s GPU-yr (x1e21)", gpu_yr_300s / 1e21, 1.875, 0.01, failures)
    check_close("Tab.S-III solar hours", solar_h, 10.9, 0.1, failures)

    # 104-bit 2x Max-Q (d=25, m_total=2*1,540,096)
    sust_factor = p4i_s["raw_Gops_s"] / rate_a
    m2 = 2 * bi["config"]["walkers"]
    ops_104_115 = 1.15 * (2.0 ** 52) + m2 * (2.0 ** 25)
    ops_104_136 = 1.36 * (2.0 ** 52) + m2 * (2.0 ** 25)
    d104_lo = ops_104_115 / (2.0 * p4i_s["raw_Gops_s"] * 1e9 * 86400.0)
    d104_hi = ops_104_136 / (2.0 * p4i_s["raw_Gops_s"] * 1e9 * 86400.0)
    check_close("Tab.VI 104b 8s lo (days)", d104_lo, 5.54, 0.02, failures)
    check_close("Tab.VI 104b 8s hi (days)", d104_hi, 6.53, 0.02, failures)
    check_close("Tab.VI 104b sustained lo (days)", d104_lo * sust_factor, 6.00, 0.02, failures)
    check_close("Tab.VI 104b sustained hi (days)", d104_hi * sust_factor, 7.07, 0.02, failures)
    print(f"[PASS] Table VI & S-III (2^127.83 ops, {gpu_yr_8s:.2e} GPU-yr, 104b={d104_lo:.2f}-{d104_hi:.2f} d 8s / {d104_lo*sust_factor:.2f}-{d104_hi*sust_factor:.2f} d sustained)")

    # ------------------------------------------------------------------
    # Table S-II: Two-host x86-64 BMI2+ADX CPU controls
    # ------------------------------------------------------------------
    cpu_mob = load_json(rdir, "p256_cpu_baseline.json")
    cpu_ws = load_json(rdir, "p256_cpu_baseline_workstation.json")
    ws48 = {s["threads"]: s for s in cpu_ws["speedup_summary"]}[48]
    mob24 = {s["threads"]: s for s in cpu_mob["speedup_summary"]}[24]
    check_close("Tab.S-II 9960X 48T Mont M/s", ws48["walk_mont_Mits_s"], 241.991, 0.01, failures)
    check_close("Tab.S-II 9960X 48T Sol M/s", ws48["walk_solinas_Mits_s"], 190.423, 0.01, failures)
    check_close("Tab.S-II 9960X 48T ratio", ws48["walk_mont_over_sol"], 1.271, 0.002, failures)
    check_close("Tab.S-II mobile 24T Mont M/s", mob24["walk_mont_Mits_s"], 64.097, 0.01, failures)
    check_close("Tab.S-II mobile 24T Sol M/s", mob24["walk_solinas_Mits_s"], 49.783, 0.01, failures)
    check_close("Tab.S-II mobile 24T ratio", mob24["walk_mont_over_sol"], 1.288, 0.002, failures)
    check_close("Tab.S-II GPU/48T sustained", (rate_a * 1000.0) / ws48["walk_mont_Mits_s"], 21.06, 0.05, failures)
    print(f"[PASS] Table S-II (9960X 48T {ws48['walk_mont_Mits_s']:.2f} vs {ws48['walk_solinas_Mits_s']:.2f} M/s = {ws48['walk_mont_over_sol']:.3f}x; mobile 24T {mob24['walk_mont_Mits_s']:.2f} vs {mob24['walk_solinas_Mits_s']:.2f} = {mob24['walk_mont_over_sol']:.3f}x)")

    if failures:
        print("\nFAILED CHECKS:")
        for f in failures:
            print(f"  [FAIL] {f}")
        return 1

    print("\nALL PAPER TABLES & CLAIMS CONSISTENT WITH ARCHIVED JSONs (Tables I-VI, S-II, S-III).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
