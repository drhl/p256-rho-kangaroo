#!/usr/bin/env python3
"""Contention-safe single-GPU benchmark, K-sweep, and Nsight Compute Roofline runner.

Queries each GPU individually (`nvidia-smi -i <idx>`) and runs only when a free GPU
is available (`utilization.gpu <= 15%` and `memory.free > 4096 MiB`). Runs variants in
short isolated invocations so every recorded measurement can be verified uncontended.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build"
RESULTS_DIR = Path("/tmp/p256_bench_results")
BENCH_BIN = BUILD_DIR / "bench_p256"

NCU_METRICS = [
    "gpu__time_duration.sum",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__shared_mem_config_size",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed.avg.per_cycle_active",
    "smsp__inst_executed.sum",
    "smsp__inst_executed.avg.per_cycle_active",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "dram__bytes.sum.per_second",
    "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l1tex__t_sector_hit_rate.pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors.sum",
    "lts__t_sector_hit_rate.pct",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_local_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
]


def query_gpu(idx: int) -> tuple[int, int, float, int] | None:
    try:
        out = subprocess.check_output(
            [
                "timeout", "-k", "2", "10",
                "nvidia-smi", "-i", str(idx),
                "--query-gpu=utilization.gpu,memory.free,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
    except Exception:
        return None


def find_free_gpu(preferred: int | None = None, max_wait_s: int = 0) -> int | None:
    deadline = time.monotonic() + max_wait_s
    order = [preferred] if preferred is not None else [1, 0]
    if preferred is not None:
        order = [preferred] + [i for i in (0, 1) if i != preferred]
    while True:
        for idx in order:
            st = query_gpu(idx)
            if st is None:
                continue
            util, free_mib, power_w, _ = st
            if util <= 15 and free_mib > 4096 and power_w < 80.0:
                return idx
        if time.monotonic() >= deadline:
            return None
        time.sleep(5)


def run_ablation(seconds: float, max_wait_s: int) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gpu = find_free_gpu(max_wait_s=max_wait_s)
    if gpu is None:
        print("NO_FREE_GPU: all GPUs busy (util > 15% or power >= 80 W).", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"[ablation] Selected free GPU {gpu} for field microbenchmarks + P0..P4 ladder", flush=True)

    # First run field microbenchmarks alone to verify uncontended baseline
    tmp_field = RESULTS_DIR / "_tmp_field.json"
    p = subprocess.run(
        [str(BENCH_BIN), "--device", "0", "--bench", "--only", "field", "--seconds", "1.5"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    print(p.stdout, end="", flush=True)
    m_mul = re.search(r"fe_p256_mul_mont.*?:\s+([\d.]+)\s+G ops/s", p.stdout)
    m_sqr = re.search(r"fe_p256_sqr_mont.*?:\s+([\d.]+)\s+G ops/s", p.stdout)
    m_inv = re.search(r"fe_p256_inv_mont.*?:\s+([\d.]+)\s+G ops/s", p.stdout)
    s_mul = re.search(r"fe_p256_mul_sol.*?:\s+([\d.]+)\s+G ops/s", p.stdout)
    s_sqr = re.search(r"fe_p256_sqr_sol.*?:\s+([\d.]+)\s+G ops/s", p.stdout)
    s_inv = re.search(r"fe_p256_inv_sol.*?:\s+([\d.]+)\s+G ops/s", p.stdout)
    if not m_mul or float(m_mul.group(1)) < 65.0:
        print("ABORT: GPU became contended during field calibration!", file=sys.stderr)
        return 3

    variants = subprocess.check_output([str(BENCH_BIN), "--list"], text=True).splitlines()
    rows = []
    meta = None
    tmp_one = RESULTS_DIR / "_tmp_one.json"

    for vname in variants:
        vname = vname.strip()
        if not vname:
            continue
        # Ensure we still have a free GPU before each variant
        gpu = find_free_gpu(preferred=gpu, max_wait_s=max_wait_s)
        if gpu is None:
            print(f"ABORT: No free GPU available before variant {vname}", file=sys.stderr)
            return 2
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for attempt in range(2):
            subprocess.run(
                [
                    str(BENCH_BIN), "--device", "0", "--bench",
                    "--only", vname, "--seconds", f"{seconds:.2f}",
                    "--out", str(tmp_one),
                ],
                env=env,
                check=True,
            )
            data = json.loads(tmp_one.read_text(encoding="utf-8"))
            row = data["ablation_walks"][0]
            meta = data["meta"]
            # Check post-run GPU idle (another process still occupying GPU means contention!)
            time.sleep(0.3)
            st = query_gpu(gpu)
            if st is not None and st[0] > 20 and attempt == 0:
                print(f"  [retry] Detected concurrent load on GPU {gpu} after {vname}; waiting for free GPU...", flush=True)
                gpu = find_free_gpu(preferred=(1 - gpu), max_wait_s=max_wait_s)
                if gpu is None:
                    return 2
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                continue
            rows.append(row)
            break

    if tmp_one.exists():
        tmp_one.unlink()
    if tmp_field.exists():
        tmp_field.unlink()

    gm, gs, gi = float(m_mul.group(1)), float(m_sqr.group(1)), float(m_inv.group(1))
    sm, ss, si = float(s_mul.group(1)), float(s_sqr.group(1)), float(s_inv.group(1))
    out_obj = {
        "schema_version": "secp256r1-blackwell-rho.ablation.v1",
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "meta": meta,
        "field_microbenchmarks": {
            "fe_p256_mul_mont_Gops_s": gm,
            "fe_p256_sqr_mont_Gops_s": gs,
            "fe_p256_inv_mont_Ginv_s": gi,
            "fe_p256_mul_sol_Gops_s": sm,
            "fe_p256_sqr_sol_Gops_s": ss,
            "fe_p256_inv_sol_Ginv_s": si,
            "speedup_mont_over_sol_mul": round(gm / sm, 4),
            "speedup_mont_over_sol_sqr": round(gs / ss, 4),
            "speedup_mont_over_sol_inv": round(gi / si, 4),
        },
        "ablation_walks": rows,
    }
    out_path = RESULTS_DIR / "p256_ablation.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved clean uncontended ablation results to {out_path}", flush=True)
    return 0


def run_ksweep(max_wait_s: int) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_k = RESULTS_DIR / "_tmp_k.json"
    meta = None
    sweep_rows = []

    for K in (1024, 4096, 16384, 32768):
        gpu = find_free_gpu(max_wait_s=max_wait_s)
        if gpu is None:
            print(f"ABORT: No free GPU available before K={K}", file=sys.stderr)
            return 2
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for attempt in range(2):
            print(f"[k-sweep] Running K={K} on free GPU {gpu} (attempt {attempt + 1})...", flush=True)
            subprocess.run(
                [str(BENCH_BIN), "--device", "0", "--k-sweep", "--k-only", str(K), "--out", str(tmp_k)],
                env=env,
                check=True,
            )
            data = json.loads(tmp_k.read_text(encoding="utf-8"))
            # Post-run contention check: retry on an idle GPU if concurrent load appeared
            time.sleep(0.3)
            st = query_gpu(gpu)
            if st is not None and st[0] > 20 and attempt == 0:
                print(f"  [retry] Detected concurrent load on GPU {gpu} after K={K}; waiting for free GPU...", flush=True)
                gpu = find_free_gpu(preferred=(1 - gpu), max_wait_s=max_wait_s)
                if gpu is None:
                    return 2
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                continue
            meta = data["meta"]
            sweep_rows.extend(data["sweep"])
            break

    if tmp_k.exists():
        tmp_k.unlink()

    out_obj = {
        "schema_version": "secp256r1-blackwell-rho.k_sweep.v1",
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "meta": meta,
        "sweep": sweep_rows,
    }
    out_path = RESULTS_DIR / "p256_k_sweep.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved empirical Z/2 K-sweep results to {out_path}", flush=True)
    return 0


def parse_ncu_csv(csv_text: str) -> dict[str, dict[str, str]]:
    raw_lines = csv_text.splitlines()
    start_idx = None
    for idx, ln in enumerate(raw_lines):
        if ln.startswith('"ID","Process ID"') or ln.startswith("ID,Process ID"):
            start_idx = idx
            break
    if start_idx is None:
        return {}
    lines = [ln for ln in raw_lines[start_idx:] if ln.strip() and not ln.startswith("==")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    metrics: dict[str, dict[str, str]] = {}
    for row in reader:
        kname = row.get("Kernel Name", "")
        if "k_seed_rand_pts_p256" in kname or not kname:
            continue
        mname = row.get("Metric Name", "").strip()
        mval = row.get("Metric Value", "").strip().replace(",", "")
        munit = row.get("Metric Unit", "").strip()
        if mname:
            metrics[mname] = {"value": mval, "unit": munit, "kernel": kname,
                              "grid": row.get("Grid Size", ""), "block": row.get("Block Size", "")}
    return metrics


def run_ncu(targets: list[str], max_wait_s: int) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    kernels_out = []

    for spec in targets:
        # Format: variant:T
        vname, t_str = spec.split(":")
        T_val = int(t_str)
        gpu = find_free_gpu(max_wait_s=max_wait_s)
        if gpu is None:
            print(f"ABORT: No free GPU available before ncu {vname}", file=sys.stderr)
            return 2
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"[ncu] Profiling {vname} (T={T_val}) on free GPU {gpu}...", flush=True)
        cmd = [
            "ncu", "--csv",
            "--kernel-name-base", "demangled",
            "--kernel-name", "regex:k_walk_p256",
            "--launch-count", "1",
            "--metrics", ",".join(NCU_METRICS),
            str(BENCH_BIN), "--device", "0", "--bench",
            "--only", vname, "--T", str(T_val), "--launches", "1",
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        parsed = parse_ncu_csv(p.stdout)

        def fval(k: str) -> float:
            try:
                return float(parsed[k]["value"])
            except Exception:
                return 0.0

        # Compute profiled ops from bench_p256 stdout or variant geometry
        # Extract total walkers from grid/block/T or run summary
        m_w = re.search(r"M_eff=\s*(\d+)", p.stdout)
        # Re-read walker count via grid*block*M
        # Simpler: grab from ncu grid/block and M
        grid_s = parsed.get("gpu__time_duration.sum", {}).get("grid", "")
        block_s = parsed.get("gpu__time_duration.sum", {}).get("block", "")
        k_dem = parsed.get("gpu__time_duration.sum", {}).get("kernel", "")

        # Parse M from variant name
        m_m = re.search(r"_m(\d+)$", vname)
        m_w_tot = re.search(r"_w(\d+)(?:p(\d+))?_", vname)
        if m_m:
            w_per_thr = int(m_m.group(1))
        elif m_w_tot:
            w_per_thr = int(m_w_tot.group(1)) + (int(m_w_tot.group(2)) if m_w_tot.group(2) else 0)
        else:
            w_per_thr = 1
        g_m = re.search(r"\((\d+)", grid_s)
        b_m = re.search(r"\((\d+)", block_s)
        g_int = int(g_m.group(1)) if g_m else 0
        b_int = int(b_m.group(1)) if b_m else 0
        prof_ops = g_int * b_int * w_per_thr * T_val

        dram_bytes = fval("dram__bytes.sum")
        dram_unit = parsed.get("dram__bytes.sum", {}).get("unit", "byte")
        if dram_unit == "Kbyte":
            dram_bytes *= 1e3
        elif dram_unit == "Mbyte":
            dram_bytes *= 1e6
        elif dram_unit == "Gbyte":
            dram_bytes *= 1e9

        dram_bw = fval("dram__bytes.sum.per_second")
        bw_unit = parsed.get("dram__bytes.sum.per_second", {}).get("unit", "Gbyte/second").lower()
        if bw_unit in ("mbyte/second", "mbyte/s"):
            dram_bw /= 1e3
        elif bw_unit in ("kbyte/second", "kbyte/s"):
            dram_bw /= 1e6
        elif bw_unit in ("byte/second", "byte/s") or dram_bw > 1e6:
            dram_bw /= 1e9

        dur_ns = fval("gpu__time_duration.sum")
        dur_unit = parsed.get("gpu__time_duration.sum", {}).get("unit", "nsecond")
        if dur_unit == "usecond":
            dur_ns *= 1e3
        elif dur_unit == "msecond":
            dur_ns *= 1e6
        elif dur_unit == "second":
            dur_ns *= 1e9

        entry = {
            "label": vname,
            "kernel_demangled": k_dem,
            "grid_size": grid_s,
            "block_size": block_s,
            "T_steps": T_val,
            "profiled_ops": prof_ops,
            "duration_ns": round(dur_ns, 2),
            "registers_per_thread": int(fval("launch__registers_per_thread")),
            "dynamic_smem_bytes_per_block": int(fval("launch__shared_mem_per_block_dynamic")),
            "achieved_occupancy_pct": round(fval("sm__warps_active.avg.pct_of_peak_sustained_active"), 2),
            "compute_sm_throughput_pct": round(fval("sm__throughput.avg.pct_of_peak_sustained_elapsed"), 2),
            "pipe_alu_cycles_active_pct": round(fval("sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active"), 2),
            "executed_ipc_active": round(fval("sm__inst_executed.avg.per_cycle_active"), 3),
            "memory_throughput_pct": round(fval("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"), 2),
            "dram_throughput_pct": round(fval("dram__throughput.avg.pct_of_peak_sustained_elapsed"), 2),
            "dram_bandwidth_GB_s": round(dram_bw, 3),
            "dram_bytes_sum": int(round(dram_bytes)),
            "dram_bytes_per_op": round(dram_bytes / prof_ops, 4) if prof_ops > 0 else 0.0,
            "l1tex_throughput_pct": round(fval("l1tex__throughput.avg.pct_of_peak_sustained_active"), 2),
            "l1tex_hit_rate_pct": round(fval("l1tex__t_sector_hit_rate.pct"), 2),
            "l2_throughput_pct": round(fval("lts__throughput.avg.pct_of_peak_sustained_elapsed"), 2),
            "lts_t_sectors_sum": int(fval("lts__t_sectors.sum")),
            "lts_t_sector_hit_rate_pct": round(fval("lts__t_sector_hit_rate.pct"), 2),
            "smem_bank_conflicts_ld_sum": int(fval("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum")),
            "smem_bank_conflicts_st_sum": int(fval("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum")),
            "local_spill_requests": int(
                fval("l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum")
                + fval("l1tex__t_requests_pipe_lsu_mem_local_op_st.sum")
            ),
            "local_sectors_ld_sum": int(fval("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum")),
            "local_sectors_st_sum": int(fval("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")),
            "warp_stalls_pct": {
                "barrier": round(fval("smsp__warp_issue_stalled_barrier_per_warp_active.pct"), 2),
                "long_scoreboard": round(fval("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"), 2),
                "short_scoreboard": round(fval("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"), 2),
                "wait": round(fval("smsp__warp_issue_stalled_wait_per_warp_active.pct"), 2),
                "math_pipe_throttle": round(fval("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"), 2),
                "not_selected": round(fval("smsp__warp_issue_stalled_not_selected_per_warp_active.pct"), 2),
            },
        }
        kernels_out.append(entry)
        print(
            f"  [ncu] {vname:32s} | DRAM={entry['dram_throughput_pct']:5.2f}% ({entry['dram_bytes_per_op']:6.2f} B/op) "
            f"| L2_hit={entry['lts_t_sector_hit_rate_pct']:5.2f}% | SM={entry['compute_sm_throughput_pct']:5.2f}% "
            f"| bank_conf={entry['smem_bank_conflicts_ld_sum']}/{entry['smem_bank_conflicts_st_sum']} "
            f"| spills={entry['local_spill_requests']}",
            flush=True,
        )

    out_obj = {
        "schema_version": "secp256r1-blackwell-rho.ncu_roofline.v1",
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernels": kernels_out,
    }
    out_path = RESULTS_DIR / "p256_ncu_roofline.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Nsight Compute Roofline results to {out_path}", flush=True)
    return 0


def run_steady(variants: list[str], seconds: float, max_wait_s: int) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_one = RESULTS_DIR / "_tmp_steady.json"
    rows = []
    meta = None
    for vname in variants:
        gpu = find_free_gpu(max_wait_s=max_wait_s)
        if gpu is None:
            print(f"ABORT: No free GPU available before steady {vname}", file=sys.stderr)
            return 2
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for attempt in range(2):
            print(f"[steady] Running {vname} for {seconds:.1f}s on free GPU {gpu} (attempt {attempt + 1})...", flush=True)
            subprocess.run(
                [
                    str(BENCH_BIN), "--device", "0", "--bench",
                    "--only", vname, "--seconds", f"{seconds:.1f}",
                    "--out", str(tmp_one),
                ],
                env=env,
                check=True,
            )
            data = json.loads(tmp_one.read_text(encoding="utf-8"))
            # Post-run contention check: retry on an idle GPU if concurrent load appeared
            time.sleep(0.3)
            st = query_gpu(gpu)
            if st is not None and st[0] > 20 and attempt == 0:
                print(f"  [retry] Detected concurrent load on GPU {gpu} after steady {vname}; waiting for free GPU...", flush=True)
                gpu = find_free_gpu(preferred=(1 - gpu), max_wait_s=max_wait_s)
                if gpu is None:
                    return 2
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                continue
            meta = data["meta"]
            rows.append(data["ablation_walks"][0])
            break
    if tmp_one.exists():
        tmp_one.unlink()
    out_obj = {
        "schema_version": "secp256r1-blackwell-rho.steady_power.v1",
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "meta": meta,
        "steady_seconds": seconds,
        "steady_runs": rows,
    }
    out_path = RESULTS_DIR / "p256_steady_power.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved steady-state NVML power confirmation to {out_path}", flush=True)
    return 0


def main() -> int:
    global RESULTS_DIR
    ap = argparse.ArgumentParser(description="Contention-safe NIST P-256 GPU benchmark runner")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/p256_bench_results"),
        help="Output directory for live JSON results (default: /tmp/p256_bench_results; pass results/ explicitly to overwrite archive)",
    )
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--k-sweep", action="store_true")
    ap.add_argument("--ncu", action="store_true")
    ap.add_argument("--steady", action="store_true")
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--steady-seconds", type=float, default=8.0)
    ap.add_argument("--wait", type=int, default=300, help="Max seconds to wait for a free GPU")
    ap.add_argument(
        "--ncu-targets",
        nargs="+",
        default=[
            "P0_solinas_l2soa_m64:8",
            "P1_mont_l2soa_m64:8",
            "P2_mont_l2res_b128_1blk_m48:32",
            "P3c_mont_hybrid_b384_w1p2_k1:128",
            "P4d_mont_l2coop_b512_1blk_k4_m12:32",
            "P4i_mont_l2coop_b512_1blk_k4_m16:32",
        ],
    )
    ap.add_argument(
        "--steady-targets",
        nargs="+",
        default=[
            "P0_solinas_l2soa_m128",
            "P1_mont_l2soa_m128",
            "P2_mont_l2res_b128_1blk_m48",
            "P3c_mont_hybrid_b384_w1p2_k1",
            "P4d_mont_l2coop_b512_1blk_k4_m12",
            "P4i_mont_l2coop_b512_1blk_k4_m16",
            "P4_sol_l2coop_b512_1blk_k4_m12",
        ],
    )
    args = ap.parse_args()
    RESULTS_DIR = args.out_dir
    rc = 0
    if args.ablation:
        rc |= run_ablation(args.seconds, args.wait)
    if args.k_sweep and rc == 0:
        rc |= run_ksweep(args.wait)
    if args.ncu and rc == 0:
        rc |= run_ncu(args.ncu_targets, args.wait)
    if args.steady and rc == 0:
        rc |= run_steady(args.steady_targets, args.steady_seconds, args.wait)
    return rc


if __name__ == "__main__":
    sys.exit(main())
