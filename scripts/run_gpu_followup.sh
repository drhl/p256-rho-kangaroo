#!/usr/bin/env bash
# ============================================================================
# secp256r1-blackwell-rho — Turnkey GPU Validation & 1:1 Follow-Up Suite
#
# Runs end-to-end validation and 1:1 benchmarks on an idle NVIDIA Blackwell GPU:
#   1. Pre-flight GPU idle & ECC Enabled check (never competes with busy jobs)
#   2. Rebuild & run fixed test_p256 (doubling P=Q, inverse P=-Q, sloppy inv)
#   3. Build multi-arch p256_kangaroo_solver (sm_86;sm_89;sm_120), verify
#      0 B spills/stack via ptxas, run:
#        - --mode self-test (CPU vs GPU bit-exact walk/DP + live 40-bit solve)
#        - --mode kangaroo-audit --bits 56 --trials 50  -> <OUT_DIR>/p256_kangaroo_audit_56b.json
#        - --mode kangaroo-audit --bits 64 --trials 1   -> <OUT_DIR>/p256_kangaroo_live_64b.json
#        - --mode dp-overhead-burnin --duration 300 --dp-bits 26 --K 32768
#                                                       -> <OUT_DIR>/p256_dp_burnin_300s.json
#   4. Clone, build, and 1:1 benchmark aburan28/rho-blackwell (pinned commit 8b524a03)
#      on the EXACT SAME GPU with 30 s thermal warmup + 60 s steady-state
#      1 Hz NVML telemetry -> <OUT_DIR>/p256_buran_1to1.json
#      (Default OUT_DIR is /tmp/p256_followup_results so archival results/ and
#      results/SHA256SUMS are never overwritten unless --out-dir results is passed.)
#
# Usage:
#   bash scripts/run_gpu_followup.sh [OPTIONS]
#
# Options:
#   --gpu N             Physical GPU index (default: 0)
#   --build-dir DIR     Build output directory (default: build)
#   --out-dir DIR       JSON results directory (default: /tmp/p256_followup_results)
#   --burnin-sec SEC    Duration of Stage A P4i_dp burn-in in seconds (default: 300)
#   --kangaroo-bits B   Bit-width for multi-trial Kangaroo audit (default: 56)
#   --kangaroo-trials N Number of independent random keys to solve (default: 50)
#   --buran-warmup-sec SEC Warmup duration before Buran-Nguyen measurement (default: 30)
#   --buran-sec SEC     Target steady-state duration for Buran-Nguyen 1:1 (default: 60)
#   --buran-cmd CMD     Optional explicit shell command override for P-256 benchmark inside repo
#   --skip-buran        Skip Step 4 (aburan28/rho-blackwell 1:1 benchmark)
#   --only-buran        Run only Step 1 + Step 4
#   --allow-ecc-off     Do not abort if ECC mode is Disabled
#   --force-busy-gpu    Proceed even if GPU utilization > 15% or power >= 80 W
#   -h, --help          Show this help message
# ============================================================================

set -euo pipefail

GPU_IDX=0
BUILD_DIR="build"
OUT_DIR="/tmp/p256_followup_results"
BURNIN_SEC=300
KANG_BITS=56
KANG_TRIALS=50
BURAN_WARMUP_SEC=30
BURAN_SEC=60
BURAN_CMD=""
SKIP_BURAN=0
ONLY_BURAN=0
ALLOW_ECC_OFF=0
FORCE_BUSY_GPU=0

usage() {
  sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)             GPU_IDX="$2"; shift 2 ;;
    --build-dir)       BUILD_DIR="$2"; shift 2 ;;
    --out-dir)         OUT_DIR="$2"; shift 2 ;;
    --burnin-sec)      BURNIN_SEC="$2"; shift 2 ;;
    --kangaroo-bits)   KANG_BITS="$2"; shift 2 ;;
    --kangaroo-trials) KANG_TRIALS="$2"; shift 2 ;;
    --buran-warmup-sec) BURAN_WARMUP_SEC="$2"; shift 2 ;;
    --buran-sec)       BURAN_SEC="$2"; shift 2 ;;
    --buran-cmd)       BURAN_CMD="$2"; shift 2 ;;
    --skip-buran)      SKIP_BURAN=1; shift ;;
    --only-buran)      ONLY_BURAN=1; shift ;;
    --allow-ecc-off)   ALLOW_ECC_OFF=1; shift ;;
    --force-busy-gpu)  FORCE_BUSY_GPU=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

LOG_DIR="/tmp/p256_gpu_followup_logs"
mkdir -p "${BUILD_DIR}" "${OUT_DIR}" "${LOG_DIR}"
T_START=$(date +%s)

check_gpu_idle() {
  local phase_label="$1"
  local line
  line=$(timeout -k 2 10 nvidia-smi -i "${GPU_IDX}" \
    --query-gpu=utilization.gpu,memory.free,power.draw,temperature.gpu \
    --format=csv,noheader,nounits | head -n 1)
  IFS=',' read -r util free_mib power_w temp_c <<< "${line}"
  util=$(echo "${util}" | xargs)
  free_mib=$(echo "${free_mib}" | xargs)
  power_w=$(echo "${power_w}" | xargs)
  temp_c=$(echo "${temp_c}" | xargs)
  echo "  [${phase_label}] GPU ${GPU_IDX} state: util=${util}%, free=${free_mib} MiB, power=${power_w} W, temp=${temp_c} C"
  if [[ "${FORCE_BUSY_GPU}" -eq 0 ]]; then
    local p_int="${power_w%%.*}"
    if [[ "${util}" -gt 15 ]] || [[ "${free_mib}" -lt 8192 ]] || [[ "${p_int}" -ge 80 ]]; then
      echo "ABORT [${phase_label}]: GPU ${GPU_IDX} is not idle (util=${util}%, free=${free_mib} MiB, power=${power_w} W)." >&2
      echo "Re-run when GPU is free, select another GPU with --gpu <idx>, or pass --force-busy-gpu." >&2
      exit 2
    fi
  fi
}

echo "============================================================================"
echo " secp256r1-blackwell-rho — GPU Validation & 1:1 Follow-Up Suite"
echo "============================================================================"

export CUDA_DEVICE_ORDER=PCI_BUS_ID

# ----------------------------------------------------------------------------
# Step 1: Pre-flight GPU Identity, Idle Gate & ECC Check
# ----------------------------------------------------------------------------
echo ""
echo "=== [Step 1/4] Pre-Flight GPU Idle & ECC Gate ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found." >&2
  exit 1
fi
if ! command -v nvcc >/dev/null 2>&1; then
  if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  else
    echo "ERROR: nvcc not found on PATH." >&2
    exit 1
  fi
fi

GPU_INFO=$(nvidia-smi -i "${GPU_IDX}" \
  --query-gpu=name,compute_cap,driver_version,ecc.mode.current,power.limit \
  --format=csv,noheader | head -n 1)
IFS=',' read -r GPU_NAME GPU_CC GPU_DRV GPU_ECC GPU_PLIM <<< "${GPU_INFO}"
GPU_NAME=$(echo "${GPU_NAME}" | xargs)
GPU_CC=$(echo "${GPU_CC}" | xargs)
GPU_DRV=$(echo "${GPU_DRV}" | xargs)
GPU_ECC=$(echo "${GPU_ECC}" | xargs)
GPU_PLIM=$(echo "${GPU_PLIM}" | xargs)
SM_ARCH="sm_${GPU_CC//./}"

echo "  GPU ${GPU_IDX}  : ${GPU_NAME} (cc ${GPU_CC} / ${SM_ARCH})"
echo "  Driver : ${GPU_DRV} | Power Cap: ${GPU_PLIM} | ECC: ${GPU_ECC}"
echo "  nvcc   : $(nvcc --version | tail -n 1)"

if [[ "${ALLOW_ECC_OFF}" -eq 0 ]] && [[ "${GPU_ECC}" != "Enabled" ]]; then
  echo "ABORT: ECC mode is '${GPU_ECC}' (expected 'Enabled'). Pass --allow-ecc-off to override." >&2
  exit 3
fi

check_gpu_idle "pre-flight"
export CUDA_VISIBLE_DEVICES="${GPU_IDX}"

if [[ "${ONLY_BURAN}" -eq 0 ]]; then
  # --------------------------------------------------------------------------
  # Step 2: Build & Run Fixed test_p256 (Doubling P=Q, Inverse P=-Q, Sloppy Inv)
  # --------------------------------------------------------------------------
  echo ""
  echo "=== [Step 2/4] Build & Run Fixed test_p256 Bit-Exact Suite ==="
  cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
    -DP256_ENABLE_PTXAS_VERBOSE=ON \
    -DP256_BUILD_TESTS=ON
  cmake --build "${BUILD_DIR}" --target test_p256 -j "$(nproc)"

  ./"${BUILD_DIR}/test_p256" --device 0 | tee "${LOG_DIR}/test_p256.log"
  if grep -Eq "dbl=[1-9]|double_hits=[1-9]|doubling.*PASS|P=Q" "${LOG_DIR}/test_p256.log"; then
    echo "  [OK] Confirmed P=Q doubling corner coverage in test_p256 output."
  else
    echo "  [WARN] test_p256 exited 0 but no non-zero dbl/double_hits counter was found in log." >&2
    exit 4
  fi
  sleep 1
  check_gpu_idle "post-test_p256"

  # --------------------------------------------------------------------------
  # Step 3: Build Multi-Arch p256_kangaroo_solver + Zero-Spill Gate + Audits
  # --------------------------------------------------------------------------
  echo ""
  echo "=== [Step 3/4] Build p256_kangaroo_solver & Execute Kangaroo / DP Burn-In Audits ==="
  nvcc -O3 -std=c++20 -lineinfo --ptxas-options=-v \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_120,code=sm_120 \
    -Xcompiler=-Wall -Xcompiler=-Wextra \
    -Isrc src/kangaroo/p256_kangaroo_solver.cu \
    -o "${BUILD_DIR}/p256_kangaroo_solver" -lpthread -ldl \
    2>&1 | tee "${LOG_DIR}/p256_kangaroo_ptxas.log"

  # Enforce 0 B stack frame / 0 B spill stores / 0 B spill loads across all compiled kernels!
  if grep -E "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" "${LOG_DIR}/p256_kangaroo_ptxas.log"; then
    echo "ERROR: Non-zero stack frame or register spills detected in ptxas output!" >&2
    exit 4
  fi
  echo "  [OK] ptxas verified: 0 B stack frame, 0 B spill stores, 0 B spill loads on sm_86/sm_89/sm_120!"

  echo ""
  echo "  [3a] Running --mode self-test (CPU vs GPU bit-exact walk/DP + live 40-bit solve)..."
  ./"${BUILD_DIR}/p256_kangaroo_solver" --device 0 --mode self-test \
    | tee "${LOG_DIR}/kangaroo_selftest.log"

  echo ""
  echo "  [3b] Running --mode kangaroo-audit --bits ${KANG_BITS} --trials ${KANG_TRIALS}..."
  ./"${BUILD_DIR}/p256_kangaroo_solver" --device 0 --mode kangaroo-audit \
    --bits "${KANG_BITS}" --trials "${KANG_TRIALS}" --jump-k 1024 \
    --out "${OUT_DIR}/p256_kangaroo_audit_${KANG_BITS}b.json" \
    | tee "${LOG_DIR}/kangaroo_audit_${KANG_BITS}b.log"

  echo ""
  echo "  [3c] Running live 64-bit NIST P-256 Kangaroo solve..."
  ./"${BUILD_DIR}/p256_kangaroo_solver" --device 0 --mode kangaroo-audit \
    --bits 64 --trials 1 --jump-k 4096 \
    --out "${OUT_DIR}/p256_kangaroo_live_64b.json" \
    | tee "${LOG_DIR}/kangaroo_live_64b.log"

  echo ""
  echo "  [3d] Running ${BURNIN_SEC} s sustained P4i DP-writer + k_confirm_cycles thermal burn-in..."
  ./"${BUILD_DIR}/p256_kangaroo_solver" --device 0 --mode dp-overhead-burnin \
    --duration "${BURNIN_SEC}" --dp-bits 26 --K 32768 --walkers-m 16 \
    --warmup-sec 30 --compare-sec 60 \
    --out "${OUT_DIR}/p256_dp_burnin_${BURNIN_SEC}s.json" \
    | tee "${LOG_DIR}/dp_burnin_${BURNIN_SEC}s.log"

  sleep 5
  check_gpu_idle "post-kangaroo-and-burnin"
fi

# ----------------------------------------------------------------------------
# Step 4: 1:1 Same-GPU Benchmark of Buran & Nguyen (aburan28/rho-blackwell)
# ----------------------------------------------------------------------------
if [[ "${SKIP_BURAN}" -eq 0 ]]; then
  echo ""
  echo "=== [Step 4/4] 1:1 Same-GPU Benchmark: aburan28/rho-blackwell (nist/bench P-256 + 1 Hz NVML) ==="
  BURAN_PINNED_SHA="${BURAN_PINNED_SHA:-8b524a0315711793bfc690611a99e069f11a6a4a}"
  BURAN_DIR="/tmp/buran_nguyen_1to1"
  if [[ -d "${BURAN_DIR}/.git" ]]; then
    echo "  Updating existing clone at ${BURAN_DIR} and checking out pinned ${BURAN_PINNED_SHA}..."
    git -C "${BURAN_DIR}" fetch --all --tags
  else
    rm -rf "${BURAN_DIR}"
    git clone https://github.com/aburan28/rho-blackwell.git "${BURAN_DIR}"
  fi
  git -C "${BURAN_DIR}" checkout --force --detach "${BURAN_PINNED_SHA}"

  BURAN_SHA=$(git -C "${BURAN_DIR}" rev-parse HEAD)
  if [[ "${BURAN_SHA}" != "${BURAN_PINNED_SHA}" ]]; then
    echo "ERROR: Expected aburan28/rho-blackwell commit ${BURAN_PINNED_SHA}, got ${BURAN_SHA}" >&2
    exit 1
  fi
  BURAN_DATE=$(git -C "${BURAN_DIR}" log -1 --format=%cI)
  echo "  Checked out pinned aburan28/rho-blackwell @ ${BURAN_SHA} (${BURAN_DATE})"

  # Run verified nist/bench build + ptxas audit + warmup + steady-state 1 Hz NVML harness in Python
  python3 - "${BURAN_DIR}" "${GPU_IDX}" "${GPU_NAME}" "${GPU_CC}" "${GPU_DRV}" "${GPU_ECC}" \
            "${BURAN_SHA}" "${BURAN_DATE}" "${BURAN_WARMUP_SEC}" "${BURAN_SEC}" "${BURAN_CMD}" \
            "${OUT_DIR}/p256_buran_1to1.json" \
            "${OUT_DIR}/p256_dp_burnin_${BURNIN_SEC}s.json" <<'PYEOF'
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

(
    buran_dir_s, gpu_idx_s, gpu_name, gpu_cc, gpu_drv, gpu_ecc,
    buran_sha, buran_date, buran_warmup_s, buran_sec_s, buran_cmd_override,
    out_json_s, our_burnin_s
) = sys.argv[1:14]

buran_dir = Path(buran_dir_s)
gpu_idx = int(gpu_idx_s)
buran_warmup_sec = float(buran_warmup_s)
buran_sec = float(buran_sec_s)
out_json = Path(out_json_s)
sm_num = gpu_cc.replace(".", "")
sm_arch = f"sm_{sm_num}"

# 1. Inspect repo files
files = sorted(
    str(p.relative_to(buran_dir))
    for p in buran_dir.rglob("*")
    if p.is_file() and ".git" not in p.parts
)
print(f"  [buran] Repository contains {len(files)} files")

build_log = ""
build_cmd_used: list[str] = []
built_bins: list[Path] = []
env = os.environ.copy()
env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

P256_RE = re.compile(r"secp256r1|p-?256|nist[_-]?p?256", re.I)
NON_P256_CURVE_RE = re.compile(r"ecc2k|k130|130|p-?384|secp384|p-?521|p-?224|p-?192|secp256k1|256k1", re.I)
IGNORED_SUFFIXES = {
    ".sh", ".py", ".md", ".txt", ".cu", ".cuh", ".c", ".cc", ".cpp",
    ".h", ".hpp", ".o", ".a", ".so", ".cmake", ".json", ".csv", ".ptx",
}

# Exact verified stdout format of aburan28/rho-blackwell/nist/bench.cu:130:
#   P-256 rho: walks=12320768 threads/blk=256 blocks=3008 W=16  1.340 Gstep/s  (6094 DPs, dp_bits=24)
NIST_BENCH_P256_RE = re.compile(
    r"^P-256\s+rho:\s+walks=(\d+)\s+threads/blk=(\d+)\s+blocks=(\d+)\s+W=(\d+)\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+Gstep/s\s+\((\d+)\s+DPs,\s+dp_bits=(\d+)\)",
    re.M,
)

# Exact ptxas verbose parser (nist/Makefile already passes -Xptxas=-v)
PTXAS_ENTRY_RE = re.compile(
    r"Compiling entry function '([^']+)' for '(sm_\d+)'\s*\n"
    r"ptxas info\s*:\s*Function properties for \S+\s*\n"
    r"\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s*\n"
    r"ptxas info\s*:\s*Used (\d+) registers, used (\d+) barriers([^\n]*)"
    r"(?:\nptxas info\s*:\s*Compile time = ([0-9.]+) ms)?",
    re.M,
)


def parse_ptxas_entries(log_text: str) -> list[dict]:
    entries: list[dict] = []
    for m in PTXAS_ENTRY_RE.finditer(log_text):
        fn, arch, stk, sp_st, sp_ld, regs, bars, _extra, ct_ms = m.groups()
        entries.append({
            "kernel": fn,
            "arch": arch,
            "registers": int(regs),
            "stack_frame_bytes": int(stk),
            "spill_store_bytes": int(sp_st),
            "spill_load_bytes": int(sp_ld),
            "barriers": int(bars),
            "compile_time_ms": float(ct_ms) if ct_ms is not None else None,
        })
    return entries


def run_cmd(cmd: list[str], cwd: Path = buran_dir, timeout: int = 1800) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + "\n" + p.stderr


def find_executables(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.exists():
        return found
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if ".git" in p.parts or "CMakeFiles" in p.parts:
            continue
        if p.suffix.lower() in IGNORED_SUFFIXES:
            continue
        if os.access(p, os.X_OK):
            found.append(p)
    return found


def build_dir_priority(p: Path) -> tuple[int, int, int, str]:
    rel = str(p.relative_to(buran_dir)).lower()
    depth = len(p.relative_to(buran_dir).parts)
    is_p256 = 0 if (P256_RE.search(rel) or rel.startswith("nist")) else 1
    is_other = 1 if (NON_P256_CURVE_RE.search(rel) and not P256_RE.search(rel)) else 0
    return (is_other, is_p256, depth, rel)


# 2. Primary verified build path: aburan28/rho-blackwell/nist/bench
#    (Verified against commit 8b524a03: nist/Makefile builds ./nist/bench with
#     ARCH=sm_<cc> NIST_PTX=1 and -Xptxas=-v; avoids compiling ecc2k130/.)
nist_dir = buran_dir / "nist"
nist_makefile = nist_dir / "Makefile"
nist_bench_cu = nist_dir / "bench.cu"
nist_bench_bin = nist_dir / "bench"

is_verified_nist_bench = False
upstream_supported_W: list[int] = []
selected_W: int | None = None
target_iters: int | None = None
upstream_round2_w32_present = False
target_bin: Path | None = None
run_cmd_used: list[str] = []
target_selection_reason = ""
ptxas_entries: list[dict] = []

if nist_makefile.is_file() and nist_bench_cu.is_file():
    bench_src = nist_bench_cu.read_text(encoding="utf-8", errors="replace")
    found_w = sorted({int(w) for w in re.findall(r"K_RHO_LAUNCH\s*\(\s*C\s*,\s*(\d+)\s*\)", bench_src)})
    upstream_supported_W = found_w or [2, 4, 8, 16]
    upstream_round2_w32_present = (32 in upstream_supported_W)
    selected_W = max(upstream_supported_W)
    print(
        f"  [buran] Detected verified nist/bench.cu: compiled W instantiations={upstream_supported_W} "
        f"(selecting max supported W={selected_W}; Round-2 W=32 present={upstream_round2_w32_present})"
    )
    print(
        f"  [buran] Building nist/bench for {sm_arch} (NIST_PTX=1, -Xptxas=-v); "
        f"note: cicc/ptxas typically takes 5-15 min due to __forceinline__ expansion..."
    )
    build_cmd_used = ["make", "-B", "bench", f"ARCH={sm_arch}", "NIST_PTX=1"]
    rc_b, out_b = run_cmd(build_cmd_used, cwd=nist_dir, timeout=2400)
    build_log += f"\n--- {' '.join(build_cmd_used)} (cwd=nist, rc={rc_b}) ---\n{out_b}"
    ptxas_entries = parse_ptxas_entries(out_b)
    if rc_b == 0 and nist_bench_bin.is_file() and os.access(nist_bench_bin, os.X_OK):
        built_bins.append(nist_bench_bin)
        p256_ptx = [e for e in ptxas_entries if "P256" in e["kernel"] and "k_rho" in e["kernel"]]
        for e in p256_ptx:
            print(
                f"  [buran] ptxas {e['arch']}: {e['kernel']} -> "
                f"{e['registers']} regs, {e['stack_frame_bytes']} B stack, "
                f"{e['spill_store_bytes']} B/{e['spill_load_bytes']} B spills"
            )
        if not buran_cmd_override.strip():
            # nist/bench scales blocks = 16 * SMs, so wall-clock runtime for fixed iters is
            # nearly SM-count invariant:
            #   W=16 -> iters=8192 (upstream's exact published count) ~ 75-92 s of k_rho
            #   W=32 -> iters=4096 ~ 62-75 s of k_rho
            if selected_W <= 16:
                target_iters = 8192 if abs(buran_sec - 60.0) < 1e-6 else max(256, int(round(buran_sec * 110.0)))
            else:
                target_iters = 4096 if abs(buran_sec - 60.0) < 1e-6 else max(256, int(round(buran_sec * 68.0)))
            target_bin = nist_bench_bin
            run_cmd_used = [str(nist_bench_bin), "256", "rho", str(selected_W), str(target_iters)]
            target_selection_reason = (
                f"verified nist/bench P-256 rho target (threads=256, W={selected_W}, iters={target_iters}, "
                f"supported_W={upstream_supported_W})"
            )
            is_verified_nist_bench = True

if buran_cmd_override.strip():
    run_cmd_used = shlex.split(buran_cmd_override.strip())
    cand0 = buran_dir / run_cmd_used[0]
    target_bin = cand0 if cand0.exists() else Path(run_cmd_used[0])
    target_selection_reason = "explicit --buran-cmd override"
    is_verified_nist_bench = False
elif not run_cmd_used:
    # Generic fallback ONLY if upstream refactors and removes nist/Makefile or nist/bench.cu
    print("  [buran] Verified nist/bench path unavailable; running generic P-256 build discovery...")
    cmake_files = sorted(
        [p for p in buran_dir.rglob("CMakeLists.txt") if ".git" not in p.parts and "build_1to1" not in p.parts],
        key=build_dir_priority,
    )
    make_files = sorted(
        [
            p for p in buran_dir.rglob("Makefile")
            if ".git" not in p.parts and "build_1to1" not in p.parts
            and not (NON_P256_CURVE_RE.search(str(p.relative_to(buran_dir))) and not P256_RE.search(str(p.relative_to(buran_dir))))
        ],
        key=build_dir_priority,
    )

    for idx_c, cm in enumerate(cmake_files):
        src_d = cm.parent
        bdir = buran_dir / f"build_1to1_cmake_{idx_c}"
        rc1, o1 = run_cmd([
            "cmake", "-S", str(src_d), "-B", str(bdir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={sm_num}",
        ])
        rc2, o2 = (
            run_cmd(["cmake", "--build", str(bdir), "-j", str(os.cpu_count() or 4)], timeout=1800)
            if rc1 == 0 else (rc1, "")
        )
        build_log += f"\n--- cmake {cm.relative_to(buran_dir)} (rc1={rc1}, rc2={rc2}) ---\n{o1}\n{o2}"
        built_bins.extend(find_executables(bdir))

    for mf in make_files:
        md = mf.parent
        cmd_m = ["make", "-j", str(os.cpu_count() or 4), f"ARCH={sm_arch}"]
        rc, o = run_cmd(cmd_m, cwd=md, timeout=1800)
        if rc != 0:
            rc, o2 = run_cmd(["make", "-j", str(os.cpu_count() or 4)], cwd=md, timeout=1800)
            o = o + "\n" + o2
        build_log += f"\n--- make {mf.relative_to(buran_dir)} (rc={rc}) ---\n{o}"
        ptxas_entries.extend(parse_ptxas_entries(o))
        built_bins.extend(find_executables(md))

    p256_cu_files = [
        p for p in buran_dir.rglob("*.cu")
        if ".git" not in p.parts and "build_1to1" not in p.parts and P256_RE.search(str(p.relative_to(buran_dir)))
    ]
    if not any(P256_RE.search(str(b.relative_to(buran_dir))) for b in built_bins):
        for cu in sorted(p256_cu_files):
            out_bin = buran_dir / f"bin_{cu.stem}"
            cmd_nv = [
                "nvcc", "-O3", f"-arch={sm_arch}", "--ptxas-options=-v",
                "-I", str(buran_dir), "-I", str(buran_dir / "nist"), "-I", str(cu.parent),
                str(cu), "-o", str(out_bin), "-lpthread",
            ]
            rc, o = run_cmd(cmd_nv, timeout=1800)
            build_log += f"\n--- nvcc {cu.relative_to(buran_dir)} (rc={rc}) ---\n{o}"
            ptxas_entries.extend(parse_ptxas_entries(o))
            if rc == 0 and out_bin.exists():
                built_bins.append(out_bin)

    seen_bins: set[Path] = set()
    dedup_bins: list[Path] = []
    for b in built_bins:
        rb = b.resolve()
        if rb not in seen_bins:
            seen_bins.add(rb)
            dedup_bins.append(b)
    built_bins = dedup_bins

    def score_bin(p: Path) -> tuple[int, str]:
        nm = str(p.relative_to(buran_dir)).lower()
        sc = 0
        if P256_RE.search(nm):
            sc += 200
        if NON_P256_CURVE_RE.search(nm) and not P256_RE.search(nm):
            sc -= 500
        if "bench" in nm or "rho" in nm:
            sc += 20
        if "test" in nm or "verify" in nm:
            sc -= 30
        return (-sc, nm)

    built_bins.sort(key=score_bin)
    for cand in built_bins:
        rel_nm = str(cand.relative_to(buran_dir))
        if NON_P256_CURVE_RE.search(rel_nm) and not P256_RE.search(rel_nm):
            continue
        is_named_p256 = bool(P256_RE.search(rel_nm))
        try:
            _, help_out = run_cmd([str(cand), "--help"], timeout=15)
        except Exception:
            help_out = ""
        cmd = [str(cand)]
        curve_flag_confirmed = False
        if re.search(r"--curve\b", help_out) and P256_RE.search(help_out):
            cval = "secp256r1" if re.search(r"\bsecp256r1\b", help_out, re.I) else "p256"
            cmd += ["--curve", cval]
            curve_flag_confirmed = True
        elif re.search(r"(?<!\w)-c\b", help_out) and P256_RE.search(help_out):
            cval = "secp256r1" if re.search(r"\bsecp256r1\b", help_out, re.I) else "p256"
            cmd += ["-c", cval]
            curve_flag_confirmed = True
        if is_named_p256 or curve_flag_confirmed:
            if "--seconds" in help_out:
                cmd += ["--seconds", str(int(buran_sec))]
            elif "--duration" in help_out:
                cmd += ["--duration", str(int(buran_sec))]
            target_bin = cand
            run_cmd_used = cmd
            target_selection_reason = (
                "p256-named binary" if is_named_p256 else "confirmed --curve p256/secp256r1 CLI flag"
            )
            break

if not run_cmd_used:
    selection_error = (
        "FATAL: No confirmed NIST P-256 / secp256r1 executable found in aburan28/rho-blackwell "
        "(expected nist/bench or a confirmed P-256 CLI target). Refusing to benchmark an "
        "unconfirmed binary (risk of silently benchmarking ECC2K-130). Inspect build_log_tail "
        "and re-run with --buran-cmd '<explicit P-256 command>'."
    )
    print(f"  [buran] {selection_error}", file=sys.stderr)
    fail_report = {
        "schema_version": "secp256r1-blackwell-rho.buran_1to1.v3",
        "status": "ERROR_NO_P256_TARGET",
        "error": selection_error,
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "upstream_repo": {
            "url": "https://github.com/aburan28/rho-blackwell",
            "commit_sha": buran_sha,
            "commit_date": buran_date,
            "file_count": len(files),
            "build_command": build_cmd_used,
            "candidate_executables": [str(b.relative_to(buran_dir)) for b in built_bins[:20]],
        },
        "build_log_tail": build_log[-12000:],
    }
    out_json.write_text(json.dumps(fail_report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.exit(5)

print(f"  [buran] Selected P-256 target ({target_selection_reason}): {' '.join(run_cmd_used)}")


def run_nist_bench_p256_only(
    cmd_args: list[str],
    t0_anchor: float,
    timeout_sec: float = 1800.0,
) -> tuple[str, str, dict | None, float | None, int | None, bool]:
    """Stream nist/bench stdout under stdbuf -oL and stop cleanly once P-256 rho prints,
    avoiding the 5-7 min P-384 tail and isolating pure P-256 k_rho NVML telemetry."""
    launch_cmd = (["stdbuf", "-oL"] + cmd_args) if shutil.which("stdbuf") else list(cmd_args)
    proc = subprocess.Popen(
        launch_cmd,
        cwd=nist_dir if nist_dir.is_dir() else buran_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stderr_chunks: list[str] = []

    def drain_stderr():
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_chunks.append(ln)

    t_err = threading.Thread(target=drain_stderr, daemon=True)
    t_err.start()

    out_lines: list[str] = []
    parsed_p256: dict | None = None
    t_p256_done: float | None = None
    early_stopped = False
    deadline = time.monotonic() + timeout_sec

    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            out_lines.append(line)
            m = NIST_BENCH_P256_RE.search(line)
            if m:
                t_p256_done = time.monotonic() - t0_anchor
                parsed_p256 = {
                    "walks": int(m.group(1)),
                    "threads_per_block": int(m.group(2)),
                    "blocks": int(m.group(3)),
                    "W": int(m.group(4)),
                    "gstep_s": float(m.group(5)),
                    "observed_dps": int(m.group(6)),
                    "dp_bits": int(m.group(7)),
                }
                # Terminate cleanly before P-384 seeding/benchmarking begins
                early_stopped = True
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                break
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait(timeout=5)
                break
    finally:
        if proc.poll() is None:
            try:
                proc.wait(timeout=max(5.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        t_err.join(timeout=3.0)

    exit_code = 0 if early_stopped else proc.returncode
    return "".join(out_lines), "".join(stderr_chunks), parsed_p256, t_p256_done, exit_code, early_stopped


def run_for_window(cmd_args: list[str], target_sec: float) -> tuple[list[tuple[str, str]], float, int | None]:
    t_start = time.monotonic()
    invocations: list[tuple[str, str]] = []
    last_rc: int | None = None
    while (time.monotonic() - t_start) < target_sec:
        rem = max(5.0, target_sec - (time.monotonic() - t_start) + 5.0)
        proc = subprocess.Popen(
            cmd_args, cwd=buran_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:
            so, se = proc.communicate(timeout=rem)
            last_rc = proc.returncode
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGINT)
            try:
                so, se = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                so, se = proc.communicate()
            last_rc = 0
        invocations.append((so, se))
        if last_rc not in (0, None):
            break
    return invocations, (time.monotonic() - t_start), last_rc


# 3. Thermal warmup before steady-state measurement (mirrors Stage A warmup)
warmup_elapsed_s = 0.0
if buran_warmup_sec > 0.0:
    print(f"  [buran] Running thermal warmup (~{buran_warmup_sec:.0f} s) before steady-state capture...")
    t_w0 = time.monotonic()
    if is_verified_nist_bench and selected_W is not None:
        # Note: k_rho_seed already runs ~25-35 s on GPU before k_rho; add ~15-20 s of k_rho soak
        w_iters = max(256, int(round(buran_warmup_sec * (55.0 if selected_W <= 16 else 34.0))))
        warmup_cmd = [str(nist_bench_bin), "256", "rho", str(selected_W), str(w_iters)]
        _, _, w_parsed, _, w_rc, _ = run_nist_bench_p256_only(warmup_cmd, t_w0, timeout_sec=max(300.0, buran_warmup_sec * 10.0))
        warmup_elapsed_s = time.monotonic() - t_w0
        w_rate_str = f", P-256 warmup={w_parsed['gstep_s']:.3f} Gstep/s" if w_parsed else ""
        print(f"  [buran] Warmup complete ({warmup_elapsed_s:.1f} s, rc={w_rc}{w_rate_str})")
    else:
        warmup_cmd = list(run_cmd_used)
        for flag in ("--seconds", "--duration"):
            if flag in warmup_cmd:
                fi = warmup_cmd.index(flag)
                if fi + 1 < len(warmup_cmd):
                    warmup_cmd[fi + 1] = str(int(buran_warmup_sec))
        _, warmup_elapsed_s, w_rc = run_for_window(warmup_cmd, buran_warmup_sec)
        print(f"  [buran] Warmup complete ({warmup_elapsed_s:.1f} s, rc={w_rc})")

# 4. 1 Hz NVML sampler via nvidia-smi on physical GPU index
samples: list[dict] = []
stop_ev = threading.Event()
t0_ref = [0.0]


def poll_nvml():
    while not stop_ev.is_set():
        t_now = time.monotonic() - t0_ref[0]
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi", "-i", str(gpu_idx),
                    "--query-gpu=power.draw,clocks.current.sm,temperature.gpu,utilization.gpu,ecc.errors.uncorrected.volatile.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True, stderr=subprocess.DEVNULL, timeout=5
            ).strip()
            parts = [x.strip() for x in out.split(",")]
            ecc_val = int(parts[4]) if parts[4].isdigit() else 0
            samples.append({
                "t_s": round(t_now, 3),
                "power_W": float(parts[0]),
                "sm_MHz": int(float(parts[1])),
                "temp_C": int(float(parts[2])),
                "gpu_util": int(float(parts[3])),
                "ecc_dbe": ecc_val,
            })
        except Exception:
            pass
        stop_ev.wait(1.0)


print(f"  [buran] Running steady-state 1:1 measurement: {' '.join(run_cmd_used)}")
t0_ref[0] = time.monotonic()
poller = threading.Thread(target=poll_nvml, daemon=True)
poller.start()

parsed_nist_p256: dict | None = None
t_p256_done: float | None = None
early_stopped_before_p384 = False
invocations: list[tuple[str, str]] = []

if is_verified_nist_bench:
    so, se, parsed_nist_p256, t_p256_done, exit_code, early_stopped_before_p384 = run_nist_bench_p256_only(
        run_cmd_used, t0_ref[0], timeout_sec=max(600.0, buran_sec * 12.0)
    )
    elapsed_s = time.monotonic() - t0_ref[0]
    invocations = [(so, se)]
else:
    invocations, elapsed_s, exit_code = run_for_window(run_cmd_used, buran_sec)

stop_ev.set()
poller.join(timeout=3.0)

raw_stdout = "\n".join(so for so, _ in invocations)
raw_stderr = "\n".join(se for _, se in invocations)
combined_out = raw_stdout + "\n" + raw_stderr

# Sanity-check curve identity from output so ECC2K-130 / P-384-only can never slip in silently
if NON_P256_CURVE_RE.search(combined_out) and not P256_RE.search(combined_out):
    curve_err = (
        "FATAL: Output mentions a non-P-256 curve (e.g. ECC2K-130/P-384/secp256k1) "
        "without confirming NIST P-256 / secp256r1. Aborting to prevent curve misattribution."
    )
    print(f"  [buran] {curve_err}", file=sys.stderr)
    sys.exit(6)

# 5. Exact stdout throughput & DP parsing (verified nist/bench parser first, generic fallback second)
RATE_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(G|M)\s*(?:step/s|steps/s|it/s|iter/s|iterations/s|ops/s|keys/s|points/s|op/s|add/s)",
    re.I,
)
SKIP_LINE_RE = re.compile(r"\b(?:warmup|warm-up|baseline|cpu|fpga|ecc2k|p-?384|secp256k1)\b", re.I)
PREFER_LINE_RE = re.compile(r"\b(?:p-?256|secp256r1|steady|final|average|avg|mean|total|sustained|summary)\b", re.I)

all_filtered_samples: list[float] = []
steady_per_invocation: list[float] = []

if parsed_nist_p256 is not None:
    steady_per_invocation.append(parsed_nist_p256["gstep_s"])
    all_filtered_samples.append(parsed_nist_p256["gstep_s"])
else:
    for so, se in invocations:
        m_exact = NIST_BENCH_P256_RE.search(so + "\n" + se)
        if m_exact:
            parsed_nist_p256 = {
                "walks": int(m_exact.group(1)),
                "threads_per_block": int(m_exact.group(2)),
                "blocks": int(m_exact.group(3)),
                "W": int(m_exact.group(4)),
                "gstep_s": float(m_exact.group(5)),
                "observed_dps": int(m_exact.group(6)),
                "dp_bits": int(m_exact.group(7)),
            }
            steady_per_invocation.append(parsed_nist_p256["gstep_s"])
            all_filtered_samples.append(parsed_nist_p256["gstep_s"])
            continue
        inv_all: list[float] = []
        inv_pref: list[float] = []
        for line in (so + "\n" + se).splitlines():
            if SKIP_LINE_RE.search(line):
                continue
            matches = list(RATE_RE.finditer(line))
            if not matches:
                continue
            m = matches[-1]
            val = float(m.group(1))
            gops = val if m.group(2).upper() == "G" else (val / 1000.0)
            inv_all.append(gops)
            all_filtered_samples.append(gops)
            if PREFER_LINE_RE.search(line):
                inv_pref.append(gops)
        if inv_pref:
            steady_per_invocation.append(inv_pref[-1])
        elif len(inv_all) >= 5:
            steady_per_invocation.append(statistics.median(inv_all[len(inv_all) // 2:]))
        elif inv_all:
            steady_per_invocation.append(inv_all[-1])

# 6. Isolate NVML steady-state window strictly to P-256 k_rho (excluding host table build, k_rho_seed, and P-384)
k_rho_kernel_s: float | None = None
expected_dps: float | None = None
nvml_steady_window_s: list[float] | None = None

if parsed_nist_p256 is not None and target_iters is not None and parsed_nist_p256["gstep_s"] > 0.0:
    total_steps = float(parsed_nist_p256["walks"]) * float(target_iters)
    k_rho_kernel_s = total_steps / (parsed_nist_p256["gstep_s"] * 1e9)
    expected_dps = total_steps / float(1 << parsed_nist_p256["dp_bits"])
    if parsed_nist_p256["observed_dps"] <= 0 and expected_dps >= 20.0:
        print(
            f"  [buran] ERROR: observed_dps={parsed_nist_p256['observed_dps']} vs expected={expected_dps:.1f} "
            f"(kernel may have compiled empty or faulted).",
            file=sys.stderr,
        )
        sys.exit(8)

if parsed_nist_p256 is not None and t_p256_done is not None and k_rho_kernel_s is not None:
    win_start = max(0.0, t_p256_done - 0.8 * k_rho_kernel_s)
    win_end = max(win_start + 1.0, t_p256_done - 0.5)
    steady_samples = [s for s in samples if win_start <= s["t_s"] <= win_end]
    if len(steady_samples) < 3:
        win_start = max(0.0, t_p256_done - k_rho_kernel_s)
        win_end = t_p256_done
        steady_samples = [s for s in samples if win_start <= s["t_s"] <= win_end] or samples
    nvml_steady_window_s = [round(win_start, 3), round(win_end, 3)]
else:
    steady_samples = [s for s in samples if s["t_s"] >= elapsed_s * 0.2] or samples
    if steady_samples:
        nvml_steady_window_s = [steady_samples[0]["t_s"], steady_samples[-1]["t_s"]]

mean_power_W = statistics.mean(s["power_W"] for s in steady_samples) if steady_samples else 0.0
max_power_W = max((s["power_W"] for s in steady_samples), default=0.0)
mean_sm_MHz = statistics.mean(s["sm_MHz"] for s in steady_samples) if steady_samples else 0.0
mean_temp_C = statistics.mean(s["temp_C"] for s in steady_samples) if steady_samples else 0.0
max_ecc_dbe = max((s["ecc_dbe"] for s in samples), default=0)

buran_gops_s = statistics.mean(steady_per_invocation) if steady_per_invocation else None
buran_mops_per_W = ((buran_gops_s * 1000.0) / mean_power_W) if (buran_gops_s and mean_power_W > 0.0) else None

# Cross-reference our own P4i_dp burn-in JSON if present (and published ePrint 2026/2469 anchors)
our_ref: dict = {
    "published_buran_round1_w16_600W_Gops_s": 1.340,
    "published_buran_round2_w32_600W_Gops_s": 1.632,
}
our_path = Path(our_burnin_s)
if our_path.exists():
    try:
        ob = json.loads(our_path.read_text(encoding="utf-8"))
        sa = ob["stages"]["stage_a_dpwriter_confirm"]
        sc = ob["stages"]["stage_c_counter_bare"]
        our_ref.update({
            "p4i_dp_Gops_s": sa["raw_Gops_s"],
            "p4i_dp_power_W": sa["steady_mean_power_W"],
            "p4i_bare_Gops_s": sc["raw_Gops_s"],
            "p4i_bare_power_W": sc["steady_mean_power_W"],
            "speedup_p4i_dp_over_same_gpu_buran": round(sa["raw_Gops_s"] / buran_gops_s, 4) if buran_gops_s else None,
            "speedup_p4i_bare_over_same_gpu_buran": round(sc["raw_Gops_s"] / buran_gops_s, 4) if buran_gops_s else None,
            "speedup_p4i_dp_over_published_w32": round(sa["raw_Gops_s"] / 1.632, 4),
            "speedup_p4i_bare_over_published_w32": round(sc["raw_Gops_s"] / 1.632, 4),
        })
    except Exception:
        pass

p256_ptxas_summary = [e for e in ptxas_entries if "P256" in e["kernel"]]

report = {
    "schema_version": "secp256r1-blackwell-rho.buran_1to1.v3",
    "status": "OK" if buran_gops_s is not None else "PARSE_MANUAL_CHECK",
    "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "upstream_repo": {
        "url": "https://github.com/aburan28/rho-blackwell",
        "commit_sha": buran_sha,
        "commit_date": buran_date,
        "file_count": len(files),
        "selected_binary": str(target_bin.relative_to(buran_dir)) if (target_bin and target_bin.is_relative_to(buran_dir)) else str(target_bin),
        "selection_reason": target_selection_reason,
        "build_command": build_cmd_used,
        "command": run_cmd_used,
        "upstream_supported_W": upstream_supported_W,
        "selected_W": selected_W,
        "upstream_round2_w32_present": upstream_round2_w32_present,
        "ptxas_sm_arch": sm_arch,
        "ptxas_p256_kernels": p256_ptxas_summary,
    },
    "gpu": {
        "index": gpu_idx,
        "cuda_device_order": "PCI_BUS_ID",
        "name": gpu_name,
        "cc": gpu_cc,
        "driver": gpu_drv,
        "ecc_current": gpu_ecc,
    },
    "measurement": {
        "warmup_target_s": buran_warmup_sec,
        "warmup_elapsed_s": round(warmup_elapsed_s, 3),
        "target_duration_s": buran_sec,
        "elapsed_s": round(elapsed_s, 3),
        "k_rho_kernel_s": round(k_rho_kernel_s, 3) if k_rho_kernel_s is not None else None,
        "nvml_steady_window_s": nvml_steady_window_s,
        "nvml_steady_sample_count": len(steady_samples),
        "early_stopped_before_p384": early_stopped_before_p384,
        "invocations": len(invocations),
        "exit_code": exit_code,
        "walks": parsed_nist_p256["walks"] if parsed_nist_p256 else None,
        "threads_per_block": parsed_nist_p256["threads_per_block"] if parsed_nist_p256 else None,
        "blocks": parsed_nist_p256["blocks"] if parsed_nist_p256 else None,
        "W": parsed_nist_p256["W"] if parsed_nist_p256 else selected_W,
        "iters": target_iters,
        "observed_dps": parsed_nist_p256["observed_dps"] if parsed_nist_p256 else None,
        "expected_dps": round(expected_dps, 1) if expected_dps is not None else None,
        "dp_bits": parsed_nist_p256["dp_bits"] if parsed_nist_p256 else None,
        "parsed_steady_Gops_s_reports": steady_per_invocation,
        "parsed_all_filtered_Gops_s_samples": all_filtered_samples,
        "mean_Gops_s": round(buran_gops_s, 6) if buran_gops_s is not None else None,
        "steady_mean_power_W": round(mean_power_W, 3),
        "steady_max_power_W": round(max_power_W, 3),
        "steady_mean_sm_MHz": round(mean_sm_MHz, 1),
        "steady_mean_temp_C": round(mean_temp_C, 2),
        "steady_Mops_per_W": round(buran_mops_per_W, 4) if buran_mops_per_W is not None else None,
        "max_ecc_dbe": max_ecc_dbe,
        "nvml_1hz": samples,
    },
    "comparison_vs_ours": our_ref,
    "raw_stdout_tail": raw_stdout[-8000:],
    "raw_stderr_tail": raw_stderr[-4000:],
    "build_log_tail": build_log[-8000:],
}

out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"  [buran] Saved 1:1 comparison report -> {out_json}")
if buran_gops_s is not None:
    dp_msg = (
        f", DPs={parsed_nist_p256['observed_dps']}/{expected_dps:.0f}"
        if (parsed_nist_p256 and expected_dps is not None) else ""
    )
    print(
        f"  [buran] Measured P-256 (W={report['measurement']['W']}): {buran_gops_s:.4f} Gstep/s "
        f"@ {mean_power_W:.1f} W ({buran_mops_per_W:.2f} Mstep/s/W, {mean_sm_MHz:.0f} MHz, "
        f"{mean_temp_C:.1f} C{dp_msg})"
    )
else:
    print("  [buran] WARNING: throughput pattern did not auto-parse; inspect raw_stdout_tail in JSON.", file=sys.stderr)
    sys.exit(7)
PYEOF

  sleep 5
  check_gpu_idle "post-buran-1to1"
fi

T_END=$(date +%s)
echo ""
echo "============================================================================"
echo " GPU FOLLOW-UP SUITE COMPLETE ($((T_END - T_START)) s)"
echo " Outputs written under: ${OUT_DIR}/"
ls -lh "${OUT_DIR}"/p256_kangaroo_*.json "${OUT_DIR}"/p256_dp_burnin_*.json "${OUT_DIR}"/p256_buran_1to1.json 2>/dev/null || true
echo "============================================================================"
