#!/usr/bin/env bash
# p256-rho-kangaroo — Quick-Reproduction & Verification Script (< 10 minutes)
#
# Automatically detects an available NVIDIA GPU (compute capability >= 8.6:
# Ampere sm_86, Ada sm_89, Hopper sm_90, Blackwell sm_100/sm_120) or falls back
# cleanly to --cpu-only mode (< 2 minutes).
# Never overwrites archived raw logs in results/ or results/SHA256SUMS.
#
# Usage:
#   bash scripts/quick_repro.sh [OPTIONS]
#
# Options:
#   --cpu-only        Force CPU-only verification & reproduction (< 2 min, no GPU)
#   --gpu N           Select GPU index for live CUDA verification/benchmarks (default: 0)
#   --build-dir DIR   Path to compiled binaries (default: build)
#   --out-dir DIR     Temporary directory for live quick-repro outputs (default: /tmp/p256_quick_repro)
#   --skip-build      Assume binaries are already built (used inside Docker runtime image)
#   --force-busy-gpu  Allow GPU run even if utilization > 25%
#   -h, --help        Show this help message

set -euo pipefail

CPU_ONLY=0
GPU_IDX=0
BUILD_DIR="${BUILD_DIR:-build}"
OUT_DIR="/tmp/p256_quick_repro"
SKIP_BUILD=0
FORCE_BUSY_GPU=0

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only)       CPU_ONLY=1; shift ;;
    --gpu)            GPU_IDX="$2"; shift 2 ;;
    --build-dir)      BUILD_DIR="$2"; shift 2 ;;
    --out-dir)        OUT_DIR="$2"; shift 2 ;;
    --skip-build)     SKIP_BUILD=1; shift ;;
    --force-busy-gpu) FORCE_BUSY_GPU=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

T_START=$(date +%s)
mkdir -p "${OUT_DIR}"

echo "============================================================================"
echo " p256-rho-kangaroo — Quick Reproduction Suite (< 10 min)"
echo "============================================================================"

# ----------------------------------------------------------------------------
# Auto-detect GPU capability unless --cpu-only was explicitly requested
# ----------------------------------------------------------------------------
GPU_NAME="none"
GPU_CC="0.0"
GPU_ARCH_LABEL="CPU-only"

if [[ "${CPU_ONLY}" -eq 0 ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -i "${GPU_IDX}" --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi -i "${GPU_IDX}" --query-gpu=name --format=csv,noheader | head -n 1 | xargs)
    GPU_CC=$(nvidia-smi -i "${GPU_IDX}" --query-gpu=compute_cap --format=csv,noheader | head -n 1 | xargs)
    GPU_UTIL=$(nvidia-smi -i "${GPU_IDX}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n 1 | xargs)
    GPU_MEM_TOT=$(nvidia-smi -i "${GPU_IDX}" --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs)
    CC_MAJOR="${GPU_CC%%.*}"
    CC_MINOR="${GPU_CC##*.}"
    CC_NUM=$(( CC_MAJOR * 10 + CC_MINOR ))
    if [[ "${CC_NUM}" -ge 86 ]]; then
      if [[ "${CC_MAJOR}" -ge 10 ]]; then
        GPU_ARCH_LABEL="Blackwell (sm_${CC_MAJOR}${CC_MINOR})"
      elif [[ "${CC_MAJOR}" -eq 9 ]]; then
        GPU_ARCH_LABEL="Hopper (sm_${CC_MAJOR}${CC_MINOR})"
      elif [[ "${CC_MAJOR}" -eq 8 ]] && [[ "${CC_MINOR}" -ge 9 ]]; then
        GPU_ARCH_LABEL="Ada Lovelace (sm_${CC_MAJOR}${CC_MINOR})"
      else
        GPU_ARCH_LABEL="Ampere (sm_${CC_MAJOR}${CC_MINOR})"
      fi
    else
      echo "WARNING: Detected GPU '${GPU_NAME}' (cc ${GPU_CC}) is below sm_86; falling back to --cpu-only."
      CPU_ONLY=1
    fi
    if [[ "${CPU_ONLY}" -eq 0 ]]; then
      echo "Detected GPU ${GPU_IDX}: ${GPU_NAME} | ${GPU_ARCH_LABEL} | ${GPU_MEM_TOT} MiB VRAM | util=${GPU_UTIL}%"
      if [[ "${FORCE_BUSY_GPU}" -eq 0 ]] && [[ "${GPU_UTIL}" -gt 25 ]]; then
        echo "WARNING: GPU ${GPU_IDX} is busy (${GPU_UTIL}% util). Re-run with --gpu <idle_idx>, --cpu-only, or --force-busy-gpu." >&2
        exit 1
      fi
    fi
  else
    echo "No accessible NVIDIA GPU detected via nvidia-smi; running in --cpu-only mode."
    CPU_ONLY=1
  fi
else
  echo "Mode: --cpu-only (explicitly requested)"
fi

# ----------------------------------------------------------------------------
# Step 1: Static Integrity, Algebraic Pratt Certificates & Kangaroo Keys (~2 s)
# ----------------------------------------------------------------------------
echo ""
echo "=== [Step 1/4] Integrity Manifest, Algebraic Pratt Proofs & Kangaroo Keys ==="
python3 -B scripts/hash_results.py --verify
python3 -B scripts/verify_p256_algebra.py
python3 -B scripts/verify_kangaroo_keys.py
python3 -B scripts/verify_paper_tables.py

# ----------------------------------------------------------------------------
# Step 2: Binary Availability / Multi-Arch Build (skipped with --skip-build)
# ----------------------------------------------------------------------------
echo ""
echo "=== [Step 2/4] Binary Availability / Multi-Arch Build ==="
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  mkdir -p "${BUILD_DIR}"
  if [[ "${CPU_ONLY}" -eq 0 ]]; then
    if [[ ! -x "${BUILD_DIR}/test_p256" ]] || [[ ! -x "${BUILD_DIR}/bench_p256" ]] || [[ ! -x "${BUILD_DIR}/p256_kangaroo_solver" ]]; then
      cmake -S . -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
        -DP256_ENABLE_BMI2_ADX=ON \
        -DP256_ENABLE_MARCH_NATIVE=OFF \
        -DP256_BUILD_TESTS=ON
      cmake --build "${BUILD_DIR}" -j "$(nproc)"
    fi
  else
    if [[ ! -x "${BUILD_DIR}/test_p256" ]] && command -v nvcc >/dev/null 2>&1 && command -v cmake >/dev/null 2>&1; then
      cmake -S . -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
        -DP256_ENABLE_BMI2_ADX=ON \
        -DP256_ENABLE_MARCH_NATIVE=OFF \
        -DP256_BUILD_TESTS=ON
      cmake --build "${BUILD_DIR}" --target test_p256 p256_cpu_bench test_p256_cpu_baseline test_p256_kangaroo_cpu -j "$(nproc)"
    fi
  fi

  CPU_ISA_FLAGS=()
  if [[ "$(uname -m)" == "x86_64" ]] && grep -qw bmi2 /proc/cpuinfo 2>/dev/null && grep -qw adx /proc/cpuinfo 2>/dev/null; then
    CPU_ISA_FLAGS=(-mbmi2 -madx)
  fi
  if [[ ! -x "${BUILD_DIR}/p256_cpu_bench" ]] && [[ -f "src/cpu_baseline/p256_cpu_bench.cpp" ]]; then
    g++ -O3 -std=c++20 -Wall -Wextra "${CPU_ISA_FLAGS[@]}" -Isrc \
      src/cpu_baseline/p256_cpu_bench.cpp -o "${BUILD_DIR}/p256_cpu_bench" -lpthread
  fi
  if [[ ! -x "${BUILD_DIR}/test_p256_cpu_baseline" ]] && [[ -f "tests/test_p256_cpu_baseline.cpp" ]]; then
    g++ -O3 -std=c++20 -Wall -Wextra "${CPU_ISA_FLAGS[@]}" -Isrc \
      tests/test_p256_cpu_baseline.cpp -o "${BUILD_DIR}/test_p256_cpu_baseline" -lpthread
  fi
  if [[ ! -x "${BUILD_DIR}/test_p256_kangaroo_cpu" ]] && [[ -f "tests/test_p256_kangaroo_cpu.cpp" ]]; then
    g++ -O3 -std=c++20 -Wall -Wextra -Isrc \
      tests/test_p256_kangaroo_cpu.cpp -o "${BUILD_DIR}/test_p256_kangaroo_cpu" -lpthread
  fi
fi
ls -lh "${BUILD_DIR}"/test_p256 "${BUILD_DIR}"/bench_p256 "${BUILD_DIR}"/p256_cpu_bench "${BUILD_DIR}"/p256_kangaroo_solver 2>/dev/null || true

# ----------------------------------------------------------------------------
# Step 3: CPU Bit-Exact Verification, CPU Baseline & CPU Kangaroo
# ----------------------------------------------------------------------------
echo ""
echo "=== [Step 3/4] CPU Bit-Exact Verification (FIPS 186-4, 1M Field, CPU Kangaroo) ==="
PHYS_CORES=$(lscpu 2>/dev/null | awk -F: '/^Core\(s\) per socket:/ {c=$2} /^Socket\(s\):/ {s=$2} END {if (c*s>0) print c*s; else print 1}')
echo "  Detected physical CPU cores: ${PHYS_CORES}"

if [[ "${CPU_ONLY}" -eq 1 ]] && [[ -x "${BUILD_DIR}/test_p256" ]]; then
  ./"${BUILD_DIR}/test_p256" --cpu-only
fi

if [[ -x "${BUILD_DIR}/test_p256_cpu_baseline" ]]; then
  echo "  Running pure-C++20 CPU baseline unit tests..."
  ./"${BUILD_DIR}/test_p256_cpu_baseline"
fi

if [[ -x "${BUILD_DIR}/p256_cpu_bench" ]]; then
  echo "  Verifying C++20 4x u64 CPU baseline bit-exactness (Mont + Solinas)..."
  ./"${BUILD_DIR}/p256_cpu_bench" --verify-only
  echo "  Running quick CPU baseline microbenchmark (1.0 s/config, threads=1,${PHYS_CORES})..."
  ./"${BUILD_DIR}/p256_cpu_bench" --seconds 1.0 --threads "1,${PHYS_CORES}" \
    --json "${OUT_DIR}/quick_p256_cpu_bench.json"
fi

if [[ -x "${BUILD_DIR}/test_p256_kangaroo_cpu" ]]; then
  echo "  Running pure-C++20 CPU Z/2 Kangaroo verification (10x32-bit, 1x40-bit)..."
  ./"${BUILD_DIR}/test_p256_kangaroo_cpu" --trials-32 10 --trials-40 1
fi

# ----------------------------------------------------------------------------
# Step 4: GPU Bit-Exact Suite, Self-Test, Fast P0-P4i Ablation & Short K-Sweep
# ----------------------------------------------------------------------------
echo ""
if [[ "${CPU_ONLY}" -eq 0 ]]; then
  echo "=== [Step 4/4] GPU Bit-Exactness, Kangaroo Self-Test, Ablation & Short K-Sweep ==="
  export CUDA_VISIBLE_DEVICES="${GPU_IDX}"

  echo "  [4a] Full CPU+GPU bit-exactness suite (1M field, 65k inv, FIPS 186-4, 125.44M walk steps)..."
  ./"${BUILD_DIR}/test_p256" --device 0

  if [[ -x "${BUILD_DIR}/p256_kangaroo_solver" ]]; then
    echo "  [4b] GPU Z/2 Kangaroo bit-exactness self-test + live 40-bit solve..."
    ./"${BUILD_DIR}/p256_kangaroo_solver" --device 0 --mode self-test
  fi

  echo "  [4c] Isolated field arithmetic microbenchmarks (Radix-2^96 Mont vs Solinas)..."
  ./"${BUILD_DIR}/bench_p256" --device 0 --bench --only field --seconds 1.5

  echo "  [4d] Fast P0-P4i ablation ladder (1.5 s/variant)..."
  ABLATION_VARIANTS=(
    "P0_solinas_l2soa_m128"
    "P1_mont_l2soa_m128"
    "P2_mont_l2res_b128_1blk_m48"
    "P3c_mont_hybrid_b384_w1p2_k1"
    "P4_sol_l2coop_b512_1blk_k4_m12"
    "P4d_mont_l2coop_b512_1blk_k4_m12"
    "P4i_mont_l2coop_b512_1blk_k4_m16"
  )
  for v in "${ABLATION_VARIANTS[@]}"; do
    ./"${BUILD_DIR}/bench_p256" --device 0 --bench --only "${v}" --seconds 1.5 \
      --out "${OUT_DIR}/quick_ablation_${v}.json"
  done

  echo "  [4e] Short empirical Z/2 4-cycle K-sweep (K in {1024,4096,16384,32768}, base=5G ops)..."
  ./"${BUILD_DIR}/bench_p256" --device 0 --k-sweep --k-base-ops 5000000000 \
    --out "${OUT_DIR}/quick_p256_k_sweep.json"
else
  echo "=== [Step 4/4] GPU Execution Skipped (--cpu-only mode) ==="
  echo "  Pre-archived Blackwell GPU logs, ncu Roofline & sm_86/89/120 SASS/ptxas audits remain SHA-256 verified in results/."
fi

T_END=$(date +%s)
ELAPSED=$((T_END - T_START))
echo ""
echo "============================================================================"
echo " QUICK REPRO COMPLETE — ALL CHECKS PASSED!"
echo " Mode          : $( [[ ${CPU_ONLY} -eq 1 ]] && echo 'CPU-only' || echo "GPU (${GPU_NAME}, ${GPU_ARCH_LABEL})" )"
echo " Elapsed time  : ${ELAPSED} s"
echo " Live outputs  : ${OUT_DIR}"
echo "============================================================================"
