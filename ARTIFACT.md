# Reproducibility & Artifact Guide (`ARTIFACT.md`)

**Repository:** `p256-rho-kangaroo` (`https://github.com/drhl/p256-rho-kangaroo`)  
**Authors:** Michał Glet & Kamil Kaczyński (Military University of Technology)  
**License:** MIT (`LICENSE`)  
**Supported GPU Architectures:** Multi-arch `sm_86` (Ampere), `sm_89` (Ada Lovelace), `sm_90` (Hopper), `sm_100`/`sm_120` (Blackwell), plus full `--cpu-only` verification mode on any x86-64 Linux host.

---

## 1. Quick-Start Reproduction (`< 10 min` GPU / `< 2 min` CPU-Only)

### Option A — Docker Container
```bash
# Build portable multi-stage container (CUDA 13.0 default; BMI2+ADX enabled on x86-64, -DP256_ENABLE_MARCH_NATIVE=OFF)
docker build -t p256-rho-kangaroo:latest .

# Full < 10 min reproduction with NVIDIA GPU passthrough
docker run --rm --gpus all p256-rho-kangaroo:latest

# CPU-only reproduction (< 2 min, zero GPU required)
docker run --rm p256-rho-kangaroo:latest bash scripts/quick_repro.sh --skip-build --cpu-only
```
*(For CUDA 12.8/12.9 hosts, pass `--build-arg BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 --build-arg RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04`. Use `--target devel` to retain `nvcc`/`cuobjdump`/`cmake` inside the container.)*

### Option B — Native Linux Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
      -DP256_ENABLE_BMI2_ADX=ON \
      -DP256_ENABLE_MARCH_NATIVE=OFF \
      -DP256_BUILD_TESTS=ON
cmake --build build -j "$(nproc)"

# (Pass -DP256_ENABLE_BMI2_ADX=OFF only on pre-Haswell/pre-Zen+ CPUs without BMI2/ADX.)

# End-to-end verification (auto-detects GPU or falls back to --cpu-only)
bash scripts/quick_repro.sh

# Or force CPU-only verification (< 2 min)
bash scripts/quick_repro.sh --cpu-only
```

---

## 2. Claim-to-Command Traceability Matrix

All `15` archived raw JSON benchmark logs in `results/` are hash-locked in `results/SHA256SUMS` (`15/15 PASS`). Live runner scripts write to `/tmp/*` by default so archival datasets and `results/SHA256SUMS` are never overwritten unintentionally.

| Experiment / Claim | Exact Command to Reproduce / Verify | Expected Runtime | Raw Data File (`results/`) | Verification Criterion |
|---|---|---|---|---|
| **Static integrity, Pratt CM primality proofs, Kangaroo keys & JSON-to-table consistency** | `python3 -B scripts/hash_results.py --verify && python3 -B scripts/verify_p256_algebra.py && python3 -B scripts/verify_kangaroo_keys.py && python3 -B scripts/verify_paper_tables.py` | `< 3 s` | `results/SHA256SUMS`, all `15` `results/*.json` | `15/15` SHA-256 PASS; `8/8` algebraic invariants + 9-node Pratt CM certs PASS; `5/5` direct `[d]G==Q` + `51/51` SplitMix64 archive PASS; Tables I–VI & S-II–S-III verified directly from JSON |
| **Bit-exact arithmetic & 11-kernel walk parity** (`1M` field + `65,536` sloppy inv + FIPS 186-4 + `125.44M` steps + corner counters) | `./build/test_p256 --device 0` *(or `--cpu-only`)* | `~20 s` GPU / `~3 s` CPU | `tests/test_p256.cu`, `src/field/fe_p256_*.cuh` | `0` bit mismatches across Mont == Solinas == CPU; `11/11` kernels `corners[O=2 dbl=1 inv=1]`; `0` ECC Canary errors |
| **Isolated field microbenchmarks & multi-arch `ptxas` zero-spill audit** | `./build/bench_p256 --device 0 --bench --only field --seconds 1.5` | `~10 s` | `p256_ablation.json`, `p256_ptxas_sass_audit.json` | Radix-$2^{96}$ 3-block Mont (`62` PTX vs. `106` Solinas); `-14.3%` `inv` SASS (`6,200` vs. `7,232`); `0 B` spills across `sm_86;sm_89;sm_120` |
| **Two-host symmetric BMI2+ADX CPU baseline** | `./build/test_p256_cpu_baseline && ./build/p256_cpu_bench --verify --seconds 3.0 --threads 1,2,4,8,12,24,48 --json /tmp/cpu.json` | `~2.5 min` full / `~20 s` quick | `p256_cpu_baseline.json`, `p256_cpu_baseline_workstation.json` | `verify_status=PASS`; 9960X 48T `241.991` vs. `190.423 M it/s` (`1.271x`); mobile 24T `64.097` vs. `49.783 M it/s` (`1.288x`) |
| **Controlled 34-variant `P0–P4i` ablation & 8 s NVML power** | `python3 -B scripts/run_gpu_bench.py --ablation --steady --out-dir /tmp/p256_bench_results` | `~3 min` | `p256_ablation.json`, `p256_steady_power.json` | `P4i` `5.523 G it/s` (8 s, `275.1 W`, `20.07 M/s/W`); `P4d/P4_sol` `+12.8%`; `0` `ecc_dbe` |
| **`ncu` Hardware Roofline & `P3c` negative result** | `python3 -B scripts/run_gpu_bench.py --ncu --out-dir /tmp/p256_bench_results` *(requires `RmProfilingAdminOnly=0` or root)* | `~2 min` | `p256_ncu_roofline.json` | `P3c` barrier-starved (`74.75%` barrier stalls, `20.89%` SM, `0.58 B/op` DRAM); `P4d`/`P4i` balanced (`55.4–55.9%` SM, `86.8–99.1%` L2 hit, `0` spills) |
| **Empirical $\mathbb{Z}/2$ 4-cycle law (`455.67 B` steps)** | `python3 -B scripts/run_gpu_bench.py --k-sweep --out-dir /tmp/p256_bench_results` | `~90 s` | `p256_k_sweep.json` | $K \in \{1024,4096,16384,32768\}$: `0` 3-cycles, `105,056` FP filtered, $\chi^2 = 5.49$ ($p = 0.241$; finite-$K$ $p = 0.279$), weighted trend $z = +1.67$ ($p = 0.096$) |
| **300 s thermal burn-in, pinned 1:1 `aburan28` baseline, & 56/64-bit GPU Kangaroo** | `bash scripts/run_gpu_followup.sh` *(writes to `/tmp/p256_followup_results` by default)* | `~12 min` | `p256_dp_burnin_300s.json`, `p256_buran_1to1.json`, `p256_kangaroo_audit_56b.json`, `p256_kangaroo_live_64b.json` | `P4i_dp` `5.096 G it/s` (`300.0 W`, `85.9 C`, `0` ECC DBE); `aburan28 W=16` (`8b524a03`) `1.183 Gstep/s @ 299.9 W` (`4.31x`, `6,094` DPs); `50/50` 56-bit + `1/1` 64-bit |
| **Second-GPU replication, 6-round interleaved A/B/C + 32 B DP replay, & 5-trial 64-bit Kangaroo** | `./build/bench_p256 --device 0 --bench --seconds 2.0 --out /tmp/rtx_abl.json` ; `./build/p256_kangaroo_solver --device 0 --mode dp-overhead-burnin --warmup-sec 15 --duration 15 --compare-sec 15 --repeats 6 --dp-bits 26 --K 32768 --walkers-m 16 --out /tmp/rtx_interleaved.json` ; `./build/p256_kangaroo_solver --device 0 --mode kangaroo-audit --bits 64 --trials 5 --out /tmp/rtx_kang64.json` | `~6 min` | `p256_rtx5090_laptop_ablation.json`, `p256_rtx5090_laptop_burnin_interleaved.json`, `p256_rtx5090_laptop_kangaroo_64b.json` | Spearman $\rho = 0.972$, `P4i` #1 `2.103 G it/s`; `64/64` full 32 B `std::memcmp` DP replay PASS (`0` malformed, hard fail on `0` DPs); DP-write 95% CI `[-1.42%, +3.32%]`; `5/5` 64-bit solves with explicit `Q`/`G` |
| **Pure-C++20 CPU $\mathbb{Z}/2$ Kangaroo verification** | `./build/test_p256_kangaroo_cpu --trials-32 10 --trials-40 1` *(or `--trials-32 50 --trials-40 5 --json /tmp/kang_cpu.json`)* | `~2–10 s` | `p256_kangaroo_cpu_verify.json` | `PASS` on FIPS 186-4 corners, `16,384` invariant steps (`985` DPs), 32-bit & 40-bit live solves |

---

## 3. Repository Structure

| Path | Role |
|---|---|
| `src/field/fe_p256_common.cuh` | Shared `8x u32` inline PTX primitives (`norm`, `add`, `sub`, 64-prod `mul512`, 36-prod `sqr512`) |
| `src/field/fe_p256_mont.cuh` | Radix-$2^{96}$ Block Montgomery (`96-96-64`, `62` PTX, `0` reduction `IMAD`) + shortest-known `255S+12M` Fermat `inv` |
| `src/field/fe_p256_solinas.cuh` | Controlled branchless FIPS 186-4 Solinas (`106` PTX, `0 IMAD`, $k \in [0, 8]$) + `255S+12M` Fermat `inv` |
| `src/field/fe_p256_cpu.hpp` | Portable header-only C++20 bit-exact reference (Mont `96-96-64`, Solinas, `255S+12M`, EC $a=-3$, $\mathbb{Z}/2$ walk) |
| `src/kernels/p256_kernels.cuh`, `bench_p256.cu` | Templated `P0/P1/P2` (`l2soa`), `P3` (`coop_smem`), `P4` (`l2res_coop`), two-stage Brent confirmation, ablation & $K$-sweep CLI |
| `src/cpu_baseline/p256_cpu_bench.cpp` | Pure-C++20 `4x u64` multi-threaded BMI2+ADX CPU baseline (`Mont` + `Solinas`) |
| `src/kangaroo/` | End-to-end GPU $\mathbb{Z}/2$ Kangaroo solver, production 32 B DP-writer burn-in, 6-round interleaved A/B/C harness & full 32 B `memcmp` CPU replay verifier |
| `src/host/nvml_logger.hpp` | Dynamic `libnvidia-ml.so` 1 Hz NVML power/clock/temperature/throttle/ECC telemetry logger |
| `tests/` | `test_p256.cu` (1M field + 65k inv + 11-kernel walk parity), `test_p256_cpu_baseline.cpp`, `test_p256_kangaroo_cpu.cpp` |
| `scripts/` | `hash_results.py`, `verify_p256_algebra.py`, `verify_kangaroo_keys.py`, `verify_paper_tables.py`, `run_gpu_bench.py`, `run_gpu_followup.sh`, `quick_repro.sh` |
| `results/` | `15` raw JSON benchmark logs + `SHA256SUMS` integrity manifest (`15/15 PASS`) |

---

## 4. Hardware & Software Requirements

- **Minimum CPU-only evaluation (`< 2 min`):** Any x86-64 Linux host (or Docker) with `g++ >= 12` (C++20) and `python3 >= 3.10`; 2 GB RAM.
- **Minimum GPU evaluation (`quick_repro.sh`, `< 10 min`):** Any NVIDIA Ampere (`sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), or Blackwell (`sm_100`/`sm_120`) GPU with `>= 8 GB` VRAM and CUDA Toolkit `12.8+` or `13.0+`.
- **Reference measurement hardware:**
  - Primary workstation GPU: `1x` NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, `188` SMs, `128 MiB` L2, `96 GB` GDDR7, `300 W` TBP, `ECC Enabled`, driver `610.43.02`, CUDA `13.0.88`) hosted on `AMD Ryzen Threadripper 9960X` (`24C/48T`, `g++ 14.4.1`).
  - Cross-SKU replication GPU: `1x` NVIDIA GeForce RTX 5090 Laptop GPU (`sm_120`, `82` SMs, `24 GB`, `~117 W`, CUDA `13.1`).
