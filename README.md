# `p256-rho-kangaroo`

**High-Throughput NIST P-256 (`secp256r1`) Pollard $\rho$ and Bounded-Interval $\mathbb{Z}/2$ Kangaroo Engine for NVIDIA Blackwell (`sm_120`) and Modern CUDA GPUs**

**Authors:** Michał Glet (`michal.glet@wat.edu.pl`, ORCID: [0000-0002-0618-9655](https://orcid.org/0000-0002-0618-9655)) and Kamil Kaczyński (`kamil.kaczynski@wat.edu.pl`, ORCID: [0000-0002-8540-5538](https://orcid.org/0000-0002-8540-5538)) — Military University of Technology.  
**Interactive Attack Visualizer (GitHub Pages):** <https://drhl.github.io/p256-rho-kangaroo/>  
**License:** MIT ([LICENSE](LICENSE))  
**Supported Architectures:** Multi-arch NVIDIA CUDA `sm_86` (Ampere), `sm_89` (Ada Lovelace), `sm_90` (Hopper), `sm_100`/`sm_120` (Blackwell), plus a standalone C++20 CPU baseline & verification suite (`--cpu-only`).

---

## Overview

This repository contains the complete, self-contained CUDA/PTX kernels, symmetric C++20 x86-64 BMI2+ADX CPU controls, live GPU/CPU $\mathbb{Z}/2$ Kangaroo solvers, cryptographic verification scripts, multi-stage Docker container, and 15 SHA-256-verified raw JSON benchmark datasets supporting our NIST P-256 (`secp256r1`) Pollard $\rho$ and Kangaroo study:

1. **Radix-$2^{96}$ Block Montgomery Arithmetic (`src/field/fe_p256_mont.cuh`) vs. Controlled FIPS 186-4 Solinas (`src/field/fe_p256_solinas.cuh`):**
   - Exploits $-p_{256}^{-1} \equiv 1 \pmod{2^{96}}$ via a branchless 62-PTX 3-block (`96-96-64`) Montgomery reducer (`0` reduction `IMAD`s), 36-product squarer, and shortest-known in-domain `255S+12M` Fermat inversion compiling with **`0 B` stack frame and `0 B` spills across `sm_86`, `sm_89`, and `sm_120`**.
   - Outperforms our matched branchless FIPS 186-4 Solinas control (`106` PTX) by `1.080x–1.216x` on isolated field ops, `+12.5%–+14.2%` in memory-balanced GPU walks, and `1.271x–1.517x` on two symmetric x86-64 CPU hosts.
2. **4-SMSP `P4` L2-Resident Multi-Warp Cooperative Kernel (`src/kernels/p256_kernels.cuh`):**
   - Resolves both DRAM saturation (`P1`: `93.54%` memory utilization, `251.2 B/op`) and 256-bit single-warp shared-memory barrier starvation (`P3c`: `74.75%` barrier stall, `2.641 G it/s`), sustaining **`5.096 G it/s`** in 300 s thermal-equilibrium production `P4i_dp` (`300.0 W`, `16.99 M it/s/W`, `0` ECC SBE/DBE) and reaching **`5.523 G it/s`** in short-window bare `P4i` (8 s, `275.1 W`, `20.07 M it/s/W`).
   - Delivers **`4.31x`** same-GPU throughput and perf/W over unmodified public `aburan28/rho-blackwell` (`W=16`, commit `8b524a03`, `1.183 Gstep/s @ 299.9 W`, `1,760 B` stack) on the identical 300 W RTX PRO 6000 Blackwell Max-Q, and **`3.12x–3.38x`** vs. published 600 W Server Edition Round-2 `W=32` (`1.632 Gstep/s`).
3. **Cross-GPU Replication, Full 32 B Cryptographic DP Replay, & Live $\mathbb{Z}/2$ Kangaroo (`src/kangaroo/p256_kangaroo_solver.cu`):**
   - Additive cross-SKU runs on an 82-SM RTX 5090 Laptop replicate the 34-variant architectural hierarchy (Spearman $\rho = 0.972$: `P3c` collapse `1.055`, `P4d > P4_sol` `+8.8%`, `P4i` `#1` at `2.103 G it/s`), pass **`64/64`** full 32 B `std::memcmp` CPU replays of sampled Stage A DPs (out of `380` emitted, hard fail on `0` DPs or overflow), and show 6-round fully counterbalanced interleaved DP-write overhead (`{ABC,BCA,CAB,ACB,BAC,CBA}`) consistent with zero (median `+0.328%`, mean `+0.950%`, 95% Student-$t$ CI `[-1.420%, +3.320%]`).
   - Live GPU $\mathbb{Z}/2$ Kangaroo solves recover **`50/50`** 56-bit keys ($\bar{c} = 1.518 \pm 0.858$, 95% boot CI `[1.287, 1.758]`, Rayleigh $p_{\mathrm{Lill.}} = 0.845$) and **`6`** verified 64-bit solves across **`5`** distinct keys (`1/1` Max-Q `1.41 s`, `1.123 sqrt(W)`; `5/5` RTX 5090 Laptop $\bar{c} = 1.249 \pm 0.453$, 95% Student-$t$ CI `[0.687, 1.812]`, boot CI `[0.845, 1.514]`, with explicit `g_x_hex`/`g_y_hex` and `q_x_hex`/`q_y_hex` in JSON).
4. **Deferred-Escape $\mathbb{Z}/2$ Short-Cycle Law (`results/p256_k_sweep.json`):**
   - `455.67 billion` live NIST P-256 GPU steps across $K \in \{1024, 4096, 16384, 32768\}$ verify zero 3-cycles, `105,056` filtered 22-bit FPs, omnibus Pearson $\chi^2 = 5.49$ ($p = 0.241$; finite-$K$ $\chi^2 = 5.08, p = 0.279$), and inverse-variance weighted Poisson trend $z = +1.67$ ($p = 0.096$ asymp. / $z = +1.63, p = 0.102$ finite-$K$, non-significant).

---

## Summary of Archived Verified Results (`results/`, `15/15` SHA-256 Locked)

| Benchmark / Experiment | Hardware | Headline Result | Raw JSON Artifact |
|---|---|---|---|
| Controlled 34-variant ablation + 8 s NVML | RTX PRO 6000 Max-Q (`188` SM, `300 W`) | `P4i` **`5.523 G it/s`** (`20.07 M/s/W`), `P4d/P4_sol` **`+12.8%`** | `results/p256_ablation.json`, `p256_steady_power.json` |
| `ncu` Hardware Roofline & `ptxas`/SASS audit | RTX PRO 6000 Max-Q (`sm_86/89/120` build) | `P3c` `74.75%` barrier stall vs. `P4i` `55.44%` SM; **`0 B` spills** | `results/p256_ncu_roofline.json`, `p256_ptxas_sass_audit.json` |
| 300 s thermal burn-in (`P4i_dp` + confirm) | RTX PRO 6000 Max-Q (`300.0 W`, `85.9 C`) | **`5.096 G it/s`** (`16.99 M/s/W`, `+4.74%` total, `0` ECC DBE) | `results/p256_dp_burnin_300s.json` |
| Same-GPU 1:1 `aburan28/rho-blackwell` (`W=16`) | RTX PRO 6000 Max-Q (`299.9 W`, `8b524a03`) | `1.183 Gstep/s` (`6,094` DPs) $\Rightarrow$ **`4.31x`** rate & perf/W | `results/p256_buran_1to1.json` |
| Cross-GPU 34-variant ablation | RTX 5090 Laptop (`82` SM, `117.6 W`) | Spearman **$\rho = 0.972$**, `P4i` #1 **`2.103 G it/s`**, `P4d/P4_sol` `+8.8%` | `results/p256_rtx5090_laptop_ablation.json` |
| 6-round interleaved A/B/C + 32 B DP replay | RTX 5090 Laptop (`{ABC..CBA}`, 15 s/stage) | DP-write CI `[-1.42%, +3.32%]`; **`64/64`** full 32 B `memcmp` PASS | `results/p256_rtx5090_laptop_burnin_interleaved.json` |
| Empirical $\mathbb{Z}/2$ 4-cycle $K$-sweep | RTX PRO 6000 Max-Q (`455.67 B` steps) | `0` 3-cycles, $\chi^2 = 5.49$ ($p = 0.241$), `8.83x` vs. $\mathbb{Z}/6$ theory | `results/p256_k_sweep.json` |
| Live GPU $\mathbb{Z}/2$ Kangaroo (56-bit & 64-bit) | RTX PRO 6000 Max-Q + RTX 5090 Laptop | **`50/50`** 56-bit ($\bar{c}=1.518$); **`6`** solves / `5` 64-bit keys (`5/5` direct `[d]G==Q`) | `results/p256_kangaroo_*.json`, `p256_rtx5090_laptop_kangaroo_64b.json` |
| Two-host symmetric x86-64 BMI2+ADX CPU control | Threadripper 9960X (48T) + Ryzen AI 9 (24T) | **`241.99`** vs. `190.42 M it/s` (`1.271x`); `64.10` vs. `49.78` (`1.288x`) | `results/p256_cpu_baseline*.json`, `p256_kangaroo_cpu_verify.json` |

---

## Quick Start (Build, Verify & Reproduce)

### 1. Zero-GPU Static & Cryptographic Verification (`< 5 seconds`)
```bash
python3 -B scripts/hash_results.py --verify      # 15/15 SHA-256 manifest PASS
python3 -B scripts/verify_p256_algebra.py        # 8/8 algebraic invariants + 9-node Pratt CM certs PASS
python3 -B scripts/verify_kangaroo_keys.py       # 5/5 direct [d]G==Q + 51/51 archive PASS
python3 -B scripts/verify_paper_tables.py        # Tables I-VI & S-II..S-III verified directly from JSONs
```

### 2. Native Build & Verification Suite (Linux + CUDA `12.8+`/`13.0+`)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
      -DP256_ENABLE_BMI2_ADX=ON \
      -DP256_ENABLE_MARCH_NATIVE=OFF \
      -DP256_BUILD_TESTS=ON
cmake --build build -j "$(nproc)"

# Full < 10 min reproduction (auto-detects sm_86+ GPU or runs --cpu-only in < 2 min)
bash scripts/quick_repro.sh

# Or run CPU-only tests explicitly without a GPU
bash scripts/quick_repro.sh --cpu-only
```

### 3. Docker Container (Portable Multi-Arch Build)
```bash
docker build -t p256-rho-kangaroo:latest .
docker run --rm --gpus all p256-rho-kangaroo:latest
# CPU-only container check:
docker run --rm p256-rho-kangaroo:latest bash scripts/quick_repro.sh --skip-build --cpu-only
```

See [ARTIFACT.md](ARTIFACT.md) for the complete claim-to-command reproducibility matrix and individual runner options (`scripts/run_gpu_bench.py`, `scripts/run_gpu_followup.sh`, and `p256_kangaroo_solver`).

---

## Citation

If you use this codebase, kernels, or datasets, please cite:

```bibtex
@misc{GletKaczynski2026_P256RhoKangaroo,
  author       = {Micha{\l} Glet and Kamil Kaczy{\'n}ski},
  title        = {Radix-$2^{96}$ Block Montgomery Reduction, {L2}-Resident Multi-Warp Inversion, and $\mathbb{Z}/2$ Short-Cycle Dynamics for {NIST} {P-256} {Pollard} $\rho$ on {Blackwell}},
  howpublished = {IACR Cryptology ePrint Archive, Paper 2026/XXXX},
  year         = {2026},
  note         = {Code and verified datasets: \url{https://github.com/drhl/p256-rho-kangaroo}}
}
```

## License

MIT License. See [LICENSE](LICENSE).
