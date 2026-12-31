# NIST P-256 Pollard ρ & Z/2 Kangaroo on NVIDIA Blackwell: Verification & Reproducibility Artifact

This repository contains the complete, self-contained CUDA/PTX kernels, symmetric C++20 x86-64 BMI2+ADX CPU controls, live GPU/CPU $\mathbb{Z}/2$ Kangaroo solvers, cryptographic verification scripts, multi-stage Docker container, 15 SHA-256-verified raw JSON benchmark datasets, and interactive HTML/JS explainer (`docs/`) accompanying the manuscript:

> **Radix-$2^{96}$ Block Montgomery Reduction, L2-Resident Multi-Warp Inversion, and $\mathbb{Z}/2$ Short-Cycle Dynamics for NIST P-256 Pollard $\rho$ on Blackwell**

**Authors:** Michał Glet (Military University of Technology, Warsaw, Poland), Kamil Kaczyński (Military University of Technology, Warsaw, Poland)  
**Repository:** <https://github.com/drhl/p256-rho-kangaroo>  
**Interactive Attack Visualizer (GitHub Pages):** <https://drhl.github.io/p256-rho-kangaroo/>

Full 256-bit **NIST P-256** (`secp256r1`) remains classically unreachable ($1.73 \times 10^{21}$ GPU-years; $10.9\;\mathrm{h}$ of total solar output); our concrete partial-key-exposure bounds quantify residual-entropy requirements when contiguous private-key bits leak.

Exploiting $-p_{256}^{-1} \equiv 1 \pmod{2^{96}}$, we derive a branchless 62-instruction PTX three-block (`96-96-64`) Montgomery reducer (`0` reduction `IMAD`s, `0 B` spills across `sm_86`/`sm_89`/`sm_120`) paired with a 36-product squarer and an in-domain `255S+12M` Fermat inversion, outperforming controlled branchless FIPS 186-4 Solinas (`106` PTX) by `1.080×–1.216×` on field ops, `+12.5%–+14.2%` in balanced GPU walks, and `1.271×–1.517×` on two symmetric x86-64 CPU hosts. Nsight Compute profiling across 34 variants exposes both DRAM saturation (`P1`: `93.54%` memory utilization) and 256-bit single-warp shared-memory barrier starvation (`P3`: `74.75%` barrier stall), motivating our four-warp L2-cached cooperative kernel (`P4`). On one 300 W RTX PRO 6000 Blackwell Max-Q, full production `P4-Prod` sustains **5.096 Gstep/s** over 300 s (`16.99 Mstep/s/W`, `85.9 °C`, `0` ECC DBEs; bare `P4-16` reaches **5.523 Gstep/s** over 8 s): **4.31×** the same-GPU rate and energy efficiency of unmodified public `aburan28/rho-blackwell` (`W=16`, commit `8b524a03`, `1.183 Gstep/s` at `299.9 W`), and **3.12×–3.38×** Buran and Nguyen's reported 600 W server result (`1.632 Gstep/s`). Across **455.67 billion** live steps we validate our stateless deferred-escape $\mathbb{Z}/2$ short-cycle law (`0` 3-cycles, $\chi^2 = 5.49$, $p = 0.241$; $9\times$ more alternating 4-cycles than $\mathbb{Z}/6$), replicate the architecture hierarchy on an 82-SM RTX 5090 Laptop (Spearman $\rho = 0.972$, `64/64` full 32 B `memcmp` DP replays, 6-round counterbalanced DP-write CI `[-1.42%, +3.32%]`), and verify live GPU $\mathbb{Z}/2$ Kangaroo recoveries on `50/50` 56-bit keys and `6` solves across `5` distinct 64-bit keys (`1.409 s` on Max-Q).

---

## Repository Layout

```text
.
├── README.md                             # Artifact overview, verification gates, and traceability matrix
├── ARTIFACT.md                           # Detailed claim-to-command reproducibility guide
├── CMakeLists.txt                        # Multi-arch CUDA (sm_86/89/90/100/120) + C++20 BMI2+ADX CPU build
├── Dockerfile                            # Portable multi-stage CUDA + CPU-only reproducible container
├── LICENSE                               # MIT License
├── .github/workflows/pages.yml           # GitHub Pages deployment workflow for docs/
├── src/
│   ├── field/                            # Radix-2^96 Montgomery (fe_p256_mont.cuh), FIPS Solinas, C++20 CPU engine
│   ├── kernels/                          # P0–P4 cooperative Pollard rho kernels (p256_kernels.cuh) & bench driver
│   ├── kangaroo/                         # Live GPU/CPU Z/2 Kangaroo solver (p256_kangaroo_solver.cu)
│   ├── cpu_baseline/                     # Symmetric x86-64 BMI2+ADX CPU benchmark harness
│   └── host/                             # 1 Hz NVML power/clock/temperature/ECC telemetry logger
├── tests/                                # Bit-exact GPU (test_p256.cu) & CPU/Kangaroo unit tests
├── scripts/
│   ├── hash_results.py                   # SHA-256 manifest verifier (results/SHA256SUMS, 15/15 PASS)
│   ├── verify_p256_algebra.py            # 8/8 algebraic invariants + 9-node recursive Pratt CM certificates
│   ├── verify_kangaroo_keys.py           # Direct 256-bit [k]G == Q verification against FIPS 186-4 G
│   ├── verify_paper_tables.py            # Standalone JSON-to-table & statistical cross-checker
│   ├── quick_repro.sh                    # Automated <10 min GPU (or <2 min --cpu-only) reproduction runner
│   ├── run_gpu_bench.py                  # 34-variant ablation, 8 s steady NVML, ncu Roofline & K-sweep runner
│   └── run_gpu_followup.sh               # 300 s burn-in, 1:1 aburan28 baseline, 6-round CI & live Kangaroo runner
├── results/                              # 15 SHA-256-locked raw JSON experimental datasets + SHA256SUMS
└── docs/                                 # Standalone bilingual (EN/PL) interactive GitHub Pages visualizer (docs/index.html)
```

Detailed per-experiment runner flags and hardware requirements live in [`ARTIFACT.md`](ARTIFACT.md).

---

## Quick Verification (Any Laptop CPU, `< 5` Seconds)

Zero external Python packages are required (Python 3 standard library only; CUDA is needed only to re-run live GPU benchmarks):

```bash
python3 -B scripts/hash_results.py --verify
python3 -B scripts/verify_p256_algebra.py
python3 -B scripts/verify_kangaroo_keys.py
python3 -B scripts/verify_paper_tables.py
```

These four scripts execute four independent verification gates (exiting with status `0` only if every assertion passes):
1. **Gate 1 (`hash_results.py --verify` — SHA-256 Release Manifest):** Verifies byte-for-byte integrity of all `15/15` archived experimental JSON datasets listed in `results/SHA256SUMS`.
2. **Gate 2 (`verify_p256_algebra.py` — Algebraic Invariants & Pratt Certificates):** Independently verifies `8/8` NIST P-256 algebraic properties, including `-p_256^{-1} ≡ 1 (mod 2^96)`, `j(E) ∉ {0, 1728}`, deterministic **9-node recursive Pratt primality certificates** proving the squarefree 258-bit CM discriminant `|D_K| = 3·5·q_39·q_81·q_136`, quadratic twist security `2^{120.28}`, embedding degree `> 10,000`, and ideal $\mathbb{Z}/2$ Pollard $\rho$ cost `2^{127.83}`.
3. **Gate 3 (`verify_kangaroo_keys.py` — Direct 256-Bit `[k]G == Q` Check):** Verifies all `5/5` archived 64-bit keys in `results/p256_rtx5090_laptop_kangaroo_64b.json` directly against FIPS 186-4 generator `G` and archived `(q_x, q_y)` coordinates (including Trial 0 `0x6c50dbe955ceca42` cross-replicated on the 300 W Max-Q GPU), plus `50/50` 56-bit and `1/1` Max-Q 64-bit SplitMix64 schedules and on-curve `[k]G` checks.
4. **Gate 4 (`verify_paper_tables.py` — Full JSON-to-Table & Statistical Audit):** Recomputes every quantitative table cell and statistical test directly from all 15 JSONs: SASS/IADD/IMAD counts (`0 B` spills across 102 entries), 34-variant workstation & laptop ablations (Spearman $\rho = 0.9719$), Nsight Compute Roofline counters, 455.67 B-step $\mathbb{Z}/2$ $K$-sweep ($\chi^2 = 5.49, p = 0.241$; finite-$K$ $p = 0.279$; trend $z = +1.67, p = 0.096$), 300 s burn-in + `4.31×` same-GPU baseline, 6-round counterbalanced CI `[-1.42%, +3.32%]` & `64/64` 32 B `memcmp` replays, two-host x86-64 CPU baselines, and partial-key-exposure bounds.

### Native Build & Reproduction (Linux + CUDA `12.8+`/`13.0+` or `--cpu-only`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
      -DP256_ENABLE_BMI2_ADX=ON \
      -DP256_ENABLE_MARCH_NATIVE=OFF \
      -DP256_BUILD_TESTS=ON
cmake --build build -j "$(nproc)"

# Full < 10 min reproduction (auto-detects sm_86+ GPU or runs --cpu-only in < 2 min)
bash scripts/quick_repro.sh

# Or run CPU-only bit-exact tests & BMI2+ADX baseline explicitly without a GPU
bash scripts/quick_repro.sh --cpu-only
```

### Docker (Portable Multi-Arch Build)

```bash
docker build -t p256-rho-kangaroo:latest .
docker run --rm --gpus all p256-rho-kangaroo:latest
# CPU-only container verification:
docker run --rm p256-rho-kangaroo:latest bash scripts/quick_repro.sh --skip-build --cpu-only
```

---

## Paper Section / Proposition / Table → Command → Archived Evidence

| Paper Element | Description | Command | Archived Evidence (`results/`) |
| :--- | :--- | :--- | :--- |
| Sec. 2.1; Prop. 1; Table 1 | Algebraic audit of `secp256r1` vs. `secp256k1`, 9-node Pratt CM primality certificates, twist security (`2^{120.28}`), embedding degree `> 10,000` | `python3 -B scripts/verify_p256_algebra.py` | Deterministic script output |
| Sec. 2.2–2.3, 6.2; Prop. 2; Table 3 | 62-PTX radix-$2^{96}$ (`96-96-64`) Montgomery vs. 106-PTX Solinas, `255S+12M` inversion, `sm_86/89/120` `ptxas`/SASS audit (`0 B` spills) | `python3 -B scripts/run_gpu_bench.py` & `verify_paper_tables.py` | `p256_ptxas_sass_audit.json`, `p256_ablation.json` |
| Sec. 6.3; Table 4 | Two-host symmetric x86-64 BMI2+ADX CPU control (`241.99` vs. `190.42 Mstep/s` = `1.271×` on 48T Threadripper 9960X; `1.288×` on 24T mobile) | `build/p256_cpu_bench` (`--cpu-only`) | `p256_cpu_baseline_workstation.json`, `p256_cpu_baseline.json` |
| Sec. 4, 6.4; Tables 2, 5–6; Figs. 1–2 | 34-variant ablation ladder, 8 s NVML steady power (`P4-16` `5.523 Gstep/s`, `20.07 Mstep/s/W`, `P4-12/P4-Sol` `+12.8%`), Nsight Compute Roofline (`P3` `74.75%` barrier stall) | `python3 -B scripts/run_gpu_bench.py` | `p256_ablation.json`, `p256_steady_power.json`, `p256_ncu_roofline.json` |
| Sec. 5, 6.5; Prop. 3; Thm. 1; Table 7; Fig. 3 | Deferred-escape $\mathbb{Z}/2$ alternating 4-cycle law validated over `455.67 B` live steps (`0` 3-cycles, $\chi^2 = 5.49$, $p = 0.241$, `8.83×` vs. $\mathbb{Z}/6$ model) | `python3 -B scripts/run_gpu_bench.py --ksweep` | `p256_k_sweep.json` |
| Sec. 6.6; Table 8A; Fig. 4a | 300 s thermal burn-in (`P4-Prod` `5.096 Gstep/s`, `300.0 W`, `85.9 °C`, `0` ECC DBEs) & same-GPU 1:1 `aburan28/rho-blackwell` (`W=16`, `1.183 Gstep/s` → `4.31×` rate & perf/W) | `bash scripts/run_gpu_followup.sh` | `p256_dp_burnin_300s.json`, `p256_buran_1to1.json` |
| Sec. 6.7, 7; Table 8B, 9–10; Fig. 4b | Live GPU $\mathbb{Z}/2$ Kangaroo recoveries (`50/50` 56-bit $\bar{c}=1.518$; `1/1` Max-Q 64-bit `1.409 s`; `5/5` RTX 5090 Laptop 64-bit $\bar{c}=1.249$), cross-GPU ablation ($\rho = 0.972$), 6-round CI `[-1.42%, +3.32%]` & `64/64` 32 B `memcmp` DP replays | `bash scripts/run_gpu_followup.sh` & `verify_kangaroo_keys.py` | `p256_kangaroo_*.json`, `p256_rtx5090_laptop_*.json` |
| Full Artifact Audit | Complete 15-file SHA-256 manifest, algebraic invariants, Kangaroo `[k]G == Q` verification, and table consistency check | All 4 `scripts/verify_*.py` / `hash_results.py` commands above | `results/SHA256SUMS` (`15/15 PASS`) |

---

## Interactive Attack Visualizer

Launch the live bilingual (EN/PL, Dark/Light) interactive visualizer directly in your browser via GitHub Pages:

- **Live URL:** <https://drhl.github.io/p256-rho-kangaroo/>
- **Offline local copy:** open [`docs/index.html`](docs/index.html) directly in any browser (100% self-contained, zero external dependencies).

The visualizer provides an interactive walkthrough of the 4-stage `96-96-64` radix-$2^{96}$ Montgomery reducer with a live 256-bit `BigInt` verifier (including `255S+12M` in-domain Fermat inversion), the `P0`–`P4-Prod` Blackwell Roofline and 4-SMSP shared-memory architecture, a live 61-bit Mersenne-curve $\mathbb{Z}/2$ quotient-walk simulator validating Theorem 1, a live 256-bit NIST P-256 `[k]G == Q` verifier across all 5 archived 64-bit keys, and an interactive adversary-tiered partial-key-exposure calculator.

---

## Scope

Live end-to-end GPU $\mathbb{Z}/2$ Kangaroo key recoveries are validated up to 64-bit intervals (`50/50` 56-bit trials and `6` verified solves across `5` distinct 64-bit keys); partial-key-exposure projections for $L \ge 80$ unknown bits and the classical `secp256k1` field-parity breakdown are analytical transfers anchored to measured sustained hardware rates. Full 256-bit NIST P-256 remains classically out of reach.

---

## Citation

If you use this codebase, kernels, or datasets, please cite:

```bibtex
@misc{GletKaczynski2026_P256RhoKangaroo,
  author       = {Micha{\l} Glet and Kamil Kaczy{\'n}ski},
  title        = {Radix-$2^{96}$ Block Montgomery Reduction, {L2}-Resident Multi-Warp Inversion, and $\mathbb{Z}/2$ Short-Cycle Dynamics for {NIST} {P-256} {Pollard} $\rho$ on {Blackwell}},
  year         = {2026},
  howpublished = {Preprint; code and SHA-256-verified datasets available at \url{https://github.com/drhl/p256-rho-kangaroo}}
}
```

---

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
