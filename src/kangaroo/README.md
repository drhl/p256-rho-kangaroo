# NIST P-256 End-to-End $\mathbb{Z}/2$ Kangaroo Solver & Production DP-Writer

This directory provides the end-to-end bounded-interval ECDLP solver, real 32-byte global Distinguished Point (DP) ring-buffer writer, pure-C++20 CPU verification suite, and turnkey GPU evaluation harness covering end-to-end DLP/Kangaroo solving, 300 s sustained thermal burn-in with real global DP writes and active cycle confirmation, and a 1:1 same-GPU benchmark of `aburan28/rho-blackwell`.

---

## 1. Mathematical Formulation ($\mathbb{Z}/2$ Equivalence-Class Kangaroo)

Given the NIST P-256 generator $G$ and target $Q = d \cdot G$ with unknown $d \in [a, a + W)$ ($W = 2^b$, $a = 0$ by default):

1. **Symmetric Interval Centering:** Define midpoint $M_0 = a + 2^{b-1}$ and shifted target
   $$Q' = Q - M_0 \cdot G = k \cdot G, \qquad k = d - M_0 \in [-W/2,\; W/2).$$
2. **Canonical $\mathbb{Z}/2$ Montgomery Representative:** Every walker stores a normalized Montgomery point $P = (xR \bmod p,\; yR \bmod p)$ with canonical even $y$ (`(y.v0 & 1) == 0`). Because $p_{256}$ is odd, $(yR \bmod p) + ((p - yR) \bmod p) = p \equiv 1 \pmod 2$, so negation canonicalization operates directly in Montgomery domain without leaving it.
3. **Exact Linear Distance Invariant:** Every walker maintains a signed 120-bit distance $\delta \in [-2^{119}, 2^{119} - 1]$ (packed into a single 16-byte `uint4` alongside 8-bit `flags`):
   - **Tame walkers** ($m/2$ walkers stratified uniformly in $[1, W/2 - 1]$): $P = \delta \cdot G$.
   - **Wild walkers** ($m/2$ walkers stratified uniformly in $[-W/4, +W/4]$ around $Q'$): $P = \sigma \cdot Q' + \delta \cdot G$ with sign bit $\sigma \in \{+1, -1\}$.
4. **Step Transition (Bit-Exact Mirror of `P4` Pollard $\rho$):**
   - Index $j = \mathrm{esc} ? (K + ((h \gg 24) \bmod n_{\mathrm{esc}})) : (h \bmod K)$, where $h = \mathrm{hash\_x32}(x)$ (using bits `>> 24` eliminates index overlap up to $K = 2^{24}$).
   - Add precomputed jump point $J_j = s_j \cdot G$: $P' = P + J_j$, $\delta' = \delta + s_j$.
   - Canonicalize $y$: if $y(P')$ is odd, replace $(P', \delta', \sigma') \leftarrow (-P', -\delta', -\sigma')$.
   - **Stateless deferred 2-cycle escape:** Identical to `p256_kernels.cuh` — if `esc == 0 && changed && (hash_x32(xc) & kmask) == j`, set `esc = 1` without modifying $(P, \delta, \sigma)$.
   - **22-bit Brent 4-cycle escape:** Identical 22-bit Brent snapshot filter; on hit, sets `TrapFlags[wid] = 2` and schedules a 1-step escape (`next_esc = 1`) so walkers trapped in a $\mathbb{Z}/2$ 4-cycle (rate $1/(4K^2)$) recover automatically.
   - **Mean Jump Calibration:** Under $\mathbb{Z}/2$ negation, $|\delta|$ undergoes symmetric 1D diffusion with radius $\sqrt{t_{\mathrm{exp}}} \cdot \bar{s}$ over $t_{\mathrm{exp}} = \max(1,\; 1.25\sqrt{W}/m)$ steps/walker. Setting $\bar{s} = \mathrm{clamp}(\lfloor 0.10\,W / \sqrt{t_{\mathrm{exp}}} \rfloor,\; 64,\; \lfloor W/16 \rfloor)$ keeps walkers densely mixed inside $[0, W/2]$ and $[-W/4, +W/4]$ with **zero hot-loop reseeding**, yielding empirical scaling $c \approx 1.25$–$1.36\sqrt{W}$ (with scale-mixture dispersion over uniform $|k| \in [0, W/2]$ yielding empirical $\mathrm{sd}/\mathrm{mean}$ slightly above pure fixed-scale Rayleigh $0.5227$).
5. **32-Byte Coalesced Global DP Record (`DpRecordP256`):**
   - `x_hi` (`uint64_t`: canonical Mont `x` limbs `v6..v7`) + `x_lo_hash` (`uint32_t`: Murmur3 mix of `v0..v5`) $\implies$ **96-bit `x` verification tag**;
   - `dist_lo` (`uint64_t`) + `dist_hi_flags` (`uint64_t`: signed 56-bit `dist_hi` + 8-bit `flags`) $\implies$ **120-bit signed distance**;
   - `walker_id` (`uint32_t`).
   - Written to global memory via two coalesced 128-bit `STG.E.128` stores with `atomicAdd(&dp_count, 1)` and explicit `dp_overflow` tracking.
6. **Exact $\mathbb{Z}/2$ Collision Resolution + Independent Key Check:**
   - **Tame vs. Wild:** $k = \sigma_W (\delta_T - \delta_W)$.
   - **Wild vs. Wild (opposite $\sigma$):** $\sigma_1 = -\sigma_2 \implies 2\sigma_1 k = \delta_2 - \delta_1 \implies k = \sigma_1 (\delta_2 - \delta_1)/2$.
   - Every candidate $d = M_0 + k$ is independently verified via exact NIST P-256 scalar multiplication $[d]G \stackrel{?}{=} Q$.

---

## 2. Files Created

| File | Role |
| :--- | :--- |
| `src/kangaroo/p256_kangaroo_common.hpp` | Shared C++20/CUDA header: portable `i128_p256`, 32-byte `DpRecordP256`, deterministic jump table builder, CPU reference step, open-addressing `DpCollectorP256` resolver, bootstrap CI & Rayleigh KS audit stats |
| `src/kangaroo/p256_kangaroo_gpu.cuh` | Zero-spill CUDA kernels built on `fe_p256_mont.cuh` & `p256_kernels.cuh`: `k_init_kangaroo_walkers_p256`, `k_p256_kangaroo_p4_t`, and `k_p256_rho_p4_dpwriter_t` |
| `src/kangaroo/p256_kangaroo_solver.cu` | Turnkey CUDA CLI with `--mode self-test`, `--mode kangaroo-audit`, and `--mode dp-overhead-burnin` (1 Hz NVML + warm-GPU A/B/C overhead decomposition) |
| `tests/test_p256_kangaroo_cpu.cpp` | Pure C++20 multi-threaded CPU test & live solver suite (zero CUDA dependency; batched Montgomery inversion bit-exact with scalar reference) |
| `scripts/run_gpu_followup.sh` | Turnkey idempotent GPU evaluation script (idle/ECC gate, fixed `test_p256`, multi-arch `ptxas` zero-spill check, 56-bit×50 + live 64-bit solves, 300 s burn-in, and 1:1 `aburan28/rho-blackwell` benchmark) |
| `src/kangaroo/README.md` | This documentation |

---

## 3. CMake Targets (Integrated in Top-Level `CMakeLists.txt`)

The following targets are wired into the top-level `CMakeLists.txt`:

```cmake
# End-to-end Z/2 Kangaroo solver & production DP-writer burn-in binary
add_executable(p256_kangaroo_solver
  src/kangaroo/p256_kangaroo_solver.cu
)
target_include_directories(p256_kangaroo_solver PRIVATE ${P256_INCLUDE_DIRS})
target_link_libraries(p256_kangaroo_solver PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})

# Pure-C++20 CPU Kangaroo verification & live 32/40-bit solver suite
if(P256_BUILD_TESTS)
  add_executable(test_p256_kangaroo_cpu
    tests/test_p256_kangaroo_cpu.cpp
  )
  target_include_directories(test_p256_kangaroo_cpu PRIVATE ${P256_INCLUDE_DIRS})
  target_link_libraries(test_p256_kangaroo_cpu PRIVATE Threads::Threads)
  add_test(NAME p256_kangaroo_cpu_tests COMMAND test_p256_kangaroo_cpu)
endif()
```

---

## 4. Local CPU & CUDA Compile Verification Results

### 4.1 Pure-C++20 CPU Verification (`g++ 13.3.0 -O3 -march=native -std=c++20 -Wall -Wextra -Werror`)
- **Compiler warnings:** `0`
- **Unit & Bit-Exact Invariant Suite:** PASS — FIPS 186-4 `G`, `[2]G`, `[3]G`, `P=Q` doubling, `P=-Q` inverse, $\mathcal{O}$, 120-bit signed `i128_p256`, 32-byte `DpRecordP256`, `K=64` jump table, `256 × 64 = 16,384` bit-exact batched-vs-scalar steps (`985` identical DPs), and exact algebraic invariant $P = \sigma Q' + \delta G$ on all 256 walkers.
- **Live 32-bit solves (`K = 64`, Brent escape):** `10/10` solved & verified (`mean c = 1.8000`, `max = 2.875`).
- **Live 32-bit audit (`K = 1024`, 50 independent keys, 24T CPU):**
  - **`50/50` solved & verified** in `3.36 s`
  - **`mean c = 1.3088 ± 0.8477 * sqrt(W)`** (`95%` bootstrap CI `[1.0925, 1.5488]`, median `1.2500`)
  - **Descriptive Rayleigh KS (Lilliefors-calibrated):** `sd/mean = 0.6477` (pure fixed-scale Rayleigh `0.5227`; uniform-key scale-mixture sits above `0.5227`), KS `D = 0.1039` (`p_lilliefors = 0.2784` via 2,000-trial parametric Lilliefors Monte Carlo)
  - **Collision breakdown:** `47` Tame–Wild (`T-W`), `3` opposite-sign Wild–Wild (`W+-W-`)
- **Live 40-bit audit (`K = 1024`, 5 independent keys, 24T CPU):**
  - **`5/5` solved & verified** in `1.43 s` (`5.87 M it/s`, `4,462`–`41,131` DPs/key, `mean c = 1.6031 * sqrt(W)`)
- **Independent Arbitrary-Precision Python NIST P-256 Verification:**
  - EC test points: `5/5` EXACT MATCH
  - `K = 64` jump table sample: `16/16` EXACT MATCH
  - 32-bit recovered keys: `50/50` EXACT `[d]G == Q` MATCH
  - 40-bit recovered keys: `5/5` EXACT `[d]G == Q` MATCH

### 4.2 Multi-Arch CUDA Compile & `ptxas` Spill Audit (`nvcc 13.1`, `-Wall -Wextra -Werror`)
Compiled cleanly across `sm_86`, `sm_89`, and `sm_120` with **0 warnings**, **0 B stack frame**, **0 B spill stores**, and **0 B spill loads** on every kernel:

| Kernel | `sm_86` regs | `sm_89` regs | `sm_120` regs | Stack / Spills (`sm_86`/`89`/`120`) |
| :--- | :---: | :---: | :---: | :---: |
| `k_p256_rho_p4_dpwriter_t<512, 4, 1>` | 119 | 119 | **121** | **0 B / 0 B / 0 B** |
| `k_p256_kangaroo_p4_t<512, 4, 1>` | 124 | 124 | **122** | **0 B / 0 B / 0 B** |
| `k_p256_kangaroo_p4_t<256, 2, 1>` | 124 | 124 | **132** | **0 B / 0 B / 0 B** |
| `k_init_kangaroo_walkers_p256` | 118 | 118 | **123** | **0 B / 0 B / 0 B** |

*(Note: on Blackwell `sm_120`, both `k_p256_rho_p4_dpwriter_t<512,4,1>` at 121 regs and `k_p256_kangaroo_p4_t<512,4,1>` at 122 regs stay strictly $\le 128$ registers/thread, preserving the full 512 threads/SM occupancy tier of `P4i`.)*

---

## 5. Single-Command GPU Execution (When GPUs Are Idle)

```bash
bash scripts/run_gpu_followup.sh --gpu 0
```

This single idempotent command verifies GPU idle/ECC state, runs fixed `test_p256`, compiles `p256_kangaroo_solver` with a hard `0 B` spill/stack gate, executes `--mode self-test`, `--mode kangaroo-audit --bits 56 --trials 50`, a live 64-bit NIST P-256 solve, the 300 s sustained `P4i` DP-writer + `k_confirm_cycles` thermal burn-in, and the 1:1 60 s same-GPU benchmark of `aburan28/rho-blackwell`.
