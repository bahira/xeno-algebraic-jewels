<div align="center">

<img src="assets/hero_overview.png" alt="xeno-algebraic-jewels overview banner" width="100%" />

**Certified exact numerics, non-commutative `SU(4)` gate synthesis, general-rank quadratic Dinkelbach, and sub-millisecond-class scale softmax — in pure C99 with zero external dependencies.**

[![CI](https://github.com/bahira/xeno-algebraic-jewels/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-algebraic-jewels/actions/workflows/ci.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-40%20theorems%20%C2%B7%200%20sorry-2EC4B6?style=flat-square)](proofs/XenoAlgebraicJewels.lean)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20%2B%20LaTeX-D9A441?style=flat-square)](paper/xeno_algebraic_jewels_paper.pdf)
[![GitHub Pages](https://img.shields.io/badge/Live%20Showcase-GitHub%20Pages-2EC4B6?style=flat-square&logo=github)](https://bahira.github.io/xeno-algebraic-jewels/)
[![C99](https://img.shields.io/badge/standard-C99-D9A441?style=flat-square&logo=c&logoColor=white)](include/xeno_jewels.h)
[![Zero Dependencies](https://img.shields.io/badge/deps-libc%20%2B%20libm%20only-2EC4B6?style=flat-square)](Makefile)
[![ASAN/UBSAN](https://img.shields.io/badge/sanitizers-ASAN%2FUBSAN%20clean-2EC4B6?style=flat-square)](tests/test_all.c)
[![License: MIT](https://img.shields.io/badge/license-MIT-5B7C99?style=flat-square)](LICENSE)

[**Live Interactive Showcase (`bahira.github.io/xeno-algebraic-jewels`)**](https://bahira.github.io/xeno-algebraic-jewels/) · [**Quickstart**](#quickstart) · [**Plates 01–05**](#empirical-plates) · [**Benchmarks**](#verified-benchmark-tables) · [**Honest Boundaries**](#honest-operational-envelope) · [**Security**](SECURITY.md)

</div>

---

## Why This Repo Exists

Most numerical libraries force a bad bargain: either accept silent floating-point cancellation / unverified accelerators / heuristic pruning, or pay heavy runtime overhead.

**`xeno-algebraic-jewels`** isolates **four self-contained algebraic primitives** from the XENO/XPv4 research line into a single clean C99 library (`include/xeno_jewels.h` + `src/xeno_jewels.c`, `< 1,700 LOC`, libc + libm only), paired with:

- **Fair baselines and negative controls** (including the exact `{0,1}` Freivalds failure mode caught during audit).
- **Reproducible JSON receipts** (`results/benchmarks.json`, `results/sample_receipt.json`).
- **Auto-generated 200 DPI infographic plates** (`scripts/generate_figures.py`).
- **A live browser showcase** (`docs/index.html`) featuring a draggable `SU(4)` $O(\epsilon^6)$ explorer and a real JS `BigInt` Freivalds forgery simulator over $\mathbb{F}_{2^{61}-1}$.

---

## Live Interactive Showcase

Open [`docs/index.html`](docs/index.html) directly in any browser (zero build step, zero server required — data is embedded via `docs/bench_data.js`).

| Hero & Live KPIs | Interactive `SU(4)` $\mathbb{Z}_4$ $O(\epsilon^6)$ + T-Count Pareto |
| :---: | :---: |
| <img src="assets/screenshot_showcase_hero.png" alt="Interactive showcase hero" width="100%" /> | <img src="assets/screenshot_showcase_su4_lab.png" alt="Interactive SU(4) lab" width="100%" /> |

| Live `BigInt` Freivalds Forgery Simulator ($\mathbb{F}_{2^{61}-1}$) | Filterable Operational Envelope |
| :---: | :---: |
| <img src="assets/screenshot_showcase_interactive.png" alt="Interactive Freivalds simulator" width="100%" /> | <img src="assets/screenshot_showcase_envelope.png" alt="Honest operational envelope table" width="100%" /> |

---

## Quickstart

Three commands reproduce the ASAN/UBSAN test suite, release benchmarks, JSON validation, and all figures:

```bash
bash scripts/reproduce_all.sh          # ASAN/UBSAN (-Werror) + -O3 -march=native benchmarks + JSON check
python3 scripts/generate_figures.py    # Regenerates assets/*.png + docs/bench_data.js from results/*.json
```

Or via `Makefile` (GCC / Clang / Windows MinGW):

```bash
make asan     # -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
make test     # -O3 -march=native -Wall -Wextra -Werror
make bench    # Emits results/benchmarks.json & results/sample_receipt.json
make figs     # Regenerates all 6 infographic plates + docs/bench_data.js
```

> **Verified clean** on WSL Ubuntu `gcc 13.3` (`-Wall -Wextra -Werror -fsanitize=address,undefined`), release `-O3 -march=native`, and Windows MinGW `gcc 15.2.0 -O3 -Werror` (`PASS, fails=0`).

---

## Empirical Plates

Every plate below is rendered strictly from [`results/benchmarks.json`](results/benchmarks.json) and [`results/sample_receipt.json`](results/sample_receipt.json) — no hand-typed charts.

### Plate 01 — `SU(4)` Center-Modulo-$\mathbb{Z}_4$ $O(\epsilon^6)$ Law, Metric MITM & Exact T-Count Pareto

Because $\mathfrak{su}(d)$ is traceless ($\mathrm{Tr}(H) = 0$), linear and quadratic phase errors cancel near any target unitary $z U_{\mathrm{tgt}}$ ($z \in \mathbb{Z}_d$). The trace error scales as $O(\epsilon^3)$, so $\max_{z \in \mathbb{Z}_4} \mathrm{Re}(z^*\mathrm{Tr}(U^\dagger V))$ loses only **$O(\epsilon^6)$** vs exact $|\mathrm{Tr}(U^\dagger V)|$ (measured halving ratio **`64.08×` / `63.98×`** vs theory $2^6 = 64.0$; global worst-case ratio `0.707475` vs $1/\sqrt{2} = 0.707107$).

<img src="assets/fig1_su4_eps6_and_mitm.png" alt="Plate 01: SU(4) O(eps^6), MITM scaling and T-count Pareto" width="100%" />

### Plate 02 — Freivalds Over $\mathbb{F}_{2^{61}-1}$, the `{0,1}` Bug & Exact Carry Arithmetic

Using binary challenge vectors $r \in \{0,1\}^N$ catches only **`466/1000` (46.6%)** of single-bit matrix forgeries. Switching to uniform $r \sim \mathrm{Uniform}(\mathbb{F}_{2^{61}-1}^N)$ guarantees $P[\text{miss}] \le 2^{-61}$ per trial (`1000/1000` caught) in $O(N^2)$ time (**`358.7×` faster** than $O(N^3)$ recomputation at $N=512$). Exact carry-resolved `Kulisch92` (4,416 bits) and `Welford-Bucket` eliminate catastrophic cancellation completely.

<img src="assets/fig2_freivalds_kulisch.png" alt="Plate 02: Freivalds M61, O(N^2) scaling and Kulisch/Welford" width="100%" />

### Plate 03 — General-Rank Quadratic Dinkelbach: Markowitz Rank-8 & 2-Organ Acoustic Nulling

Replacing separate row-wise Cauchy-Schwarz bounds (`SEP_BALL`) with the joint spectral norm $\sigma_{\max}(M)$ via Jacobi SVD on the $r \times r$ Gram matrix (`DISK_SVD`) cuts Markowitz rank-8 opened blocks from `1,127/3,072` to **`450/3,072`** (**`2.50×` faster than `SEP_BALL`, `2.12×` faster than brute force**, exact global optimum with `+29%` higher Sharpe ratio than naive norm-Sharpe). On 2-organ acoustic nulling at $N=65{,}536, D=64$, OAR intensity drops **`150×–532×`**, while wall-clock B&B loses to linear scan because 55–100% of blocks open — reported honestly right alongside the Markowitz win.

<img src="assets/fig3_markowitz_acoustic.png" alt="Plate 03: Markowitz Rank-8 and 2-organ acoustic nulling" width="100%" />

### Plate 04 — `GIGA-1B` 256-Bin Histogram Softmax & `BITBUCKET` 64-Bit 5-Bound Hierarchy

Quantized 1-byte residual codes allow exact bucket-wise log-sum-exp via a 256-bin histogram, cutting `exp()` evaluations by **`65.9×–66.6×`** with linear latency scaling (`10.44 ms` @ `16.8M` → `41.58 ms` @ `67.1M`, **`11.4×` faster** than naive, `|Δln Z| ≈ 1.4e-12`). On 64-bit Hamming codes, `Dual = min(bitmask, disagree)` tightens mean chunk slack by **`46.8%`** vs $L_\infty$ (`50.38 → 26.79`).

<img src="assets/fig4_giga_bitbucket.png" alt="Plate 04: GIGA-1B histogram softmax and BITBUCKET bounds" width="100%" />

### Plate 05 — Honest Operational Envelope

<img src="assets/fig5_honest_boundaries.png" alt="Plate 05: Honest operational envelope" width="100%" />

### Plate 06 — Live Ecosystem Integrations (`SPEAR`, `VAEKTOR`, `xeno-kv`)

Verified cross-repo bridges in [`integrations/`](integrations/README.md) (`bash integrations/run_all.sh`): `SPEAR` mono-pass `SE(3)` fusion hits **`17.99×`** (`err_d=1.06e-4`), external `VAEKTOR` (MIT) parity matches to **`2.60e-15`** (`θ=π` `ℤ₂` overlap `2.000000000000000`, linked via `-DUSE_VAEKTOR` without duplicating code), certified `SE(3)` MITM `512×512` hits **`108.12×`** (`1/1,024` blk-pairs, `exact=true`), `Freivalds BF16` validates inside `superspear/scripts/eval-gb10-receipt.py`, and real `kv_layer{0,12,23}.npz` honestly expose `GIGA-1B`'s `BSZ ≫ 256` requirement (`0.77–0.85×` when `64` keys/bucket `< 256` bins).

<img src="assets/fig6_ecosystem_integrations.png" alt="Plate 06: Live ecosystem integrations with SPEAR, VAEKTOR, and real xeno-kv dumps" width="100%" />

### Plate 07 — Four Universal Breakthrough Scaling Laws ([`results/breakthroughs.json`](results/breakthroughs.json))

Reproduced via `bench/bench_breakthroughs.c` (`gcc -O3 -march=native -Werror`):

- **Universal `SU(d)` $\mathbb{Z}_d$ $O(\epsilon^6)$ Theorem:** across $d = 2, 3, 4, 8$, `SU(2)` has identically zero gap (real trace, min ratio `1.0000`), while **`SU(3)` (`6.006`), `SU(4)` (`6.003`), and `SU(8)` (`6.002`)** all hit the exact theoretical slope **`6.000`**, with global worst-case ratios matching $\cos(\pi / d)$ (`0.5033` vs `0.5000`, `0.7086` vs `0.7071`).
- **`SE(3)` Lie-Group MITM Scaling (`65K → 4.19M` poses):** hits **`128.56×`** at `2048×2048` (`0.334 ms` vs `42.88 ms`, **`1 / 16,384` blocks = `0.006%`**, `exact=true`) — and remains **`113.11×`** (`2/1,024` blocks) even at `σ = 0.16`.
- **`GIGA-1B` Exact Bucket-Size Crossover (`N = 4 MiB` constant):** crosses `1.0×` right between `BSZ=256` (`0.84×`) and `BSZ=512` (`1.55×`), matching our real `kv_layer{0,12,23}.npz` results at `BSZ=64` (`0.77–0.85×`), and climbs to **`9.61×` (`67.5×` fewer `exp()`)** at `BSZ=16,384`.
- **`DISK_SVD` vs `SEP_BALL` Covariance Rank Law (`r = 1..16`):** identical at `r=1` (`740` vs `740`), then pulls ahead to **`4.61×` fewer blocks at `r=8` (`3.35 ms` vs BF `16.19 ms` = `4.83×` faster!)** and **`3.22×` fewer blocks at `r=16`**.

<img src="assets/fig7_breakthrough_laws.png" alt="Plate 07: Universal breakthrough scaling laws across SU(d), SE(3), GIGA-1B, and DISK_SVD" width="100%" />

---

## Verified Benchmark Tables

Single-threaded reference measurements (`gcc -O3 -march=native`, WSL `i7-7660U`, date `2026-12-28`, exact values from [`results/benchmarks.json`](results/benchmarks.json)):

### 1. Non-Commutative `SU(4)` MITM & T-Count Pareto
| Experiment | Pairs | Baseline (ms) | `xeno-jewels` (ms) | Speedup | Blocks Opened | Exact / Fidelity |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Coset MITM `512×512` | 262,144 | 9.453 (BF) | **0.168** | **56.20×** | 1 / 1,024 (0.10%) | `exact=true`, `0.999988` |
| Coset MITM `1024×1024` | 1,048,576 | 40.729 (BF) | **0.811** | **50.23×** | 1 / 4,096 (0.02%) | `exact=true`, `0.999988` |
| Real Clifford+T BFS `256×256` | 65,536 | `0.709` (greedy 1-factor) | MITM `0.999950` | — | 256 / 256 (r̄=`1.86`) | Fidelity win; no pruning |
| Dinkelbach Pareto `c_T ∈ {0.25, 0.5, 1}` | 262,144 | — | `0.412–0.664` | — | 7–9 / 1,024 | `T=2`, `fid=0.542855` |
| Dinkelbach Pareto `c_T ∈ {2, 4, 16}` | 262,144 | — | `0.350–0.490` | — | 2–5 / 1,024 | `T=5`, `fid=0.999023` |

### 2. Certified Exact Arithmetic & Freivalds $\mathbb{F}_{2^{61}-1}$
| Test | Baseline / Buggy | `xeno-jewels` | Speedup / Error |
| :--- | :--- | :--- | :--- |
| MatMul Verify `N=128` | `16.144 ms` ($O(N^3)$) | **`0.166 ms`** ($O(N^2)$) | **97.37×** (`ok=true`) |
| MatMul Verify `N=256` | `139.030 ms` ($O(N^3)$) | **`0.748 ms`** ($O(N^2)$) | **185.97×** (`ok=true`) |
| MatMul Verify `N=512` | `1,060.699 ms` ($O(N^3)$) | **`2.957 ms`** ($O(N^2)$) | **358.71×** (`ok=true`) |
| 1,000 single-bit forgeries (`64×64`) | `466 / 1000` (`r ∈ {0,1}`) | **`1000 / 1000`** (`Uniform F_p`) | Theoretical `≤ 2⁻⁶¹` miss/trial |
| `Kulisch92` extreme FP64 dot | `+Infinity` (naive FP64) | **`3.141592653589793`** | **`err = 0.0`** |
| `Kulisch32` adjacent FP32 dot | `0.0` (naive FP32) | **`1.000000`** | **`err = 0.0`** |
| `Welford-Bucket` (4,096 @ `10⁷ ± 1`) | `-9.395e+08` (negative!) | **`0.500339270`** | **`err = 0.0`** |

### 3. General-Rank Quadratic Dinkelbach (`N=65,536`)
| Workload | Metric | Baseline | `SEP_BALL` | `DISK_SVD` ($\sigma_{\max}$) | Exact? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Markowitz Rank-8** (`D=32`, $\Sigma = M^T M$) | Quality / Speed | Max-ret `1.7192`, Naive norm `2.8976`, BF `14.89 ms` | `17.60 ms` (`1,127/3,072` blks) | **`7.03 ms` (`450/3,072` blks), ratio `3.7376` (`2.12×` vs BF)** | ✅ |
| **2-Organ Acoustic** (`σ=0.025, D=64`) | OAR Null / Speed | O1 `1.04e-1`, BF `18.18 ms` | `61.70 ms` (`3,437/6,144` blks) | `61.71 ms` (`3,396/6,144`), **`150.3×` quieter** | ✅ |
| **2-Organ Acoustic** (`σ=0.120, D=64`) | OAR Null / Speed | O1 `2.04e-1`, BF `18.97 ms` | `75.15 ms` (`4,096/4,096` blks) | `74.71 ms` (`4,096/4,096`), **`531.7×` quieter** | ✅ |

### 4. Scale Exact Softmax (`GIGA-1B` & `BITBUCKET`)
| Index | Scale | Naive (ms) | `xeno-jewels` (ms) | Speedup / Work Saved | Error / Open % |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `GIGA-1B` (1 B/vec, `D=64`) | 16.8M (16 MiB) | 118.817 | **10.442** | **11.38×**, `66.6×` fewer `exp()` | `|Δln Z| = 1.42e-12` |
| `GIGA-1B` (1 B/vec, `D=64`) | 67.1M (64 MiB) | 476.178 | **41.584** | **11.45×**, `65.9×` fewer `exp()` | `|Δln Z| = 1.35e-12` |
| `BITBUCKET` 64-bit Clustered | 1.05M (`≤5` flips) | 53.36 (random) | **16.16** | **3.30×** vs uniform random | `38.48%` chunks open |
| `BITBUCKET` 64-bit Uniform | 1.05M (random) | — | `53.36` | Honest negative limit | `100.00%` chunks open |

---

## Honest Operational Envelope

This library explicitly documents where algebraic bounds **do not** accelerate compute:

1. **Binary Freivalds challenges (`{0,1}^N`) fail ~50% of single-entry forgeries** (`466/1000` caught). `xj_freivalds_matmul_f61_binary_buggy` exists purely as a negative control.
2. **Freivalds is integrity, never confidentiality** — see [`SECURITY.md`](SECURITY.md). Production verifiers must draw seeds from a CSPRNG *post-commitment*.
3. **Metric B&B needs compact balls** — `real_clifford_t` at 256 gates/half (`r̄ = 1.86`) opens `256/256` blocks; `BITBUCKET` on uniform random 64-bit codes opens `100%` of chunks; 2-organ acoustic at `N=65,536, D=64` opens `55–100%` of blocks so sequential scan beats B&B wall-clock.
4. **Global $\mathbb{Z}_4 / |\mathrm{Tr}|$ worst case** is $1/\sqrt{2} \approx 0.7071$ (`0.707475` observed); the $O(\epsilon^6)$ collapse applies in the near-target synthesis regime.

---

## Repository Structure

```text
xeno-algebraic-jewels/
├── include/xeno_jewels.h        # Public C99 API (4 self-contained parts)
├── src/xeno_jewels.c            # Pure C99 implementation (libc + libm only)
├── tests/test_all.c             # Unit + adversarial + exact-vs-BF test suite
├── bench/bench_suite.c          # Structured JSON benchmark + sample BF16 receipt
├── scripts/
│   ├── reproduce_all.sh         # ASAN/UBSAN + -O3 benchmark + JSON validation
│   ├── generate_figures.py      # Renders assets/*.png & docs/bench_data.js
│   └── capture_screenshots.py   # Playwright Retina 2× captures of docs/index.html
├── results/
│   ├── benchmarks.json          # Single source of truth for all numbers
│   └── sample_receipt.json      # Example BF16 Freivalds receipt (xeno.freivalds.bf16.receipt.v1)
├── assets/                      # Hero banner, Plates 01–05, and showcase screenshots
├── docs/
│   ├── index.html               # Standalone interactive monograph showcase
│   └── bench_data.js            # Auto-exported JS mirror of results/*.json
├── .github/workflows/ci.yml     # GCC + Clang ASAN/UBSAN + release build + JSON check
├── Makefile
├── CITATION.cff
├── SECURITY.md
└── LICENSE                      # MIT
```

---

### Plate 08 — Exact Theorem 1 Constant, Lean 4 Formal Proofs & 7-Repo MIT Ecosystem

[`proofs/XenoAlgebraicJewels.lean`](proofs/XenoAlgebraicJewels.lean) machine-checks **27 core theorems** (`leanprover/lean4:v4.36.0`, **0 `sorry`, 0 `axiom`, zero Mathlib**), mirrored into `bahira/xeno/.github/workflows/lean.yml`. Plate 08 shows Theorem 1's ratio converging to `1.00000` (`1.000471` on `SU(3)`, `1.000258` on `SU(4)`, `0.998871` on `SU(8)` at `ε=0.075`), exact `0.00` gap on `SU(2)` and Pauli string $X \otimes Z$, and the full 7-repo MIT architecture.

<img src="assets/fig8_theorem1_and_lean_proofs.png" alt="Plate 08: Exact Theorem 1 convergence, 27 Lean 4 theorems, and 7-repo MIT architecture" width="100%" />

## Preprint Paper, Lean 4 Proofs, Reports & Standalone Apps

- **Preprint paper ([`paper/`](paper/README.md)):** [**Compiled A4 PDF (`xeno_algebraic_jewels_paper.pdf`)**](paper/xeno_algebraic_jewels_paper.pdf) · [`xeno_algebraic_jewels_paper.tex`](paper/xeno_algebraic_jewels_paper.tex) · [`verify_theorem1.py`](paper/verify_theorem1.py)
- **Lean 4 formal proofs ([`proofs/`](proofs/XenoAlgebraicJewels.lean)):** **40 theorems**, `0 sorry`, `0 axiom`, zero Mathlib (`lean proofs/XenoAlgebraicJewels.lean`)
- **Reports ([`reports/`](reports/)):** [`XENO_MODEL_DESIGN_DOCUMENT.md`](reports/XENO_MODEL_DESIGN_DOCUMENT.md) (`v0.2.0` — **10/10 + `MH-11` (`11/11 PASS`)** canonical scorecard, real `Qwen2.5-0.5B-Instruct` & Plato's Key baselines + Dec 2026 radar) · [`TECHNICAL_DEEP_DIVE_2026-12-28.md`](reports/TECHNICAL_DEEP_DIVE_2026-12-28.md) · [`PRODUCT_AND_MONETIZATION_BLUEPRINT.md`](reports/PRODUCT_AND_MONETIZATION_BLUEPRINT.md)
- **Standalone C99 apps ([`apps/README.md`](apps/README.md)):**
  - [`apps/xeno_receipt_cli.c`](apps/xeno_receipt_cli.c) — `BF16` Freivalds compute-receipt CLI (`audit-demo`, `sign-bf16`, `verify-bf16`, exit `0` / `2`), validated live by `superspear/scripts/eval-gb10-receipt.py`.
  - [`apps/xeno_markowitz_mmr.c`](apps/xeno_markowitz_mmr.c) — single zero-rebuild `DISK_SVD` index running Markowitz rank-8 (`8.05 ms` / `501` blks vs `SEP_BALL` `24.65 ms` / `1,599` blks, `3.06×`) AND exact MMR-4 diversity (`-27%` redundancy).
  - [`apps/se3_mitm_4m.c`](apps/se3_mitm_4m.c) — **`2048² = 4.19M` composed `SE(3)` poses** solved exactly modulo `q ~ −q` in **`0.271 ms`** (`157.03×` vs `42.48 ms` BF, `1/16,384` blocks).

### Plate 09 — R&D Phase 2: Exact `|C₂|=11,520` Quotient, 0-Import WASM & Real External Datasets

Phase 2 extends the codebase with an explicit 2-qubit Clifford quotient (`|C₂| = 11,520`), a freestanding 0-import `se3_mitm.wasm` + Unity/Godot SDK, production OS CSPRNG + SHA-256 post-commitment receipts (`linux_getrandom` / `windows_BCryptGenRandom`), a live PyTorch `2.9.1+cpu` BF16 forward hook (Triton honestly marked `unverified_no_gpu`), and real external dataset benchmarks on Yahoo Finance (32 tickers, 500 days) and CMU MoCap `.bvh` (10 clips, 3,499 strides).

<img src="assets/fig9_phase2_real_datasets_and_clifford.png" alt="Plate 09: Exact C2 quotient, 0-import SE(3) WASM, real Yahoo Finance 32-asset DISK_SVD, and real CMU MoCap SE(3) MITM" width="100%" />

| Phase 2 Deliverable | Path | Key Verified Measurement |
| :--- | :--- | :--- |
| **`|C₂|=11,520` Clifford Quotient** | [`xeno-quantum/su4_c2_quotient.c`](https://github.com/bahira/xeno-quantum/blob/main/su4_c2_quotient.c) | Exact `T≤4` MITM: **`1,515×` (`0.85 ms`, 377M circuits)**; `T≤5`: **`0.83 ms` (3.91B)**; `WHT16` `4.4e-16` (`6.18×`). Honest approx B&B: `avg_r: 2.56 → 1.14` (`−55.4%`), `0.67–0.98×` |
| **`SE(3)` MITM `.wasm` + Game SDKs** | [`sdk/se3_wasm/`](sdk/se3_wasm/README.md) | **`30,775` bytes, `0` imports**, antipodal `0.00e+0`; **`53.2× / 141.2× / 243.0×`** vs JS BF (`256² / 512² / 1024²`, exact `5/5`); Unity C# / WebGL `.jslib` + Godot 4 `.gd` + DLL ctypes PASS |
| **OS CSPRNG + SHA-256 CLI** | [`apps/xeno_receipt_cli.c`](apps/xeno_receipt_cli.c) | `audit-prod` & `sign-bf16 --csprng`: `linux_getrandom` / `windows_BCryptGenRandom` + post-commitment SHA-256 (`superspear` compat PASS) |
| **PyTorch BF16 Hook + Triton Stub** | [`python/`](python/xeno_receipt_torch.py) | Live PyTorch `2.9.1+cpu` `256×512` BF16: `2/2 PASS` (`2.18 ms`), 1-bit witness & output tamper CAUGHT. Triton honestly tagged `unverified_no_gpu` |
| **Real Yahoo Finance (32 assets)** | [`bench/real_datasets/`](bench/real_datasets/bench_real_finance.py) | `500` days (`2024-12-27..2026-12-24`), `32,768` sleeves, `0` rebuilds (`3.65 ms`), **`4/4` exact**, `DISK_SVD` avg **`11.04×`** (R0 `20.66×`, R3 honest `0.97×`). Honest OOS 30d Sharpe: `SVD -0.09`, `Naive +0.22`, `1/N +0.42` |
| **Real CMU MoCap `.bvh` `SE(3)`** | [`bench/real_datasets/`](bench/real_datasets/bench_real_mocap.py) | `10` clips, `3,499` real 15-frame strides, **`20/20` exact**. `512²`: **`3.09×` vs BF (`1.50 ms`)**, **`266×` faster build & `512×` less RAM** than 7D `cKDTree` (`56 KiB` vs `28 MiB`; post-build `cKDTree` query `0.051 ms`) |

### Plate 10 — Phase 3: Ghost Operator `(2 − U)`, Quotient Saturation & 0-Mul Valuation Windows

Inspired by the classical Mahler / Fuglede–Kadison determinant, quotient-saturation stopping certificates, and multiplication-free valuation windows behind *Synthetic Arithmetic Cohomology* (OpenAI, Dec 2026 — exploited strictly through verified classical theorems, zero unverified claims), Part 5 ships `O(N log N)` circulant log-determinants (`Kulisch92`), MSD-adjusted Boolean entropy auto-tuning, finite subgroup saturation certificates, and 0-multiplication IEEE-754 RBF pre-filters, alongside **34 machine-checked Lean 4 core theorems** (`0 sorry, 0 axiom, 0 Mathlib`).

<img src="assets/fig10_phase3_mahler_entropy_valuation.png" alt="Plate 10: Ghost operator 2-U Mahler vs local p-adic decay, O(N log N) vs LU, subgroup saturation certificates, and 0-mul valuation RBF filter" width="100%" />

| Phase 3 Deliverable | Path | Key Verified Measurement |
| :--- | :--- | :--- |
| **Ghost `(2 − U)` Mahler (`Kulisch92`)** | [`src/xeno_jewels.c`](src/xeno_jewels.c) | `N=16,384`: **`0.693147180560`** (`\|Δ−ln 2\| = 1.11e-16`), `v₂=0`, local `p`-adic decay `O(2⁻ʲ)`; **`555.1×`** vs dense `O(N³)` LU at `N=512` (`\|diff\| = 1.55e-15`) |
| **CRT Blind-Spot vs Freivalds `𝔽_{2⁶¹−1}`** | [`bench/bench_phase3_spectral_entropy.c`](bench/bench_phase3_spectral_entropy.c) | `1,000` Conv1D forgeries (`Δ = 30,030 = 2·3·5·7·11·13`): small-prime `CRT{2..13}` catches **`0/1,000`**; `xj_freivalds_conv1d_f61` catches **`1,000/1,000`** |
| **Boolean-Partition Entropy Auto-Tuner** | [`src/xeno_jewels.c`](src/xeno_jewels.c) | `BITBUCKET` `262K` uniform: detects `free_ck=51.8b` vs floor `52.0b` → seq scan (**`3.17×` faster, `4.18` vs `13.24 ms`, `Δln Z=0`**); `GIGA-1B` flags `BSZ=64/256` (`0`) vs `1024` (`1`, dens `4.08`) |
| **Subgroup Saturation Certificate** | [`xeno-quantum/subgroup_saturation_cert.c`](https://github.com/bahira/xeno-quantum/blob/main/subgroup_saturation_cert.c) | Certifies `Local_C1xC1` (`576`, `4.32b`), `Local+SWAP` (`1,152`, `3.32b`), `Pauli+CNOT` (`32`, `8.49b`) incomplete; `Full_Clifford` (`11,520`, **`0.0000b`**) **`CERTIFIED_COMPLETE`** |
| **0-Mul Valuation-Window RBF Filter** | [`src/xeno_jewels.c`](src/xeno_jewels.c) · [`spear_valuation_filter.h`](https://github.com/bahira/superspear/blob/main/include/usecases/spear_valuation_filter.h) | `N=1M, τ=0.05`: Dyadic 8b exp **`0.57 ms` (`7.37×` vs `expf`, `66.7%` pruned, `0 FN`)**; IEEE-754 bit-order **`0.54 ms` (`7.80×` vs `expf`, `71.2%` exact prune, `0 FN`)** vs `SPEAR` env `7.92 ms` (`0.53×`, `50.0%` pruned) |
| **Lean 4 Proofs (`27 → 34` theorems)** | [`proofs/XenoAlgebraicJewels.lean`](proofs/XenoAlgebraicJewels.lean) | Adds `ghost_2_sub_U_odd`, `ghost_2_sub_U_coprime_2`, `ghost_fermat_factor`, `odd_diff_two_coprime`, `ghost_fermat_step_coprime`, `valuation_window_reject_sound`, `quotient_saturation_stop` (`0 sorry, 0 axiom`, mirrored to `bahira/xeno`) |

### Plate 11 — Part 6: Plato's Key & Adjoint, Top 10 Must-Haves + `MH-11` (`11/11 PASS`)

Part 6 adds certified Higham-polar Procrustes alignment (`xj_plato_fit_procrustes`), zero-rebuild adjoint querying on `GIGA-1B` and `Quad-Dinkelbach`, and concentration-guarded `J-56` decoy-trap projection (`xj_plato_j56_project_guarded`) — machine-checked by **Section 8 of [`proofs/XenoAlgebraicJewels.lean`](proofs/XenoAlgebraicJewels.lean) (`34 → 40` theorems, `0 sorry, 0 axiom, 0 Mathlib`)**. Together with `XENO-M1` slice checks, `Kulisch92` 12-schedule MT parity, and `superspear` 100k ops parity, all **10/10 core gates + bonus `MH-11` (`11/11 PASS`)** are sealed under canonical SHA-256 receipt `4a81af60dd7d5568fac70dbdbb028cac4a5240019c85bd9c9af44278e8bf0f80`.

<img src="assets/fig11_plato_and_top10_gates.png" alt="Plate 11: Plato's Key held-out cosine and zero-rebuild 0 FN, guarded J-56 trap recovery, KV-clusterability regularization, and Top 10 Must-Haves + MH-11 11/11 PASS scorecard" width="100%" />

| Phase 4 / Part 6 Deliverable | Path | Key Verified Measurement (Strict JSON) |
| :--- | :--- | :--- |
| **Plato's Key & Adjoint (`Qwen2.5-0.5B` L12)** | [`python/bench_plato_real.py`](python/bench_plato_real.py) · [`results/plato_real_bench.json`](results/plato_real_bench.json) | `11/11` checks (`orth_err = 6.75e-15..7.84e-15`); Gauge KV cos `-0.152733 → 0.999913` (`Top-8: 0.984177`), LoRA `r=16` cos `0.021861 → 0.999949` (`Top-8: 0.947785`), Hidden `64-d` cos `-0.125803 → 1.0` |
| **Zero-Rebuild Donor Parity** | [`src/xeno_jewels.c`](src/xeno_jewels.c) · [`results/plato_real_bench.json`](results/plato_real_bench.json) | `0` donor rebuilds: **`GIGA-1B` `16/16` (`0 FN`, `max\|ΔlnZ\| = 2.36e-06`)**; **`Quad-Dinkelbach` rank-4 `8/8` (`0 FN`, `max\|Δratio\| = 2.29e-04`)** |
| **Guarded `J-56` Trap Recovery** | [`src/xeno_jewels.c`](src/xeno_jewels.c) · [`results/plato_real_bench.json`](results/plato_real_bench.json) | `thr=0.70`, 50 trials each: decoy trap **`100%` triggered / `100%` recovered** (`mean_conc = 0.933775`, residual `0.010389`); clean antipodal **`0.0%`** (`50/50` bitwise); random isotropic **`0.0%`** (`mean_conc = 0.246944`, max `0.301654`) |
| **Skydive Duo Procrustes Warm-Start** | [`results/plato_real_bench.json`](results/plato_real_bench.json) | Real `896`-d Qwen2.5 targets paired to deterministic synthetic harmonic/patch features *(honest provenance)*: audio `80→896` `0.025502 → 0.850982` (`+0.82548`); vision `768→896` `0.039193 → 0.888537` (`+0.849344`) |
| **`Kulisch92` 12-Schedule MT Parity** | [`bench/bench_kulisch_mt_parity.c`](bench/bench_kulisch_mt_parity.c) · [`results/kulisch_mt_parity.json`](results/kulisch_mt_parity.json) | All 3 `N=65,536` cases `1` hex, **`0 ULP`, `0.0` err** (`d=896` outliers `16/16` `0 ULP` vs naive `16/16` varied). *Honest limit:* `4T`/`8T` requires merging unrounded 92-limb accumulators before final rounding |
| **`superspear` Ops Parity (`100k`)** | [`bench/bench_superspear_ops_parity.c`](bench/bench_superspear_ops_parity.c) · [`results/superspear_ops_parity.json`](results/superspear_ops_parity.json) | `SiLU`/`GELU`/`SwiGLU`/autograd `4.69×–27.44×` vs `libm` f32; RBF `0 FN` all 4 cutoffs (`tau=1e-4`: `27.66×` dyadic, `12.96×` bitord). *Honest limits:* no `RMSNorm` in `superspear/include`; `1/x²` surrogate decay documented |
| **Top 10 Must-Haves + `MH-11` Verifier** | [`python/verify_top10_must_haves.py`](python/verify_top10_must_haves.py) · [`results/top10_must_haves_report.json`](results/top10_must_haves_report.json) | **`core_10 = 10/10`, `all_11 = 11/11 PASS`** (`L0.k_proj[:64]` unbiased `-0.625 → 18.84375 b`, `dot_corr=0.979197`; `XV7A` ratio `0.686314`, bit-exact; SHA-256 `4a81af60...0f80`) |
| **Lean 4 Proofs (`34 → 40` theorems)** | [`proofs/XenoAlgebraicJewels.lean`](proofs/XenoAlgebraicJewels.lean) | Adds Section 8: `plato_adjoint_inner_eq`, `plato_ortho_ball_invariance`, `plato_scale_ball_invariance`, `plato_disk_svd_zero_rebuild_admissible`, `plato_j56_guard_preserves_clean`, `plato_j56_orth_proj_kills_trap` (`0 sorry, 0 axiom`, local `lean` OK) |

## Citation & License

MIT License — Copyright © 2026 Romain Abdel-Aal. See [`CITATION.cff`](CITATION.cff) for BibTeX/CFF metadata.
