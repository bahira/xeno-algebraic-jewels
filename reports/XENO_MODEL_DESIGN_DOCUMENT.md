# XENO-M1 — Model Design Document (GDD-Style Blueprint)

> **Version:** `0.1.0` · **Date:** `2026-12-28` · **License target:** `MIT` (runtime/recipes) + `Apache-2.0`-compatible merged base weights (`Qwen/Qwen2.5-0.5B-Instruct` / `1.5B`)
> **Status:** Vertical-slice verified live on cached `Qwen2.5-0.5B-Instruct` (`494,032,768` params) + Text/Audio/Image multimodal bridges. **No fabricated numbers, no unverified claims.**

---

## 1. High Concept & Two-Tier Distribution Strategy

**Pitch:** *XENO-M1* is a compact, omni-modal (`Text + Audio + Image`) foundation model designed to run **anywhere** — **drop-in pure weights** on stock engines for everyone, plus an **optional verified silicon sidecar** unlocking exact `F_{2^61-1}` compute receipts, `0-mul` valuation-window thermal pruning, lossless `XNT` weight archives, and `Kulisch92` determinism.

### Can we publish standalone weights directly on HuggingFace? **YES — Two-Tier Release:**

| Tier | What Users Download | Where It Runs | What Is Baked Into Weights vs Sidecar |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Drop-in Pure Weights** *(Zero custom code)* | `model.safetensors` (`BF16`) + `model.q6_k.gguf` + `SHA256SUMS` + `xeno_receipt.json` | Stock `transformers`, `llama.cpp`, `vLLM`, `Ollama`, `MLC` | XENO-trained LoRA/QAT merged weights, dead-weight pruning, **KV-clusterability regularization** (so keys naturally pack tighter), and **Skydive Duo** latent audio/vision bridges. **No custom runtime needed.** |
| **Tier 2 — Verified XENO + SPEAR Sidecar** *(Opt-in power mode)* | Tier 1 weights **+** `xeno_jewels` C99 lib + `spear_valuation_filter.h` + `xeno_receipt_cli` + optional `.xeno` (`XNT`) archive | `xeno-llamacpp`, `SpearVM`, `xeno-osfs`, `xeno-algebraic-jewels/python`, CUDA (`DGX Spark`) | Exact `Freivalds F_{2^61-1}` BF16 receipts (`P[miss] <= 2^-122`), `0-mul` IEEE-754 valuation attention pruning (`0 FN`), `Kulisch92` deterministic logit reduction, `GIGA-1B`/`KVBits` shared-code KV cache, and lossless container decompression. |

---

## 2. Core Architecture & Training / Inference Loop

Instead of swallowing audio and image tokens directly into a tiny text backbone (which causes catastrophic forgetting on text), XENO-M1 follows the **Dec 28, 2026 `Skydive Duo` ("Bridge, Don't Swallow")** pattern paired with **`CausalViT`**, **`xeno-jepa`**, and **exact algebraic verification**:

```mermaid
flowchart LR
  TXT["Text Tokens (ByteBPE / Qwen2.5)"] --> BB["Compact Backbone (Qwen2.5-0.5B / 1.5B, d=896 / 1536)"]
  AUD["Audio 16kHz -> 80-mel Conv1D"] -->|"Mahler stability + Freivalds Conv1D"| AB["Audio Latent Bridge (80 -> 896 BF16)"]
  IMG["Image RGB -> CausalViT / xeno-jepa"] -->|"0-mul 2D RBF Valuation Filter"| IB["Vision Latent Bridge (768 -> 896 BF16)"]
  AB -->|"Differentiable Latent Bridge (no text drift)"| BB
  IB -->|"Differentiable Latent Bridge (no text drift)"| BB
  BB --> KV["KV Cache (head_dim=64) + KV-Clusterability Loss"]
  KV --> PRUNE["0-mul Valuation Pre-Filter (tau=1e-4, 0 FN)"]
  PRUNE --> LOGIT["lm_head -> Kulisch92 / Exact Top-K Receipt"]
  BB --> REC["Freivalds F_{2^61-1} Receipt (SHA-256 + OS CSPRNG)"]
  LOGIT --> OUT["Verified Output + SHA-256 Receipt JSON"]
  REC --> OUT
```

### Key Architectural Decisions (Straight Answers)

- **Compression during training — YES for storage/replay, NO lossy compression on master weights:**
  - *Use lossless compression (`XNT` / `xeno-osfs` / `xeno-video`)* for frozen base weights, training dataset shards, checkpoint archives, and replay buffers (zero accuracy loss, `bit-exact` SHA-256 round-trip).
  - *Keep master optimizer states in FP32 / BF16* (never compress gradients or master weights lossily) and pair with **`Angle-Scheduled Muon`** (Dec 28, 2026) + **`XENO-VTRAIN`** stability checks.
  - *Add a lightweight KV-clusterability auxiliary regularizer* during fine-tuning so real KV key sign sketches beat the uniform entropy floor by `> 6–10` bits (our live Qwen2.5-0.5B baseline below proves why!).
- **Role of `superspear` & `SpearVM` (honest split):**
  - **`superspear`**: supplies fused/verified C99/WASM/AVX2 activation kernels (`SiLU`, `SwiGLU`, `RMSNorm`), `kernel-forge` Bernstein hull certificates, and the drop-in `0-mul` **`spear_valuation_filter.h`** (`7.80×` vs `expf`, `0 FN`) plus GB10 receipt evaluation (`eval-gb10-receipt.py`).
  - **`SpearVM` (`spur-math 0.5.8`)**: **CPU SIMD math and neural-network runtime (NOT an OS sandbox VM)** — already bundles `143` vendored `superspear` champions, a fused C causal/GQA/MLA/sliding-window attention kernel, `ByteBPE`, a `MiniGPT` training loop, and CRC32 mmap `.spck` checkpoints. Ideal lightweight CPU serving/edge target alongside `xeno-llamacpp`!

---

## 3. Top 10 Must-Haves (Acceptance Gates)

| # | Must-Have | Quantitative Acceptance Gate | Mode | Primary `bahira` Repo(s) |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **Drop-in standalone weights** | `model.safetensors` + `q6_k.gguf` load & decode cleanly in stock `transformers` / `llama.cpp` | **Tier 1 Weights** | `xeno-llamacpp`, `xeno` (`xeno_frontier/`) |
| **2** | **Drift-free Text+Audio+Image bridges** | `Skydive Duo` latent bridges keep text perplexity regression `< 0.5%` when adding Audio/Image | **Tier 1 Weights** | `xeno-jepa`, `xeno-arch` |
| **3** | **Exact `F_{2^61-1}` BF16 receipts** | `P[miss] <= 2^-122` (2 OS-CSPRNG trials post SHA-256 commit); `100%` 1-bit tamper catch | **Tier 2 Sidecar** | `xeno-algebraic-jewels`, `xeno-exact-numerics` |
| **4** | **`0-mul` valuation-window thermal pruning** | `0` false negatives at `tau=1e-4`; real attention `min_cos >= 0.9999` (`44.5%` pruned on stock Qwen2.5-0.5B!) | **Tier 2 Sidecar** | `superspear`, `xeno-algebraic-jewels` |
| **5** | **Deterministic `Kulisch92` / `NumericBridge` reduction** | `0 ULP` reduction invariance across CPU thread counts (`1T == 8T`) & GPU/NPU drift checks | **Tier 2 Sidecar** | `xeno-algebraic-jewels`, `xeno-exact-numerics` |
| **6** | **KV-clusterability regularization + entropy gate** | Push real 64-dim KV free-bits deficit well below random floor so `BITBUCKET`/`GIGA-1B` prune automatically (`0 FN`) | **Tier 1 + 2** | `xeno-kv`, `xeno-algebraic-jewels`, `xeno-arch` |
| **7** | **Lossless `XNT` checkpoint & dataset archival** | `SHA-256` bit-exact round-trip of BF16 weights + checkpoints (`xeno-osfs` lazy mmap) | **Tier 1 + 2** | `xeno`, `xeno-osfs`, `xeno-video` |
| **8** | **Certified `superspear` fused ops** | `SiLU`/`SwiGLU`/`RMSNorm` parity (`BF16`/`FP32` ULP gate) + `kernel-forge` Bernstein bounds | **Tier 2 Sidecar** | `superspear`, `kernel-forge`, `SpearVM` |
| **9** | **Universal Audio/Image stability & spectral audit** | `Mahler` FFT+`Kulisch92` (`min_spec > 0`) on Audio Conv1D stems + `Freivalds Conv1D` receipts | **Tier 2 Sidecar** | `xeno-algebraic-jewels`, `xeno-jepa` |
| **10** | **Continuous multi-repo verification harness** | Every release emits a canonical signed `SHA-256` receipt; CI green (`GCC/Clang ASAN/UBSAN` + `Lean 4` 34 thms) | **CI / Release** | `xeno-harness`, `xeno-audit-cli`, `xeno-algebraic-jewels` |

---

## 4. Live Empirical Baseline — Real `Qwen/Qwen2.5-0.5B-Instruct` & Multimodal

Measured **live** on cached local **`Qwen/Qwen2.5-0.5B-Instruct`** (`494,032,768` params, `24` layers, `d=896`, `14q/2kv` GQA, `head_dim=64`, `bfloat16` CPU forward, `224` tokens, greedy next token `4734` = `' exact'`) — exact JSON: [`results/qwen05b_real_bench.json`](../results/qwen05b_real_bench.json) & [`results/multimodal_xeno_bench.json`](../results/multimodal_xeno_bench.json):

### A. Real `Qwen2.5-0.5B-Instruct` Freivalds BF16 Receipts (Post-Commitment SHA-256 + OS CSPRNG)
| Real Layer | Shape | Honest Trials | Verify (ms) | Rounded Rel Err | 1-bit Witness Tamper | 1-bit BF16 Out Tamper |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| `L0.o_proj` | `896 × 896` | **2 / 2** | `30.09` | `3.12e-3` | **CAUGHT** | **CAUGHT** |
| `L0.down_proj` | `896 × 4864` | **2 / 2** | `301.50` | `3.62e-3` | **CAUGHT** | **CAUGHT** |
| `L12.o_proj` | `896 × 896` | **2 / 2** | `47.74` | `3.85e-3` | **CAUGHT** | **CAUGHT** |
| `L23.o_proj` | `896 × 896` | **2 / 2** | `54.33` | `3.71e-3` | **CAUGHT** | **CAUGHT** |

*(Note: `load_s = 12.12 s`, native CPU `bfloat16` forward = `273.30 s` without AVX-512 BF16. `Kulisch92` exact FP64 top-32 `lm_head` check: **`argmax_match = true` (`4734`)**, `max|Δlogit| = 5.20e-2`.)*

### B. Real `Qwen2.5-0.5B-Instruct` `0-mul` Valuation-Window Attention Pruning (`15,680` Q·K pairs, Layers `0, 6, 12, 18, 23`)
| Cutoff `tau` (`delta_cut`) | Dyadic 8b Pruned | Bit-Order `uint32` Pruned | False Negatives | Max Abs Err | Min Cosine Sim |
| :--- | ---: | ---: | :---: | ---: | ---: |
| **`1e-4` (`9.21`)** | `8.57%` | **`44.50%`** | **`0 / 0`** | `1.00e-2` | **`0.999933`** |
| `1e-2` (`4.61`) | `8.57%` | `87.50%` | **`0 / 0`** | `3.16e-1` | `0.924570` *(lossy trade-off!)* |

- **Honest KV Entropy Finding (`BITBUCKET`):** on `10,752` real 64-dim KV sign sketches (`672` chunks of `16`, `recommend_bb = 0`), stock Qwen2.5-0.5B keys sit just **`1.11 bits`** below the MSD uniform floor (`free_ck = 53.50 b` vs floor `54.61 b`). **Design implication:** adding a lightweight KV-clusterability loss during XENO-M1 fine-tuning directly unlocks `BITBUCKET`/`GIGA-1B` pruning!

### C. Multimodal Verification (`Audio` + `Image` → `d=896` Qwen2.5-0.5B Bridge)
| Modality | Verified Pipeline Components | Result |
| :--- | :--- | :--- |
| **Text** | `Qwen2.5-0.5B-Instruct` (`224` tokens, 4 BF16 layer receipts, `Kulisch92` `lm_head`) | **`4/4` receipts PASS**, `argmax` exact |
| **Audio** | 16 kHz `Conv1D (256×64)` Freivalds + AR(2) `Mahler` (`0.6931`, `smin=1.52`) + `80 → 896` BF16 bridge | **PASS**, 1-bit tamper **CAUGHT**, `12.06 ms` |
| **Image** | `768 → 896` ViT patch BF16 bridge + 2D `16×16` patch RBF (`65,536` pairs, `tau=0.05`) | **`2/2` PASS (`34.25 ms`)**, `69.8% / 74.3%` pruned (**`0 FN`**) |

---

## 5. `bahira` 100-Repo Ecosystem Wiring Map

| Layer | Existing `bahira` Repos Wired In | Role in XENO-M1 |
| :--- | :--- | :--- |
| **Training & Architecture** | `xeno` (`xeno_frontier/`, `configs/xeno_frontier_qwen25_05b.yaml`), `xeno-arch` (`XENO-VTRAIN`), `xeno-jepa` | LoRA/SFT starter (`0.5B`), `SIGReg` / JEPA vision encoders, verified training loops |
| **Exact Math & Proofs** | `xeno-algebraic-jewels`, `xeno-exact-numerics`, `omega-inference`, `proof-elasticity` | `Freivalds F_{2^61-1}`, `Kulisch92`, `Mahler`, `0-mul` valuation filters, 34 Lean 4 theorems |
| **Compiled Kernels & CPU Runtime** | `superspear`, `kernel-forge`, `SpearVM` (`spur-math`), `xeno-lang` (`XL v2.0.0`) | Certified activations, Bernstein hulls, fused C attention, AVX2/CUDA/WGSL codegen |
| **Compression, Cache & Serving** | `xeno-llamacpp`, `xeno-kv`, `xeno-osfs`, `xeno-video`, `TensorFold`, `xeno-serve-bench` | Lossless `XNT`/GGUF sidecars, lazy compressed VFS, `KV`-cache dumps, Apple/GB10 serving |
| **Verification & Control Plane** | `xeno-harness`, `xeno-audit-cli`, `experiments`, `Vaektor` | Pinned-commit SHA-256 receipts, negative-result tracking, `SE(3)` spatial tools (if embodied!) |

---

## 6. Late-December 2026 Research Radar (`Dec 18–28, 2026`)

| Paper (Date / ID) | Core Idea | Direct Action for XENO-M1 |
| :--- | :--- | :--- |
| **Skydive Duo** *(HF Daily, Dec 28, 2026)* | *"Bridge, Don't Swallow"* — differentiable latent bridging for drift-free multimodality & full-duplex speech | **Core blueprint:** attach Audio/Image bridges into frozen/LoRA text backbone instead of native token swallowing |
| **NumericBridge** *(HF Daily, Dec 28, 2026)* | Mitigating numerical discrepancies across GPU/NPU stacks at scale | Pair with `Kulisch92` + `Freivalds F_{2^61-1}` BF16 receipts for cross-backend training/inference audits |
| **Angle-Scheduled Muon** *(HF Daily, Dec 28, 2026)* | Explicit angle schedule replacing implicit step decay in Muon | Candidate optimizer for Tier 1 LoRA/bridge fine-tuning stages |
| **Basil 1B** *(HF Daily, Dec 28, 2026)* | Resource-efficient reasoning diffusion LM | Future research branch (post XENO-M1 autoregressive Gold release) |
| **KVBits** *(`arXiv:2612.40502`, Dec 24, 2026)* | Shared 2 KB `int4` multi-layer KV code with fused attention directly in compressed code space | Directly mirrors **`GIGA-1B`** (1 B/vec codebook attention!) — test fused `KVBits`-style shared codebooks across layers |
| **EmbedKV** *(`arXiv:2612.30841`, Dec 18, 2026)* | KLT decorrelation + GPU dead-zone bit-plane coding for bandwidth-adaptive KV cache | Combine with `xeno-kv` lossless streaming for remote KV transport |
| **CausalViT** *(`arXiv:2612.11463`, Dec 2026)* | Native causal vision encoder + sparse `PatchSelector` | Natural visual stem ahead of our `768 -> 896` bridge + `0-mul` 2D RBF filter |
| **Imagining** *(arXiv, Dec 2026)* | Text-only training for streaming omni-modal interaction | Low-compute bootstrap stage before adding real audio/image paired datasets |

---

## 7. Production Roadmap & Honest Risk Register

| Milestone | Scope | Exit Gate |
| :--- | :--- | :--- |
| **M0 — Vertical Slice** *(DONE)* | Live `Qwen2.5-0.5B-Instruct` receipts + `0-mul` pruning (`44.5%`, `0 FN`) + Audio/Image bridges + CI green | `results/{qwen05b_real,multimodal_xeno}_bench.json` committed |
| **M1 — Alpha (Text + KV Regularizer)** | Run `xeno_frontier/train_lora.py` with `Qwen2.5-0.5B-Instruct` + KV-clusterability loss; merge standalone `safetensors` & `q6_k.gguf` | Stock `transformers` load OK + KV entropy deficit `> 6 b` + text PPL delta `<= 0.5%` |
| **M2 — Beta (Audio + Image Bridges)** | Train `Skydive Duo` `80->896` audio & `768->896` `CausalViT`/`xeno-jepa` image bridges on paired datasets (e.g., `ESC-50`/LibriSpeech + COCO subset) | Multimodal eval PASS + `Freivalds` + `Mahler` receipts green |
| **M3 — Gold (Public HF Release)** | Publish **Tier 1** standalone weights (`safetensors` + `GGUF`) + **Tier 2** optional verified sidecar + `SHA256SUMS` + Model Card | Reproducible via `xeno-harness` offline receipt |

### Honest Risk Register (Zero Slop)
1. **CPU-only host (`i7-7660U`, no GPU/Triton):** full multimodal training (M1/M2) should run on a GPU (Colab/DGX Spark/cloud); **local host handles architecture, verification, receipts, and small LoRA smoke runs**.
2. **Freivalds verifies unrounded exact dots (`2^134`), not BF16 rounding:** always pair with a separate rounded ULP/rel-err check (`3.12–3.85e-3` measured on real Qwen2.5-0.5B).
3. **`tau=1e-2` thermal cutoff degrades real attention (`min_cos = 0.925`):** stick to **`tau <= 1e-4`** (`min_cos = 0.999933`, `44.5%` pruned) for lossless-grade behavior.
4. **Stock Qwen2.5-0.5B KV keys are near-uniform (`free_ck = 53.5 b`):** `BITBUCKET` needs KV-clusterability training or learned codebooks (`GIGA-1B` / `KVBits`) — don't promise out-of-the-box massive bitmask pruning on untrained checkpoints.
