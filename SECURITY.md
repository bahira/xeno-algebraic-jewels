# Security & Threat Model

`xeno-algebraic-jewels` is a numerical and algebraic certification library. Please understand its exact cryptographic boundaries before deploying it in adversarial settings:

## What Is Guaranteed (Information-Theoretic Integrity)
- **Freivalds verifiers over $\mathbb{F}_{2^{61}-1}$** (`xj_freivalds_*_f61`): For a fixed claimed output and a challenge vector $r \sim \mathrm{Uniform}(\mathbb{F}_p^N)$ sampled *after* the prover commits to the output (fresh CSPRNG or Fiat-Shamir hash in production), any incorrect result passes with probability $\le 2^{-61}$ per trial ($\le 2^{-122}$ across two independent trials).
- **Exact Kulisch arithmetic** (`xj_kulisch_dot_f32`, `xj_kulisch_dot_f64`): Zero catastrophic cancellation on finite IEEE-754 inputs, rounded once to IEEE-754 `double`.

## What Is NOT Provided (Out of Scope)
1. **Not confidentiality / encryption:** Freivalds verification does **not** hide matrix entries, weights, or queries. Do not treat modular embeddings or orthogonal rotations as IND-CPA encryption.
2. **Not a replacement for a CSPRNG:** The built-in `splitmix64` PRNG seeded from `uint64_t seed` is provided for **deterministic benchmarking and reproducible verification**. In an adversarial untrusted-compute protocol, the verifier MUST generate challenge seeds using a cryptographically secure RNG (`getrandom` / `BCryptGenAlgorithm` / `/dev/urandom`) *after* receiving the prover's commitment hash, or use a Fiat-Shamir transcript over a collision-resistant hash.
3. **Never use `{0,1}` binary challenges:** `xj_freivalds_matmul_f61_binary_buggy` is included strictly as a **negative control** proving that binary challenges miss ~50% of single-entry forgeries (46.6% caught in our 1,000-forgery test).
4. **No NaN/Inf proofs in BF16 embedding:** `xj_bf16_to_m61` maps `NaN`/`Inf` and `±0` to `0 mod p`; validate finiteness separately if inputs may contain non-finite floats.

## Reporting Issues
Please open a GitHub issue (or private security advisory once hosted on GitHub) with a minimal C reproducer demonstrating any false negative in a certified bound or soundness regression.
