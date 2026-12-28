# Preprint Paper & Exact Proof Verification

- [`xeno_algebraic_jewels_paper.tex`](xeno_algebraic_jewels_paper.tex) — publication-ready 2-column LaTeX preprint covering:
  - **Theorem 1** (exact $\mathbb{Z}_d$ trace-gap law $\frac{(\operatorname{Tr} H^3)^2}{72 d}\epsilon^6 + O(\epsilon^8)$ for all $\mathrm{SU}(d)$)
  - **Corollary 1** (identical vanishing on $\mathrm{SU}(2)$ and all Pauli / traceless involution generators)
  - **Proposition 1** (sharp global worst-case ratio $\cos(\pi/d)$)
  - **Theorem 2** (admissibility of joint spectral norm `DISK_SVD` for quadratic Dinkelbach)
  - **Theorem 3** (admissible $\mathbb{Z}_2$-invariant $\mathrm{SE}(3)$ MITM block-pair lower bound)
  - **Freivalds $\mathbb{F}_{2^{61}-1}$** soundness vs. `{0,1}` failure mode + `Kulisch92` + honest operational envelope.
- [`verify_theorem1.py`](verify_theorem1.py) → [`theorem1_verification.json`](theorem1_verification.json) — checks Theorem 1's exact closed-form leading constant (`1.000471` on `SU(3)`, `1.000258` on `SU(4)`, `0.998871` on `SU(8)` at $\epsilon = 0.075$, plus `0.00` gap for `SU(2)` and Pauli string $X\otimes Z$).

Compile PDF locally (requires `pdflatex` / TeX Live / MiKTeX / Overleaf):
```bash
pdflatex xeno_algebraic_jewels_paper.tex && pdflatex xeno_algebraic_jewels_paper.tex
```
*(No local TeX compiler was installed in this environment; upload `.tex` directly to Overleaf or compile with TeX Live.)*
