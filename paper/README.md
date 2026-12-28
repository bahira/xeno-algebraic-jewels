# Preprint Paper & Exact Proof Verification

- [`xeno_algebraic_jewels_paper.pdf`](xeno_algebraic_jewels_paper.pdf) — compiled A4 two-column preprint PDF (rendered with KaTeX math + Plates 02, 07, 08 via [`render_paper_pdf.py`](render_paper_pdf.py), also mirrored to `docs/paper.pdf`).
- [`xeno_algebraic_jewels_paper.tex`](xeno_algebraic_jewels_paper.tex) — publication-ready 2-column LaTeX source (Overleaf / TeX Live ready) covering:
  - **Theorem 1** (exact $\mathbb{Z}_d$ trace-gap law $\frac{(\operatorname{Tr} H^3)^2}{72 d}\epsilon^6 + O(\epsilon^8)$ for all $\mathrm{SU}(d)$)
  - **Corollary 1** (identical vanishing on $\mathrm{SU}(2)$ and all Pauli / traceless involution generators)
  - **Proposition 1** (sharp global worst-case ratio $\cos(\pi/d)$)
  - **Theorem 2** (admissibility of joint spectral norm `DISK_SVD` for quadratic Dinkelbach)
  - **Theorem 3** (admissible $\mathbb{Z}_2$-invariant $\mathrm{SE}(3)$ MITM block-pair lower bound)
  - **Machine-Checked Lean 4 Section** (27 theorems in `proofs/XenoAlgebraicJewels.lean`, 0 `sorry`, 0 `axiom`, zero Mathlib) + References.
- [`verify_theorem1.py`](verify_theorem1.py) → [`theorem1_verification.json`](theorem1_verification.json) — checks Theorem 1's exact closed-form leading constant (`1.000471` on `SU(3)`, `1.000258` on `SU(4)`, `0.998871` on `SU(8)` at $\epsilon = 0.075$, plus `0.00` gap for `SU(2)` and Pauli string $X\otimes Z$).

Regenerate PDF (requires Python Playwright):
```bash
python paper/render_paper_pdf.py
```

Compile LaTeX PDF locally (requires `pdflatex` / TeX Live / MiKTeX / Overleaf):
```bash
pdflatex xeno_algebraic_jewels_paper.tex && pdflatex xeno_algebraic_jewels_paper.tex
```
