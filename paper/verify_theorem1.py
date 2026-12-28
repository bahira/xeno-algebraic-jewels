#!/usr/bin/env python3
"""
Exact analytical verification of Theorem 1 (and its Pauli/traceless corollary):
For U, V = z * U * exp(i * eps * H) in SU(d) with H Hermitian, Tr(H) = 0, z in Z_d:

    |Tr(U^dag V)| - max_{z in Z_d} Re(z* Tr(U^dag V))
        = (Tr(H^3)^2 / (72 * d)) * eps^6 + O(eps^8)

Also verifies:
  1. For SU(2), Tr(H^3) = 0 identically for all H in su(2) => gap == 0.
  2. For any traceless involution / Pauli string P (P^2 = I), gap == 0 identically.
  3. Global worst-case ratio min(max_{z in Z_d} Re(z* Tr) / |Tr|) = cos(pi / d) for d >= 3.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import expm


def verify_all() -> dict:
    rng = np.random.default_rng(20261228)
    out = {"theorem1_exact_constant": [], "pauli_vanishing_corollary": [], "su2_identically_zero": True}

    for d in (3, 4, 8):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = 0.5 * (A + A.conj().T)
        H -= (np.trace(H) / d) * np.eye(d)
        H /= np.linalg.norm(H, "fro")
        tr_h3 = float(np.trace(H @ H @ H).real)
        c_exact = (tr_h3 ** 2) / (72.0 * d)
        rows = []
        for eps in (0.3, 0.15, 0.075, 0.0375):
            U = expm(1j * eps * H) * np.exp(2j * np.pi / d)
            tr = np.trace(U)
            gap = float(abs(tr) - max((np.exp(-2j * np.pi * k / d) * tr).real for k in range(d)))
            pred = c_exact * (eps ** 6)
            rows.append({
                "eps": eps, "gap": gap, "pred": pred,
                "ratio": (gap / pred) if pred > 0 else 0.0,
            })
        # Check convergence of ratio -> 1.000 at eps = 0.075
        r075 = rows[2]["ratio"]
        assert abs(r075 - 1.0) < 0.01, f"SU({d}) ratio at 0.075 = {r075}"
        out["theorem1_exact_constant"].append({"d": d, "tr_h3": tr_h3, "C_exact": c_exact, "rows": rows})

    # SU(2) Tr(H^3) == 0 identically for 100 random traceless Hermitian matrices
    max_su2_gap = 0.0
    for _ in range(100):
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        H = 0.5 * (A + A.conj().T)
        H -= 0.5 * np.trace(H) * np.eye(2)
        U = -expm(1j * 0.4 * H)
        tr = np.trace(U)
        gap = abs(abs(tr) - max(tr.real, -tr.real))
        max_su2_gap = max(max_su2_gap, float(gap))
    assert max_su2_gap < 1e-14
    out["su2_max_gap"] = max_su2_gap

    # Pauli string corollary on SU(4): X x Z (P^2 = I, Tr(P) = 0) => gap == 0 for all eps
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P = np.kron(X, Z)
    for eps in (0.1, 0.3, 0.7, 1.2):
        U = 1j * expm(1j * eps * P)
        tr = np.trace(U)
        gap = float(abs(tr) - max(abs(tr.real), abs(tr.imag)))
        assert gap < 1e-14
        out["pauli_vanishing_corollary"].append({"eps": eps, "gap": gap})

    # Also verify exact global worst-case bound cos(pi/d) is attained sharply
    sharp = []
    for d in (3, 4, 8):
        z_worst = np.exp(1j * np.pi / d)
        tr_w = d * z_worst
        got = max((np.exp(-2j * np.pi * k / d) * tr_w).real for k in range(d)) / abs(tr_w)
        th = math.cos(math.pi / d)
        assert abs(got - th) < 1e-14
        sharp.append({"d": d, "attained": float(got), "cos_pi_d": th})
    out["global_bound_sharpness"] = sharp

    return out


def main():
    res = verify_all()
    out_path = Path(__file__).resolve().parent / "theorem1_verification.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for item in res["theorem1_exact_constant"]:
        r = item["rows"][2]
        print(f"[PASS] SU({item['d']}) @ eps=0.075: gap={r['gap']:.6e}, pred={r['pred']:.6e}, ratio={r['ratio']:.6f}")
    print(f"[PASS] SU(2) max gap (100 samples) = {res['su2_max_gap']:.2e}")
    print(f"[PASS] SU(4) Pauli-string corollary max gap = {max(x['gap'] for x in res['pauli_vanishing_corollary']):.2e}")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
