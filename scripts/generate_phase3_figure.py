"""generate_phase3_figure.py — Plate 10: Mahler/Fuglede-Kadison Ghost, Entropy Certificates & 0-Mul Valuation Windows."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
OUT_PNG = REPO / "assets" / "fig10_phase3_mahler_entropy_valuation.png"
DOCS_PNG = REPO / "docs" / "assets" / "fig10_phase3_mahler_entropy_valuation.png"

BG = "#0B0F14"
PANEL = "#121821"
GRID = "#263241"
TEXT = "#F3EFE6"
MUTED = "#9AA6B2"
TEAL = "#2EC4B6"
AMBER = "#D9A441"
CORAL = "#E85D3F"
SLATE = "#5B6B7C"


def style_ax(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.9)
    ax.tick_params(colors=MUTED, labelsize=8.4)
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7, linestyle="--")
    ax.set_axisbelow(True)
    ax.text(0.0, 1.09, title, transform=ax.transAxes, color=TEXT, fontsize=10.8, fontweight="bold", va="bottom")
    ax.text(0.0, 1.025, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7.9, va="bottom")


def main() -> int:
    p3 = json.loads((RES / "phase3_spectral_entropy_bench.json").read_text(encoding="utf-8"))
    sg = json.loads((RES / "subgroup_cert_bench.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.5, 9.6), facecolor=BG)
    fig.suptitle(
        "PLATE 10  |  Phase 3: Ghost Operator (2 − U), Quotient Saturation & 0-Mul Valuation Windows",
        color=TEXT, fontsize=14.4, fontweight="bold", x=0.04, ha="left", y=0.965,
    )
    crt = p3["crt_blindspot"]
    fig.text(
        0.04, 0.930,
        f"34 Lean 4 core theorems (0 sorry, 0 axiom, 0 Mathlib)  •  "
        f"CRT{{2..13}} blind-spot (Δ={crt['delta']:,}): {crt['crt_caught']}/1,000 caught vs Freivalds F(2⁶¹−1): {crt['freivalds_f61_caught']}/1,000",
        color=TEAL, fontsize=9.0, ha="left",
    )

    gs = fig.add_gridspec(2, 2, left=0.065, right=0.965, top=0.855, bottom=0.095, wspace=0.22, hspace=0.39)

    # Panel A: Ghost operator (2 - U) local p-adic leakage vs global Mahler log(2)
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(
        ax_a,
        "A.  Ghost Operator (2 − U): Global log(2) vs Local p-adic Decay",
        "v₂(2ᴺ − 1) = 0 ∀j  •  fixed primes decay as O(2⁻ʲ)  •  Mahler summed via Kulisch92",
    )
    gh = p3["ghost_2_sub_u"]
    js = [r["j"] for r in gh]
    lds = [r["logdet"] for r in gh]
    l3 = [max(r["loc3"], 1e-6) for r in gh]
    l5 = [max(r["loc5"], 1e-6) for r in gh]
    l257 = [max(r["loc257"], 1e-6) for r in gh]
    ax_a.plot(js, lds, color=TEAL, marker="o", linewidth=2.2, markersize=4.5, label="Global Mahler log|det|/N → ln(2)")
    ax_a.plot(js, l3, color=AMBER, marker="s", linewidth=1.5, markersize=3.8, linestyle="--", label="p=3: v₃(2ᴺ−1)·ln 3 / N")
    ax_a.plot(js, l5, color=CORAL, marker="^", linewidth=1.5, markersize=3.8, linestyle="--", label="p=5: v₅(2ᴺ−1)·ln 5 / N")
    ax_a.plot(js, l257, color=SLATE, marker="d", linewidth=1.4, markersize=3.6, linestyle=":", label="p=257: v₂₅₇(2ᴺ−1)·ln 257 / N")
    ax_a.axhline(np.log(2.0), color=TEAL, linewidth=0.8, alpha=0.5, linestyle=":")
    ax_a.set_yscale("log")
    ax_a.set_ylim(2e-5, 2.2)
    ax_a.set_xticks(js[::2])
    ax_a.set_xticklabels([f"j={j}\n(2^{j})" for j in js[::2]], color=TEXT, fontsize=7.8)
    ax_a.set_ylabel("Normalized log-volume (log scale)", color=MUTED, fontsize=8.4)
    ax_a.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.3, labelcolor=TEXT)
    ax_a.text(
        0.985, 0.78,
        f"j=14 (N=16,384):\nMahler = {gh[-1]['logdet']:.12f}\n|Δ − ln 2| = {gh[-1]['abs_err_log2']:.2e}\nv₂ = 0 (always)",
        transform=ax_a.transAxes, ha="right", va="top", color=TEXT, fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=TEAL, linewidth=0.9),
    )

    # Panel B: O(N log N) Mahler vs dense O(N^3) LU
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(
        ax_b,
        "B.  O(N log N) Mahler FFT+Kulisch92 vs Dense O(N³) LU",
        "Invertible circulant filter [2, −1, 0.25, 0, …]  •  |diff| ≤ 1.55e−15 everywhere",
    )
    ml = p3["mahler_vs_lu"]
    labels_b = [f"N={r['N']}" for r in ml]
    m_ms = [r["mahler_ms"] for r in ml]
    lu_ms = [r["lu_ms"] for r in ml]
    sp_b = [r["speedup"] for r in ml]
    x_b = np.arange(len(labels_b))
    w_b = 0.34
    b1 = ax_b.bar(x_b - w_b / 2, lu_ms, width=w_b, color=CORAL, label="Dense LU O(N³) (ms)", edgecolor=BG)
    b2 = ax_b.bar(x_b + w_b / 2, m_ms, width=w_b, color=TEAL, label="Mahler FFT+Kulisch (ms)", edgecolor=BG)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.0015, 160)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(labels_b, color=TEXT, fontsize=8.6)
    ax_b.set_ylabel("Wall-clock Latency (ms, log, lower is better)", color=MUTED, fontsize=8.4)
    ax_b.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0, labelcolor=TEXT)
    for r1, r2, v1, v2, s in zip(b1, b2, lu_ms, m_ms, sp_b):
        ax_b.text(r1.get_x() + r1.get_width() / 2, v1 * 1.15, f"{v1:.2f}" if v1 < 10 else f"{v1:.1f}",
                  ha="center", va="bottom", color=CORAL, fontsize=7.6)
        ax_b.text(r2.get_x() + r2.get_width() / 2, v2 * 1.15, f"{v2:.4f}", ha="center", va="bottom", color=TEAL, fontsize=7.2)
        ax_b.text(r1.get_x() + w_b, v1 * 2.05, f"{s:.0f}×", ha="center", va="bottom", color=AMBER, fontsize=8.2, fontweight="bold")

    # Panel C: Finite Subgroup Saturation Certificate (|C_2| = 11,520)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(
        ax_c,
        "C.  Quotient-Saturation Certificates Inside C₂ (|C₂| = 11,520)",
        "Finite stop: |⟨S⟩ₘ₊₁| = |⟨S⟩ₘ|  •  residual = log₂(|C₂| / |⟨S⟩|)",
    )
    certs = sg["certificates"]
    palette_c = [SLATE, AMBER, CORAL, TEAL]
    for cobj, col in zip(certs, palette_c):
        lvls = cobj["levels"]
        xs = list(range(len(lvls)))
        lbl = f"{cobj['name']} ({cobj['order']:,}, rem={cobj['residual_bits']:.1f}b)"
        ax_c.plot(xs, lvls, color=col, marker="o", linewidth=2.0, markersize=3.8, label=lbl)
    ax_c.axhline(11520, color=TEAL, linewidth=0.9, linestyle=":", alpha=0.6)
    ax_c.set_yscale("log")
    ax_c.set_ylim(1, 28000)
    ax_c.set_xlabel("Word Depth m", color=MUTED, fontsize=8.3)
    ax_c.set_ylabel("Subgroup Size |⟨S⟩ₘ| (log)", color=MUTED, fontsize=8.4)
    ax_c.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.2, labelcolor=TEXT)

    # Panel D: 0-Mul Valuation-Window RBF Pre-Filter (N = 1,000,000) + BITBUCKET Auto-Tuner note
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(
        ax_d,
        "D.  0-Mul Valuation-Window RBF Filter (N=1M, τ=0.05, 0 FN)",
        "Pure integer bit ops (no FP mul, no sqrtf, no expf)  •  100% certified recall",
    )
    vr = p3["valuation_rbf"]
    labels_d = ["SPEAR Env\n(sqrtf+expf)", "Naive\nexpf(−x²)", "Dyadic 0-mul\n(8b exp)", "BitOrd 0-mul\n(uint32 ord)"]
    ms_d = [vr["spear_env"]["ms"], vr["naive_expf"]["ms"], vr["dyadic_0mul"]["ms"], vr["bitord_0mul"]["ms"]]
    pr_d = [vr["spear_env"]["prune_pct"], vr["naive_expf"]["prune_pct"], vr["dyadic_0mul"]["prune_pct"], vr["bitord_0mul"]["prune_pct"]]
    col_d = [CORAL, SLATE, AMBER, TEAL]
    x_d = np.arange(len(labels_d))
    bd = ax_d.bar(x_d, ms_d, width=0.58, color=col_d, edgecolor=BG)
    ax_d.set_ylim(0, 10.6)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(labels_d, color=TEXT, fontsize=8.0)
    ax_d.set_ylabel("Time for 1M Floats (ms, lower is better)", color=MUTED, fontsize=8.4)
    for b, v, pr in zip(bd, ms_d, pr_d):
        sp_txt = f"{vr['naive_expf']['ms'] / v:.2f}×" if v != vr["naive_expf"]["ms"] else "1.00×"
        ax_d.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f} ms ({sp_txt})\n{pr:.1f}% pruned",
                  ha="center", va="bottom", color=TEXT, fontsize=7.6, fontweight="bold")
    bba = p3["bitbucket_auto"]["uniform"]
    ax_d.text(
        0.985, 0.94,
        f"BITBUCKET Auto-Tuner (262K unif.):\nfree_ck={bba['free_ck']:.1f}b vs floor 52.0b → seq.\n{bba['auto_ms']:.2f} vs {bba['bb_ms']:.2f} ms ({bba['auto_speedup']:.2f}×, ΔlnZ=0)",
        transform=ax_d.transAxes, ha="right", va="top", color=TEXT, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=TEAL, linewidth=0.9),
    )

    fig.text(
        0.04, 0.025,
        "Sources: results/{phase3_spectral_entropy_bench, subgroup_cert_bench}.json  •  "
        "WSL gcc 13.3 -O3 -Werror  •  Companion header: superspear/include/usecases/spear_valuation_filter.h  •  MIT License",
        color=MUTED, fontsize=8.0, ha="left",
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=240, facecolor=BG)
    plt.close(fig)
    shutil.copy2(OUT_PNG, DOCS_PNG)
    print(f"[Plate 10] wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
