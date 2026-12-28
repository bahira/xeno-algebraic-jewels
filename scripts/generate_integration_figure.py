#!/usr/bin/env python3
"""Render Plate 06 (assets/fig6_ecosystem_integrations.png + docs/assets mirror) from integration JSONs."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ASSETS = ROOT / "assets"
DOCS_ASSETS = ROOT / "docs" / "assets"
DOCS_ASSETS.mkdir(parents=True, exist_ok=True)

SP = json.loads((RES / "spear_xeno_bridge.json").read_text(encoding="utf-8"))
SE3 = json.loads((RES / "se3_mitm.json").read_text(encoding="utf-8"))
KV = json.loads((RES / "xeno_kv_giga.json").read_text(encoding="utf-8"))

BG, PANEL, PANEL_HI, GRID, BORDER = "#0B0F14", "#121821", "#17202C", "#233040", "#2B3A4D"
IVORY, MUTED, VERM, TEAL, BRASS, STEEL = "#F3EFE6", "#8FA1B3", "#E85D3F", "#2EC4B6", "#D9A441", "#5B7C99"
SERIF, SANS, MONO = ["Georgia", "DejaVu Serif"], ["Segoe UI", "DejaVu Sans"], ["Consolas", "DejaVu Sans Mono"]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": BORDER,
    "axes.labelcolor": IVORY, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": IVORY, "font.family": SANS, "savefig.facecolor": BG, "savefig.dpi": 200,
})

def style_ax(ax, grid_axis="y"):
    ax.set_facecolor(PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(labelsize=8.4, colors=MUTED)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.55, color=GRID)
    ax.set_axisbelow(True)

fig = plt.figure(figsize=(16, 5.75))
fig.text(0.032, 0.955, "PLATE 06  ·  ECOSYSTEM INTEGRATIONS (SPEAR · VAEKTOR · XENO-KV)", fontsize=8.5, fontweight="bold", color=BRASS, family=MONO)
fig.text(0.032, 0.905, "Live Cross-Repo Benchmarks: SE(3) MITM 108×, SPEAR Fused 18× & Honest Real-KV Boundary", fontsize=16.2, fontweight="bold", color=IVORY, family=SERIF)
fig.text(0.032, 0.858, "All three integrations compiled under -Wall -Wextra -Werror with zero UNLICENSED code copied; real kv_layer{0,12,23}.npz expose GIGA-1B's bucket-size threshold.", fontsize=9.6, color=MUTED, family=SANS)
fig.patches.append(mpatches.Rectangle((0.032, 0.840), 0.936, 0.0022, transform=fig.transFigure, facecolor=BORDER, edgecolor="none"))

gs = fig.add_gridspec(1, 3, left=0.055, right=0.968, top=0.77, bottom=0.14, wspace=0.28)

# Panel A: SE(3) MITM & SPEAR Fused Speedups
ax = fig.add_subplot(gs[0, 0])
style_ax(ax)
f_sp = SE3["spear_se3_fused"]["speedup"]
m_sp = SE3["se3_mitm_512"]["speedup"]
r_sp = SP["rbf_certified_filter"]["speedup"]
cats = ["SPEAR RBF\n4M (31% prune)", "SPEAR SE(3)\nCSE fused (1M)", "SE(3) MITM\n512² (1/1024 blk)"]
vals = [r_sp, f_sp, m_sp]
cols = [BRASS, TEAL, TEAL]
bars = ax.bar(cats, vals, width=0.56, color=cols, edgecolor=BORDER, lw=0.9)
ax.set_yscale("log")
ax.set_ylim(0.6, 300)
ax.axhline(1.0, color=VERM, ls="--", lw=1.0, alpha=0.8)
for b, v, c in zip(bars, vals, cols):
    ax.text(b.get_x() + b.get_width()/2, v * 1.22, f"{v:.2f}×", ha="center", fontsize=8.8, color=c, family=MONO, fontweight="bold")
vp = SE3["vaektor_parity"]
ax.text(0.5, 0.89, f"VAEKTOR linked parity: {vp['max_err_1000']:.2e}\nθ=π SU(2) Z₂ overlap: {vp['theta_pi_su2_overlap']:.6f}",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color=IVORY, family=MONO,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PANEL_HI, edgecolor=TEAL, lw=0.7))
ax.set_ylabel("Speedup vs baseline  (log scale)", fontsize=9)
ax.set_title("A.  SPEAR & VAEKTOR Integration Gains", fontsize=9.5, color=IVORY, loc="left", pad=8, fontweight="bold")

# Panel B: SPEAR xeno-jewels Exactness Ledger Card
ax = fig.add_subplot(gs[0, 1])
ax.set_facecolor(PANEL)
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_color(BORDER)
ax.set_title("B.  SPEAR Receipt & Exactness Checks", fontsize=9.5, color=IVORY, loc="left", pad=8, fontweight="bold")
km = SP["kulisch_low_mse"]
wb = SP["welford_bucket"]
fr = SP["freivalds_bf16"]
rf = SP["rbf_certified_filter"]
cards = [
    ("Freivalds BF16 → eval-gb10-receipt.py",
     f"shape={fr['rows']}×{fr['cols']} · trials={fr['trials_passed']}/2 · tamper_caught={fr['tamper_caught']}",
     f"verify={fr['verify_ms']:.3f} ms · P[miss] ≤ 2⁻¹²²", TEAL),
    ("Kulisch92 Ultra-Low-MSE Check",
     f"Naive FP64: {km['naive_f64']:.1e}  (100% lost!)",
     f"Kulisch92: {km['kulisch92']:.3e} (err={km['err']:.0e})", BRASS),
    ("SPEAR Certified RBF Envelope (4M)",
     f"pruned={rf['pruned_pct']:.1f}% · false_neg={rf['false_neg']} · rel_ΔZ={rf['rel_dz']:.0e}",
     f"Welford var={wb['bucket_var']:.6f} vs naive {wb['naive_f32_var']:.2e}", TEAL),
]
for idx, (hdr, l1, l2, col) in enumerate(cards):
    y = 6.9 - idx * 3.05
    ax.add_patch(FancyBboxPatch((0.35, y), 9.3, 2.55, boxstyle="round,pad=0.05,rounding_size=0.18",
                                facecolor=PANEL_HI, edgecolor=BORDER, lw=0.85))
    ax.text(0.65, y + 1.98, hdr, fontsize=8.1, color=col, family=MONO, fontweight="bold")
    ax.text(0.65, y + 1.24, l1, fontsize=7.6, color=IVORY, family=MONO)
    ax.text(0.65, y + 0.50, l2, fontsize=7.4, color=MUTED, family=MONO)

# Panel C: HONEST Real-KV x GIGA-1B Boundary (T=2048, BSZ=64 < 256!)
ax = fig.add_subplot(gs[0, 2])
style_ax(ax)
layers = KV["layers"]
xl = [f"Layer {l['layer']}\n(MAE={l['mae_lnZ_vs_fp32']:.2f})" for l in layers]
x = np.arange(len(layers))
w = 0.34
b1 = ax.bar(x - w/2, [l["speedup"] for l in layers], w, color=VERM, label="Wall-clock speedup (<1×)")
b2 = ax.bar(x + w/2, [l["exp_reduction_x"] for l in layers], w, color=BRASS, label="exp() reduction (×)")
ax.axhline(1.0, color=IVORY, ls="--", lw=1.0, alpha=0.75)
for i, l in enumerate(layers):
    ax.text(x[i] - w/2, l["speedup"] + 0.06, f"{l['speedup']:.2f}×", ha="center", va="bottom",
            fontsize=7.6, color=VERM, family=MONO, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=PANEL, edgecolor="none", alpha=0.92))
    ax.text(x[i] + w/2, l["exp_reduction_x"] + 0.08, f"{l['exp_reduction_x']:.1f}×", ha="center", fontsize=7.6, color=BRASS, family=MONO, fontweight="bold")
ax.text(0.5, 0.90, "Honest limit: 64 keys/bucket < 256 hist bins\n⇒ overhead beats exp() savings at T=2048",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color=IVORY, family=MONO,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PANEL_HI, edgecolor=VERM, lw=0.75))
ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.3, color=IVORY)
ax.set_ylim(0, 3.35)
ax.set_ylabel("Ratio vs naive quantized exp()", fontsize=9)
ax.set_title("C.  Real KV NPZ × GIGA-1B (Honest Negative)", fontsize=9.4, color=IVORY, loc="left", pad=8, fontweight="bold")
ax.legend(fontsize=7.3, facecolor=PANEL_HI, edgecolor=BORDER, loc="upper left", bbox_to_anchor=(0.0, 0.72))

fig.text(0.032, 0.018, "License boundary: MIT repo; VAEKTOR/release/vaektor.c linked externally via -DUSE_VAEKTOR only (0 lines copied). Real KV source: XENO-2765/real-kv-validation/kv_layer{0,12,23}.npz.", fontsize=7.4, color=MUTED, family=MONO)
fig.text(0.968, 0.018, "xeno-algebraic-jewels  ·  integrations/", fontsize=7.6, color=STEEL, family=MONO, ha="right")

out = ASSETS / "fig6_ecosystem_integrations.png"
fig.savefig(out, dpi=200)
shutil.copy2(out, DOCS_ASSETS / out.name)
plt.close(fig)
print("Generated", out, "and mirrored to", DOCS_ASSETS)
