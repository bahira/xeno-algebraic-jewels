#!/usr/bin/env python3
"""Render Plate 07 (fig7_breakthrough_laws.png + docs/assets mirror) from results/breakthroughs.json."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ASSETS = ROOT / "assets"
DOCS_ASSETS = ROOT / "docs" / "assets"
DOCS_ASSETS.mkdir(parents=True, exist_ok=True)

BT = json.loads((RES / "breakthroughs.json").read_text(encoding="utf-8"))
KV = json.loads((RES / "xeno_kv_giga.json").read_text(encoding="utf-8"))

BG, PANEL, PANEL_HI, GRID, BORDER = "#0B0F14", "#121821", "#17202C", "#233040", "#2B3A4D"
IVORY, MUTED, VERM, TEAL, BRASS, STEEL = "#F3EFE6", "#8FA1B3", "#E85D3F", "#2EC4B6", "#D9A441", "#5B7C99"
SERIF, SANS, MONO = ["Georgia", "DejaVu Serif"], ["Segoe UI", "DejaVu Sans"], ["Consolas", "DejaVu Sans Mono"]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": BORDER,
    "axes.labelcolor": IVORY, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": IVORY, "font.family": SANS, "savefig.facecolor": BG, "savefig.dpi": 200,
})

def style_ax(ax, grid_axis="both"):
    ax.set_facecolor(PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(labelsize=8.2, colors=MUTED)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.52, color=GRID)
    ax.set_axisbelow(True)

fig = plt.figure(figsize=(16, 9.2))
fig.text(0.032, 0.968, "PLATE 07  ·  UNIVERSAL SCALING LAWS & BREAKTHROUGH PHASE TRANSITIONS", fontsize=8.5, fontweight="bold", color=BRASS, family=MONO)
fig.text(0.032, 0.935, "Four Verified Mathematical Laws Across SU(d), SE(3) MITM, GIGA-1B & DISK_SVD", fontsize=17.5, fontweight="bold", color=IVORY, family=SERIF)
fig.text(0.032, 0.903, "Single-threaded C99 (-O3 -march=native) — every point read directly from results/breakthroughs.json & results/xeno_kv_giga.json.", fontsize=9.8, color=MUTED, family=SANS)
fig.patches.append(mpatches.Rectangle((0.032, 0.889), 0.936, 0.002, transform=fig.transFigure, facecolor=BORDER, edgecolor="none"))

gs = fig.add_gridspec(2, 2, left=0.06, right=0.965, top=0.845, bottom=0.075, wspace=0.22, hspace=0.33)

# --- Panel A: Universal SU(d) Z_d O(eps^6) Theorem ---
ax = fig.add_subplot(gs[0, 0])
style_ax(ax)
sud = BT["sud_universal_eps6"]
cols_d = {3: VERM, 4: TEAL, 8: BRASS}
for row in sud:
    d = row["d"]
    if d == 2:
        continue  # SU(2) gap is identically 0 (real trace)
    pts = [p for p in row["points"] if p["gap"] > 0]
    ex = np.array([p["eps"] for p in pts])
    gp = np.array([p["gap"] for p in pts])
    ax.loglog(ex, gp, "o-", color=cols_d[d], lw=2.0, ms=6.0,
              label=f"SU({d})  slope={row['slope_025_0125']:.3f}  min Z_{d}/|Tr|={row['global_min_ratio']:.3f} (th {row['theory_cos_pi_d']:.3f})")
# Dashed reference slope 6
ref_e = np.array([0.03, 0.5])
ax.loglog(ref_e, 1e-10 * (ref_e / 0.125) ** 6, "--", color=IVORY, lw=1.2, alpha=0.7, label="Theory slope 6.000 (C·ε⁶)")
ax.text(0.03, 0.06, "SU(2): gap ≡ 0 (real trace, min Z₂/|Tr| = 1.0000 exact)\nTr(H)=0 on su(d) cancels O(ε) & O(ε²) phase for ALL d ≥ 3",
        transform=ax.transAxes, fontsize=7.4, color=IVORY, family=MONO,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PANEL_HI, edgecolor=BRASS, lw=0.75))
ax.set_xlabel("Perturbation scale  ε  (||H||_F)", fontsize=9)
ax.set_ylabel("Trace gap  |Tr| − max Re(z* Tr)", fontsize=9)
ax.set_title("A.  Universal SU(d) ℤ_d  O(ε⁶) Theorem  (d = 2, 3, 4, 8)", fontsize=10.2, color=IVORY, loc="left", pad=8, fontweight="bold")
ax.legend(fontsize=7.3, facecolor=PANEL_HI, edgecolor=BORDER, loc="upper left")

# --- Panel B: SE(3) Lie-Group MITM Scaling to 2048^2 = 4.19M poses ---
ax = fig.add_subplot(gs[0, 1])
style_ax(ax, grid_axis="y")
se3s = BT["se3_mitm_scaling"]
ns = [f"{r['n']}²\n({r['pairs']/1e6:.2f}M)" if r["pairs"] >= 1e6 else f"{r['n']}²\n({r['pairs']//1000}K)" for r in se3s]
x = np.arange(len(se3s))
w = 0.34
ax.bar(x - w/2, [r["bf_ms"] for r in se3s], w, color=STEEL, label="Brute force SE(3) (exact)")
ax.bar(x + w/2, [r["mitm_ms"] for r in se3s], w, color=TEAL, label="SE(3) MITM Z₂ (exact)")
ax.set_yscale("log")
ax.set_ylim(0.003, 180)
for i, r in enumerate(se3s):
    ax.text(x[i] - w/2, r["bf_ms"] * 1.22, f"{r['bf_ms']:.2f}", ha="center", fontsize=7.2, color=IVORY, family=MONO)
    ax.text(x[i] + w/2, r["mitm_ms"] * 1.22, f"{r['mitm_ms']:.3f}", ha="center", fontsize=7.2, color=TEAL, family=MONO, fontweight="bold")
    ax.text(x[i], r["bf_ms"] * 2.25, f"{r['speedup']:.0f}×", ha="center", fontsize=8.4, color=BRASS, family=MONO, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=PANEL_HI, edgecolor=BRASS, lw=0.7))
sig_last = BT["se3_sigma_sweep"][-1]
ax.text(0.03, 0.92, f"Noise resilience @ σ={sig_last['sigma']:.2f}: {sig_last['speedup']:.0f}× ({sig_last['blk_open']}/{sig_last['blk_total']} blks)\nAt 2048² (4.19M poses): 1/16,384 blks = 0.006%",
        transform=ax.transAxes, va="top", fontsize=7.2, color=IVORY, family=MONO,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PANEL_HI, edgecolor=TEAL, lw=0.75))
ax.set_xticks(x); ax.set_xticklabels(ns, fontsize=8.3, color=IVORY)
ax.set_ylabel("Query latency  (ms, log scale)", fontsize=9)
ax.set_title("B.  SE(3) Lie-Group MITM Scaling  (65K → 4.19M Poses)", fontsize=10.2, color=IVORY, loc="left", pad=8, fontweight="bold")
ax.legend(fontsize=7.5, facecolor=PANEL_HI, edgecolor=BORDER, loc="lower right")

# --- Panel C: GIGA-1B Exact BSZ Crossover Curve + Real KV Overlay ---
ax = fig.add_subplot(gs[1, 0])
style_ax(ax)
gc = BT["giga_bsz_crossover"]
bsz = np.array([r["bsz"] for r in gc])
sp = np.array([r["speedup"] for r in gc])
ax.semilogx(bsz, sp, "o-", color=TEAL, lw=2.2, ms=6.8, base=2, label="Constant N=4M (1 B/vec, D=64)")
ax.axhline(1.0, color=VERM, ls="--", lw=1.2, label="Break-even (1.00×)")
# Overlay real KV NPZ layers at BSZ=64!
kv_sps = [l["speedup"] for l in KV["layers"]]
ax.scatter([64, 64, 64], kv_sps, s=68, marker="D", color=BRASS, edgecolor=IVORY, lw=0.9, zorder=5,
           label="Real KV NPZ (L0/L12/L23, avg 64 keys/blk)")
ax.fill_between([24, 340], 0, 11.2, color=VERM, alpha=0.06)
ax.fill_between([340, 22000], 0, 11.2, color=TEAL, alpha=0.06)
for r in gc:
    if r["bsz"] in (64, 256, 512, 4096, 16384):
        if r["bsz"] == 64:
            ax.text(r["bsz"], r["speedup"] + 1.05, f"{r['speedup']:.2f}×\n({r['exp_reduction_x']:.0f}× exp)",
                    ha="center", fontsize=6.9, color=IVORY, family=MONO)
        else:
            dy = 0.45 if r["bsz"] != 256 else 0.55
            ax.text(r["bsz"], r["speedup"] + dy, f"{r['speedup']:.2f}×\n({r['exp_reduction_x']:.0f}× exp)",
                    ha="center", fontsize=6.9, color=IVORY, family=MONO)
ax.text(85, 8.8, "OVERHEAD ZONE\n(BSZ < ~320 bins)", ha="center", fontsize=7.5, color=VERM, family=MONO, fontweight="bold")
ax.text(3200, 1.8, "HISTOGRAM WIN ZONE\n(BSZ >> 256 bins)", ha="center", fontsize=7.5, color=TEAL, family=MONO, fontweight="bold")
ax.set_xlim(24, 24000); ax.set_ylim(0, 11.3)
ax.set_xticks([32, 64, 128, 256, 512, 1024, 4096, 16384])
ax.set_xticklabels(["32", "64", "128", "256", "512", "1K", "4K", "16K"], fontsize=8.0)
ax.set_xlabel("Keys per bucket  (log₂ scale, 256-bin histogram)", fontsize=9)
ax.set_ylabel("Wall-clock speedup vs naive exp()", fontsize=9)
ax.set_title("C.  GIGA-1B Exact Bucket-Size Crossover  (Why T=2K < 1×)", fontsize=10.2, color=IVORY, loc="left", pad=8, fontweight="bold")
ax.legend(fontsize=7.3, facecolor=PANEL_HI, edgecolor=BORDER, loc="upper left", bbox_to_anchor=(0.0, 0.78))

# --- Panel D: DISK_SVD vs SEP_BALL Rank-Scaling Law ---
ax = fig.add_subplot(gs[1, 1])
style_ax(ax, grid_axis="y")
dl = BT["disk_svd_rank_law"]
ranks = [f"r = {r['rank']}" for r in dl]
x = np.arange(len(dl))
w = 0.27
ax.bar(x - w, [r["sep_blk"] for r in dl], w, color=VERM, alpha=0.92, label="SEP_BALL blocks opened")
ax.bar(x,     [r["svd_blk"] for r in dl], w, color=TEAL, alpha=0.95, label="DISK_SVD blocks opened")
ax2 = ax.twinx()
ax2.plot(x, [r["blk_advantage_x"] for r in dl], "D--", color=BRASS, lw=1.9, ms=6.2, label="Pruning ratio (SEP/SVD)")
ax2.set_ylabel("Pruning advantage  (SEP ÷ SVD)", fontsize=8.8, color=BRASS)
ax2.tick_params(axis="y", colors=BRASS, labelsize=8.0)
ax2.spines["top"].set_visible(False); ax2.spines["left"].set_visible(False); ax2.spines["right"].set_color(BRASS)
ax2.set_ylim(0.5, 5.8)
for i, r in enumerate(dl):
    ax.text(x[i] - w, r["sep_blk"] + 38, f"{r['sep_blk']}", ha="center", fontsize=6.9, color=VERM, family=MONO)
    ax.text(x[i], r["svd_blk"] + 38, f"{r['svd_blk']}", ha="center", fontsize=6.9, color=TEAL, family=MONO, fontweight="bold")
    if r["blk_advantage_x"] > 1.2:
        ax2.text(x[i], r["blk_advantage_x"] + 0.34, f"{r['blk_advantage_x']:.2f}×", ha="center", fontsize=7.6, color=BRASS, family=MONO, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor=PANEL, edgecolor="none", alpha=0.88))
ax.set_xticks(x); ax.set_xticklabels(ranks, fontsize=8.6, color=IVORY)
ax.set_ylim(0, 2050)
ax.set_ylabel("Total blocks opened across Dinkelbach iters", fontsize=8.8)
ax.set_title("D.  DISK_SVD (σ_max) vs SEP_BALL Across Covariance Rank", fontsize=10.2, color=IVORY, loc="left", pad=8, fontweight="bold")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.3, facecolor=PANEL_HI, edgecolor=BORDER, loc="upper left")

fig.text(0.032, 0.018, "Exactness: 100% of SE(3) MITM and DISK_SVD points verified exact == brute force. Notice r=8 hits 4.61× fewer blocks (3.35 ms vs BF 16.19 ms = 4.83×).", fontsize=7.6, color=MUTED, family=MONO)
fig.text(0.968, 0.018, "xeno-algebraic-jewels  ·  results/breakthroughs.json", fontsize=7.6, color=STEEL, family=MONO, ha="right")

out = ASSETS / "fig7_breakthrough_laws.png"
fig.savefig(out, dpi=200)
shutil.copy2(out, DOCS_ASSETS / out.name)
plt.close(fig)
print("Generated", out, "and mirrored to", DOCS_ASSETS)
