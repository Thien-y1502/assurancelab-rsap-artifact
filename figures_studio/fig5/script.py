#!/usr/bin/env python3
"""Generate Figure 5 (28_J51): Nine-Cell Budget and Probability-Shift Sensitivity."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig5.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
budgets = [40, 80, 120]
shifts = [-0.02, 0.0, 0.02]
mat = np.zeros((len(budgets), len(shifts)))
for r in rows:
    bi = budgets.index(int(r["budget"]))
    si = shifts.index(float(r["loss_shift"]))
    mat[bi, si] = float(r["safe_fav_pct"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.10}, constrained_layout=True)

im = ax1.imshow(mat, cmap="Blues", vmin=98.2, vmax=100.1, aspect="auto")
for bi in range(len(budgets)):
    for si in range(len(shifts)):
        val = mat[bi, si]
        tcol = "white" if val > 99.3 else "#111827"
        ax1.text(si, bi, f"{val:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color=tcol)
ax1.set_xticks(range(len(shifts)))
ax1.set_xticklabels([r"$-0.02$", r"$0$", r"$+0.02$"])
ax1.set_yticks(range(len(budgets)))
ax1.set_yticklabels([str(b) for b in budgets])
ax1.set_xlabel(r"Bernoulli loss-probability shift $\delta$")
ax1.set_ylabel("Episode budget $B$")
ax1.set_title("(a) Safe favorable completion (%)")
cbar = fig.colorbar(im, ax=ax1, fraction=0.055, pad=0.04)
cbar.set_label("Safe favorable (%)", fontsize=9.0)

from matplotlib.lines import Line2D

# Panel (b): Unsafe false-favorable empirical rate vs 95% Wilson upper limit & 5% bound
ax2.errorbar([0, 1, 2], [0.0, 0.0, 0.0], yerr=[[0, 0, 0], [0.3827, 0.3827, 0.3827]], fmt="o", markersize=6.0, color=OI["blue"], ecolor=OI["blue"], elinewidth=1.8, capsize=5.0, capthick=1.5, label="Observed 0/1,000 (95% Wilson cap: 0.383%)", zorder=4)
ax2.axhline(0.3827, color=OI["blue"], linestyle=":", linewidth=1.1, alpha=0.7, zorder=2)
ax2.axhline(5.0, color=OI["orange"], linestyle="--", linewidth=1.4, label=r"Nominal bound $\alpha_P = 5.0\%$", zorder=3)
for xi in (0, 1, 2):
    ax2.text(xi, 0.52, "0/1,000\n[0, 0.383%]", ha="center", va="bottom", fontsize=8.5, color=OI["blue"])
ax2.text(1.0, 2.75, "All 9 grid cells lie 13\u00d7 below\nthe 5.0% nominal bound", ha="center", va="center", fontsize=8.6, color="#334155",
         bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", lw=0.8))
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels([r"$B=40$", r"$B=80$", r"$B=120$"])
ax2.set_xlim(-0.55, 2.55)
ax2.set_ylim(-0.25, 5.7)
ax2.set_xlabel("Episode budget stratum (3 shifts each)")
ax2.set_ylabel("Unsafe erroneous favorable (%)")
ax2.set_title("(b) Unsafe false-favorable bound")
qk.style_axes(ax2)
ax2.grid(axis="x", visible=False)
qk.place_panel_top_legend(ax2, ncol=1, title_above=True, fontsize=8.5)

qk.export_figure(
    fig, OUT, "fig5", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for nine-cell sensitivity and unsafe false-favorable Wilson limits.",
)
print("Generated V2 fig5")
