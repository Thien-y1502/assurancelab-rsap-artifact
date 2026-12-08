#!/usr/bin/env python3
"""Generate Figure 3 (28_J51): Unsafe Decision Breakdown & Latent-State Cost CDFs."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig3.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
urows = [r for r in rows if r["panel"] == "unsafe_outcomes"]
cdfs = [r for r in rows if r["panel"] == "cdf"]

fig, axes = plt.subplots(
    1, 3, figsize=(9.8, 3.15), gridspec_kw={"width_ratios": [1.05, 1.0, 1.0]}, constrained_layout=True
)

# Panel (a): Unsafe terminal outcome breakdown (ZERO PASS/FAIL/UNKNOWN!)
ax1 = axes[0]
y = np.arange(len(urows))[::-1]
unfav = np.array([float(r["x"]) for r in urows])
indet = np.array([float(r["y"]) for r in urows])
fav = np.array([float(r["z"]) for r in urows])

ax1.barh(y, unfav, height=0.58, color=OI["blue"], edgecolor="#222222", linewidth=0.5, label="Unfavorable (rejected)")
ax1.barh(y, indet, left=unfav, height=0.58, color=OI["orange"], edgecolor="#222222", linewidth=0.5, hatch="//", label="Indeterminate")
ax1.barh(y, fav, left=unfav + indet, height=0.58, color=OI["green"], edgecolor="#222222", linewidth=0.5, label="Erroneous favorable")

for idx, yi in enumerate(y):
    ax1.text(unfav[idx] / 2, yi, f"{unfav[idx]:.2f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
ax1.set_yticks(y)
ax1.set_yticklabels([r["policy"] for r in urows])
ax1.set_xlim(0, 102)
ax1.set_ylim(-0.6, 4.95)
ax1.set_xlabel("Unsafe episode share (%)")
ax1.set_title("(a) Unsafe outcomes (n=5,000)")
qk.style_axes(ax1)
ax1.grid(axis="y", visible=False)
ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

# Panel (b) & (c): Safe and Unsafe empirical cost CDFs
for pidx, (st, title, med_r, med_u) in enumerate([
    ("safe", "(b) Safe-state cost CDF", 15.0, 34.5),
    ("unsafe", "(c) Unsafe-state cost CDF", 42.0, 39.0),
]):
    ax = axes[pidx + 1]
    for pol, lbl, col, ls in [
        ("rsap", "RSAP", OI["blue"], "-"),
        ("uniform_eprocess", "Uniform", OI["orange"], "--"),
    ]:
        pts = [(float(r["x"]), float(r["y"])) for r in cdfs if r["policy"] == pol and r["state"] == st]
        ax.step([p[0] for p in pts], [p[1] for p in pts], where="post", color=col, linestyle=ls, linewidth=1.7, label=lbl, zorder=4)
    ax.axhline(0.5, color="#64748B", linestyle=":", linewidth=1.0, zorder=1)
    if pidx == 0:
        ax.text(46, 0.56, f"Medians:\n{med_r:.1f} vs. {med_u:.1f}", fontsize=8.5, color="#334155")
    else:
        ax.text(4, 0.62, f"Medians:\n{med_r:.1f} vs. {med_u:.1f}", fontsize=8.5, color="#334155")
    ax.set_xlim(0, 82)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Cumulative episode cost (units)")
    ax.set_ylabel("Empirical CDF" if pidx == 0 else "")
    ax.set_title(title)
    qk.style_axes(ax)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

qk.export_figure(
    fig, OUT, "fig3", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for unsafe terminal outcomes and latent-state cost CDFs.",
)
print("Generated V2 fig3")
