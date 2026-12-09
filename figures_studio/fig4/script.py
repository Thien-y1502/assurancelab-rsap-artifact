#!/usr/bin/env python3
"""Generate Figure 4 (28_J51): Seed-Block Medians and Action Allocation Counts."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig4.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
seeds = [r for r in rows if r["panel"] == "seed"]
alloc = [r for r in rows if r["panel"] == "alloc"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.55, 3.20), constrained_layout=True)

# Panel (a): Per-seed median expenditure
sx = np.arange(len(seeds))
rsap_m = [float(r["v1"]) for r in seeds]
unif_m = [float(r["v2"]) for r in seeds]
ax1.plot(sx, unif_m, "o-", color=OI["blue"], linewidth=1.7, markersize=6.0, label="Uniform e-process", zorder=4)
ax1.plot(sx, rsap_m, "s--", color=OI["orange"], linewidth=1.7, markersize=5.8, label="RSAP / risk-score", zorder=4)
qk.add_clean_lateral_callout(
    ax1,
    xy=(2.0, 27.2),
    xytext=(2.0, 32.3),
    text=r"Paired diff: $-9.8$" + "\n" + r"$[-10.04, -9.56]$",
    color=OI["orange"],
    side="left",
    ha="center",
    shrinkB=5.0,
    fontsize=8.5,
)
ax1.set_xticks(sx)
ax1.set_xticklabels([r["key"] for r in seeds])
ax1.set_ylim(23.5, 41.0)
ax1.set_xlabel("Simulation seed block (2,000 ep./seed)")
ax1.set_ylabel("Per-seed median cost (units)")
ax1.set_title("(a) Per-seed cost stability")
qk.style_axes(ax1)
qk.place_panel_top_legend(ax1, ncol=2, title_above=True, fontsize=8.5)

# Panel (b): Recorded RSAP action allocation by latent state (in thousands)
ax = np.arange(len(alloc))
w = 0.36
safe_k = [float(r["v1"]) / 1000.0 for r in alloc]
unsafe_k = [float(r["v2"]) / 1000.0 for r in alloc]
b1 = ax2.bar(ax - w / 2, safe_k, width=w, color=OI["green"], edgecolor="#222222", linewidth=0.5, label="Safe (total 81.2k)", zorder=3)
b2 = ax2.bar(ax + w / 2, unsafe_k, width=w, color=OI["purple"], edgecolor="#222222", linewidth=0.5, hatch="//", label="Unsafe (total 94.7k)", zorder=3)
for idx_b, (vs, vu) in enumerate(zip(safe_k, unsafe_k)):
    if idx_b == 0:
        ax2.text(idx_b - w / 2, vs + 1.5, "88.0%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OI["green"])
    elif vs >= 0.5:
        ax2.text(idx_b - w / 2, vs + 1.5, f"{vs:.1f}k", ha="center", va="bottom", fontsize=8.5, color=OI["green"])
    ax2.text(idx_b + w / 2, vu + 1.5, f"{vu:.1f}k", ha="center", va="bottom", fontsize=8.5, color=OI["purple"])
ax2.set_xticks(ax)
ax2.set_xticklabels([f"${r['key'][0]}_{r['key'][1:]}$" for r in alloc])
ax2.set_ylim(0, 86)
ax2.set_xlabel("Selected evidence action")
ax2.set_ylabel("Accepted observations (thousands)")
ax2.set_title("(b) RSAP action allocation")
qk.style_axes(ax2)
ax2.grid(axis="x", visible=False)
qk.place_panel_top_legend(ax2, ncol=2, title_above=True, fontsize=8.5)

qk.export_figure(
    fig, OUT, "fig4", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for per-seed cost medians and RSAP action allocation.",
)
print("Generated V2 fig4")
