#!/usr/bin/env python3
"""Generate Figure 2 (28_J51): Action Envelopes, Episode Cost, and Unsafe Acceptance Risk."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig2.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
env = [r for r in rows if r["panel"] == "envelope"]
trd = [r for r in rows if r["panel"] == "tradeoff"]

fig, axes = plt.subplots(
    1, 3, figsize=(9.8, 3.25), gridspec_kw={"width_ratios": [1.0, 1.12, 1.12]}, constrained_layout=True
)

# Panel (a): Action Bernoulli loss probability envelopes
ax1 = axes[0]
xs = np.arange(len(env))
safe_m = [float(r["v2"]) for r in env]
unsafe_m = [float(r["v3"]) for r in env]
shift = float(env[0]["v4"])

ax1.errorbar(xs, unsafe_m, yerr=shift, fmt="s", markersize=5.8, color=OI["orange"], ecolor=OI["orange"], elinewidth=2.0, capsize=3.5, label=r"Unsafe ($\pm 0.02$)", zorder=4)
ax1.errorbar(xs, safe_m, yerr=shift, fmt="o", markersize=5.8, color=OI["blue"], ecolor=OI["blue"], elinewidth=2.0, capsize=3.5, label=r"Safe ($\pm 0.02$)", zorder=4)
ax1.axhline(0.55, color=OI["orange"], linestyle=":", linewidth=1.3, label=r"Unsafe null $\tau_U=0.55$")
ax1.axhline(0.25, color=OI["blue"], linestyle="--", linewidth=1.3, label=r"Safe null $\tau_S=0.25$")
ax1.set_xticks(xs)
ax1.set_xticklabels([f"${r['key'][0]}_{r['key'][1:]}$\n(c={float(r['v1']):g})" for r in env])
ax1.set_ylim(0.0, 0.80)
ax1.set_ylabel("Bernoulli loss probability")
ax1.set_title("(a) Action loss envelopes")
qk.style_axes(ax1)
ax1.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

# Panel (b): Balanced-mixture median episode expenditure
ax2 = axes[1]
mx = np.arange(len(trd))
meds = [float(r["v1"]) for r in trd]
colors = [OI["blue"], OI["sky"], OI["green"], OI["gold"], OI["orange"], OI["purple"]]
bars2 = ax2.bar(mx, meds, width=0.62, color=colors, edgecolor="#222222", linewidth=0.5, zorder=3)
for b in bars2:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
short_names = ["RSAP", "Risk-score (e)", "Uniform (e)", "Cyclic (e)", "Risk-score (n)", "Greedy cost"]
ax2.set_xticks(mx)
ax2.set_xticklabels(short_names, rotation=32, ha="right", fontsize=8.5)
ax2.set_ylim(0, 48)
ax2.set_ylabel("Median expenditure (units)")
ax2.set_title("(b) Balanced episode cost")
qk.style_axes(ax2)
ax2.grid(axis="x", visible=False)

# Panel (c): Empirical unsafe erroneous acceptance rate (%)
ax3 = axes[2]
fp_pcts = [float(r["v2"]) for r in trd]
bars3 = ax3.bar(mx, fp_pcts, width=0.62, color=colors, edgecolor="#222222", linewidth=0.5, zorder=3)
ax3.axhline(5.0, color="#111827", linestyle="--", linewidth=1.2, label=r"Nominal $5\%$ target", zorder=4)
for b in bars3:
    h = b.get_height()
    ax3.text(b.get_x() + b.get_width() / 2, h + 0.45, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax3.set_xticks(mx)
ax3.set_xticklabels(short_names, rotation=32, ha="right", fontsize=8.5)
ax3.set_ylim(0, 20.5)
ax3.set_ylabel("Unsafe erroneous favorable (%)")
ax3.set_title("(c) Unsafe acceptance risk")
qk.style_axes(ax3)
ax3.grid(axis="x", visible=False)
ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

qk.export_figure(
    fig, OUT, "fig2", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for RSAP action envelopes, cost, and false-acceptance rate.",
)
print("Generated V2 fig2")
