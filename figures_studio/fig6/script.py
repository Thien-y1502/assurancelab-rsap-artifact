#!/usr/bin/env python3
"""Generate Figure 6 (28_J51): Seed 701 Episode 0 Evidence-Wealth Trajectories."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig6.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.15), sharey=True, constrained_layout=True)

for idx, (st, title) in enumerate([
    ("safe", "(a) Representative safe episode"),
    ("unsafe", "(b) Representative unsafe episode"),
]):
    ax = axes[idx]
    for pol, pname, col_fav, col_unfav, mk in [
        ("rsap", "RSAP", OI["blue"], OI["orange"], "s"),
        ("uniform_eprocess", "Uniform", OI["green"], OI["purple"], "o"),
    ]:
        pts = sorted(
            [(int(r["step"]), float(r["w_fav"]), float(r["w_unfav"])) for r in rows if r["policy"] == pol and r["state"] == st],
            key=lambda x: x[0],
        )
        xs = [p[0] for p in pts]
        wf = [p[1] for p in pts]
        wu = [p[2] for p in pts]
        ax.plot(xs, wf, color=col_fav, linestyle="-", marker=mk, markevery=3, markersize=4.5, linewidth=1.55, label=f"{pname} favorable wealth" if idx == 0 else None, zorder=4)
        ax.plot(xs, wu, color=col_unfav, linestyle="--", linewidth=1.55, label=f"{pname} unfavorable wealth" if idx == 0 else None, zorder=3)
    ax.axhline(20.0, color="#111827", linestyle=":", linewidth=1.3, label=r"Boundary $1/\alpha = 20$" if idx == 0 else None, zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(0.10, 40.0)
    ax.set_xlabel("Evidence observations")
    ax.set_ylabel("Certificate wealth (log scale)" if idx == 0 else "")
    ax.set_title(title)
    qk.style_axes(ax)

handles, labels = axes[0].get_legend_handles_labels()
qk.place_top_legend(
    fig, handles=handles, labels=labels, ncol=3, y=1.01, frameon=False,
    columnspacing=1.0, handletextpad=0.4, fontsize=8.5,
)

qk.export_figure(
    fig, OUT, "fig6", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for seed 701 episode 0 wealth trajectories.",
)
print("Generated V2 fig6")
