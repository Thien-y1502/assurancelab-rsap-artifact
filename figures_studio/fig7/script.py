from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import apply_style, style_axes, export_figure, ortho_callout, OI

apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=8.8, legend_font=8.6)

abl_csv = PAPER_DIR / "experiments" / "results" / "rsap_component_ablations.csv"
swp_csv = PAPER_DIR / "experiments" / "results" / "rsap_null_boundary_sweep.csv"

with abl_csv.open("r", encoding="utf-8", newline="") as fh:
    abl_rows = list(csv.DictReader(fh))
with swp_csv.open("r", encoding="utf-8", newline="") as fh:
    swp_rows = list(csv.DictReader(fh))

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.45, 3.30), gridspec_kw={"width_ratios": [1.05, 1.15]})
fig.subplots_adjust(left=0.085, right=0.985, top=0.79, bottom=0.22, wspace=0.28)

# Panel (a): Component ablations safe vs unsafe median cost
keep = ["RSAP", "ablation_no_optimism", "ablation_no_smoothing", "ablation_no_cost_norm", "uniform_eprocess"]
lbls = ["RSAP\n(full)", "No opt.\nbound", "No Beta\nsmooth", "No cost\nnorm.", "Uniform\ne-proc."]
abl_map = {r["policy"]: r for r in abl_rows}
safe_c = [float(abl_map[k]["safe_median_cost"]) for k in keep]
uns_c = [float(abl_map[k]["unsafe_median_cost"]) for k in keep]

x = np.arange(len(keep))
w = 0.35
ax0.bar(x - w / 2, safe_c, width=w, color=OI["green"], edgecolor="#2C3E50", linewidth=0.75, zorder=3)
ax0.bar(x + w / 2, uns_c, width=w, color=OI["blue"], edgecolor="#2C3E50", linewidth=0.75, zorder=3)

ax0.text(0 - w / 2, safe_c[0] + 1.0, f"{safe_c[0]:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
ax0.text(3 + w / 2, uns_c[3] + 1.0, f"{uns_c[3]:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
ax0.text(4 - w / 2, safe_c[4] + 1.0, f"{safe_c[4]:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

ax0.set_xticks(x)
ax0.set_xticklabels(lbls, fontsize=8.6)
ax0.set_ylim(0, 62)
ax0.set_ylabel("5-Seed Median Expenditure (Units)", fontsize=9.0)
ax0.set_title("(a) Component Ablations (Safe vs. Unsafe)", fontsize=9.5, fontweight="bold", pad=7)
style_axes(ax0, grid="major")
ax0.xaxis.grid(False)

ortho_callout(
    ax0,
    "Cost norm. lowers safe\nexpenditure (15.4 vs. 34.5)",
    xy=(0 - w / 2, 22.8),
    xytext=(2.15, 52.5),
    color=OI["green"],
    mode="hv",
    fontsize=8.6,
    ha="center",
)

# Panel (b): Null-boundary sweep delta in [-0.15, +0.20]
rsap_swp = [r for r in swp_rows if r["policy"] == "RSAP"]
unif_swp = [r for r in swp_rows if r["policy"] == "uniform_eprocess"]
deltas = np.array([float(r["delta"]) for r in rsap_swp])
rsap_ff = np.array([float(r["unsafe_false_fav_pct"]) for r in rsap_swp])
rsap_ci = np.array([float(r["unsafe_ff_tci95_half"]) for r in rsap_swp])
unif_ff = np.array([float(r["unsafe_false_fav_pct"]) for r in unif_swp])

ax1.axvspan(-0.02, 0.02, color="#E8F4F8", alpha=0.85, zorder=1)
ax1.axhline(5.0, color=OI["vermilion"], linestyle="--", linewidth=1.3, zorder=2)
ax1.errorbar(deltas, rsap_ff, yerr=rsap_ci, fmt="o-", color=OI["blue"], linewidth=1.8, markersize=5.0, capsize=3.0, zorder=4)
ax1.plot(deltas, unif_ff, "s--", color=OI["orange"], linewidth=1.6, markersize=4.6, zorder=3)

ax1.set_xlim(-0.165, 0.215)
ax1.set_ylim(-0.6, 8.2)
ax1.set_xlabel(r"Loss-probability shift $\delta$", fontsize=9.0)
ax1.set_ylabel("Unsafe False Favorable (%)", fontsize=9.0)
ax1.set_title(r"(b) Null-Violation Boundary ($\alpha = 5\%$)", fontsize=9.5, fontweight="bold", pad=7)
style_axes(ax1, grid="major")

ortho_callout(
    ax1,
    r"Valid band $[-0.02, 0.02]$" + "\n" + r"($\delta=-0.15 \rightarrow 5.86\% > 5\%$)",
    xy=(-0.15, 5.86),
    xytext=(0.065, 6.45),
    color=OI["vermilion"],
    mode="hv",
    fontsize=8.6,
    ha="center",
)

handles = [
    Patch(facecolor=OI["green"], edgecolor="#2C3E50", linewidth=0.75, label="Safe median cost"),
    Patch(facecolor=OI["blue"], edgecolor="#2C3E50", linewidth=0.75, label="Unsafe cost / RSAP"),
    Patch(facecolor=OI["orange"], edgecolor="#2C3E50", linewidth=0.75, label="Uniform e-process"),
    Patch(facecolor="#E8F4F8", edgecolor="#8AA4B5", linewidth=0.6, label=r"Valid shift grid $[-0.02, +0.02]$"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.975), ncol=4, frameon=False, fontsize=8.6, columnspacing=0.9)

out_dir = Path(__file__).resolve().parent
overleaf_pdf = PAPER_DIR / "overleaf_package" / "fig7.pdf"
export_figure(
    fig,
    out_dir=out_dir,
    stem="fig7",
    overleaf_pdf=overleaf_pdf,
    source_csvs=[abl_csv, swp_csv],
    preset="ieee_journal",
    dpi=600,
    notes="RSAP component ablations and wider null-violation boundary stress sweep across 5 seeds.",
)
plt.close(fig)
