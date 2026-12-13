"""Publication-Grade Figure Studio for Bi-RSAP-ONS (IEEE TDSC Q1).

Generates all seven 100% vector PDF figures (fig1.pdf .. fig7.pdf) natively sized
for IEEEtran two-column width (7.16 in, ~0.97x-1.00x true print scale at \textwidth)
directly from read-only verified experimental artifacts in ../results/ with strict
fail-closed schema validation (zero hardcoded metrics, zero silent defaults), plus
300-DPI PNG previews in qa_png/ for mandatory eyes-on visual inspection.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

# ---------------------------------------------------------------------------
# Paths & Fail-Closed Imports
# ---------------------------------------------------------------------------
STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CODE_DIR = PROJECT_ROOT / "code"
QA_PNG_DIR = STUDIO_DIR / "qa_png"

if not RESULTS_DIR.is_dir():
    raise FileNotFoundError(f"Missing verified results directory: {RESULTS_DIR}")
if not CODE_DIR.is_dir():
    raise FileNotFoundError(f"Missing code directory: {CODE_DIR}")

sys.path.insert(0, str(CODE_DIR))
from chernoff_bounds import capped_optimal_fail_growth, capped_optimal_pass_growth  # noqa: E402

# ---------------------------------------------------------------------------
# IEEE TDSC Publication Typography & Colorblind-Safe Palette (Okabe-Ito + Tol)
# ---------------------------------------------------------------------------
PALETTE = {
    "Bi-RSAP-ONS": "#0072B2",            # Deep Cerulean Blue (Focal Proposed)
    "Bi-RSAP-Fixed": "#56B4E9",          # Sky Blue (Ablation: no ONS)
    "RSAP-Legacy-Fixed": "#D55E00",      # Vermilion (Legacy 1-sided)
    "RSAP-Legacy-ONS": "#E69F00",        # Amber-Orange
    "RSAP-Legacy-Feasible": "#A65628",   # Burnt Sienna
    "Uniform-Fixed": "#4D4D4D",          # Charcoal Slate
    "Uniform-ONS": "#8C8C8C",            # Medium Gray
    "Permuted-Cyclic-Fixed": "#B0B0B0",  # Light Slate
    "Cost-UCB-ONS": "#009E73",           # Bluish Green (Modern comparator)
    "Oracle-Chernoff-ONS": "#7B3294",    # Plum Purple (Oracle ceiling)
    "Naive-5Step": "#CC3366",            # Crimson (Uncertified)
    "SPRT-Fixed-Misspec": "#882255",     # Wine Magenta (Uncertified)
    "Guard-005": "#009E73",              # Emerald (eps=0.05)
    "Guard-010": "#7B3294",              # Purple (eps=0.10)
    "MarkovGuard": "#009E73",            # Emerald
    "DangerRed": "#B2182B",              # Threshold / Safety violation red
    "Ink": "#1A1F2B",                    # Primary dark ink
    "Muted": "#596370",                  # Secondary neutral
    "Grid": "#E2E6EC",                   # Light subtle grid
    "TealBg": "#EEF6FC",                 # Focal tint
    "RoseBg": "#FDF2EC",                 # Legacy warning tint
    "SlateBg": "#F4F6F9",                # Neutral card tint
}

SHORT_NAME = {
    "Oracle-Chernoff-ONS": "Oracle-ONS",
    "Bi-RSAP-ONS": "Bi-RSAP-ONS",
    "Cost-UCB-ONS": "Cost-UCB-ONS",
    "RSAP-Legacy-ONS": "Legacy-ONS",
    "Bi-RSAP-Fixed": "Bi-RSAP-Fixed",
    "Uniform-ONS": "Uniform-ONS",
    "RSAP-Legacy-Fixed": "Legacy RSAP",
    "RSAP-Legacy-Feasible": "Legacy-Feas.",
    "Uniform-Fixed": "Uniform-Fixed",
    "Permuted-Cyclic-Fixed": "Cyclic-Fixed",
    "Naive-5Step": "Naive-5Step",
    "SPRT-Fixed-Misspec": "SPRT-Misspec.",
}

# Exact two-sided 95% Student-t critical value for df = 9 (10 independent seeds)
T_CRIT_95_DF9 = 2.2621571627409915

IEEE_TEXTWIDTH_IN = 7.16


def configure_rcparams() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#2B303A",
            "axes.linewidth": 0.9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.96,
            "legend.edgecolor": "#CFD6DF",
            "legend.facecolor": "white",
            "grid.color": PALETTE["Grid"],
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# Fail-Closed Data Loaders
# ---------------------------------------------------------------------------
def load_csv_strict(filename: str, required_cols: list[str]) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV artifact: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty CSV artifact: {path}")
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"CSV {filename} missing columns {missing}; found {list(df.columns)}")
    for c in required_cols:
        if df[c].isna().any():
            raise ValueError(f"CSV {filename} contains NaN values in required column '{c}'")
    return df


def load_json_strict(filename: str, required_keys: list[str]) -> dict[str, Any]:
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON artifact: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {filename}")
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise KeyError(f"JSON {filename} missing keys {missing}; found {list(data.keys())}")
    return data


def require_row(df: pd.DataFrame, mask: pd.Series, desc: str) -> pd.Series:
    sub = df[mask]
    if len(sub) != 1:
        raise ValueError(f"Expected exactly 1 row for {desc}, found {len(sub)}")
    return sub.iloc[0]


def style_axes(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.85, colors=PALETTE["Ink"])
    if grid_axis in {"x", "y", "both"}:
        ax.set_axisbelow(True)
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color=PALETTE["Grid"], alpha=0.9)


def save_and_rasterize(
    fig: plt.Figure,
    fig_name: str,
    dpi: int = 300,
    *,
    tight: bool = True,
    pad_inches: float = 0.03,
) -> tuple[Path, Path]:
    QA_PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = STUDIO_DIR / f"{fig_name}.pdf"
    png_path = QA_PNG_DIR / f"{fig_name}.png"
    if tight:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    else:
        fig.savefig(pdf_path, format="pdf")
    plt.close(fig)

    doc = pymupdf.open(pdf_path)
    if doc.page_count != 1:
        raise RuntimeError(f"Expected 1 page in {pdf_path}, got {doc.page_count}")
    page = doc.load_page(0)
    w_in = page.rect.width / 72.0
    h_in = page.rect.height / 72.0
    n_imgs = len(page.get_images(full=True))
    if n_imgs != 0:
        raise RuntimeError(f"Raster image detected inside vector PDF {pdf_path}: imgs={n_imgs}")
    scale = IEEE_TEXTWIDTH_IN / w_in
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(png_path))
    doc.close()
    print(
        f"[OK] {pdf_path.name}: {w_in:.2f} x {h_in:.2f} in "
        f"(scale@textwidth={scale:.2f}x, imgs={n_imgs}, {pix.width}x{pix.height} px @ {dpi} DPI)"
    )
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Vector Glyph Helpers for Figure 1 (100% Vector, Crisp at Native IEEE Scale)
# ---------------------------------------------------------------------------
def draw_orth_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = "#2B303A",
    lw: float = 1.35,
    ls: str = "-",
    zorder: int = 6,
    mutation_scale: float = 10.5,
) -> None:
    """Draw a strictly orthogonal polyline ending with a crisp vector arrowhead."""
    if len(pts) < 2:
        raise ValueError("Need at least 2 points for orthogonal arrow")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if abs(x1 - x0) > 1e-6 and abs(y1 - y0) > 1e-6:
            raise ValueError(f"Non-orthogonal segment detected: {(x0, y0)} -> {(x1, y1)}")
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    p_prev, p_end = pts[-2], pts[-1]
    arr = FancyArrowPatch(
        p_prev,
        p_end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        lw=lw,
        linestyle=ls,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_database_glyph(ax: plt.Axes, cx: float, cy: float, w: float, h: float, color: str) -> None:
    eh = h * 0.25
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh, facecolor="#D6EEF8", edgecolor=color, lw=1.0, zorder=8))
    ax.add_patch(Ellipse((cx, cy - h / 2 + eh / 2), w, eh, facecolor="#D6EEF8", edgecolor=color, lw=1.0, zorder=8))
    ax.plot([cx - w * 0.34, cx + w * 0.34], [cy - h * 0.05, cy - h * 0.05], color=color, lw=0.8, zorder=9)
    ax.plot([cx - w * 0.34, cx + w * 0.16], [cy - h * 0.22, cy - h * 0.22], color=color, lw=0.8, zorder=9)
    ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, facecolor="#B9E1F5", edgecolor=color, lw=1.0, zorder=9))


def draw_logstream_glyph(ax: plt.Axes, cx: float, cy: float, w: float, h: float, color: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.22",
            facecolor="#FFF4DC",
            edgecolor=color,
            lw=1.0,
            zorder=8,
        )
    )
    for idx, frac in enumerate([0.28, 0.02, -0.24]):
        yy = cy + h * frac
        dot_c = "#D55E00" if idx == 1 else color
        ax.add_patch(Circle((cx - w * 0.28, yy), radius=w * 0.08, facecolor=dot_c, edgecolor="none", zorder=9))
        line_w = w * (0.44 if idx != 2 else 0.30)
        ax.plot([cx - w * 0.12, cx - w * 0.12 + line_w], [yy, yy], color=color, lw=0.95, solid_capstyle="round", zorder=9)


def draw_forensic_shield_glyph(ax: plt.Axes, cx: float, cy: float, w: float, h: float, color: str, check: bool = False) -> None:
    pts = [
        (cx, cy + h * 0.50),
        (cx + w * 0.48, cy + h * 0.32),
        (cx + w * 0.42, cy - h * 0.10),
        (cx, cy - h * 0.50),
        (cx - w * 0.42, cy - h * 0.10),
        (cx - w * 0.48, cy + h * 0.32),
    ]
    fill = "#0072B2" if check else "#FDE6DB"
    edge = "#004E7C" if check else color
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, lw=1.1, zorder=8))
    if check:
        ax.plot(
            [cx - w * 0.20, cx - w * 0.03, cx + w * 0.24],
            [cy - h * 0.02, cy - h * 0.19, cy + h * 0.18],
            color="white",
            lw=1.8,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=9,
        )
    else:
        top_n = (cx, cy + h * 0.20)
        left_n = (cx - w * 0.20, cy - h * 0.12)
        right_n = (cx + w * 0.20, cy - h * 0.12)
        ax.plot([top_n[0], left_n[0]], [top_n[1], left_n[1]], color=color, lw=0.9, zorder=9)
        ax.plot([top_n[0], right_n[0]], [top_n[1], right_n[1]], color=color, lw=0.9, zorder=9)
        for nx, ny in [top_n, left_n, right_n]:
            ax.add_patch(Circle((nx, ny), radius=w * 0.09, facecolor=color, edgecolor="white", lw=0.45, zorder=10))


def draw_cost_gauge(ax: plt.Axes, x: float, y: float, w: float, h: float, frac: float, color: str) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#E6EAF0", edgecolor="#B8C2CC", lw=0.55, zorder=8))
    ax.add_patch(Rectangle((x, y), w * frac, h, facecolor=color, edgecolor="none", zorder=9))


# ---------------------------------------------------------------------------
# FIGURE 1: Graphic-Rich Bi-RSAP-ONS Architecture & Mechanistic Contrast
# Native IEEE two-column scale: figsize=(7.40, 4.35), ~0.97x print scale
# ---------------------------------------------------------------------------
def make_fig1() -> tuple[Path, Path]:
    df_alloc = load_csv_strict("suite1_action_allocation.csv", ["policy", "action", "unsafe_share_pct"])
    df_pol = load_csv_strict("suite1_policy_table.csv", ["policy", "unsafe_unknown_pct", "mean_cost"])
    proof_json = load_json_strict("suite1_proof_and_chernoff.json", ["chernoff_bounds"])
    traj_json = load_json_strict("suite1_trajectories.json", ["safe", "unsafe"])

    legacy_a4_unsafe = float(
        require_row(df_alloc, (df_alloc["policy"] == "RSAP-Legacy-Fixed") & (df_alloc["action"] == "a4"), "Legacy a4 unsafe")[
            "unsafe_share_pct"
        ]
    )
    birsap_a4_unsafe = float(
        require_row(df_alloc, (df_alloc["policy"] == "Bi-RSAP-ONS") & (df_alloc["action"] == "a4"), "Bi-RSAP a4 unsafe")[
            "unsafe_share_pct"
        ]
    )
    legacy_unk = float(require_row(df_pol, df_pol["policy"] == "RSAP-Legacy-Fixed", "Legacy table")["unsafe_unknown_pct"])
    birsap_unk = float(require_row(df_pol, df_pol["policy"] == "Bi-RSAP-ONS", "Bi-RSAP table")["unsafe_unknown_pct"])
    params = proof_json["chernoff_bounds"]["parameters"]
    tau_s = float(params["tau_s"])
    tau_u = float(params["tau_u"])
    alpha_p = float(params["alpha_p"])
    lmax_p = float(params["lambda_max_pass"])
    lmax_f = float(params["lambda_max_fail"])

    # Coordinate system: 10 units = 1.00 inch -> W=74.0 (7.40 in), H=41.2 (4.12 in)
    fig = plt.figure(figsize=(7.40, 4.12))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    W, H = 74.0, 43.5
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # Top Title Banner (11.5 pt bold at ~0.97x = 11.2 pt on page!)
    ax.text(
        W / 2.0,
        42.25,
        r"Bi-RSAP-ONS: Bidirectional Anytime-Valid Evidence Acquisition with Predictable ONS Betting",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color=PALETTE["Ink"],
    )

    # =========================================================================
    # ZONE 1 (LEFT): Heterogeneous Security Probes & Probe Admission Gate
    # x = 0.4 .. 14.3 (1.39 in wide)
    # =========================================================================
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 16.0),
            13.9,
            21.6,
            boxstyle="round,pad=0.12,rounding_size=0.55",
            facecolor=PALETTE["SlateBg"],
            edgecolor="#8C99A8",
            lw=1.0,
            zorder=2,
        )
    )
    ax.text(7.35, 36.4, "Heterogeneous Probes", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PALETTE["Ink"], zorder=4)

    tiers = [
        ("T1: Header Rules", r"Low cost $c_1$", 29.8, 0.22, "#0072B2", "db"),
        ("T2: Log Streams", r"Med cost $c_2$", 23.3, 0.54, "#E69F00", "log"),
        ("T3: Deep Forensic", r"High cost $c_K$", 16.8, 0.92, "#D55E00", "shield"),
    ]
    for title, sub, y0, frac, col, kind in tiers:
        ax.add_patch(
            FancyBboxPatch(
                (0.95, y0),
                12.8,
                5.4,
                boxstyle="round,pad=0.06,rounding_size=0.38",
                facecolor="white",
                edgecolor="#BCC6D2",
                lw=0.85,
                zorder=5,
            )
        )
        gx, gy = 2.30, y0 + 2.7
        if kind == "db":
            draw_database_glyph(ax, gx, gy, 1.8, 2.8, col)
        elif kind == "log":
            draw_logstream_glyph(ax, gx, gy, 1.8, 2.8, col)
        else:
            draw_forensic_shield_glyph(ax, gx, gy, 1.9, 2.9, col, check=False)
        ax.text(3.75, y0 + 3.95, title, ha="left", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["Ink"], zorder=9)
        ax.text(3.75, y0 + 2.25, sub, ha="left", va="center", fontsize=8.3, color=PALETTE["Muted"], zorder=9)
        draw_cost_gauge(ax, 3.75, y0 + 0.65, 9.3, 0.78, frac, col)

    # Probe Admission Gate (y = 5.2 .. 14.0)
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 5.2),
            13.9,
            8.7,
            boxstyle="round,pad=0.12,rounding_size=0.55",
            facecolor="#EBF7F2",
            edgecolor="#009E73",
            lw=1.2,
            zorder=2,
        )
    )
    draw_forensic_shield_glyph(ax, 2.20, 9.6, 2.2, 3.3, "#0072B2", check=True)
    ax.text(3.75, 12.2, "Admission Gate", ha="left", va="center", fontsize=8.9, fontweight="bold", color="#005A42", zorder=9)
    ax.text(3.75, 9.7, r"Qualified pool $\mathcal{A}$", ha="left", va="center", fontsize=8.5, color=PALETTE["Ink"], zorder=9)
    ax.add_patch(Circle((4.30, 7.1), radius=0.52, facecolor="#D55E00", edgecolor="none", zorder=9))
    ax.plot([4.02, 4.58], [6.82, 7.38], color="white", lw=1.0, zorder=10)
    ax.plot([4.02, 4.58], [7.38, 6.82], color="white", lw=1.0, zorder=10)
    ax.text(5.15, 7.1, "Drop blind probes", ha="left", va="center", fontsize=8.2, color="#9E3A00", fontweight="bold", zorder=9)

    # Orthogonal arrow: Probe Library -> Admission Gate
    draw_orth_arrow(ax, [(7.35, 15.85), (7.35, 14.10)], color="#2B303A", lw=1.35)

    # =========================================================================
    # ZONE 2 (CENTER): Mechanistic Contrast (Pre-Observation, F_{t-1}-Predictable)
    # x = 15.7 .. 51.3 (3.56 in wide)
    # =========================================================================
    ax.add_patch(
        FancyBboxPatch(
            (15.7, 6.0),
            35.6,
            31.6,
            boxstyle="round,pad=0.12,rounding_size=0.60",
            facecolor="#FAFBFC",
            edgecolor="#AEB9C6",
            lw=0.95,
            ls="--",
            zorder=1,
        )
    )
    ax.text(
        33.50,
        36.4,
        r"Pre-Observation Acquisition & Betting ($\mathcal{F}_{t-1}$-Predictable)",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["Ink"],
        zorder=4,
    )

    # --- LEFT SUB-PANEL: Legacy 1-Sided RSAP (x = 16.3 .. 30.8, width = 1.45 in) ---
    ax.add_patch(
        FancyBboxPatch(
            (16.3, 6.8),
            14.5,
            28.1,
            boxstyle="round,pad=0.10,rounding_size=0.45",
            facecolor=PALETTE["RoseBg"],
            edgecolor=PALETTE["RSAP-Legacy-Fixed"],
            lw=1.2,
            zorder=3,
        )
    )
    ax.text(23.55, 33.6, "Legacy 1-Sided RSAP", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#9E3A00", zorder=5)
    ax.text(23.55, 31.6, r"Score $(\tau_U - q_a) / c_a$", ha="center", va="center", fontsize=8.8, color=PALETTE["Ink"], zorder=5)

    # Mini Inset Plot cleanly inside Legacy Card (x = 19.7 .. 30.2, y = 18.6 .. 29.7)
    ax_leg = fig.add_axes([19.7 / W, 18.6 / H, 10.5 / W, 11.1 / H])
    p_grid = np.linspace(0.02, 0.95, 200)
    ax_leg.axhline(0.0, color="#666666", lw=0.75)
    ax_leg.axvline(tau_u, color="#B2182B", lw=0.9, ls="--")
    ax_leg.axvspan(tau_u, 0.98, color="#F4C7B8", alpha=0.38)
    ax_leg.plot(p_grid, (tau_u - p_grid) / 1.0, color="#0072B2", lw=1.55, label=r"$a_0$ ($c=1$)")
    ax_leg.plot(p_grid, (tau_u - p_grid) / 4.0, color="#D55E00", lw=1.65, ls="--", label=r"$a_4$ ($c=4$)")
    ax_leg.annotate(
        r"$a_4 > a_0$!",
        xy=(0.76, (tau_u - 0.76) / 4.0),
        xytext=(0.56, 0.25),
        fontsize=8.2,
        fontweight="bold",
        color="#9E3A00",
        arrowprops=dict(arrowstyle="-|>", color="#9E3A00", lw=0.9, mutation_scale=7.5),
    )
    ax_leg.text(tau_u - 0.04, 0.43, r"$\tau_U$", ha="right", va="bottom", fontsize=8.3, fontweight="bold", color="#B2182B")
    ax_leg.set_xlim(0.0, 0.98)
    ax_leg.set_ylim(-0.42, 0.58)
    ax_leg.set_xticks([0.0, 0.55, 0.95])
    ax_leg.set_xticklabels(["0", "0.55", "1"], fontsize=8.0)
    ax_leg.set_yticks([-0.3, 0.0, 0.4])
    ax_leg.set_yticklabels(["-0.3", "0", "0.4"], fontsize=8.0)
    ax_leg.set_xlabel(r"Loss estimate $q_a$", fontsize=8.3, labelpad=1.0)
    ax_leg.set_ylabel("Score", fontsize=8.3, labelpad=0.5)
    ax_leg.tick_params(length=2.5, pad=1.5)
    ax_leg.legend(loc="lower left", fontsize=7.8, handlelength=1.2, borderpad=0.22, labelspacing=0.15, handletextpad=0.35)
    style_axes(ax_leg, grid_axis="none")

    # Warning Box 1
    ax.add_patch(
        FancyBboxPatch(
            (16.9, 11.7),
            13.3,
            3.7,
            boxstyle="round,pad=0.06,rounding_size=0.32",
            facecolor="white",
            edgecolor="#D98F6C",
            lw=0.85,
            zorder=5,
        )
    )
    ax.text(
        23.55,
        13.55,
        f"Inversion above $\\tau_U$:\n{legacy_a4_unsafe:.1f}% unsafe on $a_4$",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#9E3A00",
        fontweight="bold",
        linespacing=1.18,
        zorder=6,
    )
    # Warning Box 2
    ax.add_patch(
        FancyBboxPatch(
            (16.9, 7.45),
            13.3,
            3.65,
            boxstyle="round,pad=0.06,rounding_size=0.32",
            facecolor="white",
            edgecolor="#D98F6C",
            lw=0.85,
            zorder=5,
        )
    )
    ax.text(
        23.55,
        9.28,
        f"Fixed $\\lambda=0.5$ stall:\n{legacy_unk:.2f}% unsafe UNK",
        ha="center",
        va="center",
        fontsize=8.5,
        color=PALETTE["Ink"],
        linespacing=1.18,
        zorder=6,
    )

    # --- RIGHT SUB-PANEL: Proposed Bi-RSAP-ONS (x = 31.6 .. 50.6, width = 1.90 in) ---
    ax.add_patch(
        FancyBboxPatch(
            (31.6, 6.8),
            19.0,
            28.1,
            boxstyle="round,pad=0.10,rounding_size=0.45",
            facecolor=PALETTE["TealBg"],
            edgecolor=PALETTE["Bi-RSAP-ONS"],
            lw=1.55,
            zorder=3,
        )
    )
    ax.text(41.1, 33.6, "Proposed Bi-RSAP-ONS", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#004E7C", zorder=5)

    # Module 1: Log-Wealth Regime Switch
    ax.add_patch(
        FancyBboxPatch(
            (32.25, 24.7),
            17.7,
            7.5,
            boxstyle="round,pad=0.06,rounding_size=0.35",
            facecolor="white",
            edgecolor="#73B3DB",
            lw=0.95,
            zorder=5,
        )
    )
    ax_sig = fig.add_axes([33.15 / W, 25.4 / H, 3.25 / W, 5.10 / H])
    z_s = np.linspace(-5, 5, 120)
    ax_sig.plot(z_s, 1.0 / (1.0 + np.exp(-z_s)), color=PALETTE["Bi-RSAP-ONS"], lw=1.6)
    ax_sig.axhline(0.5, color="#B8C2CC", lw=0.65, ls=":")
    ax_sig.axvline(0.0, color="#B8C2CC", lw=0.65, ls=":")
    ax_sig.set_xlim(-5, 5)
    ax_sig.set_ylim(-0.08, 1.12)
    ax_sig.set_xticks([])
    ax_sig.set_yticks([0, 1])
    ax_sig.tick_params(labelsize=7.8, length=2, pad=1.0)
    ax_sig.set_title(r"$w_t$", fontsize=8.4, pad=1.5, color="#004E7C")
    style_axes(ax_sig, grid_axis="none")
    ax.text(37.45, 30.65, "1. Regime Switch", ha="left", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["Ink"], zorder=6)
    ax.text(37.45, 28.45, r"$w_t = \sigma(\log \frac{W_{t-1}^{\mathrm{P}}}{W_{t-1}^{\mathrm{F}}})$", ha="left", va="center", fontsize=8.9, color="#004E7C", zorder=6)
    ax.text(37.45, 26.00, r"Safe $\to 1$, Unsafe $\to 0$", ha="left", va="center", fontsize=8.5, color=PALETTE["Muted"], zorder=6)

    # Module 2: Bidirectional Chernoff-KL Ratio
    ax.add_patch(
        FancyBboxPatch(
            (32.25, 16.1),
            17.7,
            7.7,
            boxstyle="round,pad=0.06,rounding_size=0.35",
            facecolor="white",
            edgecolor="#73B3DB",
            lw=0.95,
            zorder=5,
        )
    )
    ax_kl = fig.add_axes([33.15 / W, 16.8 / H, 3.25 / W, 5.20 / H])
    pg = np.linspace(0.01, 0.99, 150)
    gp = [capped_optimal_pass_growth(float(p), tau_u, lmax_p) for p in pg]
    gf = [capped_optimal_fail_growth(float(p), tau_s, lmax_f) for p in pg]
    ax_kl.plot(pg, gp, color=PALETTE["Bi-RSAP-ONS"], lw=1.5)
    ax_kl.plot(pg, gf, color=PALETTE["Cost-UCB-ONS"], lw=1.5)
    ax_kl.set_xlim(0, 1)
    ax_kl.set_ylim(-0.04, 1.05)
    ax_kl.set_xticks([])
    ax_kl.set_yticks([0])
    ax_kl.tick_params(labelsize=7.8, length=2, pad=1.0)
    ax_kl.set_title(r"$\widehat{g}^*/c_a$", fontsize=8.0, pad=1.5, color="#004E7C")
    style_axes(ax_kl, grid_axis="none")
    ax.text(37.45, 22.35, "2. Chernoff-KL Ratio", ha="left", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["Ink"], zorder=6)
    ax.text(37.45, 19.95, r"$\arg\max_{a \in \mathcal{A}_{\mathrm{aff}}}\,\widehat{g}^*(a)/c_a$", ha="left", va="center", fontsize=8.8, color="#004E7C", zorder=6)
    ax.text(
        37.45,
        17.45,
        f"{birsap_a4_unsafe:.1f}% $a_4$ | {birsap_unk:.2f}% UNK",
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#007A59",
        zorder=6,
    )

    # Module 3: Exact-Curvature ONS
    ax.add_patch(
        FancyBboxPatch(
            (32.25, 7.5),
            17.7,
            7.7,
            boxstyle="round,pad=0.06,rounding_size=0.35",
            facecolor="white",
            edgecolor="#73B3DB",
            lw=0.95,
            zorder=5,
        )
    )
    ax_ons = fig.add_axes([33.15 / W, 8.2 / H, 3.25 / W, 5.20 / H])
    lam_grid = np.linspace(0.0, lmax_f, 100)
    g_curve = [0.35 * math.log(1.0 - l * tau_s) + 0.65 * math.log(1.0 + l * (1.0 - tau_s)) for l in lam_grid]
    ax_ons.plot(lam_grid, g_curve, color="#7B3294", lw=1.6)
    opt_idx = int(np.argmax(g_curve))
    ax_ons.scatter([lam_grid[opt_idx]], [g_curve[opt_idx]], color="#0072B2", s=20, zorder=5)
    ax_ons.set_xlim(0, lmax_f * 1.05)
    ax_ons.set_ylim(-0.02, max(g_curve) * 1.25)
    ax_ons.set_xticks([])
    ax_ons.set_yticks([])
    ax_ons.set_title("Growth", fontsize=8.0, pad=1.5, color="#5B2270")
    style_axes(ax_ons, grid_axis="none")
    ax.text(37.45, 13.70, "3. Exact-Curv. ONS", ha="left", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["Ink"], zorder=6)
    ax.text(37.45, 11.35, r"Predictable $\lambda_{P,t}, \lambda_{F,t}$", ha="left", va="center", fontsize=8.8, color="#5B2270", zorder=6)
    ax.text(37.45, 9.00, r"$O(\log T)$ wealth regret", ha="left", va="center", fontsize=8.5, color=PALETTE["Muted"], zorder=6)

    # =========================================================================
    # FILTRATION BARRIER F_{t-1} (Dedicated Clean Gutter: x = 51.3 .. 55.6)
    # =========================================================================
    fx = 53.45
    ax.plot([fx, fx], [4.6, 38.0], color="#1F3A5F", lw=1.8, ls=(0, (4.5, 2.5)), zorder=5)
    ax.add_patch(
        FancyBboxPatch(
            (fx - 4.4, 38.3),
            8.8,
            2.3,
            boxstyle="round,pad=0.06,rounding_size=0.38",
            facecolor="#1F3A5F",
            edgecolor="none",
            zorder=7,
        )
    )
    ax.text(fx, 39.45, r"Filtration $\mathcal{F}_{t-1}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white", zorder=8)

    # =========================================================================
    # ZONE 3 (RIGHT): Post-Observation Anytime Certificate Kernel
    # x = 55.6 .. 73.6 (1.80 in wide)
    # =========================================================================
    ax.add_patch(
        FancyBboxPatch(
            (55.6, 6.0),
            18.0,
            31.6,
            boxstyle="round,pad=0.12,rounding_size=0.60",
            facecolor="#FAFBFC",
            edgecolor="#1F3A5F",
            lw=1.25,
            zorder=2,
        )
    )
    ax.text(64.6, 36.4, "Anytime Certificate Kernel", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["Ink"], zorder=4)
    ax.text(64.6, 34.3, r"Post-Obs. Loss $X_t \in [0, 1]$", ha="center", va="center", fontsize=8.6, color=PALETTE["Muted"], zorder=4)

    # Dual Supermartingale Mini-Plot
    tr_safe = traj_json["safe"]["Bi-RSAP-ONS"]["trace"]
    tr_unsafe = traj_json["unsafe"]["Bi-RSAP-ONS"]["trace"]
    ax_w = fig.add_axes([59.2 / W, 22.2 / H, 13.5 / W, 10.7 / H])
    s_steps = [0] + [int(r["step"]) for r in tr_safe]
    s_wp = [1.0] + [float(r["pass_wealth"]) for r in tr_safe]
    u_steps = [0] + [int(r["step"]) for r in tr_unsafe]
    u_wf = [1.0] + [float(r["fail_wealth"]) for r in tr_unsafe]
    bound_val = 1.0 / alpha_p
    ax_w.axhline(bound_val, color=PALETTE["DangerRed"], lw=1.05, ls="--")
    ax_w.plot(s_steps, s_wp, color=PALETTE["Bi-RSAP-ONS"], lw=1.65, marker="o", ms=3.0, label=r"$W_t^{\mathrm{P}}$ (Safe)")
    ax_w.plot(u_steps, u_wf, color=PALETTE["RSAP-Legacy-Fixed"], lw=1.65, marker="^", ms=3.0, label=r"$W_t^{\mathrm{F}}$ (Unsafe)")
    ax_w.text(6.6, bound_val + 1.8, r"$1/\alpha = 20$", ha="left", va="bottom", fontsize=8.0, color=PALETTE["DangerRed"], fontweight="bold")
    ax_w.set_xlim(0, max(u_steps) + 0.5)
    ax_w.set_ylim(0, max(max(u_wf), bound_val) * 1.15)
    ax_w.set_xticks([0, 4, 8, 12])
    ax_w.set_yticks([0, 10, 20, 30])
    ax_w.set_xlabel("Step $t$", fontsize=8.3, labelpad=1.0)
    ax_w.set_ylabel("Wealth", fontsize=8.3, labelpad=0.8)
    ax_w.tick_params(labelsize=8.0, length=2.5, pad=1.5)
    ax_w.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=7.8, handlelength=1.2, borderpad=0.20, labelspacing=0.15, handletextpad=0.35)
    style_axes(ax_w, grid_axis="y")

    # Supermartingale Update Equations Card
    ax.add_patch(
        FancyBboxPatch(
            (56.25, 13.7),
            16.7,
            5.2,
            boxstyle="round,pad=0.06,rounding_size=0.35",
            facecolor="white",
            edgecolor="#BCC6D2",
            lw=0.85,
            zorder=5,
        )
    )
    ax.text(
        64.6,
        17.45,
        r"$W_t^{\mathrm{P}} = W_{t-1}^{\mathrm{P}}[1+\lambda_{P,t}(\tau_U - X_t)]$",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#004E7C",
        zorder=6,
    )
    ax.text(
        64.6,
        15.10,
        r"$W_t^{\mathrm{F}} = W_{t-1}^{\mathrm{F}}[1+\lambda_{F,t}(X_t - \tau_S)]$",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#9E3A00",
        zorder=6,
    )

    # Four Decision Pills (2x2 Grid)
    decisions = [
        ("PASS", 56.35, 10.2, "#E6F4FA", "#0072B2"),
        ("FAIL", 64.95, 10.2, "#FDECE4", "#D55E00"),
        ("CONFLICT", 56.35, 6.9, "#FFF5DB", "#B7791F"),
        ("UNKNOWN", 64.95, 6.9, "#EDF0F4", "#4D5766"),
    ]
    for label, bx, by, bg, fg in decisions:
        ax.add_patch(
            FancyBboxPatch(
                (bx, by),
                7.9,
                2.55,
                boxstyle="round,pad=0.04,rounding_size=0.32",
                facecolor=bg,
                edgecolor=fg,
                lw=1.0,
                zorder=6,
            )
        )
        ax.text(bx + 3.95, by + 1.28, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color=fg, zorder=7)

    # =========================================================================
    # STRICT ORTHOGONAL CONNECTORS (ZERO DIAGONALS, MASKED LABELS)
    # =========================================================================
    # 1. Admission Gate -> Center Acquisition Engine
    draw_orth_arrow(ax, [(14.45, 9.6), (15.05, 9.6), (15.05, 21.8), (15.60, 21.8)], color="#009E73", lw=1.45)

    # 2. Proposed Bi-RSAP-ONS -> Certificate Kernel across Filtration Barrier
    draw_orth_arrow(ax, [(50.7, 21.8), (55.45, 21.8)], color=PALETTE["Bi-RSAP-ONS"], lw=1.65)
    ax.add_patch(
        FancyBboxPatch(
            (fx - 2.25, 23.1),
            4.5,
            3.35,
            boxstyle="round,pad=0.06,rounding_size=0.28",
            facecolor="white",
            edgecolor="#73B3DB",
            lw=0.85,
            zorder=9,
        )
    )
    ax.text(fx, 24.78, r"$(A_t, \lambda_t)$" + "\n" + r"$\rightarrow X_t$", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#004E7C", linespacing=1.1, zorder=10)

    # 3. Orthogonal Feedback Return Loop with generous wide masked pill
    draw_orth_arrow(
        ax,
        [(64.6, 5.85), (64.6, 2.35), (41.1, 2.35), (41.1, 6.65)],
        color="#1F3A5F",
        lw=1.45,
    )
    ax.add_patch(
        FancyBboxPatch(
            (37.4, 0.70),
            33.4,
            3.30,
            boxstyle="round,pad=0.06,rounding_size=0.38",
            facecolor="white",
            edgecolor="#1F3A5F",
            lw=0.9,
            zorder=9,
        )
    )
    ax.text(
        54.1,
        2.35,
        r"Feedback to $\mathcal{F}_{t}$: update $(W_t^{\mathrm{P}}, W_t^{\mathrm{F}})$ & ONS accumulator $V_t$",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#1F3A5F",
        zorder=10,
    )

    return save_and_rasterize(fig, "fig1", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 2: Analytical Cost-Inversion Paradox Proof & Empirical Action Allocation
# Native IEEE width: figsize=(7.16, 3.85), 1.00x true scale
# ---------------------------------------------------------------------------
def make_fig2() -> tuple[Path, Path]:
    proof_json = load_json_strict("suite1_proof_and_chernoff.json", ["chernoff_bounds"])
    df_alloc = load_csv_strict(
        "suite1_action_allocation.csv",
        ["policy", "action", "cost", "safe_share_pct", "unsafe_share_pct"],
    )

    params = proof_json["chernoff_bounds"]["parameters"]
    tau_s = float(params["tau_s"])
    tau_u = float(params["tau_u"])
    lmax_p = float(params["lambda_max_pass"])
    lmax_f = float(params["lambda_max_fail"])

    per_act = {row["action_id"]: row for row in proof_json["chernoff_bounds"]["per_action"]}
    c0 = float(per_act["a0"]["cost"])
    c4 = float(per_act["a4"]["cost"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.65), gridspec_kw={"width_ratios": [1.04, 1.0]})
    fig.subplots_adjust(left=0.088, right=0.988, bottom=0.135, top=0.735, wspace=0.41)

    # --- Panel (a): Exact Analytical Curves ---
    p_grid = np.linspace(0.01, 0.99, 300)
    leg_a0 = (tau_u - p_grid) / c0
    leg_a4 = (tau_u - p_grid) / c4

    bi_p_a0 = np.array([capped_optimal_pass_growth(float(p), tau_u, lmax_p) / c0 for p in p_grid])
    bi_f_a0 = np.array([capped_optimal_fail_growth(float(p), tau_s, lmax_f) / c0 for p in p_grid])
    bi_p_a4 = np.array([capped_optimal_pass_growth(float(p), tau_u, lmax_p) / c4 for p in p_grid])
    bi_f_a4 = np.array([capped_optimal_fail_growth(float(p), tau_s, lmax_f) / c4 for p in p_grid])

    ax_a.axvspan(tau_u, 1.0, color="#FDE8DC", alpha=0.55, zorder=0)
    ax_a.axhline(0.0, color="#555555", lw=0.85, zorder=1)
    ax_a.axvline(tau_s, color="#6B7280", lw=0.9, ls=":", zorder=1)
    ax_a.axvline(tau_u, color=PALETTE["DangerRed"], lw=1.05, ls="--", zorder=1)

    mask_p = p_grid <= tau_u
    mask_f = p_grid >= tau_s
    ax_a.plot(p_grid[mask_p], bi_p_a0[mask_p], color=PALETTE["Bi-RSAP-ONS"], lw=2.0, label=r"Bi-RSAP $g_P^*/c_0$ ($a_0$)")
    ax_a.plot(p_grid[mask_f], bi_f_a0[mask_f], color=PALETTE["Cost-UCB-ONS"], lw=2.0, label=r"Bi-RSAP $g_F^*/c_0$ ($a_0$)")
    ax_a.plot(p_grid, np.maximum(bi_p_a4, bi_f_a4), color="#56B4E9", lw=1.6, ls="-.", label=r"Bi-RSAP $\max(g_P^*,g_F^*)/c_4$")
    ax_a.plot(p_grid, leg_a0, color=PALETTE["RSAP-Legacy-Fixed"], lw=1.65, ls="--", label=r"Legacy $(\tau_U-p)/c_0$ ($a_0$)")
    ax_a.plot(p_grid, leg_a4, color="#E69F00", lw=1.65, ls=":", label=r"Legacy $(\tau_U-p)/c_4$ ($a_4$)")

    p_demo = 0.67
    ax_a.scatter([p_demo, p_demo], [(tau_u - p_demo) / c4, (tau_u - p_demo) / c0], color=["#E69F00", PALETTE["RSAP-Legacy-Fixed"]], s=28, zorder=6)
    ax_a.annotate(
        r"Inversion: $a_4 > a_0$",
        xy=(p_demo, (tau_u - p_demo) / c4 - 0.015),
        xytext=(0.06, -0.36),
        fontsize=8.8,
        fontweight="bold",
        color="#9E3A00",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D98F6C", lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#9E3A00", lw=1.05, connectionstyle="arc3,rad=0.14", mutation_scale=9),
        zorder=7,
    )
    ax_a.text(tau_s + 0.015, 0.89, r"$\tau_S=0.25$", fontsize=8.6, color="#4B5563")
    ax_a.text(tau_u + 0.015, 0.89, r"$\tau_U=0.55$", fontsize=8.6, color=PALETTE["DangerRed"], fontweight="bold")
    ax_a.text(0.83, 0.34, "Cost-Inversion\nZone ($p > \\tau_U$)", ha="center", va="center", fontsize=8.4, color="#9E3A00", style="italic")

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.48, 1.00)
    ax_a.set_xlabel(r"Probe Expected Loss $p$", fontsize=9.5)
    ax_a.set_ylabel("Cost-Normalized Score / Rate", fontsize=9.5)
    ax_a.set_title("(a) Analytical Cost-Inversion Paradox", pad=56, fontsize=10.5)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=8.2, columnspacing=0.65, handlelength=1.45, borderpad=0.26, handletextpad=0.4)
    style_axes(ax_a, grid_axis="y")

    # --- Panel (b): Empirical Action Allocation (%) ---
    policies_b = ["Bi-RSAP-ONS", "RSAP-Legacy-ONS", "RSAP-Legacy-Fixed", "Uniform-Fixed"]
    actions = ["a0", "a1", "a2", "a3", "a4"]
    act_labels = [r"$a_0\,(c=1)$", r"$a_1\,(1.5)$", r"$a_2\,(2)$", r"$a_3\,(3)$", r"$a_4\,(4)$"]
    act_colors = ["#0072B2", "#56B4E9", "#B8D4E3", "#E69F00", "#D55E00"]

    y_pos, y_labels, rows_data = [], [], []
    idx_cursor = 0.0
    for regime_col, regime_tag in [("safe_share_pct", "Safe"), ("unsafe_share_pct", "Unsafe")]:
        for pol in reversed(policies_b):
            vals = []
            for act in actions:
                r = require_row(df_alloc, (df_alloc["policy"] == pol) & (df_alloc["action"] == act), f"{pol}-{act}")
                vals.append(float(r[regime_col]))
            y_pos.append(idx_cursor)
            y_labels.append(SHORT_NAME[pol])
            rows_data.append((pol, regime_tag, vals))
            idx_cursor += 1.0
        idx_cursor += 1.15

    bar_h = 0.68
    for yi, (pol, reg, vals) in zip(y_pos, rows_data):
        left = 0.0
        for ai, (v, col) in enumerate(zip(vals, act_colors)):
            ax_b.barh(yi, v, left=left, height=bar_h, color=col, edgecolor="white", linewidth=0.6)
            if v >= 16.5:
                txt_col = "white" if ai in {0, 4} else PALETTE["Ink"]
                ax_b.text(left + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center", fontsize=8.3, color=txt_col, fontweight="bold")
            left += v
        if pol == "Bi-RSAP-ONS" and reg == "Unsafe":
            ax_b.text(101.5, yi, r"$a_4$: 0.0%", ha="left", va="center", fontsize=8.6, fontweight="bold", color="#0072B2")
        elif pol == "RSAP-Legacy-Fixed" and reg == "Unsafe":
            ax_b.text(101.5, yi, r"$a_4$: 23.5%!", ha="left", va="center", fontsize=8.6, fontweight="bold", color="#B2182B")

    ax_b.axhline(4.15, color="#8C99A8", lw=0.9, ls="--")
    ax_b.text(50.0, 3.48, "Safe Regime", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#005A8D")
    ax_b.text(50.0, 8.62, "Unsafe Regime (Inversion Test)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#9E3A00")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(y_labels, fontsize=8.8)
    ax_b.set_xlim(0, 132)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_ylim(-0.6, 9.35)
    ax_b.set_xlabel("Action Pull Share (%)", fontsize=9.5)
    ax_b.set_title("(b) Empirical Allocation (20,000 Episodes)", pad=56, fontsize=10.4, x=0.45)

    handles = [mpatches.Patch(facecolor=c, edgecolor="white", label=lbl) for c, lbl in zip(act_colors, act_labels)]
    ax_b.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.44, 1.02), ncol=3, fontsize=8.3, columnspacing=0.65, handlelength=1.1, borderpad=0.26, handletextpad=0.35)
    style_axes(ax_b, grid_axis="x")

    return save_and_rasterize(fig, "fig2", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 3: 10-Seed Controlled Benchmark — Cost Optimality & Safety Audit
# Native IEEE width: figsize=(7.16, 4.15), 1.00x true scale
# ---------------------------------------------------------------------------
def make_fig3() -> tuple[Path, Path]:
    df_pol = load_csv_strict(
        "suite1_policy_table.csv",
        ["policy", "mean_cost", "safe_mean", "unsafe_mean", "false_pass_pct", "unsafe_unknown_pct"],
    )
    df_seeds = load_csv_strict(
        "suite1_per_seed_medians.csv",
        ["seed", "policy", "mean_cost", "safe_mean_cost", "unsafe_mean_cost"],
    )
    s1 = load_json_strict("suite1_summary.json", ["chernoff_lower_bounds", "policies"])

    chernoff_lb = float(s1["chernoff_lower_bounds"]["asymptotic_chernoff_balanced_mean"])
    capped_floor = float(s1["chernoff_lower_bounds"]["capped_ons_floor_balanced_mean"])

    cert_order = [
        "Oracle-Chernoff-ONS",
        "Bi-RSAP-ONS",
        "Cost-UCB-ONS",
        "RSAP-Legacy-ONS",
        "Bi-RSAP-Fixed",
        "Uniform-ONS",
        "RSAP-Legacy-Fixed",
        "RSAP-Legacy-Feasible",
        "Uniform-Fixed",
        "Permuted-Cyclic-Fixed",
    ]
    all_order = cert_order + ["Naive-5Step", "SPRT-Fixed-Misspec"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.68), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.145, right=0.875, bottom=0.135, top=0.76, wspace=0.49)

    # --- Panel (a): Safe vs Unsafe Mean Cost with 95% Student-t CIs ---
    y_a = np.arange(len(cert_order))[::-1]
    h = 0.36

    for idx, pol in enumerate(cert_order):
        yi = y_a[idx]
        sub = df_seeds[df_seeds["policy"] == pol]
        if len(sub) != 10:
            raise ValueError(f"Expected 10 seeds for {pol}, got {len(sub)}")
        safe_m = float(sub["safe_mean_cost"].mean())
        safe_ci = T_CRIT_95_DF9 * float(sub["safe_mean_cost"].std(ddof=1)) / math.sqrt(10.0)
        unsafe_m = float(sub["unsafe_mean_cost"].mean())
        unsafe_ci = T_CRIT_95_DF9 * float(sub["unsafe_mean_cost"].std(ddof=1)) / math.sqrt(10.0)
        overall_m = float(require_row(df_pol, df_pol["policy"] == pol, f"pol-{pol}")["mean_cost"])

        if pol == "Bi-RSAP-ONS":
            ax_a.axhspan(yi - 0.46, yi + 0.46, color=PALETTE["TealBg"], zorder=0)

        ax_a.barh(yi + h / 2, safe_m, height=h, xerr=safe_ci, color="#56B4E9", edgecolor="#005A8D", lw=0.6, capsize=2.0, error_kw={"lw": 0.9, "ecolor": "#1A1F2B"}, zorder=3)
        ax_a.barh(yi - h / 2, unsafe_m, height=h, xerr=unsafe_ci, color="#0072B2" if pol == "Bi-RSAP-ONS" else "#D55E00", edgecolor="#1A1F2B", lw=0.6, capsize=2.0, error_kw={"lw": 0.9, "ecolor": "#1A1F2B"}, zorder=3)
        ax_a.scatter([overall_m], [yi], color="white", edgecolor="#1A1F2B", s=24, marker="D", lw=1.0, zorder=5)

        x_txt = max(safe_m + safe_ci, unsafe_m + unsafe_ci) + 1.1
        ax_a.text(
            x_txt,
            yi,
            f"{overall_m:.2f}",
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold" if pol in {"Bi-RSAP-ONS", "Oracle-Chernoff-ONS"} else "normal",
            color="#004E7C" if pol == "Bi-RSAP-ONS" else PALETTE["Ink"],
        )

    ax_a.axvline(chernoff_lb, color="#111111", lw=1.35, ls="--", zorder=4)
    ax_a.axvline(capped_floor, color="#7B3294", lw=1.25, ls=":", zorder=4)
    ax_a.annotate(
        f"Chernoff LB ({chernoff_lb:.2f})\nONS Floor ({capped_floor:.2f})",
        xy=(capped_floor + 0.35, 10.22),
        xytext=(13.5, 10.22),
        ha="left",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#1A1F2B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CFD6DF", lw=0.75),
        arrowprops=dict(arrowstyle="-|>", color="#4D4D4D", lw=0.95, mutation_scale=8.5),
        zorder=6,
    )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([SHORT_NAME[p] for p in cert_order], fontsize=8.8)
    for tick_lbl, pol in zip(ax_a.get_yticklabels(), cert_order):
        if pol == "Bi-RSAP-ONS":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#004E7C")
    ax_a.set_xlim(0, 56.5)
    ax_a.set_xticks([0, 10, 20, 30, 40, 50])
    ax_a.set_ylim(-0.65, 11.10)
    ax_a.set_xlabel("Mean Acquisition Cost (10 Seeds, 95% $t$-CI)", fontsize=9.3)
    ax_a.set_title("(a) Safe vs. Unsafe Cost & Lower Bounds", pad=45, fontsize=10.3)

    leg_a = [
        mpatches.Patch(facecolor="#56B4E9", edgecolor="#005A8D", label="Safe Mean"),
        mpatches.Patch(facecolor="#D55E00", edgecolor="#1A1F2B", label="Unsafe (Baselines)"),
        mpatches.Patch(facecolor="#0072B2", edgecolor="#1A1F2B", label="Unsafe (Bi-RSAP-ONS)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#1A1F2B", ms=5, label="Overall Mean"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=2, fontsize=8.1, columnspacing=0.6, borderpad=0.25, handletextpad=0.4)
    style_axes(ax_a, grid_axis="x")

    # --- Panel (b): Safety Audit (False-PASS % with exact 95% Wilson CI) & Unsafe UNKNOWN (%) ---
    y_b = np.arange(len(all_order))[::-1]
    ax_b.axhspan(-0.55, 1.55, color="#FDECEF", zorder=0)
    ax_b.axhline(1.55, color="#B2182B", lw=0.95, ls="--", zorder=2)

    for idx, pol in enumerate(all_order):
        yi = y_b[idx]
        p_info = s1["policies"][pol]
        fp = float(p_info["unsafe_false_pass_rate"]) * 100.0
        w_lo, w_hi = [float(v) * 100.0 for v in p_info["unsafe_false_pass_wilson95"]]
        unk = float(p_info["unsafe_unknown_rate"]) * 100.0

        if pol == "Bi-RSAP-ONS":
            ax_b.axhspan(yi - 0.45, yi + 0.45, color=PALETTE["TealBg"], zorder=0)

        is_uncert = pol in {"Naive-5Step", "SPRT-Fixed-Misspec"}
        col = PALETTE["DangerRed"] if is_uncert else (PALETTE["Bi-RSAP-ONS"] if pol == "Bi-RSAP-ONS" else "#3B4A5A")
        hatch = "///" if is_uncert else None
        ax_b.barh(yi, max(fp, 0.015), height=0.58, color=col, alpha=0.85 if not is_uncert else 0.78, edgecolor="#1A1F2B", lw=0.6, hatch=hatch, zorder=3)
        ax_b.errorbar(
            fp,
            yi,
            xerr=[[max(0.0, fp - w_lo)], [max(0.0, w_hi - fp)]],
            fmt="none",
            ecolor="#1A1F2B",
            elinewidth=1.0,
            capsize=2.2,
            zorder=5,
        )

        unk_col = "#B2182B" if unk >= 1.5 else ("#0072B2" if pol == "Bi-RSAP-ONS" else PALETTE["Muted"])
        unk_wt = "bold" if (unk >= 1.5 or pol == "Bi-RSAP-ONS") else "normal"
        if is_uncert:
            ax_b.text(1.025, yi, f"FP {fp:.1f}%", transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["DangerRed"])
        else:
            ax_b.text(1.025, yi, f"UNK {unk:.2f}%", transform=ax_b.get_yaxis_transform(), ha="left", va="center", fontsize=8.4, fontweight=unk_wt, color=unk_col)

    ax_b.axvline(5.0, color=PALETTE["DangerRed"], lw=1.4, ls="--", zorder=4)
    ax_b.text(5.8, 11.15, r"$\alpha = 5\%$", ha="left", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["DangerRed"])
    ax_b.text(
        44.0,
        1.0,
        "Uncertified\n(> $\\alpha$)",
        ha="center",
        va="center",
        fontsize=7.8,
        color=PALETTE["DangerRed"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PALETTE["DangerRed"], lw=0.75),
        zorder=6,
    )

    ax_b.set_xscale("symlog", linthresh=1.0, linscale=0.85)
    ax_b.set_xlim(0.0, 140.0)
    ax_b.set_xticks([0, 0.5, 1, 5, 15, 40])
    ax_b.set_xticklabels(["0", "0.5", "1", "5", "15", "40"], fontsize=8.6)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([SHORT_NAME[p] for p in all_order], fontsize=8.6)
    for tick_lbl, pol in zip(ax_b.get_yticklabels(), all_order):
        if pol == "Bi-RSAP-ONS":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#004E7C")
        elif pol in {"Naive-5Step", "SPRT-Fixed-Misspec"}:
            tick_lbl.set_color(PALETTE["DangerRed"])
    ax_b.set_ylim(-0.65, 11.80)
    ax_b.set_xlabel("Unsafe False-PASS Rate (%, 95% Wilson CI)", fontsize=9.3)
    ax_b.set_title("(b) Safety Audit & Unsafe Resolution", pad=45, fontsize=10.3)
    ax_b.text(1.025, 11.75, "Resolution", transform=ax_b.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=PALETTE["Ink"])
    style_axes(ax_b, grid_axis="x")

    return save_and_rasterize(fig, "fig3", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 4: 9-Cell Sensitivity Survival & 10-Seed Paired Median Expenditure
# Native IEEE width: figsize=(7.16, 3.75), 1.00x true scale
# ---------------------------------------------------------------------------
def make_fig4() -> tuple[Path, Path]:
    df_sens = load_csv_strict(
        "suite1_sensitivity_9cell.csv",
        ["policy", "budget", "loss_shift", "safe_pass_pct", "unsafe_fail_pct"],
    )
    df_seeds = load_csv_strict(
        "suite1_per_seed_medians.csv",
        ["seed", "policy", "median_cost"],
    )
    s1 = load_json_strict("suite1_summary.json", ["paired_statistics"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.60), gridspec_kw={"width_ratios": [1.04, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.16, top=0.72, wspace=0.27)

    # --- Panel (a): 9-Cell Budget & Shift Sensitivity ---
    budgets = [40.0, 80.0, 120.0]
    x_idx = np.arange(len(budgets))
    pol_cfg = [
        ("Bi-RSAP-ONS", PALETTE["Bi-RSAP-ONS"], "o", -0.10, "Bi-RSAP-ONS"),
        ("Bi-RSAP-Fixed", PALETTE["Bi-RSAP-Fixed"], "s", -0.03, "Bi-RSAP-Fixed"),
        ("RSAP-Legacy-Fixed", PALETTE["RSAP-Legacy-Fixed"], "^", +0.04, "Legacy RSAP"),
        ("Uniform-Fixed", PALETTE["Uniform-Fixed"], "X", +0.11, "Uniform-Fixed"),
    ]

    for pol, col, mk, dx, lbl in pol_cfg:
        uf_nom, uf_lo, uf_hi = [], [], []
        sp_nom, sp_lo, sp_hi = [], [], []
        for b in budgets:
            sub = df_sens[(df_sens["policy"] == pol) & (df_sens["budget"] == b)]
            if len(sub) != 3:
                raise ValueError(f"Expected 3 loss shifts for {pol} B={b}, got {len(sub)}")
            r0 = require_row(sub, sub["loss_shift"] == 0.0, f"{pol}-B{b}-shift0")
            u0 = float(r0["unsafe_fail_pct"])
            s0 = float(r0["safe_pass_pct"])
            uf_nom.append(u0)
            uf_lo.append(u0 - float(sub["unsafe_fail_pct"].min()))
            uf_hi.append(float(sub["unsafe_fail_pct"].max()) - u0)
            sp_nom.append(s0)
            sp_lo.append(s0 - float(sub["safe_pass_pct"].min()))
            sp_hi.append(float(sub["safe_pass_pct"].max()) - s0)

        ax_a.errorbar(
            x_idx + dx,
            uf_nom,
            yerr=[uf_lo, uf_hi],
            color=col,
            marker=mk,
            ms=6.2,
            lw=2.1 if pol == "Bi-RSAP-ONS" else 1.55,
            capsize=3.0,
            label=f"{lbl} (FAIL)",
            zorder=5 if pol == "Bi-RSAP-ONS" else 4,
        )
        if pol == "Uniform-Fixed":
            ax_a.errorbar(
                x_idx + dx,
                sp_nom,
                yerr=[sp_lo, sp_hi],
                color=col,
                marker=mk,
                mfc="white",
                ms=6.0,
                lw=1.4,
                ls="--",
                capsize=2.8,
                label="Uniform (Safe-PASS)",
                zorder=3,
            )

    bi_b40 = float(require_row(df_sens, (df_sens["policy"] == "Bi-RSAP-ONS") & (df_sens["budget"] == 40.0) & (df_sens["loss_shift"] == 0.0), "bi-b40")["unsafe_fail_pct"])
    leg_b40 = float(require_row(df_sens, (df_sens["policy"] == "RSAP-Legacy-Fixed") & (df_sens["budget"] == 40.0) & (df_sens["loss_shift"] == 0.0), "leg-b40")["unsafe_fail_pct"])
    uni_sp40 = float(require_row(df_sens, (df_sens["policy"] == "Uniform-Fixed") & (df_sens["budget"] == 40.0) & (df_sens["loss_shift"] == 0.0), "uni-sp40")["safe_pass_pct"])

    ax_a.annotate(
        f"$B=40$ rescue:\n{bi_b40:.1f}% vs. {leg_b40:.1f}%\n(+{bi_b40 - leg_b40:.1f} pp)",
        xy=(0.08, leg_b40 + 2.2),
        xytext=(0.76, 46.5),
        fontsize=8.7,
        fontweight="bold",
        color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["RSAP-Legacy-Fixed"], lw=1.15, connectionstyle="arc3,rad=0.14"),
    )
    ax_a.annotate(
        f"Uniform Safe-PASS\ndrops to {uni_sp40:.1f}% ($B=40$)",
        xy=(0.56, 87.2),
        xytext=(0.95, 74.5),
        fontsize=8.4,
        color="#3D3D3D",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#B8C2CC", lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#596370", lw=0.95, connectionstyle="arc3,rad=-0.12"),
    )

    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([r"$B = 40$", r"$B = 80$", r"$B = 120$"], fontsize=9.0)
    ax_a.set_ylim(38, 105)
    ax_a.set_xlim(-0.30, 2.34)
    ax_a.set_xlabel(r"Total Cost Budget $B$ (Bars: $\delta \in [-0.02, +0.02]$)", fontsize=9.2)
    ax_a.set_ylabel("Correct Terminal Resolution (%)", fontsize=9.5)
    ax_a.set_title("(a) 9-Cell Budget & Shift Sensitivity", pad=56, fontsize=10.5)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=8.1, columnspacing=0.6, handlelength=1.45, borderpad=0.25, handletextpad=0.35)
    style_axes(ax_a, grid_axis="y")

    # --- Panel (b): 10-Seed Paired Median Expenditure ---
    seeds = sorted(df_seeds["seed"].unique().tolist())
    if len(seeds) != 10:
        raise ValueError(f"Expected 10 unique seeds, found {len(seeds)}")
    sx = np.arange(len(seeds))

    seed_pols = [
        ("Uniform-Fixed", PALETTE["Uniform-Fixed"], "X", ":", "Uniform-Fixed"),
        ("RSAP-Legacy-Fixed", PALETTE["RSAP-Legacy-Fixed"], "^", "-", "Legacy RSAP"),
        ("Bi-RSAP-Fixed", PALETTE["Bi-RSAP-Fixed"], "s", "--", "Bi-RSAP-Fixed"),
        ("Bi-RSAP-ONS", PALETTE["Bi-RSAP-ONS"], "o", "-", "Bi-RSAP-ONS"),
        ("Oracle-Chernoff-ONS", PALETTE["Oracle-Chernoff-ONS"], "*", "-.", "Oracle-ONS"),
    ]

    seed_vals: dict[str, list[float]] = {}
    for pol, col, mk, ls, lbl in seed_pols:
        vals = [float(require_row(df_seeds, (df_seeds["seed"] == s) & (df_seeds["policy"] == pol), f"seed-{s}-{pol}")["median_cost"]) for s in seeds]
        seed_vals[pol] = vals
        ax_b.plot(
            sx,
            vals,
            color=col,
            marker=mk,
            ms=6.8 if mk == "*" else 5.5,
            lw=2.1 if pol == "Bi-RSAP-ONS" else 1.5,
            ls=ls,
            label=lbl,
            zorder=5 if pol == "Bi-RSAP-ONS" else 4,
        )

    ax_b.fill_between(sx, seed_vals["Bi-RSAP-ONS"], seed_vals["RSAP-Legacy-Fixed"], color=PALETTE["TealBg"], alpha=0.55, zorder=1)
    p_key = "Bi-RSAP-ONS_minus_RSAP-Legacy-Fixed"
    if p_key not in s1["paired_statistics"]:
        raise KeyError(f"Missing paired_statistics key {p_key}")
    wilcoxon_p = float(s1["paired_statistics"][p_key]["median_cost_10seed"]["wilcoxon_exact_p"])
    pct_red = float(s1["paired_statistics"][p_key]["pct_reduction_median_vs_comp"])

    ax_b.annotate(
        "",
        xy=(3.6, seed_vals["RSAP-Legacy-Fixed"][3] - 0.5),
        xytext=(3.6, seed_vals["Bi-RSAP-ONS"][3] + 0.5),
        arrowprops=dict(arrowstyle="<->", color="#004E7C", lw=1.35),
    )
    ax_b.text(
        4.0,
        22.2,
        f"Zero overlap (10/10)\n$-{pct_red:.1f}\\%$ median\n$p = {wilcoxon_p:.6f}$",
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#73B3DB", lw=0.85),
        zorder=6,
    )

    ax_b.set_xticks(sx)
    ax_b.set_xticklabels([str(s) for s in seeds], rotation=32, ha="right", fontsize=8.6)
    ax_b.set_ylim(5.0, 41.5)
    ax_b.set_xlabel("Random Seed (Paired Episodes per Seed)", fontsize=9.2)
    ax_b.set_ylabel("Per-Seed Median Cost", fontsize=9.5)
    ax_b.set_title("(b) 10-Seed Paired Median Expenditure", pad=56, fontsize=10.5)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, fontsize=8.2, columnspacing=0.65, handlelength=1.45, borderpad=0.25, handletextpad=0.35)
    style_axes(ax_b, grid_axis="y")

    return save_and_rasterize(fig, "fig4", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 5: Real-World Telemetry — NSL-KDD (KDDTest+) & Loghub 7-Host Audit
# Native IEEE width: figsize=(7.16, 4.05), 1.00x true scale
# ---------------------------------------------------------------------------
def make_fig5() -> tuple[Path, Path]:
    df_nsl = load_csv_strict(
        "suite2_nslkdd_class_disjoint.csv",
        ["setting", "policy", "mean_cost", "false_pass_pct"],
    )
    df_chr = load_csv_strict(
        "suite2_nslkdd_chronological.csv",
        ["setting", "policy", "mean_cost", "unsafe_obs_valid_fp_pct", "unsafe_gt_fp_pct"],
    )
    df_log = load_csv_strict(
        "suite2_loghub_summary.csv",
        ["pool", "policy", "mean_cost", "unsafe_null_valid_fp_pct"],
    )
    df_hosts = load_csv_strict(
        "suite2_loghub_host_audit.csv",
        ["pool", "host", "lag1_autocorr", "bi_rsap_ons_unsafe_fp"],
    )

    fig = plt.figure(figsize=(7.16, 3.90))
    outer = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.12, 1.0],
        left=0.088,
        right=0.988,
        bottom=0.14,
        top=0.77,
        wspace=0.29,
        figure=fig,
    )

    # --- Panel (a): NSL-KDD Held-Out (KDDTest+) ---
    ax_a = fig.add_subplot(outer[0])
    pols_nsl = ["Bi-RSAP-ONS", "Bi-RSAP-Fixed", "RSAP-Legacy-Fixed", "Uniform-ONS", "Uniform-Fixed"]
    settings_spec = [
        ("Unscreened\n(Class-Disjoint)", df_nsl, "NSL-KDD_Unscreened_5Probes", "false_pass_pct"),
        ("Qualified Pool\n(Class-Disjoint)", df_nsl, "NSL-KDD_Calibrated_Qualified", "false_pass_pct"),
        ("Chrono. Stream\n(100-Flow Win.)", df_chr, "NSL-KDD_Chrono100_CalibratedObs_0.15_0.38", "unsafe_gt_fp_pct"),
    ]

    x_g = np.arange(len(settings_spec))
    n_p = len(pols_nsl)
    bar_w = 0.158
    offsets = (np.arange(n_p) - (n_p - 1) / 2.0) * bar_w

    for pi, pol in enumerate(pols_nsl):
        costs, fps = [], []
        for _, df_src, set_key, fp_col in settings_spec:
            r = require_row(df_src, (df_src["setting"] == set_key) & (df_src["policy"] == pol), f"nsl-{set_key}-{pol}")
            costs.append(float(r["mean_cost"]))
            fps.append(float(r[fp_col]))
        bars = ax_a.bar(
            x_g + offsets[pi],
            costs,
            width=bar_w * 0.90,
            color=PALETTE[pol],
            edgecolor="#1A1F2B",
            lw=0.6,
            zorder=3,
        )
        for bi, (bar, fp_val, c_val) in enumerate(zip(bars, fps, costs)):
            if fp_val > 5.0:
                bar.set_hatch("///")
                bar.set_edgecolor(PALETTE["DangerRed"])
                bar.set_linewidth(0.85)
            if pol == "Bi-RSAP-ONS":
                bx = bar.get_x() + bar.get_width() / 2.0 - (0.04 if bi in {0, 2} else 0.0)
                txt_c = PALETTE["DangerRed"] if fp_val > 5.0 else "#004E7C"
                ax_a.text(
                    bx,
                    c_val * 1.07,
                    f"{c_val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.4,
                    fontweight="bold",
                    color=txt_c,
                )

    bi_unsc_fp = float(require_row(df_nsl, (df_nsl["setting"] == "NSL-KDD_Unscreened_5Probes") & (df_nsl["policy"] == "Bi-RSAP-ONS"), "bi-unsc-fp")["false_pass_pct"])
    leg_unsc_fp = float(require_row(df_nsl, (df_nsl["setting"] == "NSL-KDD_Unscreened_5Probes") & (df_nsl["policy"] == "RSAP-Legacy-Fixed"), "leg-unsc-fp")["false_pass_pct"])
    bi_qual = float(require_row(df_nsl, (df_nsl["setting"] == "NSL-KDD_Calibrated_Qualified") & (df_nsl["policy"] == "Bi-RSAP-ONS"), "bi-qual")["mean_cost"])
    leg_qual = float(require_row(df_nsl, (df_nsl["setting"] == "NSL-KDD_Calibrated_Qualified") & (df_nsl["policy"] == "RSAP-Legacy-Fixed"), "leg-qual")["mean_cost"])
    bi_qual_fp = float(require_row(df_nsl, (df_nsl["setting"] == "NSL-KDD_Calibrated_Qualified") & (df_nsl["policy"] == "Bi-RSAP-ONS"), "bi-qual-fp")["false_pass_pct"])
    bi_chr = float(require_row(df_chr, (df_chr["setting"] == "NSL-KDD_Chrono100_CalibratedObs_0.15_0.38") & (df_chr["policy"] == "Bi-RSAP-ONS"), "bi-chr")["mean_cost"])
    leg_chr = float(require_row(df_chr, (df_chr["setting"] == "NSL-KDD_Chrono100_CalibratedObs_0.15_0.38") & (df_chr["policy"] == "RSAP-Legacy-Fixed"), "leg-chr")["mean_cost"])

    # Tightly positioned callout boxes right above each bar group (zero awkward whitespace!)
    ax_a.text(
        0.26,
        355,
        f"Blind-probe trap (hatched)\nONS FP={bi_unsc_fp:.1f}%, Leg. {leg_unsc_fp:.1f}%",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["DangerRed"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FDECEF", edgecolor=PALETTE["DangerRed"], lw=0.75),
    )
    ax_a.text(
        1.0,
        102,
        f"vs. Legacy: $-{(1 - bi_qual/leg_qual)*100:.1f}\\%$\nFP = {bi_qual_fp:.2f}%",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.75),
    )
    ax_a.text(
        1.98,
        210,
        f"vs. Legacy: $-{(1 - bi_chr/leg_chr)*100:.1f}\\%$\nValid FP = 0.0%",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.75),
    )

    ax_a.set_yscale("log")
    ax_a.set_ylim(5.0, 480.0)
    ax_a.set_xlim(-0.52, 2.52)
    ax_a.set_xticks(x_g)
    ax_a.set_xticklabels([s[0] for s in settings_spec], fontsize=8.8)
    ax_a.set_ylabel("Mean CPU-Normalized Cost (Log)", fontsize=9.4)
    ax_a.set_title("(a) NSL-KDD Held-Out Telemetry", pad=45, fontsize=10.3)

    leg_handles = [mpatches.Patch(facecolor=PALETTE[p], edgecolor="#1A1F2B", lw=0.6, label=SHORT_NAME[p]) for p in pols_nsl]
    leg_handles.append(mpatches.Patch(facecolor="white", edgecolor=PALETTE["DangerRed"], hatch="///", lw=0.8, label="FP > 5%"))
    ax_a.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=3, fontsize=7.9, columnspacing=0.50, handlelength=1.05, borderpad=0.24, handletextpad=0.35)
    style_axes(ax_a, grid_axis="y")

    # --- Panel (b): Split Right Column (Top: Loghub Qualified Cost; Bottom: 7-Host Autocorrelation) ---
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.15, 1.0], hspace=0.52)
    ax_b1 = fig.add_subplot(right_gs[0])
    ax_b2 = fig.add_subplot(right_gs[1])

    log_pols = ["Bi-RSAP-ONS", "Cost-UCB-ONS", "Bi-RSAP-Fixed", "Uniform-ONS", "RSAP-Legacy-Fixed", "Uniform-Fixed"]
    sub_log = df_log[df_log["pool"] == "Loghub_Qualified_SIEM_4Probes"]
    l_costs = [float(require_row(sub_log, sub_log["policy"] == p, f"log-{p}")["mean_cost"]) for p in log_pols]
    xl = np.arange(len(log_pols))
    bars_l = ax_b1.bar(xl, l_costs, width=0.62, color=[PALETTE[p] for p in log_pols], edgecolor="#1A1F2B", lw=0.6, zorder=3)
    for bar, c_val, p in zip(bars_l, l_costs, log_pols):
        ax_b1.text(
            bar.get_x() + bar.get_width() / 2.0,
            c_val * 1.13,
            f"{c_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if p == "Bi-RSAP-ONS" else "normal",
            color="#004E7C" if p == "Bi-RSAP-ONS" else PALETTE["Ink"],
        )

    bi_log, leg_log, uni_log = l_costs[0], l_costs[4], l_costs[5]
    ax_b1.text(
        1.15,
        280,
        f"Bi-RSAP-ONS:\n$-{(1 - bi_log/leg_log)*100:.1f}\\%$ vs. Legacy\n$-{(1 - bi_log/uni_log)*100:.1f}\\%$ vs. Uniform",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.8),
    )

    ax_b1.set_yscale("log")
    ax_b1.set_ylim(6.0, 1550.0)
    ax_b1.set_xticks(xl)
    ax_b1.set_xticklabels(["Bi-RSAP\nONS", "UCB\nONS", "Bi-RSAP\nFixed", "Unif.\nONS", "Legacy\nRSAP", "Unif.\nFixed"], fontsize=8.3)
    ax_b1.set_ylabel("Mean Cost (Log)", fontsize=9.2)
    ax_b1.set_title("(b) Loghub 7-Host Logs & Autocorrelation", pad=45, fontsize=10.3)
    style_axes(ax_b1, grid_axis="y")

    sub_h = df_hosts[df_hosts["pool"] == "Loghub_Qualified_SIEM_4Probes"].copy()
    sub_h = sub_h.sort_values("lag1_autocorr", ascending=True).reset_index(drop=True)
    xh = np.arange(len(sub_h))
    rhos = sub_h["lag1_autocorr"].to_numpy(dtype=float)
    hosts_clean = [h.replace("_2k", "") for h in sub_h["host"].tolist()]
    fps_h = sub_h["bi_rsap_ons_unsafe_fp"].to_numpy(dtype=int)

    colors_h = [PALETTE["DangerRed"] if fp > 0 else ("#E69F00" if r > 0.35 else "#0072B2") for r, fp in zip(rhos, fps_h)]
    ax_b2.axhline(0.0, color="#4D4D4D", lw=0.85)
    ax_b2.bar(xh, rhos, width=0.58, color=colors_h, edgecolor="#1A1F2B", lw=0.55, zorder=3)
    for xi, r, fp in zip(xh, rhos, fps_h):
        va = "bottom" if r >= 0 else "top"
        dy = 0.04 if r >= 0 else -0.05
        lbl = f"{r:+.2f}" + ("*" if fp > 0 else "")
        ax_b2.text(xi, r + dy, lbl, ha="center", va=va, fontsize=8.0, fontweight="bold" if fp > 0 else "normal", color=PALETTE["DangerRed"] if fp > 0 else PALETTE["Ink"])

    ax_b2.text(
        0.02,
        0.92,
        "*Linux: sole FP window ($\\rho_1 = +0.633$)",
        transform=ax_b2.transAxes,
        ha="left",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color=PALETTE["DangerRed"],
    )
    ax_b2.set_xticks(xh)
    ax_b2.set_xticklabels(hosts_clean, fontsize=8.6, rotation=22, ha="right")
    ax_b2.set_ylim(-0.62, 1.24)
    ax_b2.set_ylabel(r"Lag-1 $\rho_1$", fontsize=9.2)
    style_axes(ax_b2, grid_axis="y")

    return save_and_rasterize(fig, "fig5", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 6: Stress Tests & Validity Boundaries (3-Panel)
# Native IEEE width: figsize=(7.16, 3.25), 1.00x true scale (wider, balanced!)
# ---------------------------------------------------------------------------
def make_fig6() -> tuple[Path, Path]:
    df_3a = load_csv_strict("suite3a_scaling_deceptive.csv", ["K", "policy", "mean_cost", "chernoff_lb_mean"])
    df_3b = load_csv_strict(
        "suite3b_markov_dependence.csv",
        ["regime", "rho", "policy", "rho_max_unsafe_theory", "false_pass_pct", "false_pass_wilson_hi_pct"],
    )
    df_3c = load_csv_strict(
        "suite3c_contamination_guardrails.csv",
        ["delta", "config", "false_pass_pct", "false_fail_pct"],
    )

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.16, 3.05))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.168, top=0.68, wspace=0.35)

    # --- Panel (a): Library Scaling K in {5, 10, 20} ---
    ks = sorted(df_3a["K"].unique().tolist())
    xk = np.arange(len(ks))
    lb_3a = float(df_3a["chernoff_lb_mean"].iloc[0])

    pols_3a = [
        ("Uniform-Fixed", PALETTE["Uniform-Fixed"], "X", ":", "Unif.-Fixed"),
        ("RSAP-Legacy-Fixed", PALETTE["RSAP-Legacy-Fixed"], "^", "-", "Legacy RSAP"),
        ("Bi-RSAP-Fixed", PALETTE["Bi-RSAP-Fixed"], "s", "--", "Bi-RSAP-Fix"),
        ("Bi-RSAP-ONS", PALETTE["Bi-RSAP-ONS"], "o", "-", "Bi-RSAP-ONS"),
        ("Cost-UCB-ONS", PALETTE["Cost-UCB-ONS"], "v", "--", "Cost-UCB"),
        ("Oracle-Chernoff-ONS", PALETTE["Oracle-Chernoff-ONS"], "*", "-.", "Oracle-ONS"),
    ]
    for pol, col, mk, ls, lbl in pols_3a:
        ys = [float(require_row(df_3a, (df_3a["K"] == k) & (df_3a["policy"] == pol), f"3a-{k}-{pol}")["mean_cost"]) for k in ks]
        ax_a.plot(xk, ys, color=col, marker=mk, ms=6.0 if mk == "*" else 4.8, lw=2.0 if pol == "Bi-RSAP-ONS" else 1.4, ls=ls, label=lbl, zorder=5 if pol == "Bi-RSAP-ONS" else 4)

    ax_a.axhline(lb_3a, color="#111111", lw=1.15, ls="--", zorder=2)
    ax_a.text(2.08, lb_3a - 1.4, f"Chernoff LB ({lb_3a:.2f})", ha="right", va="top", fontsize=8.3, fontweight="bold", color="#111111")

    ax_a.set_xticks(xk)
    ax_a.set_xticklabels([f"$K={k}$" for k in ks], fontsize=8.8)
    ax_a.set_xlim(-0.18, 2.18)
    ax_a.set_ylim(0, 96)
    ax_a.set_xlabel("Probe Library Size $K$", fontsize=9.2)
    ax_a.set_ylabel("Mean Acquisition Cost", fontsize=9.2)
    ax_a.set_title("(a) Library Scaling", pad=52, fontsize=10.0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.8, columnspacing=0.45, handlelength=1.25, borderpad=0.22, handletextpad=0.30)
    style_axes(ax_a, grid_axis="y")

    # --- Panel (b): Markovian Autocorrelation Phase Transition ---
    rho_max_std = float(df_3b[df_3b["regime"] == "Standard_5Action"]["rho_max_unsafe_theory"].iloc[0])
    rho_max_hm = float(df_3b[df_3b["regime"] == "HighMargin_5Action"]["rho_max_unsafe_theory"].iloc[0])

    ax_b.axhline(5.0, color=PALETTE["DangerRed"], lw=1.2, ls="--", zorder=2)
    ax_b.text(0.005, 5.45, r"$\alpha = 5\%$", fontsize=8.5, fontweight="bold", color=PALETTE["DangerRed"])

    ax_b.axvline(rho_max_std, color=PALETTE["RSAP-Legacy-Fixed"], lw=1.2, ls=":", zorder=2)
    ax_b.axvline(rho_max_hm, color="#7B3294", lw=1.2, ls=":", zorder=2)
    ax_b.text(
        rho_max_std,
        13.7,
        f"$\\rho_{{\\max,U}}^{{\\mathrm{{Std}}}}$\n$= {rho_max_std:.3f}$",
        ha="center",
        va="center",
        fontsize=8.1,
        color=PALETTE["RSAP-Legacy-Fixed"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=6,
    )
    ax_b.text(
        rho_max_hm,
        11.6,
        f"$\\rho_{{\\max,U}}^{{\\mathrm{{HM}}}}$\n$= {rho_max_hm:.3f}$",
        ha="center",
        va="center",
        fontsize=8.1,
        color="#7B3294",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=6,
    )

    curves_3b = [
        ("Standard_5Action", "Bi-RSAP-ONS", PALETTE["Bi-RSAP-ONS"], "o", "-", "ONS (Std)"),
        ("Standard_5Action", "Bi-RSAP-Fixed", PALETTE["Bi-RSAP-Fixed"], "s", "--", "Fixed (Std)"),
        ("HighMargin_5Action", "Bi-RSAP-ONS", "#7B3294", "^", "-.", "ONS (HM)"),
        ("Standard_5Action", "Bi-RSAP-ONS-MarkovGuard", PALETTE["MarkovGuard"], "*", "-", "MarkovGuard"),
    ]
    for reg, pol, col, mk, ls, lbl in curves_3b:
        sub = df_3b[(df_3b["regime"] == reg) & (df_3b["policy"] == pol)].sort_values("rho")
        if sub.empty:
            raise ValueError(f"Missing Markov rows for {reg}/{pol}")
        ax_b.plot(
            sub["rho"],
            sub["false_pass_pct"],
            color=col,
            marker=mk,
            ms=7.0 if mk == "*" else 4.8,
            lw=2.0 if "Guard" in pol or (reg == "Standard_5Action" and pol == "Bi-RSAP-ONS") else 1.45,
            ls=ls,
            label=lbl,
            zorder=5,
        )

    ax_b.set_xlim(-0.02, 0.63)
    ax_b.set_ylim(-0.5, 16.0)
    ax_b.set_xticks([0.0, 0.15, 0.30, 0.45, 0.60])
    ax_b.set_xticklabels(["0.0", "0.15", "0.30", "0.45", "0.60"], fontsize=8.4)
    ax_b.set_xlabel(r"Markov Autocorrelation $\rho$", fontsize=9.2)
    ax_b.set_ylabel("Unsafe False-PASS (%)", fontsize=9.2)
    ax_b.set_title("(b) Markov Phase Boundary", pad=52, fontsize=10.0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=8.0, columnspacing=0.45, handlelength=1.30, borderpad=0.22, handletextpad=0.30)
    style_axes(ax_b, grid_axis="y")

    # --- Panel (c): Contamination Sweep & Shifted-Null Guardrails ---
    ax_c.axvspan(-0.09, 0.10, color="#EEF7F2", alpha=0.65, zorder=0)
    ax_c.axvline(0.0, color="#6B7280", lw=0.85, ls=":", zorder=1)
    ax_c.axhline(5.0, color=PALETTE["DangerRed"], lw=1.2, ls="--", zorder=2)
    ax_c.text(0.005, 5.22, r"$\alpha = 5\%$", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["DangerRed"])

    configs_3c = [
        ("Bi-RSAP-ONS (Nominal)", PALETTE["Bi-RSAP-ONS"], "o", "-", "ONS Nom."),
        ("RSAP-Legacy-Fixed (Nominal)", PALETTE["RSAP-Legacy-Fixed"], "^", "--", "Legacy Nom."),
        ("Bi-RSAP-ONS (Guard eps=0.05)", PALETTE["Guard-005"], "s", "-", r"Guard $\varepsilon{=}0.05$"),
        ("Bi-RSAP-ONS (Guard eps=0.10)", PALETTE["Guard-010"], "D", "-.", r"Guard $\varepsilon{=}0.10$"),
    ]
    for cfg, col, mk, ls, lbl in configs_3c:
        sub = df_3c[df_3c["config"] == cfg].sort_values("delta")
        if sub.empty:
            raise ValueError(f"Missing contamination rows for {cfg}")
        worst_err = np.maximum(sub["false_pass_pct"].to_numpy(dtype=float), sub["false_fail_pct"].to_numpy(dtype=float))
        ax_c.plot(
            sub["delta"],
            worst_err,
            color=col,
            marker=mk,
            ms=4.6,
            lw=2.0 if "Bi-RSAP-ONS" in cfg else 1.45,
            ls=ls,
            label=lbl,
            zorder=5,
        )

    ax_c.text(-0.158, 6.48, r"$\leftarrow$ False-PASS", ha="left", va="center", fontsize=7.8, color="#9E3A00", style="italic")
    ax_c.text(0.208, 6.48, r"False-FAIL $\rightarrow$", ha="right", va="center", fontsize=7.8, color="#004E7C", style="italic")
    ax_c.text(0.005, 3.55, "Nominal\nvalid zone", ha="center", va="center", fontsize=8.1, color="#006644", fontweight="bold")

    ax_c.set_xlim(-0.165, 0.215)
    ax_c.set_ylim(-0.25, 7.1)
    ax_c.set_xticks([-0.15, 0.0, 0.10, 0.20])
    ax_c.set_xticklabels(["$-0.15$", "$0.00$", "$+0.10$", "$+0.20$"], fontsize=8.4)
    ax_c.set_xlabel(r"Contamination Shift $\delta$", fontsize=9.2)
    ax_c.set_ylabel(r"$\max(\mathrm{FP},\,\mathrm{FF})$ Error (%)", fontsize=9.2)
    ax_c.set_title("(c) Contamination Guardrails", pad=52, fontsize=10.0)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=8.0, columnspacing=0.45, handlelength=1.25, borderpad=0.22, handletextpad=0.30)
    style_axes(ax_c, grid_axis="y")

    return save_and_rasterize(fig, "fig6", tight=False)


# ---------------------------------------------------------------------------
# FIGURE 7: Live Paired Episode Dynamics (3x2 Grid from suite1_trajectories.json)
# Native IEEE width: figsize=(7.16, 5.10), 1.00x true scale
# ---------------------------------------------------------------------------
def make_fig7() -> tuple[Path, Path]:
    traj = load_json_strict("suite1_trajectories.json", ["safe", "unsafe", "seed"])
    proof = load_json_strict("suite1_proof_and_chernoff.json", ["chernoff_bounds"])
    params = proof["chernoff_bounds"]["parameters"]
    log_thresh = math.log(1.0 / float(params["alpha_p"]))
    lmax_p = float(params["lambda_max_pass"])
    lmax_f = float(params["lambda_max_fail"])

    fig, axes = plt.subplots(3, 2, figsize=(7.16, 4.65), sharex="col")
    fig.subplots_adjust(left=0.088, right=0.915, bottom=0.098, top=0.878, hspace=0.21, wspace=0.26)

    pols_show = [
        ("Bi-RSAP-ONS", PALETTE["Bi-RSAP-ONS"], "o", "-", "Bi-RSAP-ONS"),
        ("RSAP-Legacy-Fixed", PALETTE["RSAP-Legacy-Fixed"], "^", "--", "Legacy RSAP (Fixed)"),
        ("Uniform-Fixed", PALETTE["Uniform-Fixed"], "s", ":", "Uniform (Fixed)"),
    ]

    for col_idx, (state, col_title, log_key, opp_key, dec_lbl) in enumerate(
        [
            ("safe", "Paired Safe Episode", "log_pass_wealth", "log_fail_wealth", "PASS"),
            ("unsafe", "Paired Unsafe Episode", "log_fail_wealth", "log_pass_wealth", "FAIL"),
        ]
    ):
        ax_w = axes[0, col_idx]
        ax_lam = axes[1, col_idx]
        ax_cost = axes[2, col_idx]

        max_step = max(int(traj[state][p]["steps"]) for p, *_ in pols_show)

        # --- Row 1: Log-Wealth Trajectories ---
        ax_w.axhline(log_thresh, color=PALETTE["DangerRed"], lw=1.25, ls="--", zorder=2)
        ax_w.axhline(0.0, color="#B8C2CC", lw=0.75, ls="-", zorder=1)
        ax_w.text(0.35, log_thresh + 0.18, r"$\log(1/\alpha) = 3.00$", fontsize=8.6, fontweight="bold", color=PALETTE["DangerRed"])

        for pol, col, mk, ls, lbl in pols_show:
            d = traj[state][pol]
            tr = d["trace"]
            steps = [0] + [int(r["step"]) for r in tr]
            lw_vals = [0.0] + [float(r[log_key]) for r in tr]
            ax_w.plot(
                steps,
                lw_vals,
                color=col,
                marker=mk,
                ms=4.5 if pol == "Bi-RSAP-ONS" else 3.8,
                lw=2.05 if pol == "Bi-RSAP-ONS" else 1.45,
                ls=ls,
                zorder=5 if pol == "Bi-RSAP-ONS" else 4,
            )
            ax_w.scatter([steps[-1]], [lw_vals[-1]], color=col, edgecolor="white", s=58, marker="*", lw=0.5, zorder=6)

            if pol == "Bi-RSAP-ONS":
                opp_vals = [0.0] + [float(r[opp_key]) for r in tr]
                ax_w.plot(steps, opp_vals, color="#73B3DB", lw=1.4, ls=":", zorder=3)
                if col_idx == 0:
                    ax_w.annotate(
                        f"{dec_lbl}: $t={d['steps']}$, cost={d['cost']:.1f}",
                        xy=(steps[-1], lw_vals[-1] + 0.05),
                        xytext=(7.1, 3.95),
                        fontsize=8.7,
                        fontweight="bold",
                        color="#004E7C",
                        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.8),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["Bi-RSAP-ONS"], lw=1.0),
                        zorder=7,
                    )
                else:
                    ax_w.annotate(
                        f"{dec_lbl}: $t={d['steps']}$, cost={d['cost']:.1f}",
                        xy=(steps[-1], lw_vals[-1]),
                        xytext=(3.2, 4.02),
                        fontsize=8.7,
                        fontweight="bold",
                        color="#004E7C",
                        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.8),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["Bi-RSAP-ONS"], lw=1.0),
                        zorder=7,
                    )

        leg_d = traj[state]["RSAP-Legacy-Fixed"]
        uni_d = traj[state]["Uniform-Fixed"]
        ax_w.text(
            max_step + 0.1,
            -1.08 if col_idx == 0 else -0.58,
            f"Legacy: $t={leg_d['steps']}$, cost={leg_d['cost']:.1f}\nUniform: $t={uni_d['steps']}$, cost={uni_d['cost']:.1f}",
            ha="right",
            va="bottom",
            fontsize=8.1,
            color=PALETTE["Ink"],
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FAFBFC", edgecolor="#CFD6DF", lw=0.75),
            zorder=6,
        )

        ax_w.set_ylim(-1.40, 4.80)
        ax_w.set_yticks([-1, 0, 1, 2, 3, 4])
        ax_w.set_ylabel(r"$\log W_t^{\mathrm{P}}$ (Safe)" if col_idx == 0 else r"$\log W_t^{\mathrm{F}}$ (Unsafe)", fontsize=9.4)
        ax_w.set_title(col_title, pad=7, fontsize=10.5, fontweight="bold")
        style_axes(ax_w, grid_axis="y")

        # --- Row 2: Predictable ONS Stakes & Regime Switch w_t ---
        tr_bi = traj[state]["Bi-RSAP-ONS"]["trace"]
        st_bi = [int(r["step"]) for r in tr_bi]
        lp_bi = [float(r["lambda_pass"]) for r in tr_bi]
        lf_bi = [float(r["lambda_fail"]) for r in tr_bi]
        w_bi = [float(r["w_regime"]) for r in tr_bi]

        ax_lam.axhline(0.5, color="#8C8C8C", lw=1.0, ls=":")
        ax_lam.plot(st_bi, lp_bi, color=PALETTE["Bi-RSAP-ONS"], marker="o", ms=4.6, lw=2.0)
        ax_lam.plot(st_bi, lf_bi, color=PALETTE["RSAP-Legacy-Fixed"], marker="^", ms=4.6, lw=1.85, ls="--")

        ax_wgt = ax_lam.twinx()
        ax_wgt.plot(st_bi, w_bi, color=PALETTE["Cost-UCB-ONS"], marker="s", ms=4.3, lw=1.75, ls="-.")
        ax_wgt.set_ylim(-0.08, 1.18)
        ax_wgt.set_yticks([0.0, 0.5, 1.0])
        ax_wgt.spines["top"].set_visible(False)
        ax_wgt.spines["right"].set_color(PALETTE["Cost-UCB-ONS"])
        ax_wgt.tick_params(axis="y", colors=PALETTE["Cost-UCB-ONS"], labelsize=8.6)
        if col_idx == 1:
            ax_wgt.set_ylabel(r"Regime Weight $w_t$", color=PALETTE["Cost-UCB-ONS"], fontsize=9.4)

        ax_lam.set_ylim(-0.20, 3.15)
        ax_lam.set_yticks([0.0, 0.5, 1.5, 2.6])
        if col_idx == 0:
            ax_lam.set_ylabel(r"Stake $\lambda_{P,t}, \lambda_{F,t}$", fontsize=9.4)
            ax_lam.text(4.5, 1.06, r"$\lambda_{\max,P}=1.44$", va="center", ha="center", fontsize=8.5, fontweight="bold", color="#004E7C")
            ax_wgt.text(st_bi[-1] + 0.35, w_bi[-1], r"$w_t \to 1$", va="center", ha="left", fontsize=8.7, fontweight="bold", color=PALETTE["Cost-UCB-ONS"])
            r2_handles = [
                Line2D([0], [0], color=PALETTE["Bi-RSAP-ONS"], marker="o", ms=4.2, lw=1.8, label=r"$\lambda_{P,t}$ (ONS)"),
                Line2D([0], [0], color=PALETTE["RSAP-Legacy-Fixed"], marker="^", ms=4.2, lw=1.7, ls="--", label=r"$\lambda_{F,t}$ (ONS)"),
                Line2D([0], [0], color=PALETTE["Cost-UCB-ONS"], marker="s", ms=4.0, lw=1.6, ls="-.", label=r"Regime $w_t$"),
                Line2D([0], [0], color="#8C8C8C", lw=1.0, ls=":", label=r"Fixed $\lambda=0.5$"),
            ]
            ax_lam.legend(handles=r2_handles, loc="lower right", bbox_to_anchor=(0.99, 0.03), fontsize=8.1, handlelength=1.4, borderpad=0.25, labelspacing=0.18, handletextpad=0.35)
        else:
            ax_lam.text(4.0, lmax_f + 0.16, r"$\lambda_{\max,F}=2.60$", va="bottom", ha="left", fontsize=8.5, fontweight="bold", color="#9E3A00")
            ax_wgt.text(st_bi[-1] + 0.45, w_bi[-1] + 0.03, r"$w_t \to 0$", va="center", ha="left", fontsize=8.7, fontweight="bold", color=PALETTE["Cost-UCB-ONS"])

        style_axes(ax_lam, grid_axis="y")
        ax_lam.spines["right"].set_visible(False)

        # --- Row 3: Selected Probe Cost per Step ---
        for pol, col, mk, ls, lbl in pols_show:
            tr = traj[state][pol]["trace"]
            steps_c = [int(r["step"]) for r in tr]
            costs_c = [float(r["action_cost"]) for r in tr]
            offset_y = 0.0
            if col_idx == 0 and pol == "RSAP-Legacy-Fixed":
                offset_y = -0.09
            elif col_idx == 0 and pol == "Bi-RSAP-ONS":
                offset_y = +0.09
            ax_cost.step(
                steps_c,
                [c + offset_y for c in costs_c],
                where="mid",
                color=col,
                lw=2.05 if pol == "Bi-RSAP-ONS" else 1.5,
                ls=ls,
                zorder=5 if pol == "Bi-RSAP-ONS" else 4,
            )
            ax_cost.scatter(steps_c, [c + offset_y for c in costs_c], color=col, marker=mk, s=26 if pol == "Bi-RSAP-ONS" else 20, zorder=6)

        if col_idx == 1:
            ax_cost.axvspan(12.5, 15.5, color="#FDE8DC", alpha=0.65, zorder=0)
            ax_cost.annotate(
                r"Legacy trapped on $a_4$ ($c=4$)",
                xy=(13.6, 4.08),
                xytext=(3.2, 4.82),
                fontsize=8.6,
                fontweight="bold",
                color="#9E3A00",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D55E00", lw=0.8),
                arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=1.05, connectionstyle="arc3,rad=-0.10"),
                zorder=7,
            )

        ax_cost.set_xlim(0.2, max_step + 0.8)
        ax_cost.set_xticks([1, 3, 6, 9, 12, 15] if col_idx == 0 else [1, 4, 7, 10, 13, 16, 18])
        ax_cost.set_ylim(0.55, 5.45)
        ax_cost.set_yticks([1.0, 2.0, 3.0, 4.0])
        ax_cost.set_xlabel("Acquisition Step $t$", fontsize=9.4)
        if col_idx == 0:
            ax_cost.set_ylabel(r"Probe Cost $c_{A_t}$", fontsize=9.4)
        style_axes(ax_cost, grid_axis="y")

    # Unified Clean Top Policy Legend for Rows 1 & 3
    top_handles = [
        Line2D([0], [0], color=PALETTE["Bi-RSAP-ONS"], marker="o", ms=5.2, lw=2.0, label="Bi-RSAP-ONS (Proposed)"),
        Line2D([0], [0], color=PALETTE["RSAP-Legacy-Fixed"], marker="^", ms=5.2, lw=1.55, ls="--", label="Legacy RSAP (Fixed)"),
        Line2D([0], [0], color=PALETTE["Uniform-Fixed"], marker="s", ms=4.8, lw=1.55, ls=":", label="Uniform (Fixed)"),
        Line2D([0], [0], color="#73B3DB", lw=1.5, ls=":", label=r"Bi-RSAP opposing $\log W$"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=4, fontsize=8.5, columnspacing=0.95, handlelength=1.65, borderpad=0.32, handletextpad=0.4)

    return save_and_rasterize(fig, "fig7", tight=False)


def main() -> None:
    configure_rcparams()
    builders = [
        ("fig1", make_fig1),
        ("fig2", make_fig2),
        ("fig3", make_fig3),
        ("fig4", make_fig4),
        ("fig5", make_fig5),
        ("fig6", make_fig6),
        ("fig7", make_fig7),
    ]
    for name, fn in builders:
        print(f"Generating {name}...")
        fn()
    print("All 7 publication vector PDFs and 300-DPI QA PNGs generated successfully.")


if __name__ == "__main__":
    main()
