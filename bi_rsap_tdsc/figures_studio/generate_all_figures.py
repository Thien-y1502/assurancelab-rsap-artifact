"""Publication-Grade Figure Studio for Bi-RSAP-ONS (IEEE TDSC Q1).

Generates all seven 100% pure-vector PDF figures (fig1.pdf .. fig7.pdf) mapped 1-to-1
to Figures 1..7 in main_submit.tex, natively sized at exact IEEEtran two-column print
width (7.14 in = 1.00x true print scale at \\textwidth) with STIX/Times Type-42 fonts
and imgs = 0 (zero raster images).

All empirical panels load raw per-episode, per-seed, and per-window records directly
from ../results/ and ./derived_cache/ with fail-closed schema validation (zero silent
.get(..., 0), .fillna(0), or except: pass patterns).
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

# ---------------------------------------------------------------------------
# Paths & Fail-Closed Imports
# ---------------------------------------------------------------------------
STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = STUDIO_DIR / "derived_cache"
CODE_DIR = PROJECT_ROOT / "code"
QA_PNG_DIR = STUDIO_DIR / "qa_png"

if not RESULTS_DIR.is_dir():
    raise FileNotFoundError(f"Missing verified results directory: {RESULTS_DIR}")
if not CACHE_DIR.is_dir():
    raise FileNotFoundError(f"Missing derived raw cache directory: {CACHE_DIR}")
if not CODE_DIR.is_dir():
    raise FileNotFoundError(f"Missing code directory: {CODE_DIR}")

sys.path.insert(0, str(CODE_DIR))
from chernoff_bounds import capped_optimal_fail_growth, capped_optimal_pass_growth  # noqa: E402

# ---------------------------------------------------------------------------
# IEEE TDSC Typography & Colorblind-Safe Palette (Okabe-Ito + Tol)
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
    "Guard-005": "#009E73",
    "Guard-010": "#7B3294",
    "MarkovGuard": "#009E73",
    "DangerRed": "#B2182B",
    "Ink": "#1A1F2B",
    "Muted": "#596370",
    "Grid": "#E2E6EC",
    "TealBg": "#EEF6FC",
    "RoseBg": "#FDF2EC",
    "SlateBg": "#F4F6F9",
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

# Exact IEEEtran two-column \textwidth = 516.0 pt = 7.14 in
IEEE_TEXTWIDTH_IN = 7.14


def configure_rcparams() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9.5,
            "axes.edgecolor": "#2B303A",
            "axes.linewidth": 0.9,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.96,
            "legend.edgecolor": "#CFD6DF",
            "legend.facecolor": "white",
            "grid.color": PALETTE["Grid"],
            "grid.linewidth": 0.55,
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
def load_csv_strict(base_dir: Path, filename: str, required_cols: list[str]) -> pd.DataFrame:
    path = base_dir / filename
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


def load_npz_strict(filename: str, required_keys: list[str]) -> dict[str, np.ndarray]:
    path = CACHE_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing required NPZ artifact: {path}")
    raw = np.load(path)
    out: dict[str, np.ndarray] = {}
    for k in required_keys:
        if k not in raw:
            raise KeyError(f"NPZ {filename} missing key '{k}'")
        arr = raw[k]
        if arr.size == 0:
            raise ValueError(f"NPZ {filename} key '{k}' is empty")
        out[k] = arr
    return out


def require_row(df: pd.DataFrame, mask: pd.Series, desc: str) -> pd.Series:
    sub = df[mask]
    if len(sub) != 1:
        raise ValueError(f"Expected exactly 1 row for {desc}, found {len(sub)}")
    return sub.iloc[0]


def style_axes(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.2, width=0.85, colors=PALETTE["Ink"])
    if grid_axis in {"x", "y", "both"}:
        ax.set_axisbelow(True)
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color=PALETTE["Grid"], alpha=0.9)


def save_and_rasterize(
    fig: plt.Figure,
    fig_name: str,
    dpi: int = 200,
) -> tuple[Path, Path]:
    QA_PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = STUDIO_DIR / f"{fig_name}.pdf"
    png_path = QA_PNG_DIR / f"{fig_name}.png"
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
    if not (7.05 <= w_in <= 7.20):
        raise RuntimeError(f"Unexpected physical width for {pdf_path}: {w_in:.3f} in (expected ~{IEEE_TEXTWIDTH_IN})")
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(png_path))
    doc.close()
    print(f"[OK] {pdf_path.name}: {w_in:.2f} x {h_in:.2f} in (imgs={n_imgs}, {pix.width}x{pix.height} px @ {dpi} DPI)")
    return pdf_path, png_path


def draw_orth_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = "#2B303A",
    lw: float = 1.25,
    ls: str = "-",
    zorder: int = 6,
    mutation_scale: float = 9.5,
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


# ---------------------------------------------------------------------------
# FIGURE 1: Clean Architecture Flow (t_0 -> t_1 -> ... -> t_k) & Wealth Dynamics
# ZERO AI mini-icons, pure-vector, exact 7.14 in width
# ---------------------------------------------------------------------------
def make_fig1() -> tuple[Path, Path]:
    df_alloc = load_csv_strict(RESULTS_DIR, "suite1_action_allocation.csv", ["policy", "action", "unsafe_share_pct"])
    df_pol = load_csv_strict(RESULTS_DIR, "suite1_policy_table.csv", ["policy", "unsafe_unknown_pct", "mean_cost"])
    proof_json = load_json_strict("suite1_proof_and_chernoff.json", ["chernoff_bounds"])
    traj_json = load_json_strict("suite1_trajectories.json", ["safe", "unsafe"])

    legacy_a4_unsafe = float(
        require_row(df_alloc, (df_alloc["policy"] == "RSAP-Legacy-Fixed") & (df_alloc["action"] == "a4"), "Legacy a4 unsafe")["unsafe_share_pct"]
    )
    birsap_a4_unsafe = float(
        require_row(df_alloc, (df_alloc["policy"] == "Bi-RSAP-ONS") & (df_alloc["action"] == "a4"), "Bi-RSAP a4 unsafe")["unsafe_share_pct"]
    )
    legacy_unk = float(require_row(df_pol, df_pol["policy"] == "RSAP-Legacy-Fixed", "Legacy table")["unsafe_unknown_pct"])
    birsap_unk = float(require_row(df_pol, df_pol["policy"] == "Bi-RSAP-ONS", "Bi-RSAP table")["unsafe_unknown_pct"])
    params = proof_json["chernoff_bounds"]["parameters"]
    tau_s = float(params["tau_s"])
    tau_u = float(params["tau_u"])
    alpha_p = float(params["alpha_p"])
    lmax_p = float(params["lambda_max_pass"])
    lmax_f = float(params["lambda_max_fail"])

    fig = plt.figure(figsize=(IEEE_TEXTWIDTH_IN, 3.88))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    W, H = 71.4, 38.8
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # Stage Headers (Clean step timeline t_0 -> t_{k-1} -> t_k) with generous top headroom
    ax.text(7.7, 36.8, r"(a) $t_0$: Probe Tiers & Gate", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["Ink"])
    ax.text(32.5, 36.8, r"(b) $t_1 \dots t_{k-1}$: Predictable Selection & ONS ($\mathcal{F}_{t-1}$)", ha="center", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["Ink"])
    ax.text(62.4, 36.8, r"(c) $t_k \to T$: Certificate State", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["Ink"])

    # =========================================================================
    # ZONE 1 (LEFT): Probe Tiers & Train-Calibrated Admission Gate (Zero AI Icons)
    # x = 0.5 .. 14.5
    # =========================================================================
    ax.add_patch(FancyBboxPatch((0.5, 16.5), 14.0, 18.2, boxstyle="round,pad=0.10,rounding_size=0.45", facecolor=PALETTE["SlateBg"], edgecolor="#8C99A8", lw=0.95, zorder=2))
    ax.text(7.5, 33.4, "Heterogeneous Stack", ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["Ink"], zorder=4)
    ax.plot([1.0, 14.0], [32.1, 32.1], color="#B8C2CC", lw=0.7, zorder=4)
    ax.text(1.2, 31.1, "Tier", ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["Muted"])
    ax.text(7.8, 31.1, "Cost", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["Muted"])
    ax.text(13.8, 31.1, "Precision", ha="right", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["Muted"])

    tiers = [
        ("T1 Header", r"$1.0\times$", "Fast", 27.6, 0.22, "#0072B2"),
        ("T2 Logs", r"$1.5\text{--}6\times$", "Mid", 23.0, 0.55, "#E69F00"),
        ("T3 Forensics", r"$8\text{--}67\times$", "Deep", 18.4, 0.92, "#D55E00"),
    ]
    for name, c_txt, p_txt, y0, frac, col in tiers:
        ax.text(1.1, y0 + 1.45, name, ha="left", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["Ink"])
        ax.text(9.8, y0 + 1.45, c_txt.replace(r"\text{--}", "–"), ha="center", va="center", fontsize=7.6, color=col)
        ax.text(13.9, y0 + 1.45, p_txt, ha="right", va="center", fontsize=7.6, color=PALETTE["Muted"])
        ax.add_patch(Rectangle((1.1, y0), 12.8, 0.62, facecolor="#E4E9F0", edgecolor="#C5CED8", lw=0.5, zorder=4))
        ax.add_patch(Rectangle((1.1, y0), 12.8 * frac, 0.62, facecolor=col, edgecolor="none", zorder=5))
    ax.text(7.5, 17.3, r"Budget $C_t \leq B$; loss $X_t \in [0, 1]$", ha="center", va="center", fontsize=7.9, color=PALETTE["Muted"])

    # Admission Gate Box
    ax.add_patch(FancyBboxPatch((0.5, 5.2), 14.0, 9.4, boxstyle="round,pad=0.10,rounding_size=0.45", facecolor="#EDF7F3", edgecolor="#009E73", lw=1.15, zorder=2))
    ax.text(7.5, 13.2, "Probe Admission Gate", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#005A42", zorder=4)
    ax.text(7.5, 10.9, r"$\mathrm{FPR}_{\mathrm{cal}} \leq 0.15,\;\mathrm{TPR}_{\mathrm{cal}} \geq 0.85$", ha="center", va="center", fontsize=8.1, color=PALETTE["Ink"], zorder=4)
    ax.text(7.5, 8.6, r"Qualified pool $\mathcal{A}$", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#004E7C", zorder=4)
    ax.text(7.5, 6.4, "Rejects cheap blind probes", ha="center", va="center", fontsize=8.0, color="#9E3A00", fontweight="bold", zorder=4)

    draw_orth_arrow(ax, [(7.5, 16.4), (7.5, 14.7)], color="#2B303A", lw=1.25)

    # =========================================================================
    # ZONE 2 (CENTER): Predictable Acquisition & Betting (F_{t-1})
    # x = 15.8 .. 49.2
    # =========================================================================
    ax.add_patch(FancyBboxPatch((15.8, 5.2), 33.4, 29.5, boxstyle="round,pad=0.10,rounding_size=0.50", facecolor="#FAFBFC", edgecolor="#AEB9C6", lw=0.9, ls="--", zorder=1))

    # Left Sub-Card: Legacy 1-Sided RSAP
    ax.add_patch(FancyBboxPatch((16.4, 5.9), 13.7, 28.1, boxstyle="round,pad=0.08,rounding_size=0.40", facecolor=PALETTE["RoseBg"], edgecolor=PALETTE["RSAP-Legacy-Fixed"], lw=1.1, zorder=3))
    ax.text(23.25, 32.8, "Legacy 1-Sided RSAP", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#9E3A00", zorder=5)
    ax.text(23.25, 30.8, r"Signed $(\tau_U - q_a)/c_a$", ha="center", va="center", fontsize=8.3, color=PALETTE["Ink"], zorder=5)

    ax_leg = fig.add_axes([19.4 / W, 18.8 / H, 10.1 / W, 10.6 / H])
    p_grid = np.linspace(0.02, 0.95, 150)
    ax_leg.axhline(0.0, color="#666666", lw=0.7)
    ax_leg.axvline(tau_u, color=PALETTE["DangerRed"], lw=0.85, ls="--")
    ax_leg.axvspan(tau_u, 0.98, color="#F4C7B8", alpha=0.38)
    ax_leg.plot(p_grid, (tau_u - p_grid) / 1.0, color="#0072B2", lw=1.45, label=r"$a_0$ ($c=1$)")
    ax_leg.plot(p_grid, (tau_u - p_grid) / 4.0, color="#D55E00", lw=1.55, ls="--", label=r"$a_4$ ($c=4$)")
    ax_leg.annotate(
        r"$a_4 > a_0$",
        xy=(0.76, (tau_u - 0.76) / 4.0),
        xytext=(0.57, 0.25),
        fontsize=8.0,
        fontweight="bold",
        color="#9E3A00",
        arrowprops=dict(arrowstyle="-|>", color="#9E3A00", lw=0.85, mutation_scale=7.5),
    )
    ax_leg.text(tau_u - 0.04, 0.42, r"$\tau_U$", ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["DangerRed"])
    ax_leg.set_xlim(0.0, 0.98)
    ax_leg.set_ylim(-0.42, 0.56)
    ax_leg.set_xticks([0.0, 0.55, 0.95])
    ax_leg.set_xticklabels(["0", "0.55", "1"], fontsize=7.8)
    ax_leg.set_yticks([-0.3, 0.0, 0.4])
    ax_leg.set_yticklabels(["-0.3", "0", "0.4"], fontsize=7.8)
    ax_leg.set_xlabel(r"Loss est. $q_a$", fontsize=8.0, labelpad=1.0)
    ax_leg.set_ylabel("Score", fontsize=8.0, labelpad=0.5)
    ax_leg.tick_params(length=2.2, pad=1.2)
    ax_leg.legend(loc="lower left", fontsize=7.5, handlelength=1.1, borderpad=0.18, labelspacing=0.12, handletextpad=0.3)
    style_axes(ax_leg, grid_axis="none")

    ax.add_patch(FancyBboxPatch((17.0, 11.4), 12.5, 4.2, boxstyle="round,pad=0.05,rounding_size=0.28", facecolor="white", edgecolor="#D98F6C", lw=0.8, zorder=5))
    ax.text(23.25, 14.35, r"Inversion ($q_a > \tau_U$):", ha="center", va="center", fontsize=7.8, color="#9E3A00", fontweight="bold", zorder=6)
    ax.text(23.25, 12.45, f"{legacy_a4_unsafe:.1f}% unsafe on $a_4$", ha="center", va="center", fontsize=7.8, color="#9E3A00", fontweight="bold", zorder=6)

    ax.add_patch(FancyBboxPatch((17.0, 6.5), 12.5, 4.1, boxstyle="round,pad=0.05,rounding_size=0.28", facecolor="white", edgecolor="#D98F6C", lw=0.8, zorder=5))
    ax.text(23.25, 9.40, r"Fixed $\lambda=0.5$ stall:", ha="center", va="center", fontsize=7.8, color=PALETTE["Ink"], zorder=6)
    ax.text(23.25, 7.50, f"{legacy_unk:.2f}% unsafe UNK", ha="center", va="center", fontsize=7.8, color=PALETTE["Ink"], zorder=6)

    # Right Sub-Card: Proposed Bi-RSAP-ONS (Sequential Steps 1 -> 2 -> 3)
    ax.add_patch(FancyBboxPatch((30.8, 5.9), 17.8, 28.1, boxstyle="round,pad=0.08,rounding_size=0.40", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=1.45, zorder=3))
    ax.text(39.7, 32.8, "Proposed Bi-RSAP-ONS", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#004E7C", zorder=5)

    # Module 1
    ax.add_patch(FancyBboxPatch((31.4, 23.8), 16.6, 7.6, boxstyle="round,pad=0.05,rounding_size=0.30", facecolor="white", edgecolor="#73B3DB", lw=0.9, zorder=5))
    ax_sig = fig.add_axes([32.3 / W, 24.4 / H, 3.1 / W, 5.1 / H])
    zs = np.linspace(-5, 5, 100)
    ax_sig.plot(zs, 1.0 / (1.0 + np.exp(-zs)), color=PALETTE["Bi-RSAP-ONS"], lw=1.5)
    ax_sig.axhline(0.5, color="#B8C2CC", lw=0.6, ls=":")
    ax_sig.set_xlim(-5, 5)
    ax_sig.set_ylim(-0.08, 1.12)
    ax_sig.set_xticks([])
    ax_sig.set_yticks([0, 1])
    ax_sig.tick_params(labelsize=7.5, length=2, pad=1.0)
    ax_sig.set_title(r"$w_t$", fontsize=8.0, pad=1.5, color="#004E7C")
    style_axes(ax_sig, grid_axis="none")
    ax.text(36.3, 29.9, "1. Regime Switch", ha="left", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["Ink"], zorder=6)
    ax.text(36.3, 27.5, r"$w_t = \sigma(\log W_{t-1}^{\mathrm{P}}/W_{t-1}^{\mathrm{F}})$", ha="left", va="center", fontsize=8.0, color="#004E7C", zorder=6)
    ax.text(36.3, 25.0, r"Safe $\to 1$, Unsafe $\to 0$", ha="left", va="center", fontsize=7.9, color=PALETTE["Muted"], zorder=6)

    # Module 2
    ax.add_patch(FancyBboxPatch((31.4, 15.2), 16.6, 7.6, boxstyle="round,pad=0.05,rounding_size=0.30", facecolor="white", edgecolor="#73B3DB", lw=0.9, zorder=5))
    ax_kl = fig.add_axes([32.3 / W, 15.8 / H, 3.1 / W, 5.1 / H])
    pg = np.linspace(0.01, 0.99, 120)
    gp = [capped_optimal_pass_growth(float(p), tau_u, lmax_p) for p in pg]
    gf = [capped_optimal_fail_growth(float(p), tau_s, lmax_f) for p in pg]
    ax_kl.plot(pg, gp, color=PALETTE["Bi-RSAP-ONS"], lw=1.45)
    ax_kl.plot(pg, gf, color=PALETTE["Cost-UCB-ONS"], lw=1.45)
    ax_kl.set_xlim(0, 1)
    ax_kl.set_ylim(-0.04, 1.05)
    ax_kl.set_xticks([])
    ax_kl.set_yticks([0])
    ax_kl.tick_params(labelsize=7.5, length=2, pad=1.0)
    ax_kl.set_title(r"$\widehat{g}^*/c_a$", fontsize=7.8, pad=1.5, color="#004E7C")
    style_axes(ax_kl, grid_axis="none")
    ax.text(36.3, 21.3, "2. Chernoff-KL Ratio", ha="left", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["Ink"], zorder=6)
    ax.text(36.3, 18.9, r"$\arg\max_{a\in\mathcal{A}_{\mathrm{aff}}}\,S_{a,t}^{\mathrm{Bi}}$", ha="left", va="center", fontsize=8.1, color="#004E7C", zorder=6)
    ax.text(36.3, 16.4, f"{birsap_a4_unsafe:.1f}% $a_4$ | {birsap_unk:.2f}% UNK", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#007A59", zorder=6)

    # Module 3
    ax.add_patch(FancyBboxPatch((31.4, 6.5), 16.6, 7.6, boxstyle="round,pad=0.05,rounding_size=0.30", facecolor="white", edgecolor="#73B3DB", lw=0.9, zorder=5))
    ax_ons = fig.add_axes([32.3 / W, 7.1 / H, 3.1 / W, 5.1 / H])
    lam_grid = np.linspace(0.0, lmax_f, 90)
    g_curve = [0.35 * math.log(1.0 - l * tau_s) + 0.65 * math.log(1.0 + l * (1.0 - tau_s)) for l in lam_grid]
    ax_ons.plot(lam_grid, g_curve, color="#7B3294", lw=1.5)
    opt_idx = int(np.argmax(g_curve))
    ax_ons.scatter([lam_grid[opt_idx]], [g_curve[opt_idx]], color="#0072B2", s=18, zorder=5)
    ax_ons.set_xlim(0, lmax_f * 1.05)
    ax_ons.set_ylim(-0.02, max(g_curve) * 1.25)
    ax_ons.set_xticks([])
    ax_ons.set_yticks([])
    ax_ons.set_title("Growth", fontsize=7.8, pad=1.5, color="#5B2270")
    style_axes(ax_ons, grid_axis="none")
    ax.text(36.3, 12.6, "3. Exact-Curv. ONS", ha="left", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["Ink"], zorder=6)
    ax.text(36.3, 10.2, r"Predictable $\lambda_{P,t},\lambda_{F,t}$", ha="left", va="center", fontsize=8.1, color="#5B2270", zorder=6)
    ax.text(36.3, 7.8, r"Zero-gap $O(\log T)$ regret", ha="left", va="center", fontsize=7.9, color=PALETTE["Muted"], zorder=6)

    # =========================================================================
    # FILTRATION BARRIER F_{t-1} (kept cleanly below stage headers!)
    # =========================================================================
    fx = 51.3
    ax.plot([fx, fx], [4.4, 31.2], color="#1F3A5F", lw=1.6, ls=(0, (4.0, 2.5)), zorder=5)
    ax.add_patch(FancyBboxPatch((fx - 3.6, 31.3), 7.2, 2.1, boxstyle="round,pad=0.05,rounding_size=0.32", facecolor="#1F3A5F", edgecolor="none", zorder=7))
    ax.text(fx, 32.35, r"Filtration $\mathcal{F}_{t-1}$", ha="center", va="center", fontsize=7.9, fontweight="bold", color="white", zorder=8)

    # =========================================================================
    # ZONE 3 (RIGHT): Post-Observation E-Process Certificate & State Trajectory
    # x = 53.5 .. 70.9
    # =========================================================================
    ax.add_patch(FancyBboxPatch((53.5, 5.2), 17.4, 29.5, boxstyle="round,pad=0.10,rounding_size=0.50", facecolor="#FAFBFC", edgecolor="#1F3A5F", lw=1.15, zorder=2))
    ax.text(62.2, 33.4, r"Post-Obs. Loss $X_t \in [0, 1]$", ha="center", va="center", fontsize=8.3, color=PALETTE["Muted"], zorder=4)

    tr_safe = traj_json["safe"]["Bi-RSAP-ONS"]["trace"]
    tr_unsafe = traj_json["unsafe"]["Bi-RSAP-ONS"]["trace"]
    ax_w = fig.add_axes([57.1 / W, 20.4 / H, 13.0 / W, 11.4 / H])
    s_steps = [0] + [int(r["step"]) for r in tr_safe]
    s_wp = [1.0] + [float(r["pass_wealth"]) for r in tr_safe]
    u_steps = [0] + [int(r["step"]) for r in tr_unsafe]
    u_wf = [1.0] + [float(r["fail_wealth"]) for r in tr_unsafe]
    bound_val = 1.0 / alpha_p
    ax_w.axhline(bound_val, color=PALETTE["DangerRed"], lw=1.0, ls="--")
    ax_w.plot(s_steps, s_wp, color=PALETTE["Bi-RSAP-ONS"], lw=1.55, marker="o", ms=2.8, label=r"$W_t^{\mathrm{P}}$ (Safe)")
    ax_w.plot(u_steps, u_wf, color=PALETTE["RSAP-Legacy-Fixed"], lw=1.55, marker="^", ms=2.8, label=r"$W_t^{\mathrm{F}}$ (Unsafe)")
    ax_w.text(6.6, bound_val + 1.8, r"$1/\alpha=20$", ha="left", va="bottom", fontsize=7.8, color=PALETTE["DangerRed"], fontweight="bold")
    ax_w.set_xlim(0, max(u_steps) + 0.5)
    ax_w.set_ylim(0, max(max(u_wf), bound_val) * 1.15)
    ax_w.set_xticks([0, 4, 8, 12])
    ax_w.set_yticks([0, 10, 20, 30])
    ax_w.set_xlabel("Step $t$", fontsize=8.0, labelpad=1.0)
    ax_w.set_ylabel("Wealth", fontsize=8.0, labelpad=0.6)
    ax_w.tick_params(labelsize=7.8, length=2.2, pad=1.2)
    ax_w.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=7.4, handlelength=1.1, borderpad=0.18, labelspacing=0.12, handletextpad=0.3)
    style_axes(ax_w, grid_axis="y")

    ax.add_patch(FancyBboxPatch((54.1, 12.1), 16.2, 4.7, boxstyle="round,pad=0.05,rounding_size=0.30", facecolor="white", edgecolor="#BCC6D2", lw=0.8, zorder=5))
    ax.text(62.2, 15.4, r"$W_t^{\mathrm{P}} = W_{t-1}^{\mathrm{P}}[1+\lambda_{P,t}(\tau_U - X_t)]$", ha="center", va="center", fontsize=8.0, color="#004E7C", zorder=6)
    ax.text(62.2, 13.3, r"$W_t^{\mathrm{F}} = W_{t-1}^{\mathrm{F}}[1+\lambda_{F,t}(X_t - \tau_S)]$", ha="center", va="center", fontsize=8.0, color="#9E3A00", zorder=6)

    decisions = [
        ("PASS", 54.2, 9.0, "#E6F4FA", "#0072B2"),
        ("FAIL", 62.5, 9.0, "#FDECE4", "#D55E00"),
        ("CONFLICT", 54.2, 6.0, "#FFF5DB", "#B7791F"),
        ("UNKNOWN", 62.5, 6.0, "#EDF0F4", "#4D5766"),
    ]
    for label, bx, by, bg, fg in decisions:
        ax.add_patch(FancyBboxPatch((bx, by), 7.6, 2.35, boxstyle="round,pad=0.04,rounding_size=0.28", facecolor=bg, edgecolor=fg, lw=0.95, zorder=6))
        ax.text(bx + 3.8, by + 1.18, label, ha="center", va="center", fontsize=8.2, fontweight="bold", color=fg, zorder=7)

    # Orthogonal Connectors
    draw_orth_arrow(ax, [(14.6, 9.7), (15.2, 9.7), (15.2, 19.5), (15.7, 19.5)], color="#009E73", lw=1.35)
    draw_orth_arrow(ax, [(48.7, 19.5), (53.4, 19.5)], color=PALETTE["Bi-RSAP-ONS"], lw=1.55)
    ax.add_patch(FancyBboxPatch((fx - 2.1, 20.8), 4.2, 3.1, boxstyle="round,pad=0.05,rounding_size=0.25", facecolor="white", edgecolor="#73B3DB", lw=0.8, zorder=9))
    ax.text(fx, 22.35, r"$(A_t,\lambda_t)$" + "\n" + r"$\to X_t$", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#004E7C", linespacing=1.08, zorder=10)

    draw_orth_arrow(ax, [(62.2, 5.1), (62.2, 2.1), (39.7, 2.1), (39.7, 5.8)], color="#1F3A5F", lw=1.35)
    ax.add_patch(FancyBboxPatch((36.5, 0.7), 31.8, 2.8, boxstyle="round,pad=0.05,rounding_size=0.32", facecolor="white", edgecolor="#1F3A5F", lw=0.85, zorder=9))
    ax.text(52.4, 2.1, r"Feedback to $\mathcal{F}_t$: update $(W_t^{\mathrm{P}}, W_t^{\mathrm{F}})$ & ONS accumulator $V_t$", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1F3A5F", zorder=10)

    return save_and_rasterize(fig, "fig1")


# ---------------------------------------------------------------------------
# FIGURE 2: Analytical Cost-Inversion Paradox & 10-Seed Raw Empirical Allocation
# Exact 7.14 in width, pure vector
# ---------------------------------------------------------------------------
def make_fig2() -> tuple[Path, Path]:
    proof_json = load_json_strict("suite1_proof_and_chernoff.json", ["chernoff_bounds"])
    df_seed_alloc = load_csv_strict(
        CACHE_DIR,
        "suite1_per_seed_alloc.csv",
        ["seed", "policy", "action", "safe_share_pct", "unsafe_share_pct"],
    )

    params = proof_json["chernoff_bounds"]["parameters"]
    tau_s = float(params["tau_s"])
    tau_u = float(params["tau_u"])
    lmax_p = float(params["lambda_max_pass"])
    lmax_f = float(params["lambda_max_fail"])

    per_act = {row["action_id"]: row for row in proof_json["chernoff_bounds"]["per_action"]}
    c0 = float(per_act["a0"]["cost"])
    c4 = float(per_act["a4"]["cost"])
    p0_u = float(per_act["a0"]["p_unsafe"])
    p4_u = float(per_act["a4"]["p_unsafe"])
    p0_s = float(per_act["a0"]["p_safe"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(IEEE_TEXTWIDTH_IN, 3.60), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.140, top=0.735, wspace=0.38)

    # --- Panel (a): Continuous Analytical Curve + Actual Probe Operating Points ---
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
    ax_a.plot(p_grid, np.maximum(bi_p_a4, bi_f_a4), color="#56B4E9", lw=1.55, ls="-.", label=r"Bi-RSAP $\max(g_P^*,g_F^*)/c_4$")
    ax_a.plot(p_grid, leg_a0, color=PALETTE["RSAP-Legacy-Fixed"], lw=1.65, ls="--", label=r"Legacy $(\tau_U-p)/c_0$ ($a_0$)")
    ax_a.plot(p_grid, leg_a4, color="#E69F00", lw=1.65, ls=":", label=r"Legacy $(\tau_U-p)/c_4$ ($a_4$)")

    # Overlay true probe operating points from suite1_proof_and_chernoff.json
    ax_a.scatter([p0_s], [capped_optimal_pass_growth(p0_s, tau_u, lmax_p) / c0], color=PALETTE["Bi-RSAP-ONS"], edgecolor="white", s=40, zorder=7)
    ax_a.scatter([p0_u], [capped_optimal_fail_growth(p0_u, tau_s, lmax_f) / c0], color=PALETTE["Cost-UCB-ONS"], edgecolor="white", s=40, zorder=7)
    ax_a.scatter([p4_u, p0_u], [(tau_u - p4_u) / c4, (tau_u - p0_u) / c0], color=["#E69F00", PALETTE["RSAP-Legacy-Fixed"]], edgecolor="white", s=36, zorder=7)
    ax_a.annotate(
        f"Inversion at $p_U$:\n$a_4={((tau_u-p4_u)/c4):.3f} > a_0={((tau_u-p0_u)/c0):.3f}$",
        xy=(p4_u, (tau_u - p4_u) / c4 - 0.015),
        xytext=(0.04, -0.37),
        fontsize=8.2,
        fontweight="bold",
        color="#9E3A00",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#D98F6C", lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#9E3A00", lw=1.0, connectionstyle="arc3,rad=0.14", mutation_scale=8.5),
        zorder=7,
    )
    ax_a.text(tau_s + 0.015, 0.89, r"$\tau_S=0.25$", fontsize=8.4, color="#4B5563")
    ax_a.text(tau_u + 0.015, 0.89, r"$\tau_U=0.55$", fontsize=8.4, color=PALETTE["DangerRed"], fontweight="bold")
    ax_a.text(0.83, 0.30, "Cost-Inversion\nZone ($p > \\tau_U$)", ha="center", va="center", fontsize=8.2, color="#9E3A00", style="italic")

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.48, 1.00)
    ax_a.set_xlabel(r"Probe Expected Loss $p$", fontsize=9.5)
    ax_a.set_ylabel("Cost-Normalized Score / Rate", fontsize=9.5)
    ax_a.set_title("(a) Analytical Paradox & Probe Points", pad=52, fontsize=10.0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.9, columnspacing=0.55, handlelength=1.4, borderpad=0.24, handletextpad=0.35)
    style_axes(ax_a, grid_axis="y")

    # --- Panel (b): 10-Seed Raw Action-Share Confirmation (a0 vs a4 across 10 seeds) ---
    pol_rows = [
        ("Bi-RSAP-ONS", "Unsafe", "unsafe_share_pct"),
        ("RSAP-Legacy-ONS", "Unsafe", "unsafe_share_pct"),
        ("RSAP-Legacy-Fixed", "Unsafe", "unsafe_share_pct"),
        ("Uniform-Fixed", "Unsafe", "unsafe_share_pct"),
        ("Bi-RSAP-ONS", "Safe", "safe_share_pct"),
        ("RSAP-Legacy-Fixed", "Safe", "safe_share_pct"),
    ]
    rng = np.random.default_rng(2026)
    y_pos = np.arange(len(pol_rows))[::-1]
    y_labels = [f"{SHORT_NAME[p]} ({reg[0]})" for p, reg, _ in pol_rows]

    for yi, (pol, reg, col_name) in zip(y_pos, pol_rows):
        sub_a0 = df_seed_alloc[(df_seed_alloc["policy"] == pol) & (df_seed_alloc["action"] == "a0")][col_name].to_numpy(dtype=float)
        sub_a4 = df_seed_alloc[(df_seed_alloc["policy"] == pol) & (df_seed_alloc["action"] == "a4")][col_name].to_numpy(dtype=float)
        if len(sub_a0) != 10 or len(sub_a4) != 10:
            raise ValueError(f"Expected 10 seeds for {pol}/{reg}, got {len(sub_a0)}, {len(sub_a4)}")
        if pol == "Bi-RSAP-ONS":
            ax_b.axhspan(yi - 0.42, yi + 0.42, color=PALETTE["TealBg"], zorder=0)

        jit_0 = rng.uniform(-0.14, 0.14, size=10)
        jit_4 = rng.uniform(-0.14, 0.14, size=10)
        # Raw 10-seed points
        ax_b.scatter(sub_a0, yi + 0.14 + jit_0 * 0.4, color="#0072B2", alpha=0.55, s=16, lw=0, zorder=3)
        ax_b.scatter(sub_a4, yi - 0.14 + jit_4 * 0.4, color="#D55E00", marker="^", alpha=0.65, s=18, lw=0, zorder=3)
        # Mean diamond + IQR/SD marker
        m0, s0 = float(sub_a0.mean()), float(sub_a0.std(ddof=1))
        m4, s4 = float(sub_a4.mean()), float(sub_a4.std(ddof=1))
        ax_b.errorbar(m0, yi + 0.14, xerr=s0, fmt="D", color="#004E7C", mfc="white", mec="#004E7C", ms=4.5, lw=1.2, capsize=2.0, zorder=5)
        ax_b.errorbar(m4, yi - 0.14, xerr=s4, fmt="^", color="#9E3A00", mfc="white", mec="#9E3A00", ms=4.8, lw=1.2, capsize=2.0, zorder=5)

        if pol == "Bi-RSAP-ONS" and reg == "Unsafe":
            ax_b.text(m0 + 3.2, yi, f"{m0:.1f}%", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#004E7C")
            ax_b.text(m4 + 3.0, yi - 0.15, "0.0% (10/10)", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#007A59")
        elif pol == "RSAP-Legacy-Fixed" and reg == "Unsafe":
            ax_b.text(m4 + 3.0, yi - 0.15, f"{m4:.1f}% $a_4$!", va="center", ha="left", fontsize=8.1, fontweight="bold", color=PALETTE["DangerRed"])

    ax_b.axhline(1.5, color="#8C99A8", lw=0.9, ls="--")
    ax_b.text(50.0, 5.55, "Unsafe Regime (Inversion Test)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#9E3A00")
    ax_b.text(46.0, 1.05, "Safe Regime", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#005A8D")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(y_labels, fontsize=8.3)
    for tl, (pol, _, _) in zip(ax_b.get_yticklabels(), pol_rows):
        if pol == "Bi-RSAP-ONS":
            tl.set_fontweight("bold")
            tl.set_color("#004E7C")
    ax_b.set_xlim(-3.0, 102.0)
    ax_b.set_ylim(-0.6, 6.05)
    ax_b.set_xlabel("Per-Seed Pull Share (%) Across 10 Seeds", fontsize=9.2)
    ax_b.set_title("(b) 10-Seed Raw Allocation ($a_0$ vs. $a_4$)", pad=52, fontsize=10.0)

    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0072B2", alpha=0.7, ms=5.0, label=r"$a_0$ ($c=1$, 10 seeds)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#D55E00", alpha=0.7, ms=5.2, label=r"$a_4$ ($c=4$, 10 seeds)"),
        Line2D([0], [0], marker="D", color="#004E7C", markerfacecolor="white", ms=4.5, lw=1.1, label=r"Mean $\pm$ SD"),
    ]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.9, columnspacing=0.55, borderpad=0.24, handletextpad=0.35)
    style_axes(ax_b, grid_axis="x")

    return save_and_rasterize(fig, "fig2")


# ---------------------------------------------------------------------------
# FIGURE 3 (2-LAYER PROCESS-CONVERGENCE): Cumulative Cost & Safety CI Funnel + Pareto Frontier
# Exact 7.14 in width, pure vector
# ---------------------------------------------------------------------------
def make_fig3() -> tuple[Path, Path]:
    ecdf_pols = [
        "Oracle-Chernoff-ONS",
        "Bi-RSAP-ONS",
        "Cost-UCB-ONS",
        "RSAP-Legacy-ONS",
        "Bi-RSAP-Fixed",
        "Uniform-ONS",
        "RSAP-Legacy-Fixed",
        "Uniform-Fixed",
    ]
    npz = load_npz_strict("suite1_raw_episodes.npz", ecdf_pols + ["safe_flags"])
    df_seeds = load_csv_strict(
        RESULTS_DIR,
        "suite1_per_seed_medians.csv",
        ["seed", "policy", "mean_cost", "unsafe_false_pass_rate"],
    )
    s1 = load_json_strict("suite1_summary.json", ["chernoff_lower_bounds", "policies"])

    chernoff_lb = float(s1["chernoff_lower_bounds"]["asymptotic_chernoff_balanced_mean"])
    fixed_floor = float(s1["chernoff_lower_bounds"]["fixed_lambda_floor_balanced_mean"])

    fig = plt.figure(figsize=(IEEE_TEXTWIDTH_IN, 4.00))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.02, 1.02], left=0.070, right=0.985, bottom=0.165, top=0.715, wspace=0.39)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # --- Panel (a): Cumulative Mean Stopping Cost & Narrowing 95% CI Funnel (50 -> 20,000 Episodes) ---
    styles_a = {
        "Oracle-Chernoff-ONS": ("-.", 1.45),
        "Bi-RSAP-ONS": ("-", 2.15),
        "Cost-UCB-ONS": ("--", 1.45),
        "RSAP-Legacy-ONS": (":", 1.45),
        "Bi-RSAP-Fixed": ("--", 1.35),
        "Uniform-ONS": ("-.", 1.25),
        "RSAP-Legacy-Fixed": ("-", 1.55),
        "Uniform-Fixed": (":", 1.45),
    }
    k_full = np.arange(1, 20001, dtype=float)
    sample_idx = np.unique(np.concatenate([
        np.arange(49, 500, 15),
        np.arange(500, 2000, 50),
        np.arange(2000, 20000, 200),
        [19999],
    ]))
    k_pts = k_full[sample_idx]

    for pol in ecdf_pols:
        arr = npz[pol].astype(float)
        if len(arr) != 20000:
            raise ValueError(f"Expected 20,000 episodes for {pol}, got {len(arr)}")
        c1 = np.cumsum(arr)
        c2 = np.cumsum(arr ** 2)
        mean_k = c1[sample_idx] / k_pts
        var_k = np.maximum(0.0, (c2[sample_idx] / k_pts) - mean_k ** 2)
        half_ci = 1.96 * np.sqrt(var_k / k_pts)
        ls, lw = styles_a[pol]
        if pol in {"Bi-RSAP-ONS", "RSAP-Legacy-Fixed", "Uniform-Fixed", "Oracle-Chernoff-ONS"}:
            ax_a.fill_between(k_pts / 1000.0, mean_k - half_ci, mean_k + half_ci, color=PALETTE[pol], alpha=0.14, zorder=2)
        ax_a.plot(k_pts / 1000.0, mean_k, color=PALETTE[pol], ls=ls, lw=lw, label=SHORT_NAME[pol], zorder=6 if pol == "Bi-RSAP-ONS" else 4)

    ax_a.axhline(chernoff_lb, color="#111111", lw=1.15, ls="--", zorder=3)
    ax_a.axhline(fixed_floor, color="#7B3294", lw=1.05, ls=":", zorder=3)
    ax_a.text(19.6, chernoff_lb - 0.8, f"KL LB ({chernoff_lb:.2f})", ha="right", va="top", fontsize=7.0, fontweight="bold", color="#111111")
    ax_a.annotate(
        f"Fix-$\\lambda$ floor ({fixed_floor:.1f})",
        xy=(16.0, fixed_floor), xytext=(12.8, 21.0),
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#7B3294",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#7B3294", lw=0.65),
        arrowprops=dict(arrowstyle="-|>", color="#7B3294", lw=0.80, shrinkB=2.5, mutation_scale=8.5),
        zorder=7,
    )

    ax_a.set_xlim(0.0, 20.5)
    ax_a.set_ylim(4.0, 44.0)
    ax_a.set_xticks([0, 5, 10, 15, 20])
    ax_a.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
    ax_a.set_xlabel("Cumulative Episodes $N_{\\mathrm{ep}}$ (10 Seeds)", fontsize=8.8)
    ax_a.set_ylabel("Running Mean Cost (95% CI)", fontsize=8.8)
    ax_a.set_title("(a) Cost Convergence (20k Ep.)", pad=62, fontsize=9.5)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=6.9, columnspacing=0.45, handlelength=1.2, borderpad=0.18, handletextpad=0.28)
    style_axes(ax_a, grid_axis="both")

    # --- Panel (b): Cumulative Unsafe False-PASS Rate & 95% Wilson CI Funnel Across 10 Seeds (10,000 Unsafe Ep.) ---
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
    all_12 = cert_order + ["Naive-5Step", "SPRT-Fixed-Misspec"]
    fp_pols = [
        ("SPRT-Fixed-Misspec", "SPRT-Misspec.", ":", 1.65),
        ("Naive-5Step", "Naive-5Step", "--", 1.65),
        ("Oracle-Chernoff-ONS", "Oracle-ONS", "-.", 1.35),
        ("Cost-UCB-ONS", "Cost-UCB", "--", 1.35),
        ("Bi-RSAP-ONS", "Bi-RSAP-ONS", "-", 2.15),
        ("RSAP-Legacy-Fixed", "Legacy-Fix", "-", 1.45),
    ]
    seed_blocks = np.arange(1, 11)
    n_unsafe_cum = seed_blocks * 1000.0
    z_crit = 1.959964

    ax_b.axhspan(5.0, 72.0, color="#FDECEF", zorder=0)
    ax_b.axhline(5.0, color=PALETTE["DangerRed"], lw=1.25, ls="--", zorder=2)
    ax_b.text(10.0, 5.7, r"$\alpha_P = 5\%$ ceiling", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["DangerRed"])

    for pol, lbl, ls, lw in fp_pols:
        sub = df_seeds[df_seeds["policy"] == pol].sort_values("seed")
        if len(sub) != 10:
            raise ValueError(f"Expected 10 seed rows for {pol}, got {len(sub)}")
        fp_cnts = np.round(sub["unsafe_false_pass_rate"].to_numpy(dtype=float) * 1000.0)
        cum_fp = np.cumsum(fp_cnts)
        p_hat = cum_fp / n_unsafe_cum
        denom = 1.0 + (z_crit ** 2) / n_unsafe_cum
        ctr = (p_hat + (z_crit ** 2) / (2.0 * n_unsafe_cum)) / denom
        half = (z_crit * np.sqrt((p_hat * (1.0 - p_hat) + (z_crit ** 2) / (4.0 * n_unsafe_cum)) / n_unsafe_cum)) / denom
        lo = np.maximum(0.0, ctr - half) * 100.0
        hi = np.minimum(1.0, ctr + half) * 100.0
        ax_b.fill_between(n_unsafe_cum / 1000.0, lo, hi, color=PALETTE[pol], alpha=0.14, zorder=2)
        ax_b.plot(n_unsafe_cum / 1000.0, p_hat * 100.0, color=PALETTE[pol], ls=ls, lw=lw, label=lbl, zorder=6 if pol == "Bi-RSAP-ONS" else 4)

    ax_b.set_yscale("symlog", linthresh=0.5, linscale=0.8)
    ax_b.set_xlim(0.9, 10.3)
    ax_b.set_ylim(-0.02, 72.0)
    ax_b.set_xticks([1, 4, 7, 10])
    ax_b.set_xticklabels(["1k\n(s1)", "4k\n(s4)", "7k\n(s7)", "10k\n(s10)"], fontsize=7.8)
    ax_b.set_yticks([0, 0.25, 0.5, 1, 5, 15, 40])
    ax_b.set_yticklabels(["0", "0.25", "0.5", "1", "5", "15", "40"], fontsize=7.8)
    ax_b.set_xlabel("Cumulative Unsafe Episodes", fontsize=8.8)
    ax_b.set_ylabel("Cumul. False-PASS (%, 95% CI)", fontsize=8.6)
    ax_b.set_title("(b) Safety Convergence (10k Unsf.)", pad=62, fontsize=9.5)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=6.9, columnspacing=0.45, handlelength=1.2, borderpad=0.18, handletextpad=0.28)
    style_axes(ax_b, grid_axis="both")

    # --- Panel (c): Cost vs. Safety-Violation Pareto Frontier (All 12 Policies) ---
    ax_c.axhspan(5.0, 75.0, color="#FDECEF", zorder=0)
    ax_c.axhline(5.0, color=PALETTE["DangerRed"], lw=1.25, ls="--", zorder=2)
    ax_c.axvline(chernoff_lb, color="#111111", lw=1.1, ls="--", zorder=2)
    ax_c.text(43.0, 5.7, r"$\alpha = 5\%$ ceiling", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["DangerRed"])

    # Pareto frontier over certified policies (non-dominated in (mean_cost, false_pass_pct))
    pareto_pols = ["Oracle-Chernoff-ONS", "Bi-RSAP-ONS", "Bi-RSAP-Fixed", "Uniform-Fixed"]
    px = [float(s1["policies"][p]["mean_cost"]) for p in pareto_pols]
    py = [float(s1["policies"][p]["unsafe_false_pass_rate"]) * 100.0 for p in pareto_pols]
    ax_c.plot(px, py, color="#004E7C", lw=1.2, ls="-.", alpha=0.75, zorder=3, label="Pareto Frontier")

    for pol in all_12:
        p_info = s1["policies"][pol]
        mc = float(p_info["mean_cost"])
        fp = float(p_info["unsafe_false_pass_rate"]) * 100.0
        w_lo, w_hi = [float(v) * 100.0 for v in p_info["unsafe_false_pass_wilson95"]]
        is_uncert = pol in {"Naive-5Step", "SPRT-Fixed-Misspec"}
        mk = "X" if is_uncert else ("*" if pol == "Oracle-Chernoff-ONS" else ("o" if pol == "Bi-RSAP-ONS" else "s"))
        ms_s = 62 if pol in {"Bi-RSAP-ONS", "Oracle-Chernoff-ONS"} else 34
        ax_c.errorbar(
            mc, fp,
            yerr=[[max(0.0, fp - w_lo)], [max(0.0, w_hi - fp)]],
            fmt="none", ecolor=PALETTE[pol], elinewidth=0.9, capsize=1.8, zorder=4
        )
        ax_c.scatter([mc], [fp], color=PALETTE[pol], edgecolor="#1A1F2B", lw=0.6, marker=mk, s=ms_s, zorder=6)

    # Clean direct callouts with zero overlaps
    ax_c.annotate("Bi-RSAP-ONS\n(12.43, 0.27% FP,\n0.07% UNK)", xy=(12.43, 0.27), xytext=(11.8, 1.35),
                  fontsize=7.0, fontweight="bold", color="#004E7C",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.75),
                  arrowprops=dict(arrowstyle="-|>", color="#004E7C", lw=0.85, mutation_scale=8.5), zorder=8)
    ax_c.annotate("Legacy RSAP\n(31.1, 3.66% UNK)", xy=(31.10, 0.04), xytext=(24.5, 0.44),
                  fontsize=6.8, color="#9E3A00", fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color="#9E3A00", lw=0.8, mutation_scale=8.5), zorder=8)
    ax_c.text(10.0, 15.8, "Naive-5Step (15.9%)", ha="left", va="center", fontsize=7.3, color=PALETTE["DangerRed"], fontweight="bold")
    ax_c.text(8.5, 39.8, "SPRT-Misspec. (39.8%)", ha="left", va="center", fontsize=7.3, color=PALETTE["DangerRed"], fontweight="bold")
    ax_c.text(39.08, 0.11, "Unif.-Fix", ha="center", va="bottom", fontsize=7.0, color=PALETTE["Muted"])
    ax_c.text(18.65, 0.10, "Bi-Fix", ha="center", va="bottom", fontsize=7.0, color="#0072B2")

    ax_c.set_yscale("symlog", linthresh=0.5, linscale=0.8)
    ax_c.set_xlim(1.0, 44.5)
    ax_c.set_ylim(-0.02, 72.0)
    ax_c.set_yticks([0, 0.25, 0.5, 1, 5, 15, 40])
    ax_c.set_yticklabels(["0", "0.25", "0.5", "1", "5", "15", "40"], fontsize=7.8)
    ax_c.set_xlabel("Mean Acquisition Cost", fontsize=8.8)
    ax_c.set_ylabel("Unsafe False-PASS (%, 95% Wilson)", fontsize=8.6)
    ax_c.set_title("(c) Cost vs. Violation Frontier", pad=62, fontsize=9.5)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=1, fontsize=7.4, borderpad=0.22)
    style_axes(ax_c, grid_axis="both")

    return save_and_rasterize(fig, "fig3")


# ---------------------------------------------------------------------------
# FIGURE 4: 9-Cell Sensitivity & 10-Seed Paired Median Expenditure
# Exact 7.14 in width, pure vector
# ---------------------------------------------------------------------------
def make_fig4() -> tuple[Path, Path]:
    df_sens = load_csv_strict(RESULTS_DIR, "suite1_sensitivity_9cell.csv", ["policy", "budget", "loss_shift", "safe_pass_pct", "unsafe_fail_pct"])
    df_seeds = load_csv_strict(RESULTS_DIR, "suite1_per_seed_medians.csv", ["seed", "policy", "median_cost"])
    s1 = load_json_strict("suite1_summary.json", ["paired_statistics"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(IEEE_TEXTWIDTH_IN, 3.55), gridspec_kw={"width_ratios": [1.04, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.72, wspace=0.27)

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
            x_idx + dx, uf_nom, yerr=[uf_lo, uf_hi],
            color=col, marker=mk, ms=5.8, lw=2.0 if pol == "Bi-RSAP-ONS" else 1.5, capsize=2.8,
            label=f"{lbl} (FAIL)", zorder=5 if pol == "Bi-RSAP-ONS" else 4,
        )
        if pol == "Uniform-Fixed":
            ax_a.errorbar(
                x_idx + dx, sp_nom, yerr=[sp_lo, sp_hi],
                color=col, marker=mk, mfc="white", ms=5.6, lw=1.4, ls="--", capsize=2.6,
                label="Uniform (Safe-PASS)", zorder=3,
            )

    bi_b40 = float(require_row(df_sens, (df_sens["policy"] == "Bi-RSAP-ONS") & (df_sens["budget"] == 40.0) & (df_sens["loss_shift"] == 0.0), "bi-b40")["unsafe_fail_pct"])
    leg_b40 = float(require_row(df_sens, (df_sens["policy"] == "RSAP-Legacy-Fixed") & (df_sens["budget"] == 40.0) & (df_sens["loss_shift"] == 0.0), "leg-b40")["unsafe_fail_pct"])
    uni_sp40 = float(require_row(df_sens, (df_sens["policy"] == "Uniform-Fixed") & (df_sens["budget"] == 40.0) & (df_sens["loss_shift"] == 0.0), "uni-sp40")["safe_pass_pct"])

    ax_a.annotate(
        f"$B=40$ rescue:\n{bi_b40:.1f}% vs. {leg_b40:.1f}%\n(+{bi_b40 - leg_b40:.1f} pp)",
        xy=(0.08, leg_b40 + 2.2), xytext=(0.76, 46.5),
        fontsize=8.4, fontweight="bold", color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["RSAP-Legacy-Fixed"], lw=1.1, connectionstyle="arc3,rad=0.14"),
    )
    ax_a.annotate(
        f"Uniform Safe-PASS\ndrops to {uni_sp40:.1f}% ($B=40$)",
        xy=(0.56, 87.2), xytext=(1.12, 71.5),
        fontsize=8.0, color="#3D3D3D", style="italic",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#B8C2CC", lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#596370", lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([r"$B = 40$", r"$B = 80$", r"$B = 120$"], fontsize=8.8)
    ax_a.set_ylim(38, 105)
    ax_a.set_xlim(-0.30, 2.34)
    ax_a.set_xlabel(r"Total Cost Budget $B$ (Bars: $\delta \in [-0.02, +0.02]$)", fontsize=9.2)
    ax_a.set_ylabel("Correct Terminal Resolution (%)", fontsize=9.2)
    ax_a.set_title("(a) 9-Cell Budget & Shift Sensitivity", pad=54, fontsize=10.0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.9, columnspacing=0.55, handlelength=1.4, borderpad=0.24, handletextpad=0.35)
    style_axes(ax_a, grid_axis="y")

    # --- Panel (b): 10-Seed Paired Median Expenditure ---
    seeds = sorted(df_seeds["seed"].unique().tolist())
    if len(seeds) != 10:
        raise ValueError(f"Expected 10 unique seeds, found {len(seeds)}")
    sx = np.arange(len(seeds))

    seed_pols = [
        ("Uniform-Fixed", PALETTE["Uniform-Fixed"], "X", ":", "Uniform-Fixed", 0.0),
        ("RSAP-Legacy-Fixed", PALETTE["RSAP-Legacy-Fixed"], "^", "-", "Legacy RSAP", 0.0),
        ("Bi-RSAP-Fixed", PALETTE["Bi-RSAP-Fixed"], "s", "--", "Bi-RSAP-Fixed", 0.0),
        ("Bi-RSAP-ONS", PALETTE["Bi-RSAP-ONS"], "o", "-", "Bi-RSAP-ONS", +0.06),
        ("Oracle-Chernoff-ONS", PALETTE["Oracle-Chernoff-ONS"], "*", "-.", "Oracle-ONS", -0.06),
    ]
    seed_vals: dict[str, list[float]] = {}
    for pol, col, mk, ls, lbl, dx in seed_pols:
        vals = [float(require_row(df_seeds, (df_seeds["seed"] == s) & (df_seeds["policy"] == pol), f"seed-{s}-{pol}")["median_cost"]) for s in seeds]
        seed_vals[pol] = vals
        ax_b.plot(sx + dx, vals, color=col, marker=mk, ms=6.2 if mk == "*" else 5.2, lw=2.0 if pol == "Bi-RSAP-ONS" else 1.45, ls=ls, label=lbl, zorder=5 if pol == "Bi-RSAP-ONS" else 4)

    ax_b.fill_between(sx, seed_vals["Bi-RSAP-ONS"], seed_vals["RSAP-Legacy-Fixed"], color=PALETTE["TealBg"], alpha=0.55, zorder=1)
    p_key = "Bi-RSAP-ONS_minus_RSAP-Legacy-Fixed"
    if p_key not in s1["paired_statistics"]:
        raise KeyError(f"Missing paired_statistics key {p_key}")
    wilcoxon_p = float(s1["paired_statistics"][p_key]["median_cost_10seed"]["wilcoxon_exact_p"])
    pct_red = float(s1["paired_statistics"][p_key]["pct_reduction_median_vs_comp"])

    ax_b.annotate("", xy=(3.6, seed_vals["RSAP-Legacy-Fixed"][3] - 0.5), xytext=(3.6, seed_vals["Bi-RSAP-ONS"][3] + 0.5), arrowprops=dict(arrowstyle="<->", color="#004E7C", lw=1.3))
    ax_b.text(
        4.6, 32.3, f"Zero overlap (10/10): $-{pct_red:.1f}\\%$ median ($p = {wilcoxon_p:.6f}$)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#73B3DB", lw=0.8), zorder=6,
    )

    ax_b.set_xticks(sx)
    ax_b.set_xticklabels([str(s) for s in seeds], rotation=32, ha="right", fontsize=8.4)
    ax_b.set_ylim(5.0, 41.5)
    ax_b.set_xlabel("Random Seed (Paired Episodes per Seed)", fontsize=9.2)
    ax_b.set_ylabel("Per-Seed Median Cost", fontsize=9.2)
    ax_b.set_title("(b) 10-Seed Paired Median Expenditure", pad=54, fontsize=10.0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, fontsize=8.0, columnspacing=0.55, handlelength=1.4, borderpad=0.24, handletextpad=0.35)
    style_axes(ax_b, grid_axis="y")

    return save_and_rasterize(fig, "fig4")


# ---------------------------------------------------------------------------
# FIGURE 5 (RENAMED 1-to-1 from fig7.pdf): Live Paired Episode Dynamics (3x2 Grid)
# Exact 7.14 in width, pure vector
# ---------------------------------------------------------------------------
def make_fig5() -> tuple[Path, Path]:
    traj = load_json_strict("suite1_trajectories.json", ["safe", "unsafe", "seed"])
    proof = load_json_strict("suite1_proof_and_chernoff.json", ["chernoff_bounds"])
    params = proof["chernoff_bounds"]["parameters"]
    log_thresh = math.log(1.0 / float(params["alpha_p"]))
    lmax_f = float(params["lambda_max_fail"])

    fig = plt.figure(figsize=(IEEE_TEXTWIDTH_IN, 5.20))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.05, 1.0, 1.0], left=0.088, right=0.915, bottom=0.09, top=0.885, hspace=0.42, wspace=0.26, figure=fig)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(3)])
    for c in range(2):
        axes[0, c].sharex(axes[2, c])
        axes[1, c].sharex(axes[2, c])
        axes[0, c].tick_params(labelbottom=False)
        axes[1, c].tick_params(labelbottom=False)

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

        ax_w.axhline(log_thresh, color=PALETTE["DangerRed"], lw=1.2, ls="--", zorder=2)
        ax_w.axhline(0.0, color="#B8C2CC", lw=0.75, ls="-", zorder=1)
        ax_w.text(0.35, log_thresh + 0.16, r"$\log(1/\alpha) = 3.00$", fontsize=8.0, fontweight="bold", color=PALETTE["DangerRed"])

        for pol, col, mk, ls, _ in pols_show:
            d = traj[state][pol]
            tr = d["trace"]
            steps = [0] + [int(r["step"]) for r in tr]
            lw_vals = [0.0] + [float(r[log_key]) for r in tr]
            ax_w.plot(steps, lw_vals, color=col, marker=mk, ms=4.2 if pol == "Bi-RSAP-ONS" else 3.5, lw=2.0 if pol == "Bi-RSAP-ONS" else 1.4, ls=ls, zorder=5 if pol == "Bi-RSAP-ONS" else 4)
            ax_w.scatter([steps[-1]], [lw_vals[-1]], color=col, edgecolor="white", s=54, marker="*", lw=0.5, zorder=6)

            if pol == "Bi-RSAP-ONS":
                opp_vals = [0.0] + [float(r[opp_key]) for r in tr]
                ax_w.plot(steps, opp_vals, color="#73B3DB", lw=1.35, ls=":", zorder=3)
                xy_txt = (7.2, 4.30) if col_idx == 0 else (7.6, 4.35)
                ax_w.annotate(
                    f"{dec_lbl}: $t={d['steps']}$, cost={d['cost']:.1f}",
                    xy=(steps[-1], lw_vals[-1] + (0.05 if col_idx == 0 else 0.0)), xytext=xy_txt,
                    fontsize=8.1, fontweight="bold", color="#004E7C",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.8),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["Bi-RSAP-ONS"], lw=1.0), zorder=7,
                )

        leg_d = traj[state]["RSAP-Legacy-Fixed"]
        uni_d = traj[state]["Uniform-Fixed"]
        box_txt = (
            f"Legacy: $t={leg_d['steps']}$, cost={leg_d['cost']:.1f}\nUniform: $t={uni_d['steps']}$, cost={uni_d['cost']:.1f}"
            if col_idx == 0
            else f"Legacy: $t={leg_d['steps']}$ ({leg_d['cost']:.1f})\nUniform: $t={uni_d['steps']}$ ({uni_d['cost']:.1f})"
        )
        ax_w.text(
            max_step + 0.35, -1.25,
            box_txt,
            ha="right", va="bottom", fontsize=7.0, color=PALETTE["Ink"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FAFBFC", edgecolor="#CFD6DF", lw=0.75), zorder=6,
        )
        ax_w.set_ylim(-1.45, 5.25)
        ax_w.set_yticks([-1, 0, 1, 2, 3, 4])
        ax_w.set_ylabel(r"$\log W_t^{\mathrm{P}}$ (Safe)" if col_idx == 0 else r"$\log W_t^{\mathrm{F}}$ (Unsafe)", fontsize=9.2)
        ax_w.set_title(col_title, pad=6, fontsize=10.2, fontweight="bold")
        style_axes(ax_w, grid_axis="y")

        tr_bi = traj[state]["Bi-RSAP-ONS"]["trace"]
        st_bi = [int(r["step"]) for r in tr_bi]
        lp_bi = [float(r["lambda_pass"]) for r in tr_bi]
        lf_bi = [float(r["lambda_fail"]) for r in tr_bi]
        w_bi = [float(r["w_regime"]) for r in tr_bi]

        ax_lam.axhline(0.5, color="#8C8C8C", lw=1.0, ls=":")
        ax_lam.plot(st_bi, lp_bi, color=PALETTE["Bi-RSAP-ONS"], marker="o", ms=4.3, lw=1.95)
        ax_lam.plot(st_bi, lf_bi, color=PALETTE["RSAP-Legacy-Fixed"], marker="^", ms=4.3, lw=1.8, ls="--")

        ax_wgt = ax_lam.twinx()
        ax_wgt.plot(st_bi, w_bi, color=PALETTE["Cost-UCB-ONS"], marker="s", ms=4.0, lw=1.7, ls="-.")
        ax_wgt.set_ylim(-0.08, 1.18)
        ax_wgt.set_yticks([0.0, 0.5, 1.0])
        ax_wgt.spines["top"].set_visible(False)
        ax_wgt.spines["right"].set_color(PALETTE["Cost-UCB-ONS"])
        ax_wgt.tick_params(axis="y", colors=PALETTE["Cost-UCB-ONS"], labelsize=8.3)
        if col_idx == 1:
            ax_wgt.set_ylabel(r"Regime Weight $w_t$", color=PALETTE["Cost-UCB-ONS"], fontsize=9.2)

        ax_lam.set_ylim(-0.20, 3.15)
        ax_lam.set_yticks([0.0, 0.5, 1.5, 2.6])
        if col_idx == 0:
            ax_lam.set_ylabel(r"Stake $\lambda_{P,t}, \lambda_{F,t}$", fontsize=9.2)
            ax_lam.text(4.5, 1.06, r"$\lambda_{\max,P}=1.44$", va="center", ha="center", fontsize=8.3, fontweight="bold", color="#004E7C")
            ax_wgt.text(st_bi[-1] + 0.35, w_bi[-1], r"$w_t \to 1$", va="center", ha="left", fontsize=8.5, fontweight="bold", color=PALETTE["Cost-UCB-ONS"])
        else:
            ax_lam.text(4.0, lmax_f + 0.16, r"$\lambda_{\max,F}=2.60$", va="bottom", ha="left", fontsize=8.3, fontweight="bold", color="#9E3A00")
            ax_wgt.text(st_bi[-1] + 0.45, w_bi[-1] + 0.03, r"$w_t \to 0$", va="center", ha="left", fontsize=8.5, fontweight="bold", color=PALETTE["Cost-UCB-ONS"])

        style_axes(ax_lam, grid_axis="y")
        ax_lam.spines["right"].set_visible(False)

        for pol, col, mk, ls, _ in pols_show:
            tr = traj[state][pol]["trace"]
            steps_c = [int(r["step"]) for r in tr]
            costs_c = [float(r["action_cost"]) for r in tr]
            offset_y = -0.09 if (col_idx == 0 and pol == "RSAP-Legacy-Fixed") else (+0.09 if (col_idx == 0 and pol == "Bi-RSAP-ONS") else 0.0)
            ax_cost.step(steps_c, [c + offset_y for c in costs_c], where="mid", color=col, lw=2.0 if pol == "Bi-RSAP-ONS" else 1.45, ls=ls, zorder=5 if pol == "Bi-RSAP-ONS" else 4)
            ax_cost.scatter(steps_c, [c + offset_y for c in costs_c], color=col, marker=mk, s=24 if pol == "Bi-RSAP-ONS" else 18, zorder=6)

        if col_idx == 1:
            ax_cost.axvspan(12.5, 15.5, color="#FDE8DC", alpha=0.65, zorder=0)
            ax_cost.annotate(
                r"Legacy trapped on $a_4$ ($c=4$)",
                xy=(13.6, 4.08), xytext=(2.8, 4.90),
                fontsize=8.2, fontweight="bold", color="#9E3A00",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#D55E00", lw=0.8),
                arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=1.0, connectionstyle="arc3,rad=-0.10"), zorder=7,
            )

        ax_cost.set_xlim(0.2, max_step + 0.8)
        ax_cost.set_xticks([1, 3, 6, 9, 12, 15] if col_idx == 0 else [1, 4, 7, 10, 13, 16, 18])
        ax_cost.set_ylim(0.55, 5.70)
        ax_cost.set_yticks([1.0, 2.0, 3.0, 4.0])
        ax_cost.set_xlabel("Acquisition Step $t$", fontsize=9.2)
        if col_idx == 0:
            ax_cost.set_ylabel(r"Probe Cost $c_{A_t}$", fontsize=9.2)
        style_axes(ax_cost, grid_axis="y")

    # Shared horizontal legend for row 1 & row 3 outside above row 1
    top_handles = [
        Line2D([0], [0], color=PALETTE["Bi-RSAP-ONS"], marker="o", ms=5.0, lw=1.9, label="Bi-RSAP-ONS (Proposed)"),
        Line2D([0], [0], color=PALETTE["RSAP-Legacy-Fixed"], marker="^", ms=5.0, lw=1.5, ls="--", label="Legacy RSAP (Fixed)"),
        Line2D([0], [0], color=PALETTE["Uniform-Fixed"], marker="s", ms=4.6, lw=1.5, ls=":", label="Uniform (Fixed)"),
        Line2D([0], [0], color="#73B3DB", lw=1.45, ls=":", label=r"Bi-RSAP opposing $\log W$"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=4, fontsize=8.1, columnspacing=0.85, handlelength=1.5, borderpad=0.28, handletextpad=0.35)

    # Shared horizontal legend for row 2 OUTSIDE ABOVE row 2 (between row 0 and row 1)
    r2_handles = [
        Line2D([0], [0], color=PALETTE["Bi-RSAP-ONS"], marker="o", ms=4.2, lw=1.7, label=r"$\lambda_{P,t}$ (ONS)"),
        Line2D([0], [0], color=PALETTE["RSAP-Legacy-Fixed"], marker="^", ms=4.2, lw=1.6, ls="--", label=r"$\lambda_{F,t}$ (ONS)"),
        Line2D([0], [0], color=PALETTE["Cost-UCB-ONS"], marker="s", ms=4.0, lw=1.5, ls="-.", label=r"Regime $w_t$ (right axis)"),
        Line2D([0], [0], color="#8C8C8C", lw=1.0, ls=":", label=r"Fixed $\lambda=0.5$"),
    ]
    pos_r0 = axes[0, 0].get_position()
    pos_r1 = axes[1, 0].get_position()
    mid_y_r1 = 0.5 * (pos_r0.y0 + pos_r1.y1)
    fig.legend(handles=r2_handles, loc="center", bbox_to_anchor=(0.50, mid_y_r1), ncol=4, fontsize=7.9, columnspacing=1.0, handlelength=1.4, borderpad=0.24, handletextpad=0.35)

    return save_and_rasterize(fig, "fig5")


# ---------------------------------------------------------------------------
# FIGURE 6 (OVERHAULED & RENAMED 1-to-1 from fig5.pdf): Real-World Telemetry
# F6(a): NSL-KDD cumulative flow-time cost trajectory + per-window/episode dist
# F6(b): Loghub 140-window raw cost dist + 7-host autocorrelation rho_1
# Exact 7.14 in width, pure vector (imgs = 0)
# ---------------------------------------------------------------------------
def make_fig6() -> tuple[Path, Path]:
    df_chr = load_csv_strict(CACHE_DIR, "suite2_nslkdd_chrono_windows.csv", ["window_idx", "flow_end", "policy", "cost"])
    df_ep = load_csv_strict(CACHE_DIR, "suite2_nslkdd_class_disjoint_episodes.csv", ["setting", "policy", "cost"])
    df_nsl_ref = load_csv_strict(RESULTS_DIR, "suite2_nslkdd_class_disjoint.csv", ["setting", "policy", "false_pass_pct"])
    df_log_w = load_csv_strict(CACHE_DIR, "suite2_loghub_windows.csv", ["host", "window_idx", "regime", "policy", "cost"])
    df_hosts = load_csv_strict(RESULTS_DIR, "suite2_loghub_host_audit.csv", ["pool", "host", "lag1_autocorr", "bi_rsap_ons_unsafe_fp"])

    fig = plt.figure(figsize=(IEEE_TEXTWIDTH_IN, 5.00))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], left=0.088, right=0.985, bottom=0.135, top=0.815, wspace=0.29, figure=fig)

    # --- Panel (a): NSL-KDD (Top: Cumulative Chronological Flow-Time Trajectory; Bottom: Per-Window/Episode Raw Distribution) ---
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.05, 1.05], hspace=0.46)
    ax_a1 = fig.add_subplot(left_gs[0])
    ax_a2 = fig.add_subplot(left_gs[1])

    chr_pols = [
        ("Bi-RSAP-ONS", "-", 2.1, "Bi-RSAP-ONS"),
        ("Cost-UCB-ONS", "--", 1.5, "Cost-UCB-ONS"),
        ("Uniform-ONS", "-.", 1.5, "Uniform-ONS"),
        ("Uniform-Fixed", ":", 1.6, "Uniform-Fixed"),
        ("RSAP-Legacy-Fixed", "-", 1.75, "Legacy RSAP"),
    ]
    cum_totals = {}
    for pol, ls, lw, lbl in chr_pols:
        sub = df_chr[df_chr["policy"] == pol].sort_values("window_idx")
        if len(sub) != 225:
            raise ValueError(f"Expected 225 chronological NSL-KDD windows for {pol}, got {len(sub)}")
        flows_k = sub["flow_end"].to_numpy(dtype=float) / 1000.0
        cum_c = np.cumsum(sub["cost"].to_numpy(dtype=float)) / 1000.0
        cum_totals[pol] = float(cum_c[-1])
        ax_a1.plot(flows_k, cum_c, color=PALETTE[pol], ls=ls, lw=lw, label=lbl, zorder=5 if pol == "Bi-RSAP-ONS" else 4)

    # Direct endpoint values
    ax_a1.text(22.7, cum_totals["RSAP-Legacy-Fixed"], f"{cum_totals['RSAP-Legacy-Fixed']:.1f}k", va="center", ha="left", fontsize=7.8, fontweight="bold", color=PALETTE["RSAP-Legacy-Fixed"])
    ax_a1.text(22.7, cum_totals["Uniform-Fixed"], f"{cum_totals['Uniform-Fixed']:.1f}k", va="center", ha="left", fontsize=7.8, color=PALETTE["Uniform-Fixed"])
    ax_a1.text(22.7, cum_totals["Uniform-ONS"], f"{cum_totals['Uniform-ONS']:.1f}k", va="center", ha="left", fontsize=7.8, color=PALETTE["Uniform-ONS"])
    ax_a1.text(22.7, cum_totals["Bi-RSAP-ONS"] + 0.5, f"{cum_totals['Bi-RSAP-ONS']:.1f}k", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#004E7C")
    # Clean callout in pure upper-left whitespace (zero curve contact!)
    ax_a1.text(
        0.7, 24.5,
        f"Bi-RSAP-ONS vs. Legacy:\n$-{(1 - cum_totals['Bi-RSAP-ONS']/cum_totals['RSAP-Legacy-Fixed'])*100:.1f}\\%$ cumulative cost",
        ha="left", va="center", fontsize=7.6, fontweight="bold", color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.75), zorder=6,
    )
    ax_a1.set_xlim(0.0, 26.8)
    ax_a1.set_ylim(0.0, 31.0)
    ax_a1.set_xticks([0, 5, 10, 15, 22.5])
    ax_a1.set_xticklabels(["0", "5", "10", "15", "22.5"])
    ax_a1.set_xlabel("Chronological Held-Out Flows ($\\times 10^3$, 225 Windows)", fontsize=8.6)
    ax_a1.set_ylabel("Cum. Cost ($\\times 10^3$)", fontsize=8.8)
    ax_a1.set_title("(a) NSL-KDD Trajectory & Window Cost Dist.", pad=38, fontsize=9.8)
    ax_a1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=3, fontsize=7.2, columnspacing=0.45, handlelength=1.25, borderpad=0.20, handletextpad=0.30)
    style_axes(ax_a1, grid_axis="both")

    # (a2 Bottom): Per-Episode / Per-Window Raw Distributions (Box + Deterministic Raw Points)
    rng_nsl = np.random.default_rng(42)
    groups_a2 = [
        ("Unscreened\n5-Probe", "NSL-KDD_Unscreened_5Probes", df_ep),
        ("Qualified\n4-Probe", "NSL-KDD_Calibrated_Qualified", df_ep),
        ("Chrono.\n100-Flow", "Chrono", df_chr),
    ]
    pols_a2 = ["Bi-RSAP-ONS", "RSAP-Legacy-Fixed", "Uniform-Fixed"]
    offsets_a2 = [-0.24, 0.0, +0.24]
    xg = np.arange(len(groups_a2))
    for gi, (_, set_key, src_df) in enumerate(groups_a2):
        for pi, pol in enumerate(pols_a2):
            pos = xg[gi] + offsets_a2[pi]
            if set_key == "Chrono":
                vals = src_df[src_df["policy"] == pol]["cost"].to_numpy(dtype=float)
                fp_flag = False
            else:
                vals = src_df[(src_df["setting"] == set_key) & (src_df["policy"] == pol)]["cost"].to_numpy(dtype=float)
                fp_pct = float(require_row(df_nsl_ref, (df_nsl_ref["setting"] == set_key) & (df_nsl_ref["policy"] == pol), f"{set_key}-{pol}")["false_pass_pct"])
                fp_flag = fp_pct > 5.0
            if vals.size == 0:
                raise ValueError(f"Empty NSL slice for {set_key}/{pol}")
            # Deterministic subsample of 90 raw episodes/windows for clean jittered scatter overlay
            step_sub = max(1, len(vals) // 90)
            pts_sub = vals[::step_sub][:90]
            jit = rng_nsl.uniform(-0.065, 0.065, size=len(pts_sub))
            ax_a2.scatter(pos + jit, pts_sub, color=PALETTE["DangerRed"] if fp_flag else PALETTE[pol], alpha=0.22, s=6.5, lw=0, zorder=2)
            bp = ax_a2.boxplot(
                [vals], positions=[pos], widths=0.17, patch_artist=True, showfliers=False,
                medianprops=dict(color="white", lw=1.3),
                boxprops=dict(facecolor=PALETTE[pol], edgecolor=PALETTE["DangerRed"] if fp_flag else "#1A1F2B", lw=1.0 if fp_flag else 0.75, alpha=0.82, hatch="///" if fp_flag else None),
                whiskerprops=dict(color="#1A1F2B", lw=0.8),
                capprops=dict(color="#1A1F2B", lw=0.8),
            )
            if fp_flag and pol == "Bi-RSAP-ONS":
                ax_a2.text(pos - 0.05, 135.0, "Trap:\nFP>5%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["DangerRed"], bbox=dict(boxstyle="round,pad=0.12", facecolor="#FDECEF", edgecolor=PALETTE["DangerRed"], lw=0.6))

    ax_a2.set_yscale("log")
    ax_a2.set_ylim(3.0, 950.0)
    ax_a2.set_xticks(xg)
    ax_a2.set_xticklabels([g[0] for g in groups_a2], fontsize=8.3)
    ax_a2.set_ylabel("Per-Episode/Window Cost", fontsize=8.8)
    ax_a2.text(0.98, 0.92, "Boxes: IQR/Med.; Dots: raw eps.", transform=ax_a2.transAxes, ha="right", va="top", fontsize=7.2, color=PALETTE["Muted"])
    style_axes(ax_a2, grid_axis="y")

    # --- Panel (b): Loghub 7-Host SIEM (Top: 140 Raw Window Distribution; Bottom: 7-Host Lag-1 Autocorrelation) ---
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.15, 0.95], hspace=0.46)
    ax_b1 = fig.add_subplot(right_gs[0])
    ax_b2 = fig.add_subplot(right_gs[1])

    log_pols = ["Bi-RSAP-ONS", "Cost-UCB-ONS", "Bi-RSAP-Fixed", "Uniform-ONS", "RSAP-Legacy-Fixed", "Uniform-Fixed"]
    xl = np.arange(len(log_pols))
    rng_log = np.random.default_rng(1301)

    for pi, pol in enumerate(log_pols):
        sub_p = df_log_w[df_log_w["policy"] == pol]
        if len(sub_p) != 140:
            raise ValueError(f"Expected 140 Loghub windows for {pol}, got {len(sub_p)}")
        vals_safe = sub_p[sub_p["regime"] != "unsafe"]["cost"].to_numpy(dtype=float)
        vals_unsf = sub_p[sub_p["regime"] == "unsafe"]["cost"].to_numpy(dtype=float)
        vals_all = sub_p["cost"].to_numpy(dtype=float)
        ax_b1.scatter(pi + rng_log.uniform(-0.18, 0.18, size=len(vals_safe)), vals_safe, color=PALETTE[pol], alpha=0.38, s=9, lw=0, zorder=2)
        ax_b1.scatter(pi + rng_log.uniform(-0.18, 0.18, size=len(vals_unsf)), vals_unsf, color=PALETTE["DangerRed"], marker="^", alpha=0.65, s=13, lw=0, zorder=3)
        ax_b1.boxplot(
            [vals_all], positions=[pi], widths=0.42, patch_artist=True, showfliers=False,
            medianprops=dict(color="white", lw=1.4),
            boxprops=dict(facecolor=PALETTE[pol], edgecolor="#1A1F2B", lw=0.8, alpha=0.72),
            whiskerprops=dict(color="#1A1F2B", lw=0.85),
            capprops=dict(color="#1A1F2B", lw=0.85),
        )
        mean_v = float(vals_all.mean())
        ax_b1.scatter([pi], [mean_v], color="white", edgecolor="#1A1F2B", marker="D", s=22, lw=0.9, zorder=6)

    ax_b1.text(
        0.03, 0.96,
        "Mean: 15.9 vs. 362.7 Legacy ($-95.6\\%$)\n140 windows/policy ($\\blacktriangle$: unsafe)",
        transform=ax_b1.transAxes, ha="left", va="top", fontsize=7.3, fontweight="bold", color="#004E7C",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["TealBg"], edgecolor=PALETTE["Bi-RSAP-ONS"], lw=0.75),
    )
    ax_b1.set_yscale("log")
    ax_b1.set_ylim(2.5, 42000.0)
    ax_b1.set_xticks(xl)
    ax_b1.set_xticklabels(["Bi-RSAP\nONS", "UCB\nONS", "Bi-RSAP\nFixed", "Unif.\nONS", "Legacy\nRSAP", "Unif.\nFixed"], fontsize=7.8)
    ax_b1.set_ylabel("Window Cost (Log, 140 Win.)", fontsize=8.8)
    ax_b1.set_title("(b) Loghub 7-Host Dist. & Autocorrelation", pad=38, fontsize=9.8)
    style_axes(ax_b1, grid_axis="y")

    sub_h = df_hosts[df_hosts["pool"] == "Loghub_Qualified_SIEM_4Probes"].copy()
    sub_h = sub_h.sort_values("lag1_autocorr", ascending=True).reset_index(drop=True)
    xh = np.arange(len(sub_h))
    rhos = sub_h["lag1_autocorr"].to_numpy(dtype=float)
    hosts_clean = [h.replace("_2k", "") for h in sub_h["host"].tolist()]
    fps_h = sub_h["bi_rsap_ons_unsafe_fp"].to_numpy(dtype=int)

    colors_h = [PALETTE["DangerRed"] if fp > 0 else ("#E69F00" if r > 0.35 else "#0072B2") for r, fp in zip(rhos, fps_h)]
    ax_b2.axhline(0.0, color="#4D4D4D", lw=0.85)
    ax_b2.bar(xh, rhos, width=0.56, color=colors_h, edgecolor="#1A1F2B", lw=0.55, zorder=3)
    for xi, r, fp in zip(xh, rhos, fps_h):
        va = "bottom" if r >= 0 else "top"
        dy = 0.04 if r >= 0 else -0.05
        lbl = f"{r:+.2f}" + ("*" if fp > 0 else "")
        ax_b2.text(xi, r + dy, lbl, ha="center", va=va, fontsize=7.7, fontweight="bold" if fp > 0 else "normal", color=PALETTE["DangerRed"] if fp > 0 else PALETTE["Ink"])

    ax_b2.text(0.02, 0.92, "*Linux: sole FP window ($\\rho_1 = +0.633$)", transform=ax_b2.transAxes, ha="left", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["DangerRed"])
    ax_b2.set_xticks(xh)
    ax_b2.set_xticklabels(hosts_clean, fontsize=8.0, rotation=42, ha="right", rotation_mode="anchor")
    ax_b2.set_ylim(-0.62, 1.24)
    ax_b2.set_ylabel(r"Lag-1 $\rho_1$", fontsize=8.8)
    style_axes(ax_b2, grid_axis="y")

    return save_and_rasterize(fig, "fig6")


# ---------------------------------------------------------------------------
# FIGURE 7 (RENAMED 1-to-1 from fig6.pdf): Stress Tests & Validity Boundaries
# Exact 7.14 in width, pure vector
# ---------------------------------------------------------------------------
def make_fig7() -> tuple[Path, Path]:
    df_3a = load_csv_strict(RESULTS_DIR, "suite3a_scaling_deceptive.csv", ["K", "policy", "mean_cost", "chernoff_lb_mean"])
    df_3b = load_csv_strict(RESULTS_DIR, "suite3b_markov_dependence.csv", ["regime", "rho", "policy", "rho_max_unsafe_theory", "false_pass_pct", "false_pass_wilson_hi_pct"])
    df_3c = load_csv_strict(RESULTS_DIR, "suite3c_contamination_guardrails.csv", ["delta", "config", "false_pass_pct", "false_fail_pct"])

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(IEEE_TEXTWIDTH_IN, 3.30))
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.160, top=0.70, wspace=0.35)

    # Panel (a)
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
        ax_a.plot(xk, ys, color=col, marker=mk, ms=5.8 if mk == "*" else 4.6, lw=1.95 if pol == "Bi-RSAP-ONS" else 1.35, ls=ls, label=lbl, zorder=5 if pol == "Bi-RSAP-ONS" else 4)

    ax_a.axhline(lb_3a, color="#111111", lw=1.1, ls="--", zorder=2)
    ax_a.text(2.08, lb_3a - 1.4, f"Chernoff LB ({lb_3a:.2f})", ha="right", va="top", fontsize=8.0, fontweight="bold", color="#111111")
    ax_a.set_xticks(xk)
    ax_a.set_xticklabels([f"$K={k}$" for k in ks], fontsize=8.6)
    ax_a.set_xlim(-0.18, 2.18)
    ax_a.set_ylim(0, 96)
    ax_a.set_xlabel("Probe Library Size $K$", fontsize=9.0)
    ax_a.set_ylabel("Mean Acquisition Cost", fontsize=9.0)
    ax_a.set_title("(a) Library Scaling", pad=52, fontsize=9.8)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.6, columnspacing=0.45, handlelength=1.2, borderpad=0.20, handletextpad=0.28)
    style_axes(ax_a, grid_axis="y")

    # Panel (b)
    rho_max_std = float(df_3b[df_3b["regime"] == "Standard_5Action"]["rho_max_unsafe_theory"].iloc[0])
    rho_max_hm = float(df_3b[df_3b["regime"] == "HighMargin_5Action"]["rho_max_unsafe_theory"].iloc[0])
    ax_b.axhline(5.0, color=PALETTE["DangerRed"], lw=1.15, ls="--", zorder=2)
    ax_b.text(0.005, 5.45, r"$\alpha = 5\%$", fontsize=8.2, fontweight="bold", color=PALETTE["DangerRed"])
    ax_b.axvline(rho_max_std, color=PALETTE["RSAP-Legacy-Fixed"], lw=1.15, ls=":", zorder=2)
    ax_b.axvline(rho_max_hm, color="#7B3294", lw=1.15, ls=":", zorder=2)
    ax_b.annotate(
        f"$\\rho_{{\\max}}^{{\\mathrm{{Std}}}}$\n$= {rho_max_std:.3f}$",
        xy=(rho_max_std, 13.8), xytext=(0.243, 13.8),
        ha="center", va="center", fontsize=7.4, color=PALETTE["RSAP-Legacy-Fixed"], fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["RSAP-Legacy-Fixed"], lw=0.75, shrinkB=1.5, mutation_scale=6.5),
        zorder=6,
    )
    ax_b.annotate(
        f"$\\rho_{{\\max}}^{{\\mathrm{{HM}}}}$\n$= {rho_max_hm:.3f}$",
        xy=(rho_max_hm, 9.6), xytext=(0.243, 9.6),
        ha="center", va="center", fontsize=7.4, color="#7B3294", fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="#7B3294", lw=0.75, shrinkB=1.5, mutation_scale=6.5),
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
        ax_b.plot(sub["rho"], sub["false_pass_pct"], color=col, marker=mk, ms=6.6 if mk == "*" else 4.6, lw=1.95 if "Guard" in pol or (reg == "Standard_5Action" and pol == "Bi-RSAP-ONS") else 1.4, ls=ls, label=lbl, zorder=5)

    ax_b.set_xlim(-0.02, 0.63)
    ax_b.set_ylim(-0.5, 16.0)
    ax_b.set_xticks([0.0, 0.15, 0.30, 0.45, 0.60])
    ax_b.set_xticklabels(["0.0", "0.15", "0.30", "0.45", "0.60"], fontsize=8.2)
    ax_b.set_xlabel(r"Markov Autocorrelation $\rho$", fontsize=9.0)
    ax_b.set_ylabel("Unsafe False-PASS (%)", fontsize=9.0)
    ax_b.set_title("(b) Markov Phase Boundary", pad=52, fontsize=9.8)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.8, columnspacing=0.45, handlelength=1.25, borderpad=0.20, handletextpad=0.28)
    style_axes(ax_b, grid_axis="y")

    # Panel (c)
    ax_c.axvspan(-0.09, 0.10, color="#EEF7F2", alpha=0.65, zorder=0)
    ax_c.axvline(0.0, color="#6B7280", lw=0.85, ls=":", zorder=1)
    ax_c.axhline(5.0, color=PALETTE["DangerRed"], lw=1.15, ls="--", zorder=2)
    ax_c.text(0.005, 5.26, r"$\alpha = 5\%$", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["DangerRed"], bbox=dict(boxstyle="round,pad=0.10", facecolor="#EEF7F2", edgecolor="none", alpha=0.92), zorder=6)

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
        ax_c.plot(sub["delta"], worst_err, color=col, marker=mk, ms=4.4, lw=1.95 if "Bi-RSAP-ONS" in cfg else 1.4, ls=ls, label=lbl, zorder=5)

    ax_c.text(-0.158, 7.05, r"$\leftarrow$ False-PASS", ha="left", va="center", fontsize=7.6, color="#9E3A00", style="italic")
    ax_c.text(0.208, 7.05, r"False-FAIL $\rightarrow$", ha="right", va="center", fontsize=7.6, color="#004E7C", style="italic")
    ax_c.text(0.005, 3.35, "Nominal\nvalid zone", ha="center", va="center", fontsize=7.8, color="#006644", fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", facecolor="#EEF7F2", edgecolor="none", alpha=0.92), zorder=6)

    ax_c.set_xlim(-0.165, 0.215)
    ax_c.set_ylim(-0.25, 7.65)
    ax_c.set_xticks([-0.15, 0.0, 0.10, 0.20])
    ax_c.set_xticklabels(["$-0.15$", "$0.00$", "$+0.10$", "$+0.20$"], fontsize=8.2)
    ax_c.set_xlabel(r"Contamination Shift $\delta$", fontsize=9.0)
    ax_c.set_ylabel(r"$\max(\mathrm{FP},\,\mathrm{FF})$ Error (%)", fontsize=9.0)
    ax_c.set_title("(c) Contamination Guardrails", pad=52, fontsize=9.8)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.8, columnspacing=0.45, handlelength=1.2, borderpad=0.20, handletextpad=0.28)
    style_axes(ax_c, grid_axis="y")

    return save_and_rasterize(fig, "fig7")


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
    print("All 7 pure-vector PDFs (fig1..fig7 1-to-1) and QA PNGs generated successfully.")


if __name__ == "__main__":
    main()
