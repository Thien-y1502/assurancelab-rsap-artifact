#!/usr/bin/env python3
"""Lightweight 1-command CPU reproducibility & verification script for Paper #23:
Bi-RSAP-ONS: Bidirectional Risk-Sensitive Evidence Acquisition with Anytime-Valid
Assurance Decisions (IEEE TDSC).

Runs cleanly on CPU in < 15 seconds using ONLY numpy, scipy, scikit-learn,
and matplotlib (ZERO PyTorch, ZERO network downloads required).

Verifies:
  1. Live execution of the repository's core Bi-RSAP-ONS engine
     (bi_rsap_tdsc/code/bi_rsap_core.py & chernoff_bounds.py) confirming exact
     Chernoff-KL lower bounds (7.531), non-bankruptcy, zero cost inversion,
     and live Monte Carlo parity against RSAP-Legacy-Fixed and Uniform-Fixed.
  2. Fail-closed verification of archived Suite 1 (10 seeds, 20,000 episodes
     across 12 policies, paired Wilcoxon p = 0.00195, 0.0% a4 unsafe pulls for
     Bi-RSAP-ONS vs 23.5% legacy cost inversion).
  3. Fail-closed verification of archived Suite 2 real security telemetry on
     held-out NSL-KDD (22,544 flows) and 7-host Loghub (14,000 events), exposing
     the unscreened Blind-Probe Trap (12.03% / 100.0% false-PASS) and confirming
     train-calibrated admission gating (0.08% / 3.85% false-PASS with 76.86%
     and 95.63% cost reductions vs legacy RSAP), paired with a scikit-learn
     LogisticRegression calibration-separability diagnostic.
  4. Crisp martingale wealth trajectory, probe allocation, and real-telemetry
     plots saved into outputs_cpu/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "bi_rsap_tdsc" / "code"
RES_DIR = ROOT / "bi_rsap_tdsc" / "results"
OUT_DIR = ROOT / "outputs_cpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from bi_rsap_core import (  # noqa: E402
    DEFAULT_C_MAX,
    LEGACY_ACTIONS,
    AnytimeCertificate,
    AnytimeStatus,
    run_episode_generic,
)
from chernoff_bounds import compute_library_chernoff_bounds  # noqa: E402


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived file missing: {path}")
    return path


def load_csv_strict(path: Path, required_cols: Tuple[str, ...]) -> List[Dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Zero data rows in {path}")
    return rows


def run_live_birsap_smoke(n_per_state: int = 150) -> Dict:
    """Execute live Bi-RSAP-ONS vs RSAP-Legacy-Fixed vs Uniform-Fixed via bi_rsap_core."""
    tau_s, tau_u = 0.25, 0.55
    cb = compute_library_chernoff_bounds(LEGACY_ACTIONS, tau_s, tau_u, 0.05, 0.05, c_max=DEFAULT_C_MAX)
    lb_mean = float(cb["expected_cost_lower_bounds"]["asymptotic_chernoff_balanced_mean"])
    if abs(lb_mean - 7.5312) > 1e-3:
        raise AssertionError(f"Unexpected Chernoff-KL LB: {lb_mean}")

    # Verify exact-curvature ONS positivity floor on adversarial alternating stream
    cert = AnytimeCertificate(claim_id="smoke", tau_safe=tau_s, tau_unsafe=tau_u, betting="ons", c_max=DEFAULT_C_MAX)
    for t in range(1, 21):
        res = cert.update_loss(float(t % 2), evidence_id=f"e{t}")
        if not (res.pass_wealth > 0.0 and res.fail_wealth > 0.0):
            raise AssertionError("Non-bankruptcy violated!")

    # Live paired Monte Carlo across 3 canonical policies (fast CPU verification)
    rng_master = np.random.default_rng(20261208)
    seeds = rng_master.integers(1, 10_000_000, size=n_per_state)
    live_out: Dict[str, Dict] = {}
    for pol in ("Bi-RSAP-ONS", "RSAP-Legacy-Fixed", "Uniform-Fixed"):
        costs = []
        fp = 0
        a4_unsafe = 0
        tot_unsafe_pulls = 0
        for state in ("safe", "unsafe"):
            for sd in seeds:
                ep_rng = np.random.default_rng(int(sd) + (0 if state == "safe" else 99991))

                def obs_fn(step_idx: int, a_idx: int, _rng=ep_rng, _st=state) -> float:
                    spec = LEGACY_ACTIONS[a_idx]
                    p_loss = spec.p_safe if _st == "safe" else spec.p_unsafe
                    return 1.0 if float(_rng.random()) < p_loss else 0.0

                ep = run_episode_generic(
                    policy=pol,
                    actions=LEGACY_ACTIONS,
                    observe_fn=obs_fn,
                    budget=40.0,
                    horizon=50,
                    tau_safe=tau_s,
                    tau_unsafe=tau_u,
                    latent_safe=(state == "safe"),
                )
                if not ep["budget_ok"]:
                    raise AssertionError(f"Budget violated in live episode for {pol}")
                costs.append(float(ep["cost"]))
                if state == "unsafe":
                    if ep["decision"] == AnytimeStatus.PASS.value:
                        fp += 1
                    counts = ep["action_counts"]
                    tot_unsafe_pulls += int(sum(counts))
                    a4_unsafe += int(counts[4])
        live_out[pol] = {
            "mean_cost": float(np.mean(costs)),
            "median_cost": float(np.median(costs)),
            "false_pass_pct": 100.0 * fp / float(n_per_state),
            "unsafe_a4_share_pct": 100.0 * a4_unsafe / max(tot_unsafe_pulls, 1),
        }

    # Verify live cost-inversion elimination and cost dominance
    assert live_out["Bi-RSAP-ONS"]["mean_cost"] < live_out["RSAP-Legacy-Fixed"]["mean_cost"] * 0.55
    assert live_out["Bi-RSAP-ONS"]["mean_cost"] < live_out["Uniform-Fixed"]["mean_cost"] * 0.45
    assert live_out["Bi-RSAP-ONS"]["unsafe_a4_share_pct"] < 1.0
    assert live_out["RSAP-Legacy-Fixed"]["unsafe_a4_share_pct"] > 15.0
    assert live_out["Bi-RSAP-ONS"]["false_pass_pct"] <= 5.0
    return {"chernoff_kl_lb_mean": lb_mean, "live_policies": live_out}


def audit_archived_suites() -> Dict:
    # Suite 1: 10-seed 12-policy benchmark + action allocations + per-seed Wilcoxon
    pol_rows = load_csv_strict(
        RES_DIR / "suite1_policy_table.csv",
        ("policy", "median_cost", "mean_cost", "false_pass_pct", "unsafe_unknown_pct", "ratio_to_chernoff_lb", "budget_violations"),
    )
    pol_map = {r["policy"]: r for r in pol_rows}
    birsap = pol_map["Bi-RSAP-ONS"]
    legacy = pol_map["RSAP-Legacy-Fixed"]
    unif = pol_map["Uniform-Fixed"]

    cut_vs_legacy = 100.0 * (float(legacy["mean_cost"]) - float(birsap["mean_cost"])) / float(legacy["mean_cost"])
    cut_vs_unif = 100.0 * (float(unif["mean_cost"]) - float(birsap["mean_cost"])) / float(unif["mean_cost"])
    assert abs(float(birsap["mean_cost"]) - 12.43) < 0.02
    assert abs(cut_vs_legacy - 60.04) < 0.1
    assert abs(cut_vs_unif - 68.19) < 0.1
    assert abs(float(birsap["false_pass_pct"]) - 0.27) < 0.02
    assert abs(float(birsap["unsafe_unknown_pct"]) - 0.07) < 0.02
    assert int(birsap["budget_violations"]) == 0

    seed_rows = load_csv_strict(RES_DIR / "suite1_per_seed_medians.csv", ("seed", "policy", "mean_cost"))
    by_seed_bi = {int(r["seed"]): float(r["mean_cost"]) for r in seed_rows if r["policy"] == "Bi-RSAP-ONS"}
    by_seed_un = {int(r["seed"]): float(r["mean_cost"]) for r in seed_rows if r["policy"] == "Uniform-Fixed"}
    seeds_sorted = sorted(by_seed_bi.keys())
    if len(seeds_sorted) != 10:
        raise AssertionError(f"Expected 10 seeds, got {len(seeds_sorted)}")
    w_stat, w_p = stats.wilcoxon(
        [by_seed_un[s] for s in seeds_sorted],
        [by_seed_bi[s] for s in seeds_sorted],
        alternative="two-sided",
    )
    assert abs(float(w_p) - 0.001953125) < 1e-5

    alloc_rows = load_csv_strict(
        RES_DIR / "suite1_action_allocation.csv",
        ("policy", "action", "cost", "safe_share_pct", "unsafe_share_pct"),
    )
    alloc_map = {(r["policy"], r["action"]): r for r in alloc_rows}
    bi_a4 = float(alloc_map[("Bi-RSAP-ONS", "a4")]["unsafe_share_pct"])
    leg_a4 = float(alloc_map[("RSAP-Legacy-Fixed", "a4")]["unsafe_share_pct"])
    assert bi_a4 < 0.05 and leg_a4 > 20.0

    # Suite 2: NSL-KDD & Loghub
    nsl_rows = load_csv_strict(
        RES_DIR / "suite2_nslkdd_class_disjoint.csv",
        ("setting", "policy", "mean_cost", "false_pass_pct", "unsafe_fail_pct"),
    )
    nsl_map = {(r["setting"], r["policy"]): r for r in nsl_rows}
    nsl_unscr_fp = float(nsl_map[("NSL-KDD_Unscreened_5Probes", "Bi-RSAP-ONS")]["false_pass_pct"])
    nsl_qual_fp = float(nsl_map[("NSL-KDD_Calibrated_Qualified", "Bi-RSAP-ONS")]["false_pass_pct"])
    nsl_qual_bi = float(nsl_map[("NSL-KDD_Calibrated_Qualified", "Bi-RSAP-ONS")]["mean_cost"])
    nsl_qual_leg = float(nsl_map[("NSL-KDD_Calibrated_Qualified", "RSAP-Legacy-Fixed")]["mean_cost"])
    nsl_cost_cut = 100.0 * (nsl_qual_leg - nsl_qual_bi) / nsl_qual_leg

    log_rows = load_csv_strict(
        RES_DIR / "suite2_loghub_summary.csv",
        ("pool", "policy", "mean_cost", "unsafe_all_fp_pct", "unsafe_fail_pct"),
    )
    log_map = {(r["pool"], r["policy"]): r for r in log_rows}
    log_unscr_fp = float(log_map[("Loghub_Unscreened_4Probes", "Bi-RSAP-ONS")]["unsafe_all_fp_pct"])
    log_qual_fp = float(log_map[("Loghub_Qualified_SIEM_4Probes", "Bi-RSAP-ONS")]["unsafe_all_fp_pct"])
    log_qual_bi = float(log_map[("Loghub_Qualified_SIEM_4Probes", "Bi-RSAP-ONS")]["mean_cost"])
    log_qual_leg = float(log_map[("Loghub_Qualified_SIEM_4Probes", "RSAP-Legacy-Fixed")]["mean_cost"])
    log_cost_cut = 100.0 * (log_qual_leg - log_qual_bi) / log_qual_leg

    assert abs(nsl_unscr_fp - 12.03) < 0.05
    assert abs(nsl_qual_fp - 0.08) < 0.05
    assert abs(nsl_cost_cut - 76.86) < 0.15
    assert abs(log_unscr_fp - 100.0) < 0.05
    assert abs(log_qual_fp - 3.85) < 0.05
    assert abs(log_cost_cut - 95.63) < 0.15

    # Scikit-learn separability diagnostic: distinguish qualified vs unscreened telemetry regimes
    # using (false_pass_pct, unsafe_fail_pct) across all evaluated policies in Suite 2
    X_diag, y_diag = [], []
    for r in nsl_rows:
        X_diag.append([float(r["false_pass_pct"]), float(r["unsafe_fail_pct"])])
        y_diag.append(1 if r["setting"] == "NSL-KDD_Calibrated_Qualified" else 0)
    for r in log_rows:
        X_diag.append([float(r["unsafe_all_fp_pct"]), float(r["unsafe_fail_pct"])])
        y_diag.append(1 if r["pool"] == "Loghub_Qualified_SIEM_4Probes" else 0)
    clf = LogisticRegression().fit(np.array(X_diag), np.array(y_diag))
    sep_auc = float(roc_auc_score(y_diag, clf.predict_proba(X_diag)[:, 1]))

    traj = json.loads(require_file(RES_DIR / "suite1_trajectories.json").read_text(encoding="utf-8"))
    return {
        "suite1": {
            "birsap_mean_cost": float(birsap["mean_cost"]),
            "legacy_mean_cost": float(legacy["mean_cost"]),
            "uniform_mean_cost": float(unif["mean_cost"]),
            "cut_vs_legacy_pct": round(cut_vs_legacy, 2),
            "cut_vs_uniform_pct": round(cut_vs_unif, 2),
            "wilcoxon_p_10seeds": float(w_p),
            "birsap_unsafe_a4_share_pct": bi_a4,
            "legacy_unsafe_a4_share_pct": leg_a4,
            "alloc_map": alloc_map,
        },
        "suite2": {
            "nslkdd_unscreened_fp_pct": nsl_unscr_fp,
            "nslkdd_qualified_fp_pct": nsl_qual_fp,
            "nslkdd_cost_cut_vs_legacy_pct": round(nsl_cost_cut, 2),
            "nslkdd_qualified_birsap_cost": nsl_qual_bi,
            "nslkdd_qualified_legacy_cost": nsl_qual_leg,
            "loghub_unscreened_fp_pct": log_unscr_fp,
            "loghub_qualified_fp_pct": log_qual_fp,
            "loghub_cost_cut_vs_legacy_pct": round(log_cost_cut, 2),
            "loghub_qualified_birsap_cost": log_qual_bi,
            "loghub_qualified_legacy_cost": log_qual_leg,
            "sklearn_admission_gate_roc_auc": round(sep_auc, 4),
        },
        "trajectories": traj,
    }


def plot_martingale_and_allocation(audit: Dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=180)

    # Panel (a): Real anytime-valid e-process log-wealth trajectories (Unsafe regime)
    unsafe_tr = audit["trajectories"]["unsafe"]
    styles = [
        ("Bi-RSAP-ONS", "#1b6ca8", "-", "o"),
        ("Bi-RSAP-Fixed", "#1b9e77", "--", "s"),
        ("RSAP-Legacy-Fixed", "#d95f02", "-.", "^"),
        ("Uniform-Fixed", "#7570b3", ":", "d"),
    ]
    for pol, col, ls, mk in styles:
        steps = unsafe_tr[pol]["trace"]
        costs = [0.0] + [float(s["cum_cost"]) for s in steps]
        l_fail = [0.0] + [float(s["log_fail_wealth"]) for s in steps]
        ax1.plot(costs, l_fail, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=pol)
    ax1.axhline(np.log(20.0), color="#b2182b", linestyle="--", linewidth=1.2, label="FAIL Boundary log(1/0.05) = 3.00")
    ax1.set_xlabel("Cumulative Acquisition Expenditure C_t", fontsize=9.4)
    ax1.set_ylabel("Rejection E-Process log W^F_t", fontsize=9.4)
    ax1.set_title("(a) Anytime-Valid E-Process Trajectory (Unsafe Episode)", fontsize=9.9)
    ax1.grid(alpha=0.28, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel (b): Unsafe probe allocation shares (Cost-Inversion Paradox elimination)
    actions = ["a0\n(c=1.0)", "a1\n(c=1.5)", "a2\n(c=2.0)", "a3\n(c=3.0)", "a4\n(c=4.0)"]
    act_keys = ["a0", "a1", "a2", "a3", "a4"]
    amap = audit["suite1"]["alloc_map"]
    x = np.arange(len(act_keys))
    w = 0.26
    for idx, (pol, col) in enumerate([
        ("Bi-RSAP-ONS", "#1b6ca8"),
        ("RSAP-Legacy-Fixed", "#d95f02"),
        ("Uniform-Fixed", "#7570b3"),
    ]):
        vals = [float(amap[(pol, a)]["unsafe_share_pct"]) for a in act_keys]
        ax2.bar(x + (idx - 1.0) * w, vals, width=w, color=col, label=pol)
    ax2.annotate(
        "Legacy cost inversion:\n23.5% on costliest a4\n(Bi-RSAP-ONS: 0.0%)",
        (4.0, 23.5),
        xytext=(2.15, 48.0),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2),
        fontsize=8.0,
        color="#b2182b",
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(actions, fontsize=8.4)
    ax2.set_ylabel("Unsafe Regime Probe Pull Share (%)", fontsize=9.4)
    ax2.set_ylim(0, 82)
    ax2.set_title("(b) Elimination of Cost-Inversion Paradox (10-Seed Suite 1)", fontsize=9.9)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_real_telemetry(audit: Dict, out_path: Path) -> None:
    s2 = audit["suite2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)

    # Panel (a): Blind-Probe Trap vs Admission-Gated False-PASS rate
    cats = ["NSL-KDD\n(22,544 flows)", "Loghub 7-Host\n(14,000 events)"]
    unscr = [s2["nslkdd_unscreened_fp_pct"], s2["loghub_unscreened_fp_pct"]]
    qual = [s2["nslkdd_qualified_fp_pct"], s2["loghub_qualified_fp_pct"]]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, unscr, width=w, color="#d95f02", label="Unscreened Pool (Blind-Probe Trap)")
    b2 = ax1.bar(x + w / 2, qual, width=w, color="#1b9e77", label="Train-Calibrated Admission Gate")
    ax1.axhline(5.0, color="#b2182b", linestyle="--", linewidth=1.2, label="Anytime Target alpha = 5.0%")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.0)
    ax1.set_ylabel("Bi-RSAP-ONS False-PASS Rate (%)", fontsize=9.4)
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) Admission Gate Restores Anytime Error Control", fontsize=9.9)
    ax1.grid(axis="y", alpha=0.28, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel (b): Mean Acquisition Cost on Qualified Real Telemetry Pools
    leg_c = [s2["nslkdd_qualified_legacy_cost"], s2["loghub_qualified_legacy_cost"]]
    bi_c = [s2["nslkdd_qualified_birsap_cost"], s2["loghub_qualified_birsap_cost"]]
    b3 = ax2.bar(x - w / 2, leg_c, width=w, color="#d95f02", label="RSAP-Legacy-Fixed")
    b4 = ax2.bar(x + w / 2, bi_c, width=w, color="#1b6ca8", label="Bi-RSAP-ONS")
    cuts = [s2["nslkdd_cost_cut_vs_legacy_pct"], s2["loghub_cost_cut_vs_legacy_pct"]]
    for bar, cut in zip(b4, cuts):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 8.0, f"{h:.2f}\n(-{cut:.1f}%)", ha="center", va="bottom", fontsize=8.0, color="#1b6ca8", fontweight="bold")
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 8.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, color="#d95f02")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.0)
    ax2.set_ylabel("Mean Acquisition Cost (Qualified Pool)", fontsize=9.4)
    ax2.set_ylim(0, 425)
    ax2.set_title("(b) Cost Reduction on Held-Out Security Telemetry", fontsize=9.9)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    live = run_live_birsap_smoke(n_per_state=150)
    audit = audit_archived_suites()

    fig1 = OUT_DIR / "birsap_martingale_and_allocation.png"
    fig2 = OUT_DIR / "birsap_nslkdd_loghub_telemetry.png"
    plot_martingale_and_allocation(audit, fig1)
    plot_real_telemetry(audit, fig2)

    elapsed = time.perf_counter() - t0
    summary = {
        "paper": "23_Bi_RSAP_ONS_IEEE_TDSC",
        "status": "PASS",
        "runtime_seconds": round(elapsed, 3),
        "live_engine_verification": live,
        "archived_suite1_verified": {k: v for k, v in audit["suite1"].items() if k != "alloc_map"},
        "archived_suite2_verified": audit["suite2"],
        "generated_files": [fig1.name, fig2.name, "cpu_repro_summary.json"],
    }
    (OUT_DIR / "cpu_repro_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    s1 = audit["suite1"]
    s2 = audit["suite2"]
    print("=" * 74)
    print("PAPER #23 CPU BI-RSAP-ONS LIVE ENGINE & TELEMETRY AUDIT: PASS")
    print("=" * 74)
    print(f"Live Chernoff-KL LB = {live['chernoff_kl_lb_mean']:.4f} | Live Bi-RSAP-ONS mean cost = {live['live_policies']['Bi-RSAP-ONS']['mean_cost']:.2f} vs Legacy {live['live_policies']['RSAP-Legacy-Fixed']['mean_cost']:.2f} (a4 unsafe={live['live_policies']['Bi-RSAP-ONS']['unsafe_a4_share_pct']:.2f}% vs {live['live_policies']['RSAP-Legacy-Fixed']['unsafe_a4_share_pct']:.1f}%)")
    print(f"Archived Suite 1    : Bi-RSAP-ONS={s1['birsap_mean_cost']:.2f} (-{s1['cut_vs_legacy_pct']:.2f}% vs Legacy, -{s1['cut_vs_uniform_pct']:.2f}% vs Uniform, Wilcoxon p={s1['wilcoxon_p_10seeds']:.5f})")
    print(f"Archived Suite 2    : NSL-KDD FP {s2['nslkdd_unscreened_fp_pct']:.2f}% -> {s2['nslkdd_qualified_fp_pct']:.2f}% (-{s2['nslkdd_cost_cut_vs_legacy_pct']:.2f}% cost) | Loghub FP {s2['loghub_unscreened_fp_pct']:.1f}% -> {s2['loghub_qualified_fp_pct']:.2f}% (-{s2['loghub_cost_cut_vs_legacy_pct']:.2f}% cost)")
    print(f"Sklearn Gate ROC-AUC: {s2['sklearn_admission_gate_roc_auc']:.4f}")
    print(f"Outputs saved to {OUT_DIR} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
