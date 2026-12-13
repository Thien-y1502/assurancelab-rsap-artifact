"""Suite 1: Exact Legacy Parity + 10-Seed 12-Policy Controlled Benchmark for Bi-RSAP-ONS.

Executes:
  0. Bit-for-bit legacy parity verification against run_rsap_v2.py (5 seeds, 10,000 episodes/policy).
  1. Exhaustive formal proof & exact ONS regret audit (2^10 = 1,024 sequences).
  2. Full 10-seed x 2,000-episode/seed (= 20,000 episodes/policy) paired benchmark across
     all 12 genuinely distinct policies with exact Chernoff-KL optimality ratios.
  3. Paired across-seed Student-t 95% CIs (df=9), exact paired Wilcoxon signed-rank p-values,
     paired Cohen's d_z, episode-level Cliff's delta, and 95% Wilson CIs.
  4. 9-cell (budget x shift) sensitivity grid across key certified policies.
  5. Paired Safe & Unsafe episode wealth/stake/action trajectories for Figure 7.

Outputs saved to ../results/:
  - suite1_proof_and_chernoff.json
  - suite1_summary.json
  - suite1_policy_table.csv
  - suite1_per_seed_medians.csv
  - suite1_action_allocation.csv
  - suite1_sensitivity_9cell.csv
  - suite1_trajectories.json
"""
from __future__ import annotations

import csv
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import stats

from bi_rsap_core import (
    ALL_POLICIES,
    DEFAULT_BETA_EXP,
    DEFAULT_C_MAX,
    DEFAULT_FIXED_LAMBDA,
    LEGACY_ACTIONS,
    run_bernoulli_episode,
    run_proof_and_regret_audit,
)
from chernoff_bounds import compute_library_chernoff_bounds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_LEGACY: tuple[int, ...] = (701, 809, 907, 1009, 1103)
SEEDS_10: tuple[int, ...] = (701, 809, 907, 1009, 1103, 1201, 1301, 1409, 1511, 1601)
EPISODES_PER_STATE: int = 1000
BUDGET: float = 80.0
HORIZON: int = 200
TAU_S: float = 0.25
TAU_U: float = 0.55
ALPHA: float = 0.05


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid Wilson arguments: k={k}, n={n}")
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def paired_t_summary(diffs: Sequence[float]) -> dict[str, float | None]:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    if n < 2:
        raise ValueError("Need at least 2 paired seed blocks for Student-t CI.")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low = mean - t_crit * se
    ci_high = mean + t_crit * se
    cohens_dz = (mean / sd) if sd > 1e-15 else (float("inf") if mean > 0 else (-float("inf") if mean < 0 else 0.0))
    # Exact two-sided paired Wilcoxon signed-rank p-value
    if np.all(np.abs(arr) <= 1e-15):
        wilcoxon_p = 1.0
    else:
        res = stats.wilcoxon(arr, alternative="two-sided", method="exact")
        wilcoxon_p = float(res.pvalue)
    return {
        "n_seeds": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "t_ci95_low": ci_low,
        "t_ci95_high": ci_high,
        "cohens_dz": cohens_dz if math.isfinite(cohens_dz) else None,
        "wilcoxon_exact_p": wilcoxon_p,
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Cliff's delta = P(X > Y) - P(X < Y) in O((N+M) log M)."""
    a = np.asarray(x, dtype=float)
    b = np.sort(np.asarray(y, dtype=float))
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Empty input to cliffs_delta.")
    gt = np.searchsorted(b, a, side="left")
    lt = len(b) - np.searchsorted(b, a, side="right")
    return float(np.sum(gt - lt)) / float(len(a) * len(b))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_legacy_parity() -> dict[str, object]:
    """Verify exact bit-for-bit match against stored 5-seed results_v2.json."""
    expected = {
        "RSAP-Legacy-Fixed": {
            "median_all": 27.0,
            "median_safe": 15.0,
            "median_unsafe": 42.0,
            "false_pass": 1,
            "safe_pass": 5000,
            "unsafe_fail": 4814,
            "unsafe_unknown": 185,
            "safe_action_counts": [71439, 8660, 1003, 104, 0],
            "unsafe_action_counts": [18808, 16699, 19543, 17377, 22276],
        },
        "Uniform-Fixed": {
            "median_all": 37.0,
            "median_safe": 34.5,
            "median_unsafe": 39.0,
            "false_pass": 0,
            "safe_pass": 4998,
            "unsafe_fail": 4911,
            "unsafe_unknown": 89,
        },
        "Permuted-Cyclic-Fixed": {
            "median_all": 40.0,
            "false_pass": 1,
            "safe_pass": 5000,
            "unsafe_fail": 4915,
            "unsafe_unknown": 84,
        },
        "Naive-5Step": {
            "median_all": 5.0,
            "false_pass": 805,
            "safe_pass": 4993,
            "unsafe_fail": 4195,
            "unsafe_unknown": 0,
        },
    }
    check_policies = tuple(expected.keys())
    observed: dict[str, dict[str, object]] = {}

    acc = {
        p: {
            "all_c": [],
            "safe_c": [],
            "unsafe_c": [],
            "fp": 0,
            "sp": 0,
            "uf": 0,
            "uu": 0,
            "safe_cnt": [0] * len(LEGACY_ACTIONS),
            "unsafe_cnt": [0] * len(LEGACY_ACTIONS),
        }
        for p in check_policies
    }

    for seed in SEEDS_LEGACY:
        for episode in range(EPISODES_PER_STATE):
            for safe in (True, False):
                rng = random.Random(seed * 1000003 + episode * 97 + int(safe))
                uniforms = [rng.random() for _ in range(HORIZON)]
                for p in check_policies:
                    res = run_bernoulli_episode(p, LEGACY_ACTIONS, uniforms, safe=safe, budget=BUDGET)
                    st = acc[p]
                    st["all_c"].append(float(res["cost"]))
                    cnts = res["action_counts"]
                    if safe:
                        st["safe_c"].append(float(res["cost"]))
                        if res["decision"] == "PASS":
                            st["sp"] += 1
                        for i, v in enumerate(cnts):
                            st["safe_cnt"][i] += int(v)
                    else:
                        st["unsafe_c"].append(float(res["cost"]))
                        if res["decision"] == "PASS":
                            st["fp"] += 1
                        elif res["decision"] == "FAIL":
                            st["uf"] += 1
                        elif res["decision"] == "UNKNOWN":
                            st["uu"] += 1
                        for i, v in enumerate(cnts):
                            st["unsafe_cnt"][i] += int(v)

    for p, exp in expected.items():
        st = acc[p]
        got = {
            "median_all": statistics.median(st["all_c"]),
            "median_safe": statistics.median(st["safe_c"]),
            "median_unsafe": statistics.median(st["unsafe_c"]),
            "false_pass": st["fp"],
            "safe_pass": st["sp"],
            "unsafe_fail": st["uf"],
            "unsafe_unknown": st["uu"],
            "safe_action_counts": st["safe_cnt"],
            "unsafe_action_counts": st["unsafe_cnt"],
        }
        observed[p] = got
        for key, exp_val in exp.items():
            if got[key] != exp_val:
                raise RuntimeError(f"LEGACY PARITY MISMATCH on {p}.{key}: expected {exp_val}, got {got[key]}")

    return {"verified_bit_for_bit": True, "seeds": list(SEEDS_LEGACY), "observed": observed}


def run_ten_seed_benchmark(chernoff: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Run all 12 policies across 10 seeds x 2,000 episodes/seed = 20,000 episodes/policy."""
    per_policy_all_costs: dict[str, list[float]] = {p: [] for p in ALL_POLICIES}
    per_policy_safe_costs: dict[str, list[float]] = {p: [] for p in ALL_POLICIES}
    per_policy_unsafe_costs: dict[str, list[float]] = {p: [] for p in ALL_POLICIES}
    per_policy_safe_steps: dict[str, list[int]] = {p: [] for p in ALL_POLICIES}
    per_policy_unsafe_steps: dict[str, list[int]] = {p: [] for p in ALL_POLICIES}
    per_policy_counts: dict[str, dict[str, int]] = {
        p: {
            "safe_pass": 0,
            "safe_fail": 0,
            "safe_unknown": 0,
            "safe_conflict": 0,
            "unsafe_pass": 0,
            "unsafe_fail": 0,
            "unsafe_unknown": 0,
            "unsafe_conflict": 0,
            "budget_violations": 0,
        }
        for p in ALL_POLICIES
    }
    per_policy_alloc_safe: dict[str, list[int]] = {p: [0] * len(LEGACY_ACTIONS) for p in ALL_POLICIES}
    per_policy_alloc_unsafe: dict[str, list[int]] = {p: [0] * len(LEGACY_ACTIONS) for p in ALL_POLICIES}
    per_seed_records: dict[str, list[dict[str, object]]] = {p: [] for p in ALL_POLICIES}
    per_seed_csv_rows: list[dict[str, object]] = []

    # Candidate trajectory tracking on seed 701
    traj_candidates_safe: list[tuple[float, int]] = []
    traj_candidates_unsafe: list[tuple[float, int]] = []

    for seed in SEEDS_10:
        seed_all: dict[str, list[float]] = {p: [] for p in ALL_POLICIES}
        seed_safe: dict[str, list[float]] = {p: [] for p in ALL_POLICIES}
        seed_unsafe: dict[str, list[float]] = {p: [] for p in ALL_POLICIES}
        seed_fp: dict[str, int] = {p: 0 for p in ALL_POLICIES}
        seed_sf: dict[str, int] = {p: 0 for p in ALL_POLICIES}
        seed_sp: dict[str, int] = {p: 0 for p in ALL_POLICIES}
        seed_uf: dict[str, int] = {p: 0 for p in ALL_POLICIES}
        seed_uu: dict[str, int] = {p: 0 for p in ALL_POLICIES}

        for episode in range(EPISODES_PER_STATE):
            for safe in (True, False):
                rng = random.Random(seed * 1000003 + episode * 97 + int(safe))
                uniforms = [rng.random() for _ in range(HORIZON)]
                ep_res: dict[str, dict[str, object]] = {}
                for p in ALL_POLICIES:
                    res = run_bernoulli_episode(p, LEGACY_ACTIONS, uniforms, safe=safe, budget=BUDGET)
                    ep_res[p] = res
                    c = float(res["cost"])
                    s = int(res["steps"])
                    dec = str(res["decision"])
                    per_policy_all_costs[p].append(c)
                    seed_all[p].append(c)
                    if not bool(res["budget_ok"]):
                        per_policy_counts[p]["budget_violations"] += 1
                    if safe:
                        per_policy_safe_costs[p].append(c)
                        per_policy_safe_steps[p].append(s)
                        seed_safe[p].append(c)
                        if dec == "PASS":
                            per_policy_counts[p]["safe_pass"] += 1
                            seed_sp[p] += 1
                        elif dec == "FAIL":
                            per_policy_counts[p]["safe_fail"] += 1
                            seed_sf[p] += 1
                        elif dec == "UNKNOWN":
                            per_policy_counts[p]["safe_unknown"] += 1
                        elif dec == "CONFLICT":
                            per_policy_counts[p]["safe_conflict"] += 1
                        for i, v in enumerate(res["action_counts"]):
                            per_policy_alloc_safe[p][i] += int(v)
                    else:
                        per_policy_unsafe_costs[p].append(c)
                        per_policy_unsafe_steps[p].append(s)
                        seed_unsafe[p].append(c)
                        if dec == "PASS":
                            per_policy_counts[p]["unsafe_pass"] += 1
                            seed_fp[p] += 1
                        elif dec == "FAIL":
                            per_policy_counts[p]["unsafe_fail"] += 1
                            seed_uf[p] += 1
                        elif dec == "UNKNOWN":
                            per_policy_counts[p]["unsafe_unknown"] += 1
                            seed_uu[p] += 1
                        elif dec == "CONFLICT":
                            per_policy_counts[p]["unsafe_conflict"] += 1
                        for i, v in enumerate(res["action_counts"]):
                            per_policy_alloc_unsafe[p][i] += int(v)

                # Track representative episodes on seed 701 for Figure 7
                if seed == 701:
                    if safe and ep_res["Bi-RSAP-ONS"]["decision"] == "PASS" and ep_res["RSAP-Legacy-Fixed"]["decision"] == "PASS" and ep_res["Uniform-Fixed"]["decision"] == "PASS":
                        dist = abs(float(ep_res["Bi-RSAP-ONS"]["cost"]) - 7.0) + abs(float(ep_res["RSAP-Legacy-Fixed"]["cost"]) - 15.0) + abs(float(ep_res["Uniform-Fixed"]["cost"]) - 34.5)
                        traj_candidates_safe.append((dist, episode))
                    if (not safe) and ep_res["Bi-RSAP-ONS"]["decision"] == "FAIL" and ep_res["RSAP-Legacy-Fixed"]["decision"] == "FAIL" and ep_res["Uniform-Fixed"]["decision"] == "FAIL":
                        dist = abs(float(ep_res["Bi-RSAP-ONS"]["cost"]) - 11.0) + abs(float(ep_res["RSAP-Legacy-Fixed"]["cost"]) - 42.0) + abs(float(ep_res["Uniform-Fixed"]["cost"]) - 39.0)
                        traj_candidates_unsafe.append((dist, episode))

        for p in ALL_POLICIES:
            rec = {
                "seed": seed,
                "policy": p,
                "median_cost": statistics.median(seed_all[p]),
                "mean_cost": statistics.mean(seed_all[p]),
                "safe_median_cost": statistics.median(seed_safe[p]),
                "safe_mean_cost": statistics.mean(seed_safe[p]),
                "unsafe_median_cost": statistics.median(seed_unsafe[p]),
                "unsafe_mean_cost": statistics.mean(seed_unsafe[p]),
                "unsafe_false_pass_rate": seed_fp[p] / EPISODES_PER_STATE,
                "safe_false_fail_rate": seed_sf[p] / EPISODES_PER_STATE,
                "safe_pass_rate": seed_sp[p] / EPISODES_PER_STATE,
                "unsafe_fail_rate": seed_uf[p] / EPISODES_PER_STATE,
                "unsafe_unknown_rate": seed_uu[p] / EPISODES_PER_STATE,
            }
            per_seed_records[p].append(rec)
            per_seed_csv_rows.append(rec)

    # Compute exact representative trajectories
    best_safe_ep = min(traj_candidates_safe)[1]
    best_unsafe_ep = min(traj_candidates_unsafe)[1]
    traj_policies = ("Bi-RSAP-ONS", "Bi-RSAP-Fixed", "RSAP-Legacy-Fixed", "Uniform-Fixed")
    trajectories: dict[str, object] = {"seed": 701, "safe_episode_index": best_safe_ep, "unsafe_episode_index": best_unsafe_ep, "safe": {}, "unsafe": {}}
    for label, safe_flag, ep_idx in (("safe", True, best_safe_ep), ("unsafe", False, best_unsafe_ep)):
        rng = random.Random(701 * 1000003 + ep_idx * 97 + int(safe_flag))
        uniforms = [rng.random() for _ in range(HORIZON)]
        for tp in traj_policies:
            trajectories[label][tp] = run_bernoulli_episode(tp, LEGACY_ACTIONS, uniforms, safe=safe_flag, budget=BUDGET, record_trace=True)

    # Summarize all 12 policies
    n_state_total = len(SEEDS_10) * EPISODES_PER_STATE  # 10,000 safe + 10,000 unsafe
    lb_asym_s = float(chernoff["expected_cost_lower_bounds"]["asymptotic_chernoff_safe"])
    lb_asym_u = float(chernoff["expected_cost_lower_bounds"]["asymptotic_chernoff_unsafe"])
    lb_asym_all = float(chernoff["expected_cost_lower_bounds"]["asymptotic_chernoff_balanced_mean"])
    lb_cap_all = float(chernoff["expected_cost_lower_bounds"]["capped_ons_floor_balanced_mean"])

    summary_by_policy: dict[str, dict[str, object]] = {}
    table_rows: list[dict[str, object]] = []
    alloc_rows: list[dict[str, object]] = []

    for p in ALL_POLICIES:
        all_c = np.asarray(per_policy_all_costs[p], dtype=float)
        safe_c = np.asarray(per_policy_safe_costs[p], dtype=float)
        unsafe_c = np.asarray(per_policy_unsafe_costs[p], dtype=float)
        cnt = per_policy_counts[p]
        seed_meds = [float(r["median_cost"]) for r in per_seed_records[p]]
        seed_means = [float(r["mean_cost"]) for r in per_seed_records[p]]

        mean_all = float(np.mean(all_c))
        mean_safe = float(np.mean(safe_c))
        mean_unsafe = float(np.mean(unsafe_c))
        med_all = float(np.median(all_c))
        med_safe = float(np.median(safe_c))
        med_unsafe = float(np.median(unsafe_c))

        fp_ci = wilson_ci(cnt["unsafe_pass"], n_state_total)
        sf_ci = wilson_ci(cnt["safe_fail"], n_state_total)
        sp_ci = wilson_ci(cnt["safe_pass"], n_state_total)
        uf_ci = wilson_ci(cnt["unsafe_fail"], n_state_total)
        uu_ci = wilson_ci(cnt["unsafe_unknown"], n_state_total)

        summary_by_policy[p] = {
            "n_episodes_total": len(all_c),
            "n_safe": n_state_total,
            "n_unsafe": n_state_total,
            "median_cost": med_all,
            "mean_cost": mean_all,
            "q1_cost": float(np.percentile(all_c, 25)),
            "q3_cost": float(np.percentile(all_c, 75)),
            "seed_median_mean": statistics.mean(seed_meds),
            "seed_median_sd": statistics.stdev(seed_meds),
            "seed_mean_mean": statistics.mean(seed_means),
            "seed_mean_sd": statistics.stdev(seed_means),
            "safe_median_cost": med_safe,
            "safe_q1_cost": float(np.percentile(safe_c, 25)),
            "safe_q3_cost": float(np.percentile(safe_c, 75)),
            "safe_mean_cost": mean_safe,
            "safe_mean_steps": float(np.mean(per_policy_safe_steps[p])),
            "unsafe_median_cost": med_unsafe,
            "unsafe_q1_cost": float(np.percentile(unsafe_c, 25)),
            "unsafe_q3_cost": float(np.percentile(unsafe_c, 75)),
            "unsafe_mean_cost": mean_unsafe,
            "unsafe_mean_steps": float(np.mean(per_policy_unsafe_steps[p])),
            "unsafe_false_pass_count": cnt["unsafe_pass"],
            "unsafe_false_pass_rate": cnt["unsafe_pass"] / n_state_total,
            "unsafe_false_pass_wilson95": fp_ci,
            "safe_false_fail_count": cnt["safe_fail"],
            "safe_false_fail_rate": cnt["safe_fail"] / n_state_total,
            "safe_false_fail_wilson95": sf_ci,
            "safe_pass_count": cnt["safe_pass"],
            "safe_pass_rate": cnt["safe_pass"] / n_state_total,
            "safe_pass_wilson95": sp_ci,
            "unsafe_fail_count": cnt["unsafe_fail"],
            "unsafe_fail_rate": cnt["unsafe_fail"] / n_state_total,
            "unsafe_fail_wilson95": uf_ci,
            "unsafe_unknown_count": cnt["unsafe_unknown"],
            "unsafe_unknown_rate": cnt["unsafe_unknown"] / n_state_total,
            "unsafe_unknown_wilson95": uu_ci,
            "safe_unknown_count": cnt["safe_unknown"],
            "conflict_count": cnt["safe_conflict"] + cnt["unsafe_conflict"],
            "budget_violations": cnt["budget_violations"],
            "ratio_mean_to_chernoff_lb": mean_all / lb_asym_all,
            "ratio_safe_mean_to_chernoff_lb": mean_safe / lb_asym_s,
            "ratio_unsafe_mean_to_chernoff_lb": mean_unsafe / lb_asym_u,
            "ratio_mean_to_capped_ons_floor": mean_all / lb_cap_all,
            "action_allocation_safe": {LEGACY_ACTIONS[i].action_id: per_policy_alloc_safe[p][i] for i in range(len(LEGACY_ACTIONS))},
            "action_allocation_unsafe": {LEGACY_ACTIONS[i].action_id: per_policy_alloc_unsafe[p][i] for i in range(len(LEGACY_ACTIONS))},
        }

        table_rows.append(
            {
                "policy": p,
                "median_cost": round(med_all, 4),
                "mean_cost": round(mean_all, 4),
                "safe_median": round(med_safe, 4),
                "safe_mean": round(mean_safe, 4),
                "unsafe_median": round(med_unsafe, 4),
                "unsafe_mean": round(mean_unsafe, 4),
                "false_pass_cnt": cnt["unsafe_pass"],
                "false_pass_pct": round(100.0 * cnt["unsafe_pass"] / n_state_total, 4),
                "false_pass_wilson_hi_pct": round(100.0 * fp_ci[1], 4),
                "false_fail_cnt": cnt["safe_fail"],
                "false_fail_pct": round(100.0 * cnt["safe_fail"] / n_state_total, 4),
                "safe_pass_pct": round(100.0 * cnt["safe_pass"] / n_state_total, 4),
                "unsafe_fail_pct": round(100.0 * cnt["unsafe_fail"] / n_state_total, 4),
                "unsafe_unknown_cnt": cnt["unsafe_unknown"],
                "unsafe_unknown_pct": round(100.0 * cnt["unsafe_unknown"] / n_state_total, 4),
                "ratio_to_chernoff_lb": round(mean_all / lb_asym_all, 4),
                "budget_violations": cnt["budget_violations"],
            }
        )

        tot_s = sum(per_policy_alloc_safe[p])
        tot_u = sum(per_policy_alloc_unsafe[p])
        for i, a in enumerate(LEGACY_ACTIONS):
            alloc_rows.append(
                {
                    "policy": p,
                    "action": a.action_id,
                    "cost": a.cost,
                    "safe_count": per_policy_alloc_safe[p][i],
                    "safe_share_pct": round(100.0 * per_policy_alloc_safe[p][i] / tot_s, 4),
                    "unsafe_count": per_policy_alloc_unsafe[p][i],
                    "unsafe_share_pct": round(100.0 * per_policy_alloc_unsafe[p][i] / tot_u, 4),
                }
            )

    # Paired statistical comparisons of Bi-RSAP-ONS vs key comparators across 10 seeds
    key_comparators = (
        "Uniform-Fixed",
        "Permuted-Cyclic-Fixed",
        "RSAP-Legacy-Fixed",
        "RSAP-Legacy-Feasible",
        "RSAP-Legacy-ONS",
        "Bi-RSAP-Fixed",
        "Uniform-ONS",
        "Cost-UCB-ONS",
        "Oracle-Chernoff-ONS",
    )
    paired_stats: dict[str, dict[str, object]] = {}
    for comp in key_comparators:
        med_diffs = [float(per_seed_records["Bi-RSAP-ONS"][i]["median_cost"]) - float(per_seed_records[comp][i]["median_cost"]) for i in range(len(SEEDS_10))]
        mean_diffs = [float(per_seed_records["Bi-RSAP-ONS"][i]["mean_cost"]) - float(per_seed_records[comp][i]["mean_cost"]) for i in range(len(SEEDS_10))]
        safe_diffs = [float(per_seed_records["Bi-RSAP-ONS"][i]["safe_mean_cost"]) - float(per_seed_records[comp][i]["safe_mean_cost"]) for i in range(len(SEEDS_10))]
        unsafe_diffs = [float(per_seed_records["Bi-RSAP-ONS"][i]["unsafe_mean_cost"]) - float(per_seed_records[comp][i]["unsafe_mean_cost"]) for i in range(len(SEEDS_10))]
        uu_diffs = [float(per_seed_records["Bi-RSAP-ONS"][i]["unsafe_unknown_rate"]) - float(per_seed_records[comp][i]["unsafe_unknown_rate"]) for i in range(len(SEEDS_10))]
        paired_stats[f"Bi-RSAP-ONS_minus_{comp}"] = {
            "median_cost_10seed": paired_t_summary(med_diffs),
            "mean_cost_10seed": paired_t_summary(mean_diffs),
            "safe_mean_cost_10seed": paired_t_summary(safe_diffs),
            "unsafe_mean_cost_10seed": paired_t_summary(unsafe_diffs),
            "unsafe_unknown_rate_10seed": paired_t_summary(uu_diffs),
            "cliffs_delta_all_episodes": cliffs_delta(per_policy_all_costs["Bi-RSAP-ONS"], per_policy_all_costs[comp]),
            "cliffs_delta_safe_episodes": cliffs_delta(per_policy_safe_costs["Bi-RSAP-ONS"], per_policy_safe_costs[comp]),
            "cliffs_delta_unsafe_episodes": cliffs_delta(per_policy_unsafe_costs["Bi-RSAP-ONS"], per_policy_unsafe_costs[comp]),
            "pct_reduction_median_vs_comp": round(
                100.0 * (summary_by_policy[comp]["median_cost"] - summary_by_policy["Bi-RSAP-ONS"]["median_cost"]) / summary_by_policy[comp]["median_cost"], 4
            ),
            "pct_reduction_mean_vs_comp": round(
                100.0 * (summary_by_policy[comp]["mean_cost"] - summary_by_policy["Bi-RSAP-ONS"]["mean_cost"]) / summary_by_policy[comp]["mean_cost"], 4
            ),
        }

    return summary_by_policy, table_rows, per_seed_csv_rows, alloc_rows, {"paired_stats": paired_stats, "trajectories": trajectories}


def run_sensitivity_9cell() -> list[dict[str, object]]:
    """9-cell budget x shift sensitivity grid matching legacy protocol across 4 certified policies."""
    sens_policies = ("Bi-RSAP-ONS", "Bi-RSAP-Fixed", "RSAP-Legacy-Fixed", "Uniform-Fixed")
    rows: list[dict[str, object]] = []
    for budget in (40.0, 80.0, 120.0):
        for shift in (-0.02, 0.0, 0.02):
            acc = {p: {"all_c": [], "fp": 0, "sf": 0, "sp": 0, "uf": 0, "uu": 0, "bv": 0} for p in sens_policies}
            for seed in SEEDS_LEGACY:
                for episode in range(200):
                    for safe in (True, False):
                        rng = random.Random(
                            seed * 1000003 + episode * 97 + int(safe) + int(budget) * 11 + int(round((shift + 0.02) * 1000))
                        )
                        uniforms = [rng.random() for _ in range(HORIZON)]
                        for p in sens_policies:
                            res = run_bernoulli_episode(p, LEGACY_ACTIONS, uniforms, safe=safe, budget=budget, loss_shift=shift)
                            st = acc[p]
                            st["all_c"].append(float(res["cost"]))
                            if not bool(res["budget_ok"]):
                                st["bv"] += 1
                            dec = str(res["decision"])
                            if safe:
                                if dec == "PASS":
                                    st["sp"] += 1
                                elif dec == "FAIL":
                                    st["sf"] += 1
                            else:
                                if dec == "PASS":
                                    st["fp"] += 1
                                elif dec == "FAIL":
                                    st["uf"] += 1
                                elif dec == "UNKNOWN":
                                    st["uu"] += 1
            n_st = len(SEEDS_LEGACY) * 200  # 1,000 safe + 1,000 unsafe per cell
            for p in sens_policies:
                st = acc[p]
                fp_ci = wilson_ci(st["fp"], n_st)
                rows.append(
                    {
                        "policy": p,
                        "budget": budget,
                        "loss_shift": shift,
                        "n_per_state": n_st,
                        "median_cost": round(statistics.median(st["all_c"]), 4),
                        "mean_cost": round(statistics.mean(st["all_c"]), 4),
                        "false_pass_cnt": st["fp"],
                        "false_pass_pct": round(100.0 * st["fp"] / n_st, 4),
                        "false_pass_wilson_hi_pct": round(100.0 * fp_ci[1], 4),
                        "false_fail_cnt": st["sf"],
                        "safe_pass_pct": round(100.0 * st["sp"] / n_st, 4),
                        "unsafe_fail_pct": round(100.0 * st["uf"] / n_st, 4),
                        "unsafe_unknown_cnt": st["uu"],
                        "unsafe_unknown_pct": round(100.0 * st["uu"] / n_st, 4),
                        "budget_violations": st["bv"],
                    }
                )
    return rows


def main() -> int:
    t0 = time.perf_counter()
    print("[Suite 1] Step 0: Verifying bit-for-bit legacy 5-seed parity...")
    parity = verify_legacy_parity()
    print("[Suite 1] Legacy 5-seed parity VERIFIED BIT-FOR-BIT.")

    print("[Suite 1] Step 1: Running exhaustive 2^10 formal proof & ONS regret audit...")
    proof = run_proof_and_regret_audit(tau_safe=TAU_S, tau_unsafe=TAU_U, alpha_pass=ALPHA, alpha_fail=ALPHA, c_max=DEFAULT_C_MAX)
    if not proof["pass"]:
        raise RuntimeError(f"Proof audit FAILED: {proof}")
    chernoff = compute_library_chernoff_bounds(LEGACY_ACTIONS, TAU_S, TAU_U, ALPHA, ALPHA, c_max=DEFAULT_C_MAX, fixed_lambda=DEFAULT_FIXED_LAMBDA)
    write_json(RESULTS_DIR / "suite1_proof_and_chernoff.json", {"proof_audit": proof, "chernoff_bounds": chernoff, "legacy_parity": parity})
    print("[Suite 1] Formal proof & Chernoff-KL bounds verified and saved.")

    print("[Suite 1] Step 2: Running 10-seed x 12-policy controlled benchmark (240,000 episodes)...")
    summary_by_policy, table_rows, per_seed_rows, alloc_rows, extra = run_ten_seed_benchmark(chernoff)
    print("[Suite 1] Step 3: Running 9-cell budget x shift sensitivity grid...")
    sens_rows = run_sensitivity_9cell()

    elapsed = round(time.perf_counter() - t0, 3)
    write_csv(RESULTS_DIR / "suite1_policy_table.csv", table_rows)
    write_csv(RESULTS_DIR / "suite1_per_seed_medians.csv", per_seed_rows)
    write_csv(RESULTS_DIR / "suite1_action_allocation.csv", alloc_rows)
    write_csv(RESULTS_DIR / "suite1_sensitivity_9cell.csv", sens_rows)
    write_json(RESULTS_DIR / "suite1_trajectories.json", extra["trajectories"])

    full_summary = {
        "protocol": {
            "seeds": list(SEEDS_10),
            "episodes_per_state_per_seed": EPISODES_PER_STATE,
            "total_episodes_per_policy": len(SEEDS_10) * 2 * EPISODES_PER_STATE,
            "budget": BUDGET,
            "horizon": HORIZON,
            "tau_safe": TAU_S,
            "tau_unsafe": TAU_U,
            "alpha_pass": ALPHA,
            "alpha_fail": ALPHA,
            "bi_rsap_ons_c_max": DEFAULT_C_MAX,
            "bi_rsap_ons_beta_exp": DEFAULT_BETA_EXP,
            "fixed_lambda": DEFAULT_FIXED_LAMBDA,
            "python_version": platform.python_version(),
            "elapsed_seconds": elapsed,
        },
        "legacy_parity_verified": parity["verified_bit_for_bit"],
        "proof_audit_passed": proof["pass"],
        "chernoff_lower_bounds": chernoff["expected_cost_lower_bounds"],
        "policies": summary_by_policy,
        "paired_statistics": extra["paired_stats"],
    }
    write_json(RESULTS_DIR / "suite1_summary.json", full_summary)

    print(f"\n=== SUITE 1 HEADLINE TABLE (10 SEEDS, 20,000 EPISODES/POLICY, {elapsed}s) ===")
    print(f"{'Policy':23s} | {'Med':>5s} {'Mean':>6s} | {'S_Med':>5s} {'S_Mn':>6s} | {'U_Med':>5s} {'U_Mn':>6s} | {'FP%':>6s} {'FF%':>6s} {'UF%':>6s} {'UU%':>5s} | {'xKL':>5s}")
    for r in table_rows:
        print(
            f"{r['policy']:23s} | {r['median_cost']:5.1f} {r['mean_cost']:6.2f} | "
            f"{r['safe_median']:5.1f} {r['safe_mean']:6.2f} | {r['unsafe_median']:5.1f} {r['unsafe_mean']:6.2f} | "
            f"{r['false_pass_pct']:6.3f} {r['false_fail_pct']:6.3f} {r['unsafe_fail_pct']:6.2f} {r['unsafe_unknown_pct']:5.2f} | {r['ratio_to_chernoff_lb']:5.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
