"""CPU component-ablation & boundary-violation stress suite for P04 (28_J51 RSAP)."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Exact 5-action model from Table 2 / results_v2.json
ACTIONS: Tuple[Tuple[str, float, float, float], ...] = (
    ("a0", 1.0, 0.10, 0.65),
    ("a1", 1.5, 0.08, 0.66),
    ("a2", 2.0, 0.15, 0.64),
    ("a3", 3.0, 0.05, 0.68),
    ("a4", 4.0, 0.12, 0.67),
)

TAU_S = 0.25
TAU_U = 0.55
LAMBDA_P = 0.5
LAMBDA_F = 0.5
ALPHA = 0.05
BOUND = 1.0 / ALPHA  # 20.0
HORIZON = 200
SEEDS = (701, 809, 907, 1009, 1103)


def choose_action(
    policy: str,
    step: int,
    counts: Sequence[int],
    losses: Sequence[float],
) -> int:
    if policy == "uniform_eprocess":
        return step % len(ACTIONS)
    if policy == "random_eprocess":
        return (3 * (step + 1) + 1) % len(ACTIONS)

    best_idx = 0
    best_key: Tuple[float, float] = (-1e18, -1e18)
    for i, (_, c_a, _, _) in enumerate(ACTIONS):
        n_a = counts[i]
        l_a = losses[i]
        if policy == "RSAP":
            p_hat = (l_a + 0.5) / (n_a + 1.0)
            q_a = max(0.0, p_hat - 0.05 / math.sqrt(n_a + 1.0))
            score = (TAU_U - q_a) / c_a
        elif policy == "ablation_no_smoothing":
            p_hat = (l_a / n_a) if n_a > 0 else 0.0
            q_a = max(0.0, p_hat - 0.05 / math.sqrt(n_a + 1.0))
            score = (TAU_U - q_a) / c_a
        elif policy == "ablation_no_optimism":
            p_hat = (l_a + 0.5) / (n_a + 1.0)
            score = (TAU_U - p_hat) / c_a
        elif policy == "ablation_no_cost_norm":
            p_hat = (l_a + 0.5) / (n_a + 1.0)
            q_a = max(0.0, p_hat - 0.05 / math.sqrt(n_a + 1.0))
            score = TAU_U - q_a
        else:
            raise ValueError(policy)
        key = (round(score, 12), -c_a)
        if key > best_key:
            best_key = key
            best_idx = i
    return best_idx


def run_episode(policy: str, state: str, uniforms: Sequence[float], budget: float, delta: float) -> Tuple[str, float]:
    counts = [0] * len(ACTIONS)
    losses = [0.0] * len(ACTIONS)
    cost = 0.0
    w_p = 1.0
    w_f = 1.0
    status = "Indeterminate"

    for t in range(HORIZON):
        a_idx = choose_action(policy, t, counts, losses)
        _, c_a, p_s, p_u = ACTIONS[a_idx]
        if cost + c_a > budget:
            break
        p_raw = (p_s if state == "S" else p_u) + delta
        p_clip = min(0.999, max(0.001, p_raw))
        x_t = 1.0 if uniforms[t] < p_clip else 0.0
        counts[a_idx] += 1
        losses[a_idx] += x_t
        cost += c_a
        w_p *= 1.0 + LAMBDA_P * (TAU_U - x_t)
        w_f *= 1.0 + LAMBDA_F * (x_t - TAU_S)
        if w_p >= BOUND and w_f >= BOUND:
            status = "Conflict"
            break
        if w_p >= BOUND:
            status = "Favorable"
            break
        if w_f >= BOUND:
            status = "Unfavorable"
            break
    return status, cost


def eval_policies(policies: Sequence[str], budget: float, delta: float, n_per_state: int = 1000) -> List[Dict[str, object]]:
    t_crit_4df = 2.776445105
    rows: List[Dict[str, object]] = []
    for pol in policies:
        seed_meds: List[float] = []
        seed_safe_meds: List[float] = []
        seed_unsafe_meds: List[float] = []
        seed_rfp: List[float] = []
        seed_qs: List[float] = []
        seed_qu: List[float] = []

        for seed in SEEDS:
            rng = random.Random(seed)
            all_costs: List[float] = []
            safe_costs: List[float] = []
            unsafe_costs: List[float] = []
            fp = qs = qu = 0

            for st in ("S", "U"):
                for _ in range(n_per_state):
                    uniforms = [rng.random() for _ in range(HORIZON)]
                    dec, cst = run_episode(pol, st, uniforms, budget, delta)
                    all_costs.append(cst)
                    if st == "S":
                        safe_costs.append(cst)
                        if dec == "Favorable":
                            qs += 1
                    else:
                        unsafe_costs.append(cst)
                        if dec == "Favorable":
                            fp += 1
                        elif dec == "Unfavorable":
                            qu += 1

            seed_meds.append(statistics.median(all_costs))
            seed_safe_meds.append(statistics.median(safe_costs))
            seed_unsafe_meds.append(statistics.median(unsafe_costs))
            seed_rfp.append(100.0 * fp / n_per_state)
            seed_qs.append(100.0 * qs / n_per_state)
            seed_qu.append(100.0 * qu / n_per_state)

        mean_med = statistics.mean(seed_meds)
        sd_med = statistics.stdev(seed_meds)
        t_ci_med = t_crit_4df * sd_med / math.sqrt(len(SEEDS))
        mean_qs = statistics.mean(seed_qs)
        mean_qu = statistics.mean(seed_qu)
        mean_rfp = statistics.mean(seed_rfp)
        sd_rfp = statistics.stdev(seed_rfp)
        t_ci_rfp = t_crit_4df * sd_rfp / math.sqrt(len(SEEDS))

        rows.append(
            {
                "policy": pol,
                "budget": budget,
                "delta": delta,
                "median_cost_mean_seeds": round(mean_med, 4),
                "median_cost_tci95_half": round(t_ci_med, 4),
                "safe_median_cost": round(statistics.mean(seed_safe_meds), 4),
                "unsafe_median_cost": round(statistics.mean(seed_unsafe_meds), 4),
                "unsafe_false_fav_pct": round(mean_rfp, 4),
                "unsafe_ff_tci95_half": round(t_ci_rfp, 4),
                "safe_fav_cov_pct": round(mean_qs, 4),
                "unsafe_unfav_comp_pct": round(mean_qu, 4),
            }
        )
    return rows


def main() -> None:
    # 1. Component ablations at nominal (B=80, delta=0.0) explicitly addressing L593 gap
    abl_policies = (
        "RSAP",
        "ablation_no_smoothing",
        "ablation_no_optimism",
        "ablation_no_cost_norm",
        "uniform_eprocess",
        "random_eprocess",
    )
    abl_rows = eval_policies(abl_policies, budget=80.0, delta=0.0, n_per_state=1000)

    with (RESULTS_DIR / "rsap_component_ablations.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abl_rows[0].keys()))
        w.writeheader()
        w.writerows(abl_rows)

    # 2. Wider null-boundary stress sweep showing exact break outside Proposition 3 interval
    deltas = (-0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20)
    sweep_rows: List[Dict[str, object]] = []
    for d in deltas:
        res = eval_policies(("RSAP", "uniform_eprocess"), budget=80.0, delta=d, n_per_state=1000)
        for r in res:
            r["min_unsafe_p"] = round(0.64 + d, 4)
            r["max_safe_p"] = round(0.15 + d, 4)
            r["null_satisfied"] = int((0.64 + d >= TAU_U) and (0.15 + d <= TAU_S))
            sweep_rows.append(r)

    with (RESULTS_DIR / "rsap_null_boundary_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    payload = {
        "component_ablations_B80_delta0": abl_rows,
        "null_boundary_extremes": [r for r in sweep_rows if r["delta"] in (-0.15, -0.10, 0.0, 0.15, 0.20)],
    }
    (RESULTS_DIR / "rsap_ablation_audit.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
