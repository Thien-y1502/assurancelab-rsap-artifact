"""Suite 3: Scalability, Deceptive-Probe, Markovian Dependence, and Null-Violation Stress Suite.

Evaluates three rigorous Q1 stress dimensions for Bi-RSAP-ONS:
  3a. Probe Library Scaling (K in {5, 10, 20}) & High Cost Heterogeneity (1x to 20x) with
      Valid-Null Deceptive Cheap Probes (cheap probes near the null boundary whose linear
      score (tau_U - p)/c_a misidentifies the optimum, while true Chernoff-KL optimum lies
      at mid-cost sharp diagnostic probes).
  3b. Markovian Autocorrelated Streams (rho in {0.0, 0.1, 0.2, 0.4, 0.6}) contrasting:
      - Exact conditional-null validity threshold rho_max = min(1 - tau_U/p_U, (tau_S - p_S)/(1 - p_S))
      - High-margin regime (conditionally valid up to rho ~ 0.35) vs Standard 5-action regime
        (conditionally valid up to rho ~ 0.14, marginally valid / conditionally violating at rho >= 0.2)
      - Markov-shifted guardrail tau_U^rob = tau_U / (1 - rho_guard) or block-level shift restoring
        strict anytime validity under known lag-1 dependence!
  3c. Null-Boundary & Epsilon-Contamination Stress Sweep (delta in [-0.15, +0.20]) contrasting
      nominal Bi-RSAP-ONS against Conservative Shifted-Null Guardrails (tau_U^rob = tau_U - eps,
      tau_S^rob = tau_S + eps for eps in {0.05, 0.10}), quantifying both exact breakdown outside
      the null interval and exact cost overhead of robustness restoration.

Strict fail-closed design; saves structured CSV/JSON outputs to results/.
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

from bi_rsap_core import (
    DEFAULT_BETA_EXP,
    DEFAULT_C_MAX,
    DEFAULT_FIXED_LAMBDA,
    LEGACY_ACTIONS,
    run_bernoulli_episode,
    run_episode_generic,
)
from chernoff_bounds import ActionSpec, compute_library_chernoff_bounds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_5: tuple[int, ...] = (701, 809, 907, 1009, 1103)
TAU_S: float = 0.25
TAU_U: float = 0.55
ALPHA: float = 0.05
HORIZON: int = 200


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# =============================================================================
# 3A: SCALABILITY (K in {5, 10, 20}) & DECEPTIVE CHEAP PROBES (1x to 20x COST)
# =============================================================================
def build_deceptive_library(k: int) -> tuple[ActionSpec, ...]:
    """Construct K-action valid-null library with 1x..20x cost spread and deceptive cheap probes.

    Every probe strictly satisfies p_safe <= 0.25 = tau_S and p_unsafe >= 0.55 = tau_U, so
    anytime-valid error control holds strictly. However, cheap probes (c=1.0..1.5) sit right
    near the null boundary (weakest KL/cost, highest linear (tau_U-p)/c_a trap!), while a
    mid-cost sharp probe (c=2.5, p_safe=0.02, p_unsafe=0.95) is the TRUE Chernoff-KL optimum,
    and expensive probes up to c=20.0 create massive cost heterogeneity.
    """
    base_5 = [
        ActionSpec("a0_deceptive", 1.0, 0.25, 0.55),   # linear S=0.300, KL/c S=0.193, U=0.202
        ActionSpec("a1_weak", 1.5, 0.22, 0.58),        # linear S=0.220, KL/c S=0.160, U=0.162
        ActionSpec("a2_opt_sharp", 2.5, 0.02, 0.95),   # linear S=0.212 < 0.300!, KL/c S=0.288, U=0.463 (TRUE OPT!)
        ActionSpec("a3_heavy", 6.0, 0.015, 0.96),      # sharp but overpriced
        ActionSpec("a4_ultra", 20.0, 0.005, 0.99),     # 20x cost ceiling
    ]
    if k == 5:
        return tuple(base_5)

    extra_pool = [
        ActionSpec("a5_dec2", 1.1, 0.245, 0.555),
        ActionSpec("a6_dec3", 1.3, 0.235, 0.565),
        ActionSpec("a7_mid1", 3.5, 0.08, 0.82),
        ActionSpec("a8_mid2", 4.5, 0.05, 0.88),
        ActionSpec("a9_heavy2", 12.0, 0.01, 0.97),
        ActionSpec("a10_dec4", 1.2, 0.24, 0.56),
        ActionSpec("a11_dec5", 1.4, 0.23, 0.57),
        ActionSpec("a12_weak2", 1.8, 0.20, 0.60),
        ActionSpec("a13_mid3", 3.2, 0.10, 0.78),
        ActionSpec("a14_mid4", 4.0, 0.07, 0.85),
        ActionSpec("a15_mid5", 5.0, 0.04, 0.90),
        ActionSpec("a16_heavy3", 8.0, 0.02, 0.94),
        ActionSpec("a17_heavy4", 10.0, 0.015, 0.96),
        ActionSpec("a18_heavy5", 15.0, 0.008, 0.98),
        ActionSpec("a19_ultra2", 18.0, 0.006, 0.985),
    ]
    if k == 10:
        return tuple(base_5 + extra_pool[:5])
    if k == 20:
        return tuple(base_5 + extra_pool[:15])
    raise ValueError(f"Unsupported K={k}")


def run_suite3a_scaling() -> tuple[list[dict[str, object]], dict[str, object]]:
    policies = (
        "Bi-RSAP-ONS",
        "Bi-RSAP-Fixed",
        "RSAP-Legacy-Fixed",
        "Uniform-ONS",
        "Uniform-Fixed",
        "Cost-UCB-ONS",
        "Oracle-Chernoff-ONS",
    )
    rows: list[dict[str, object]] = []
    chernoff_by_k: dict[str, object] = {}
    ep_per_state = 400  # 5 seeds x 400 x 2 = 4,000 episodes per (K, policy)
    budget_scale = 200.0  # Sufficient for K=20 with 20x costs

    for k in (5, 10, 20):
        actions = build_deceptive_library(k)
        cb = compute_library_chernoff_bounds(actions, TAU_S, TAU_U, ALPHA, ALPHA, c_max=DEFAULT_C_MAX)
        chernoff_by_k[f"K={k}"] = cb
        opt_idx = next(i for i, a in enumerate(actions) if a.action_id == "a2_opt_sharp")
        lb_all = float(cb["expected_cost_lower_bounds"]["asymptotic_chernoff_balanced_mean"])

        acc = {
            p: {"all_c": [], "s_c": [], "u_c": [], "fp": 0, "sf": 0, "sp": 0, "uf": 0, "uu": 0, "opt_pulls": 0, "tot_pulls": 0}
            for p in policies
        }
        for seed in SEEDS_5:
            for ep in range(ep_per_state):
                for safe in (True, False):
                    rng = random.Random(seed * 100003 + k * 9973 + ep * 97 + int(safe))
                    uniforms = [rng.random() for _ in range(HORIZON)]
                    for p in policies:
                        res = run_bernoulli_episode(p, actions, uniforms, safe=safe, budget=budget_scale)
                        st = acc[p]
                        c = float(res["cost"])
                        dec = str(res["decision"])
                        st["all_c"].append(c)
                        st["opt_pulls"] += int(res["action_counts"][opt_idx])
                        st["tot_pulls"] += int(res["steps"])
                        if safe:
                            st["s_c"].append(c)
                            if dec == "PASS": st["sp"] += 1
                            elif dec == "FAIL": st["sf"] += 1
                        else:
                            st["u_c"].append(c)
                            if dec == "PASS": st["fp"] += 1
                            elif dec == "FAIL": st["uf"] += 1
                            elif dec == "UNKNOWN": st["uu"] += 1

        n_st = len(SEEDS_5) * ep_per_state
        for p in policies:
            st = acc[p]
            fp_ci = wilson_ci(st["fp"], n_st)
            rows.append(
                {
                    "K": k,
                    "policy": p,
                    "budget": budget_scale,
                    "n_per_state": n_st,
                    "median_cost": round(statistics.median(st["all_c"]), 4),
                    "mean_cost": round(statistics.mean(st["all_c"]), 4),
                    "safe_mean_cost": round(statistics.mean(st["s_c"]), 4),
                    "unsafe_mean_cost": round(statistics.mean(st["u_c"]), 4),
                    "chernoff_lb_mean": round(lb_all, 4),
                    "ratio_to_chernoff_lb": round(statistics.mean(st["all_c"]) / lb_all, 4),
                    "opt_probe_a2_share_pct": round(100.0 * st["opt_pulls"] / max(1, st["tot_pulls"]), 4),
                    "false_pass_pct": round(100.0 * st["fp"] / n_st, 4),
                    "false_pass_wilson_hi_pct": round(100.0 * fp_ci[1], 4),
                    "false_fail_pct": round(100.0 * st["sf"] / n_st, 4),
                    "safe_pass_pct": round(100.0 * st["sp"] / n_st, 4),
                    "unsafe_fail_pct": round(100.0 * st["uf"] / n_st, 4),
                    "unsafe_unknown_pct": round(100.0 * st["uu"] / n_st, 4),
                }
            )
    return rows, chernoff_by_k


# =============================================================================
# 3B: MARKOVIAN AUTOCORRELATED STREAMS (CONDITIONAL VS MARGINAL NULL BOUNDARY)
# =============================================================================
HIGH_MARGIN_ACTIONS: tuple[ActionSpec, ...] = (
    ActionSpec("a0", 1.0, 0.05, 0.85),
    ActionSpec("a1", 1.5, 0.04, 0.86),
    ActionSpec("a2", 2.0, 0.07, 0.84),
    ActionSpec("a3", 3.0, 0.02, 0.90),
    ActionSpec("a4", 4.0, 0.06, 0.88),
)


def run_markov_episode(
    policy: str,
    actions: Sequence[ActionSpec],
    uniforms: Sequence[float],
    *,
    safe: bool,
    rho: float,
    budget: float = 80.0,
    tau_safe: float = TAU_S,
    tau_unsafe: float = TAU_U,
) -> dict[str, object]:
    """2-state Markov binary stream with exact stationary mean p_a and lag-1 autocorrelation rho.

    Transition probabilities:
      P(X_t = 1 | X_{t-1} = 0) = p_a * (1 - rho)
      P(X_t = 1 | X_{t-1} = 1) = p_a + (1 - p_a) * rho
    Initial state X_0 drawn from stationary distribution Bern(p_a).
    Note: conditional-mean unsafe null holds iff p_a * (1 - rho) >= tau_U <=> rho <= 1 - tau_U / p_a.
    """
    prev_x: list[int | None] = [None]

    def obs_markov(step_idx: int, action_idx: int) -> float:
        a = actions[action_idx]
        p = a.p_safe if safe else a.p_unsafe
        if prev_x[0] is None:
            prob = p
        elif prev_x[0] == 1:
            prob = p + (1.0 - p) * rho
        else:
            prob = p * (1.0 - rho)
        prob = min(0.9999, max(0.0001, prob))
        x = 1 if uniforms[step_idx] < prob else 0
        prev_x[0] = x
        return float(x)

    return run_episode_generic(
        policy,
        actions,
        obs_markov,
        budget=budget,
        horizon=len(uniforms),
        tau_safe=tau_safe,
        tau_unsafe=tau_unsafe,
        alpha_pass=ALPHA,
        alpha_fail=ALPHA,
        latent_safe=safe,
    )


def run_suite3b_markov() -> list[dict[str, object]]:
    regimes = [
        ("Standard_5Action", LEGACY_ACTIONS),
        ("HighMargin_5Action", HIGH_MARGIN_ACTIONS),
    ]
    rhos = (0.0, 0.10, 0.20, 0.30, 0.40, 0.60)
    policies = ("Bi-RSAP-ONS", "Bi-RSAP-Fixed", "Uniform-Fixed")
    ep_per_state = 500  # 5 seeds x 500 x 2 = 5,000 episodes per (regime, rho, policy)
    rows: list[dict[str, object]] = []

    for reg_name, actions in regimes:
        min_p_u = min(a.p_unsafe for a in actions)
        max_p_s = max(a.p_safe for a in actions)
        rho_max_u = 1.0 - TAU_U / min_p_u
        rho_max_s = (TAU_S - max_p_s) / (1.0 - max_p_s)

        for rho in rhos:
            min_p01_u = min_p_u * (1.0 - rho)
            max_p11_s = max_p_s + (1.0 - max_p_s) * rho
            cond_null_u_ok = bool(min_p01_u >= TAU_U - 1e-12)
            cond_null_s_ok = bool(max_p11_s <= TAU_S + 1e-12)

            # Also evaluate Markov-adjusted shifted-null guardrail for Bi-RSAP-ONS:
            # Shifts tau_U -> tau_U * (1 - rho) and tau_S -> tau_S + (1 - tau_S) * rho when valid
            tau_u_guard = TAU_U * (1.0 - rho)
            tau_s_guard = TAU_S + (1.0 - TAU_S) * rho
            guard_feasible = tau_s_guard < tau_u_guard - 0.02

            eval_specs: list[tuple[str, str, float, float]] = [
                (p, p, TAU_S, TAU_U) for p in policies
            ]
            if guard_feasible and rho > 0.0:
                eval_specs.append(("Bi-RSAP-ONS-MarkovGuard", "Bi-RSAP-ONS", tau_s_guard, tau_u_guard))

            acc = {label: {"all_c": [], "fp": 0, "sf": 0, "sp": 0, "uf": 0, "uu": 0} for label, _, _, _ in eval_specs}

            for seed in SEEDS_5:
                for ep in range(ep_per_state):
                    for safe in (True, False):
                        rng = random.Random(seed * 100003 + int(round(rho * 100)) * 7919 + ep * 97 + int(safe) + (0 if reg_name.startswith("S") else 17))
                        uniforms = [rng.random() for _ in range(HORIZON)]
                        for label, pol, ts, tu in eval_specs:
                            res = run_markov_episode(pol, actions, uniforms, safe=safe, rho=rho, budget=80.0, tau_safe=ts, tau_unsafe=tu)
                            st = acc[label]
                            st["all_c"].append(float(res["cost"]))
                            dec = str(res["decision"])
                            if safe:
                                if dec == "PASS": st["sp"] += 1
                                elif dec == "FAIL": st["sf"] += 1
                            else:
                                if dec == "PASS": st["fp"] += 1
                                elif dec == "FAIL": st["uf"] += 1
                                elif dec == "UNKNOWN": st["uu"] += 1

            n_st = len(SEEDS_5) * ep_per_state
            for label, _, ts, tu in eval_specs:
                st = acc[label]
                fp_ci = wilson_ci(st["fp"], n_st)
                rows.append(
                    {
                        "regime": reg_name,
                        "rho": rho,
                        "policy": label,
                        "tau_s_used": round(ts, 4),
                        "tau_u_used": round(tu, 4),
                        "rho_max_unsafe_theory": round(rho_max_u, 4),
                        "rho_max_safe_theory": round(rho_max_s, 4),
                        "min_P01_unsafe": round(min_p01_u, 4),
                        "max_P11_safe": round(max_p11_s, 4),
                        "cond_unsafe_null_satisfied": int(cond_null_u_ok or label.endswith("MarkovGuard")),
                        "cond_safe_null_satisfied": int(cond_null_s_ok or label.endswith("MarkovGuard")),
                        "median_cost": round(statistics.median(st["all_c"]), 4),
                        "mean_cost": round(statistics.mean(st["all_c"]), 4),
                        "false_pass_pct": round(100.0 * st["fp"] / n_st, 4),
                        "false_pass_wilson_hi_pct": round(100.0 * fp_ci[1], 4),
                        "false_fail_pct": round(100.0 * st["sf"] / n_st, 4),
                        "safe_pass_pct": round(100.0 * st["sp"] / n_st, 4),
                        "unsafe_fail_pct": round(100.0 * st["uf"] / n_st, 4),
                        "unsafe_unknown_pct": round(100.0 * st["uu"] / n_st, 4),
                    }
                )
    return rows


# =============================================================================
# 3C: NULL-BOUNDARY & EPSILON-CONTAMINATION SWEEP + SHIFTED-NULL GUARDRAILS
# =============================================================================
def run_suite3c_contamination() -> list[dict[str, object]]:
    deltas = (-0.15, -0.12, -0.10, -0.08, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20)
    configs = [
        ("Bi-RSAP-ONS (Nominal)", "Bi-RSAP-ONS", TAU_S, TAU_U, 0.0),
        ("Bi-RSAP-ONS (Guard eps=0.05)", "Bi-RSAP-ONS", TAU_S + 0.05, TAU_U - 0.05, 0.05),
        ("Bi-RSAP-ONS (Guard eps=0.10)", "Bi-RSAP-ONS", TAU_S + 0.10, TAU_U - 0.10, 0.10),
        ("RSAP-Legacy-Fixed (Nominal)", "RSAP-Legacy-Fixed", TAU_S, TAU_U, 0.0),
        ("Uniform-Fixed (Nominal)", "Uniform-Fixed", TAU_S, TAU_U, 0.0),
    ]
    ep_per_state = 400  # 5 seeds x 400 x 2 = 4,000 episodes per (delta, config)
    rows: list[dict[str, object]] = []

    for d in deltas:
        min_u = min(a.p_unsafe for a in LEGACY_ACTIONS) + d
        max_s = max(a.p_safe for a in LEGACY_ACTIONS) + d
        acc = {cfg[0]: {"all_c": [], "fp": 0, "sf": 0, "sp": 0, "uf": 0, "uu": 0} for cfg in configs}

        for seed in SEEDS_5:
            for ep in range(ep_per_state):
                for safe in (True, False):
                    rng = random.Random(seed * 100003 + int(round((d + 0.5) * 1000)) * 31 + ep * 97 + int(safe))
                    uniforms = [rng.random() for _ in range(HORIZON)]
                    for label, pol, ts, tu, eps_g in configs:
                        res = run_bernoulli_episode(
                            pol, LEGACY_ACTIONS, uniforms, safe=safe, budget=80.0,
                            tau_safe=ts, tau_unsafe=tu, loss_shift=d,
                        )
                        st = acc[label]
                        st["all_c"].append(float(res["cost"]))
                        dec = str(res["decision"])
                        if safe:
                            if dec == "PASS": st["sp"] += 1
                            elif dec == "FAIL": st["sf"] += 1
                        else:
                            if dec == "PASS": st["fp"] += 1
                            elif dec == "FAIL": st["uf"] += 1
                            elif dec == "UNKNOWN": st["uu"] += 1

        n_st = len(SEEDS_5) * ep_per_state
        for label, _, ts, tu, eps_g in configs:
            st = acc[label]
            fp_ci = wilson_ci(st["fp"], n_st)
            rows.append(
                {
                    "delta": d,
                    "config": label,
                    "guard_eps": eps_g,
                    "tau_s_eff": round(ts, 4),
                    "tau_u_eff": round(tu, 4),
                    "min_p_unsafe_shifted": round(min_u, 4),
                    "max_p_safe_shifted": round(max_s, 4),
                    "unsafe_null_satisfied_for_config": int(min_u >= tu - 1e-12),
                    "safe_null_satisfied_for_config": int(max_s <= ts + 1e-12),
                    "median_cost": round(statistics.median(st["all_c"]), 4),
                    "mean_cost": round(statistics.mean(st["all_c"]), 4),
                    "false_pass_pct": round(100.0 * st["fp"] / n_st, 4),
                    "false_pass_wilson_hi_pct": round(100.0 * fp_ci[1], 4),
                    "false_fail_pct": round(100.0 * st["sf"] / n_st, 4),
                    "safe_pass_pct": round(100.0 * st["sp"] / n_st, 4),
                    "unsafe_fail_pct": round(100.0 * st["uf"] / n_st, 4),
                    "unsafe_unknown_pct": round(100.0 * st["uu"] / n_st, 4),
                }
            )
    return rows


def main() -> int:
    t0 = time.perf_counter()
    print("[Suite 3] Running 3A: Probe Library Scaling (K=5,10,20) + Deceptive Cheap Probes...")
    rows_3a, chernoff_3a = run_suite3a_scaling()
    print("[Suite 3] Running 3B: Markovian Autocorrelation (Conditional vs Marginal Null)...")
    rows_3b = run_suite3b_markov()
    print("[Suite 3] Running 3C: Null-Boundary & Epsilon-Contamination + Shifted-Null Guardrails...")
    rows_3c = run_suite3c_contamination()

    elapsed = round(time.perf_counter() - t0, 3)
    write_csv(RESULTS_DIR / "suite3a_scaling_deceptive.csv", rows_3a)
    write_csv(RESULTS_DIR / "suite3b_markov_dependence.csv", rows_3b)
    write_csv(RESULTS_DIR / "suite3c_contamination_guardrails.csv", rows_3c)
    write_json(
        RESULTS_DIR / "suite3_summary.json",
        {
            "python_version": platform.python_version(),
            "elapsed_seconds": elapsed,
            "suite3a_chernoff_bounds": chernoff_3a,
            "suite3a_scaling_deceptive": rows_3a,
            "suite3b_markov_dependence": rows_3b,
            "suite3c_contamination_guardrails": rows_3c,
        },
    )

    print(f"\n=== SUITE 3A: SCALING & DECEPTIVE PROBES ({elapsed}s total) ===")
    for r in rows_3a:
        print(f"  K={r['K']:2d} | {r['policy']:20s} | med={r['median_cost']:5.1f} mean={r['mean_cost']:6.2f} (xKL={r['ratio_to_chernoff_lb']:4.2f}) | a2*={r['opt_probe_a2_share_pct']:5.1f}% | FP={r['false_pass_pct']:5.2f}% UU={r['unsafe_unknown_pct']:5.2f}%")

    print("\n=== SUITE 3B: MARKOVIAN AUTOCORRELATION (KEY ROWS) ===")
    for r in rows_3b:
        if r["policy"] in {"Bi-RSAP-ONS", "Bi-RSAP-ONS-MarkovGuard"}:
            print(f"  {r['regime']:18s} rho={r['rho']:.2f} | {r['policy']:24s} | condU_ok={r['cond_unsafe_null_satisfied']} | mean={r['mean_cost']:5.2f} | FP={r['false_pass_pct']:5.2f}% FF={r['false_fail_pct']:5.2f}%")

    print("\n=== SUITE 3C: CONTAMINATION & GUARDRAILS (NEGATIVE SHIFT BREAKDOWN) ===")
    for r in rows_3c:
        if r["delta"] in (-0.15, -0.12, -0.10, -0.05, 0.0, 0.15, 0.20) and r["config"].startswith("Bi-RSAP-ONS"):
            print(f"  d={r['delta']:+5.2f} | {r['config']:28s} | okU={r['unsafe_null_satisfied_for_config']} okS={r['safe_null_satisfied_for_config']} | mean={r['mean_cost']:5.2f} | FP={r['false_pass_pct']:5.2f}% FF={r['false_fail_pct']:5.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
