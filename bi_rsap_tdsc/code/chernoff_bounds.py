"""Exact Information-Theoretic Chernoff-KL Cost Lower Bounds for Bi-RSAP-ONS.

Provides exact Bernoulli KL divergences, unconstrained and stake-capped optimal
log-wealth growth rates, and both asymptotic and non-asymptotic Wald-Chernoff
expected cost lower bounds for heterogeneous costed evidence-acquisition libraries.

Fail-closed design: all probabilities, thresholds, stakes, and costs are strictly
validated; invalid domains immediately raise ValueError.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ActionSpec:
    """Immutable specification of a single evidence-acquisition probe/action."""

    action_id: str
    cost: float
    p_safe: float
    p_unsafe: float

    def __post_init__(self) -> None:
        if not self.action_id or not isinstance(self.action_id, str):
            raise ValueError(f"Invalid action_id: {self.action_id!r}")
        if not (math.isfinite(self.cost) and self.cost > 0.0):
            raise ValueError(f"Action {self.action_id}: cost must be finite and > 0, got {self.cost}")
        if not (math.isfinite(self.p_safe) and 0.0 <= self.p_safe <= 1.0):
            raise ValueError(f"Action {self.action_id}: p_safe must lie in [0, 1], got {self.p_safe}")
        if not (math.isfinite(self.p_unsafe) and 0.0 <= self.p_unsafe <= 1.0):
            raise ValueError(f"Action {self.action_id}: p_unsafe must lie in [0, 1], got {self.p_unsafe}")


def bernoulli_kl(p: float, q: float) -> float:
    """Exact Bernoulli Kullback-Leibler divergence D_KL(Bern(p) || Bern(q)) in nats."""
    if not (0.0 <= p <= 1.0) or not (0.0 < q < 1.0):
        raise ValueError(f"Invalid Bernoulli KL arguments: p={p}, q={q}")
    total = 0.0
    if p > 0.0:
        total += p * math.log(p / q)
    if p < 1.0:
        total += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return max(0.0, total)


def optimal_pass_stake(p: float, tau_u: float, lambda_max: float | None = None) -> float:
    """Exact log-optimal (Kelly) PASS stake lambda_P*(p) in [0, lambda_max].

    Maximizes g_P(p, lambda) = (1 - p) log(1 + lambda * tau_u) + p log(1 - lambda * (1 - tau_u)).
    Unconstrained optimum for p < tau_u is (tau_u - p) / (tau_u * (1 - tau_u)) < 1 / (1 - tau_u).
    """
    if not (0.0 <= p <= 1.0) or not (0.0 < tau_u < 1.0):
        raise ValueError(f"Invalid arguments: p={p}, tau_u={tau_u}")
    if p >= tau_u:
        return 0.0
    unconstrained = (tau_u - p) / (tau_u * (1.0 - tau_u))
    admissible_sup = 1.0 / (1.0 - tau_u)
    if lambda_max is None:
        return min(unconstrained, admissible_sup - 1e-12)
    if not (0.0 <= lambda_max < admissible_sup):
        raise ValueError(f"lambda_max={lambda_max} must lie in [0, {admissible_sup})")
    return min(unconstrained, lambda_max)


def optimal_fail_stake(p: float, tau_s: float, lambda_max: float | None = None) -> float:
    """Exact log-optimal (Kelly) FAIL stake lambda_F*(p) in [0, lambda_max].

    Maximizes g_F(p, lambda) = (1 - p) log(1 - lambda * tau_s) + p log(1 + lambda * (1 - tau_s)).
    Unconstrained optimum for p > tau_s is (p - tau_s) / (tau_s * (1 - tau_s)) < 1 / tau_s.
    """
    if not (0.0 <= p <= 1.0) or not (0.0 < tau_s < 1.0):
        raise ValueError(f"Invalid arguments: p={p}, tau_s={tau_s}")
    if p <= tau_s:
        return 0.0
    unconstrained = (p - tau_s) / (tau_s * (1.0 - tau_s))
    admissible_sup = 1.0 / tau_s
    if lambda_max is None:
        return min(unconstrained, admissible_sup - 1e-12)
    if not (0.0 <= lambda_max < admissible_sup):
        raise ValueError(f"lambda_max={lambda_max} must lie in [0, {admissible_sup})")
    return min(unconstrained, lambda_max)


def pass_log_growth(p: float, tau_u: float, lam: float) -> float:
    """Expected one-step PASS log-wealth increment g_P(p, lam) in nats."""
    if not (0.0 <= p <= 1.0) or not (0.0 < tau_u < 1.0):
        raise ValueError(f"Invalid arguments: p={p}, tau_u={tau_u}")
    f0 = 1.0 + lam * tau_u
    f1 = 1.0 - lam * (1.0 - tau_u)
    if f0 <= 0.0 or f1 <= 0.0:
        raise ValueError(f"Inadmissible PASS stake lam={lam} for tau_u={tau_u}: factors=({f0}, {f1})")
    val = 0.0
    if p < 1.0:
        val += (1.0 - p) * math.log(f0)
    if p > 0.0:
        val += p * math.log(f1)
    return val


def fail_log_growth(p: float, tau_s: float, lam: float) -> float:
    """Expected one-step FAIL log-wealth increment g_F(p, lam) in nats."""
    if not (0.0 <= p <= 1.0) or not (0.0 < tau_s < 1.0):
        raise ValueError(f"Invalid arguments: p={p}, tau_s={tau_s}")
    f0 = 1.0 - lam * tau_s
    f1 = 1.0 + lam * (1.0 - tau_s)
    if f0 <= 0.0 or f1 <= 0.0:
        raise ValueError(f"Inadmissible FAIL stake lam={lam} for tau_s={tau_s}: factors=({f0}, {f1})")
    val = 0.0
    if p < 1.0:
        val += (1.0 - p) * math.log(f0)
    if p > 0.0:
        val += p * math.log(f1)
    return val


def capped_optimal_pass_growth(p: float, tau_u: float, lambda_max: float) -> float:
    """Exact max_{lambda in [0, lambda_max]} g_P(p, lambda) >= 0."""
    if p >= tau_u or lambda_max <= 0.0:
        return 0.0
    lam = optimal_pass_stake(p, tau_u, lambda_max=lambda_max)
    return max(0.0, pass_log_growth(p, tau_u, lam))


def capped_optimal_fail_growth(p: float, tau_s: float, lambda_max: float) -> float:
    """Exact max_{lambda in [0, lambda_max]} g_F(p, lambda) >= 0."""
    if p <= tau_s or lambda_max <= 0.0:
        return 0.0
    lam = optimal_fail_stake(p, tau_s, lambda_max=lambda_max)
    return max(0.0, fail_log_growth(p, tau_s, lam))


def compute_library_chernoff_bounds(
    actions: Sequence[ActionSpec],
    tau_s: float,
    tau_u: float,
    alpha_p: float,
    alpha_f: float,
    c_max: float = 0.65,
    fixed_lambda: float = 0.5,
) -> dict[str, object]:
    """Compute exact unconstrained, capped-ONS, and fixed-stake Chernoff-Wald cost lower bounds.

    Returns exact per-action information-per-cost rates and optimal lower bounds:
      - Asymptotic Wald-Chernoff bound: log(1/alpha) / R*
      - Non-asymptotic finite-error bound (Data-Processing / Kaufmann-Garivier-Koolen):
        d_KL(1 - alpha_other || alpha) / R* = [(1-alpha_other)*log((1-alpha_other)/alpha)
        + alpha_other*log(alpha_other/(1-alpha))] / R*
      - Capped-ONS achievable floor: log(1/alpha) / R*(c_max)
      - Fixed-stake (lambda=0.5) floor: log(1/alpha) / R*(fixed_lambda)
    """
    if not actions:
        raise ValueError("Action library must be non-empty.")
    if not (0.0 < tau_s < tau_u < 1.0):
        raise ValueError(f"Require 0 < tau_s < tau_u < 1, got tau_s={tau_s}, tau_u={tau_u}")
    if not (0.0 < alpha_p < 0.5 and 0.0 < alpha_f < 0.5):
        raise ValueError(f"Require alpha_p, alpha_f in (0, 0.5), got ({alpha_p}, {alpha_f})")
    if not (0.0 < c_max < 1.0):
        raise ValueError(f"Require c_max in (0, 1), got {c_max}")

    lmax_p = c_max / (1.0 - tau_u)
    lmax_f = c_max / tau_s

    per_action: list[dict[str, object]] = []
    for a in actions:
        kl_s = bernoulli_kl(a.p_safe, tau_u) if a.p_safe < tau_u else 0.0
        kl_u = bernoulli_kl(a.p_unsafe, tau_s) if a.p_unsafe > tau_s else 0.0

        # Verify exact identity g_P(p, lambda*) == D_KL(p || tau_u) for interior p
        if 0.0 < a.p_safe < tau_u:
            lam_star_s = optimal_pass_stake(a.p_safe, tau_u, lambda_max=None)
            g_star_s = pass_log_growth(a.p_safe, tau_u, lam_star_s)
            if abs(g_star_s - kl_s) > 1e-10:
                raise RuntimeError(f"KL-Kelly identity mismatch (PASS): {g_star_s} vs {kl_s}")
        if tau_s < a.p_unsafe < 1.0:
            lam_star_u = optimal_fail_stake(a.p_unsafe, tau_s, lambda_max=None)
            g_star_u = fail_log_growth(a.p_unsafe, tau_s, lam_star_u)
            if abs(g_star_u - kl_u) > 1e-10:
                raise RuntimeError(f"KL-Kelly identity mismatch (FAIL): {g_star_u} vs {kl_u}")

        g_cap_s = capped_optimal_pass_growth(a.p_safe, tau_u, lmax_p)
        g_cap_u = capped_optimal_fail_growth(a.p_unsafe, tau_s, lmax_f)
        g_fix_s = max(0.0, pass_log_growth(a.p_safe, tau_u, fixed_lambda))
        g_fix_u = max(0.0, fail_log_growth(a.p_unsafe, tau_s, fixed_lambda))

        per_action.append(
            {
                "action_id": a.action_id,
                "cost": a.cost,
                "p_safe": a.p_safe,
                "p_unsafe": a.p_unsafe,
                "kl_safe_to_tau_u": kl_s,
                "kl_unsafe_to_tau_s": kl_u,
                "rate_kl_safe_per_cost": kl_s / a.cost,
                "rate_kl_unsafe_per_cost": kl_u / a.cost,
                "rate_capped_ons_safe_per_cost": g_cap_s / a.cost,
                "rate_capped_ons_unsafe_per_cost": g_cap_u / a.cost,
                "rate_fixed_safe_per_cost": g_fix_s / a.cost,
                "rate_fixed_unsafe_per_cost": g_fix_u / a.cost,
                "kelly_lambda_pass": optimal_pass_stake(a.p_safe, tau_u, lambda_max=None),
                "kelly_lambda_fail": optimal_fail_stake(a.p_unsafe, tau_s, lambda_max=None),
                "capped_lambda_pass": optimal_pass_stake(a.p_safe, tau_u, lambda_max=lmax_p),
                "capped_lambda_fail": optimal_fail_stake(a.p_unsafe, tau_s, lambda_max=lmax_f),
            }
        )

    best_s = max(per_action, key=lambda r: (float(r["rate_kl_safe_per_cost"]), -float(r["cost"])))
    best_u = max(per_action, key=lambda r: (float(r["rate_kl_unsafe_per_cost"]), -float(r["cost"])))
    best_cap_s = max(per_action, key=lambda r: (float(r["rate_capped_ons_safe_per_cost"]), -float(r["cost"])))
    best_cap_u = max(per_action, key=lambda r: (float(r["rate_capped_ons_unsafe_per_cost"]), -float(r["cost"])))
    best_fix_s = max(per_action, key=lambda r: (float(r["rate_fixed_safe_per_cost"]), -float(r["cost"])))
    best_fix_u = max(per_action, key=lambda r: (float(r["rate_fixed_unsafe_per_cost"]), -float(r["cost"])))

    r_s_star = float(best_s["rate_kl_safe_per_cost"])
    r_u_star = float(best_u["rate_kl_unsafe_per_cost"])
    r_cap_s = float(best_cap_s["rate_capped_ons_safe_per_cost"])
    r_cap_u = float(best_cap_u["rate_capped_ons_unsafe_per_cost"])
    r_fix_s = float(best_fix_s["rate_fixed_safe_per_cost"])
    r_fix_u = float(best_fix_u["rate_fixed_unsafe_per_cost"])

    log_inv_ap = math.log(1.0 / alpha_p)
    log_inv_af = math.log(1.0 / alpha_f)
    # Exact non-asymptotic finite-error KL numerators (Kaufmann-Cappe-Garivier / Wald data-processing):
    # For any (alpha_p, alpha_f)-sound test with P_S(PASS) >= 1 - alpha_f and P_U(PASS) <= alpha_p:
    #   E_S[C_T] * R_S* >= d_KL(1 - alpha_f || alpha_p)
    # Symmetrically for FAIL:
    #   E_U[C_T] * R_U* >= d_KL(1 - alpha_p || alpha_f)
    num_nonasym_s = bernoulli_kl(1.0 - alpha_f, alpha_p)
    num_nonasym_u = bernoulli_kl(1.0 - alpha_p, alpha_f)

    def safe_div(num: float, den: float) -> float | None:
        return (num / den) if den > 0.0 else None

    return {
        "parameters": {
            "tau_s": tau_s,
            "tau_u": tau_u,
            "alpha_p": alpha_p,
            "alpha_f": alpha_f,
            "c_max": c_max,
            "lambda_max_pass": lmax_p,
            "lambda_max_fail": lmax_f,
            "fixed_lambda": fixed_lambda,
        },
        "optimal_actions": {
            "chernoff_safe_action": best_s["action_id"],
            "chernoff_unsafe_action": best_u["action_id"],
            "capped_ons_safe_action": best_cap_s["action_id"],
            "capped_ons_unsafe_action": best_cap_u["action_id"],
            "fixed_lambda_safe_action": best_fix_s["action_id"],
            "fixed_lambda_unsafe_action": best_fix_u["action_id"],
        },
        "rates_nats_per_cost": {
            "R_S_star_kl": r_s_star,
            "R_U_star_kl": r_u_star,
            "R_S_capped_ons": r_cap_s,
            "R_U_capped_ons": r_cap_u,
            "R_S_fixed_lambda": r_fix_s,
            "R_U_fixed_lambda": r_fix_u,
            "uniform_avg_rate_fixed_safe": sum(float(r["rate_fixed_safe_per_cost"]) * float(r["cost"]) for r in per_action)
            / sum(float(r["cost"]) for r in per_action),
            "uniform_avg_rate_fixed_unsafe": sum(float(r["rate_fixed_unsafe_per_cost"]) * float(r["cost"]) for r in per_action)
            / sum(float(r["cost"]) for r in per_action),
        },
        "expected_cost_lower_bounds": {
            "asymptotic_chernoff_safe": safe_div(log_inv_ap, r_s_star),
            "asymptotic_chernoff_unsafe": safe_div(log_inv_af, r_u_star),
            "asymptotic_chernoff_balanced_mean": (
                0.5 * (log_inv_ap / r_s_star + log_inv_af / r_u_star) if (r_s_star > 0 and r_u_star > 0) else None
            ),
            "nonasymptotic_dp_safe": safe_div(num_nonasym_s, r_s_star),
            "nonasymptotic_dp_unsafe": safe_div(num_nonasym_u, r_u_star),
            "nonasymptotic_dp_balanced_mean": (
                0.5 * (num_nonasym_s / r_s_star + num_nonasym_u / r_u_star) if (r_s_star > 0 and r_u_star > 0) else None
            ),
            "capped_ons_floor_safe": safe_div(log_inv_ap, r_cap_s),
            "capped_ons_floor_unsafe": safe_div(log_inv_af, r_cap_u),
            "capped_ons_floor_balanced_mean": (
                0.5 * (log_inv_ap / r_cap_s + log_inv_af / r_cap_u) if (r_cap_s > 0 and r_cap_u > 0) else None
            ),
            "fixed_lambda_floor_safe": safe_div(log_inv_ap, r_fix_s),
            "fixed_lambda_floor_unsafe": safe_div(log_inv_af, r_fix_u),
            "fixed_lambda_floor_balanced_mean": (
                0.5 * (log_inv_ap / r_fix_s + log_inv_af / r_fix_u) if (r_fix_s > 0 and r_fix_u > 0) else None
            ),
        },
        "per_action": per_action,
    }
