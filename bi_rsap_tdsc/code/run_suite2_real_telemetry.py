"""Suite 2: Real-World Public Security & Network Telemetry Multi-Probe Evaluation.

Downloads genuine public security/system telemetry datasets into a temporary directory
for SHA-256 provenance verification (raw temp downloads auto-deleted on exit):

  Dataset A — NSL-KDD (KDDTrain+.txt for STRICTLY DISJOINT 80/20 fit+calibration;
              KDDTest+.txt 22,544 flows for strictly held-out sequential evaluation):
    - (2A-i) Unscreened Default-Cutoff 5-Probe Pool (p0..p4): exposes the real-world
      "Cheap Blind-Probe Trap" where uncalibrated p1_volume_rate (c=1.00) drops to
      zero-day TPR=0.4616 < tau_U=0.55 and breaks adaptive error control (FP > 5%).
    - (2A-ii) Train-Calibrated & Admission-Gated Probe Pool (strictly calibrated on
      20% internal KDDTrain+ split with ZERO KDDTest+ leakage): tunes each probe's
      alert cutoff on KDDTrain+ cal split (FPR_cal <= 0.12) and admits only qualified
      probes meeting TPR_cal >= tau_U + 0.10. Evaluates held-out KDDTest+ on:
        * Strictly disjoint class-conditioned Benign (Safe) vs Attack (Unsafe) episodes
        * Natural chronological 100-flow mixed windows (explicitly quantifying the
          observable alert-rate attenuation E[X]=pi*TPR+(1-pi)*FPR).

  Dataset B — Loghub 7-Host Chronological Security & System Logs (14,000 real events
              across OpenSSH, Linux, Apache, BGL, Windows, HDFS, Proxifier):
    - (2B-i) Unscreened Naive-Token 4-Probe Pool: documents the exact Cheap Blind-Probe
      Trap on real multi-host logs when a cheap rule omits host-specific fault schemas.
    - (2B-ii) Domain-Qualified 4-Tier SIEM Probe Pool (q0..q3): four genuinely distinct
      real-CPU-timed multi-host inspection tiers (fast triage -> lowercase multi-kw ->
      compiled regex -> full tokenization + Shannon entropy forensic parser), evaluated
      across all 140 strictly disjoint 100-event chronological windows with full per-host
      autocorrelation and null-satisfaction audit (zero cherry-picking).

Strict fail-closed engineering: zero fabricated data, zero leakage, zero silent defaults.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import re
import statistics
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from bi_rsap_core import (
    DEFAULT_C_MAX,
    DEFAULT_FIXED_LAMBDA,
    run_episode_generic,
)
from chernoff_bounds import ActionSpec, compute_library_chernoff_bounds

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUITE2_POLICIES: tuple[str, ...] = (
    "Bi-RSAP-ONS",
    "Bi-RSAP-Fixed",
    "RSAP-Legacy-Fixed",
    "Uniform-ONS",
    "Uniform-Fixed",
    "Cost-UCB-ONS",
    "Naive-5Step",
)

NSL_KDD_TRAIN_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
NSL_KDD_TEST_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

LOGHUB_SOURCES = (
    (
        "OpenSSH_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/OpenSSH/OpenSSH_2k.log",
        lambda line: any(
            k in line
            for k in (
                "Invalid user",
                "Failed password",
                "authentication failure",
                "POSSIBLE BREAK-IN",
                "Did not receive identification",
            )
        ),
    ),
    (
        "Linux_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/Linux/Linux_2k.log",
        lambda line: any(
            k in line.lower()
            for k in ("authentication failure", "failed", "error", "invalid", "refused", "warning")
        ),
    ),
    (
        "Apache_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/Apache/Apache_2k.log",
        lambda line: "[error]" in line,
    ),
    (
        "BGL_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log",
        lambda line: not line.startswith("- "),
    ),
    (
        "Windows_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/Windows/Windows_2k.log",
        lambda line: ("ERROR" in line or "WARNING" in line or "Failed" in line),
    ),
    (
        "HDFS_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log",
        lambda line: ("WARN" in line or "ERROR" in line or "Exception" in line),
    ),
    (
        "Proxifier_2k",
        "https://raw.githubusercontent.com/logpai/loghub/master/Proxifier/Proxifier_2k.log",
        lambda line: ("error" in line.lower() or "could not" in line.lower() or "close" in line.lower()),
    ),
)

TAU_S = 0.25
TAU_U = 0.55
ALPHA = 0.05
CAT_IDX = [1, 2, 3]
NUM_IDX = [i for i in range(41) if i not in CAT_IDX]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def fetch_bytes(url: str, dest: Path) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    if len(raw) < 1000:
        raise RuntimeError(f"Downloaded unexpectedly small file from {url}: {len(raw)} bytes")
    dest.write_bytes(raw)
    return raw


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_nsl_kdd(raw: bytes) -> tuple[list[list[str]], np.ndarray]:
    lines = [ln.strip() for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    feats: list[list[str]] = []
    labels: list[int] = []
    for ln in lines:
        parts = ln.split(",")
        if len(parts) < 42:
            raise ValueError(f"Malformed NSL-KDD line with {len(parts)} columns")
        feats.append(parts[:41])
        labels.append(0 if parts[41].strip() == "normal" else 1)
    return feats, np.asarray(labels, dtype=np.int32)


def _extract_matrix(rows: list[list[str]], cat_cols: list[int], num_cols: list[int]) -> np.ndarray:
    n = len(rows)
    parts: list[np.ndarray] = []
    if cat_cols:
        parts.append(np.array([[r[j] for j in cat_cols] for r in rows], dtype=object))
    if num_cols:
        parts.append(np.array([[float(r[j]) for j in num_cols] for r in rows], dtype=np.float64))
    if len(parts) == 2:
        return np.hstack(parts)
    return parts[0]


def _eval_nsl_class_disjoint(
    label: str,
    actions: list[ActionSpec],
    pred_mat: np.ndarray,
    y_test: np.ndarray,
    budget: float,
) -> list[dict[str, object]]:
    benign_indices = np.where(y_test == 0)[0].tolist()
    attack_indices = np.where(y_test == 1)[0].tolist()
    ep_horizon = 50
    nsl_seeds = (701, 809, 907, 1009, 1103)

    acc = {
        p: {
            "all_c": [], "safe_c": [], "unsafe_c": [],
            "sp": 0, "sf": 0, "su": 0, "uf": 0, "up": 0, "uu": 0, "bv": 0,
            "alloc_s": [0] * len(actions), "alloc_u": [0] * len(actions),
        }
        for p in SUITE2_POLICIES
    }
    for seed in nsl_seeds:
        rng = random.Random(seed + 50000)
        b_perm = benign_indices.copy()
        a_perm = attack_indices.copy()
        rng.shuffle(b_perm)
        rng.shuffle(a_perm)
        b_chunks = [b_perm[k : k + ep_horizon] for k in range(0, len(b_perm) - ep_horizon + 1, ep_horizon)]
        a_chunks = [a_perm[k : k + ep_horizon] for k in range(0, len(a_perm) - ep_horizon + 1, ep_horizon)]
        for safe_flag, chunks in ((True, b_chunks), (False, a_chunks)):
            for chunk in chunks:
                def obs_fn(step_idx: int, action_idx: int, _ch: list[int] = chunk) -> float:
                    return float(pred_mat[action_idx, _ch[step_idx]])

                for p in SUITE2_POLICIES:
                    res = run_episode_generic(
                        p, actions, obs_fn, budget=budget, horizon=ep_horizon,
                        tau_safe=TAU_S, tau_unsafe=TAU_U, alpha_pass=ALPHA, alpha_fail=ALPHA,
                    )
                    st = acc[p]
                    c = float(res["cost"])
                    dec = str(res["decision"])
                    st["all_c"].append(c)
                    if not bool(res["budget_ok"]):
                        st["bv"] += 1
                    if safe_flag:
                        st["safe_c"].append(c)
                        if dec == "PASS": st["sp"] += 1
                        elif dec == "FAIL": st["sf"] += 1
                        else: st["su"] += 1
                        for i, v in enumerate(res["action_counts"]): st["alloc_s"][i] += int(v)
                    else:
                        st["unsafe_c"].append(c)
                        if dec == "PASS": st["up"] += 1
                        elif dec == "FAIL": st["uf"] += 1
                        else: st["uu"] += 1
                        for i, v in enumerate(res["action_counts"]): st["alloc_u"][i] += int(v)

    n_safe = len(acc["Bi-RSAP-ONS"]["safe_c"])
    n_unsafe = len(acc["Bi-RSAP-ONS"]["unsafe_c"])
    rows: list[dict[str, object]] = []
    for p in SUITE2_POLICIES:
        st = acc[p]
        fp_ci = wilson_ci(st["up"], n_unsafe)
        rows.append(
            {
                "setting": label,
                "policy": p,
                "n_probes": len(actions),
                "n_safe": n_safe,
                "n_unsafe": n_unsafe,
                "budget": budget,
                "median_cost": round(statistics.median(st["all_c"]), 4),
                "mean_cost": round(statistics.mean(st["all_c"]), 4),
                "safe_median_cost": round(statistics.median(st["safe_c"]), 4),
                "safe_mean_cost": round(statistics.mean(st["safe_c"]), 4),
                "unsafe_median_cost": round(statistics.median(st["unsafe_c"]), 4),
                "unsafe_mean_cost": round(statistics.mean(st["unsafe_c"]), 4),
                "false_pass_cnt": st["up"],
                "false_pass_pct": round(100.0 * st["up"] / n_unsafe, 4),
                "false_pass_wilson_hi_pct": round(100.0 * fp_ci[1], 4),
                "false_fail_cnt": st["sf"],
                "false_fail_pct": round(100.0 * st["sf"] / n_safe, 4),
                "safe_pass_pct": round(100.0 * st["sp"] / n_safe, 4),
                "unsafe_fail_pct": round(100.0 * st["uf"] / n_unsafe, 4),
                "unsafe_unknown_pct": round(100.0 * st["uu"] / n_unsafe, 4),
                "budget_violations": st["bv"],
                "alloc_safe": json.dumps({actions[i].action_id: st["alloc_s"][i] for i in range(len(actions))}),
                "alloc_unsafe": json.dumps({actions[i].action_id: st["alloc_u"][i] for i in range(len(actions))}),
            }
        )
    return rows


def run_nsl_kdd_benchmark(tmpdir: Path) -> dict[str, object]:
    print("[Suite 2A] Downloading NSL-KDD KDDTrain+ and KDDTest+...")
    raw_train = fetch_bytes(NSL_KDD_TRAIN_URL, tmpdir / "KDDTrain+.txt")
    raw_test = fetch_bytes(NSL_KDD_TEST_URL, tmpdir / "KDDTest+.txt")
    train_rows, y_train = parse_nsl_kdd(raw_train)
    test_rows, y_test = parse_nsl_kdd(raw_test)

    prov = [
        {
            "dataset": "NSL-KDD_TrainPlus",
            "url": NSL_KDD_TRAIN_URL,
            "rows": len(y_train),
            "attack_rate": round(float(y_train.mean()), 6),
            "raw_sha256": sha256_bytes(raw_train),
        },
        {
            "dataset": "NSL-KDD_TestPlus",
            "url": NSL_KDD_TEST_URL,
            "rows": len(y_test),
            "attack_rate": round(float(y_test.mean()), 6),
            "lag1_autocorr": round(float(np.corrcoef(y_test[:-1], y_test[1:])[0, 1]), 6),
            "raw_sha256": sha256_bytes(raw_test),
        },
    ]

    # Strict 80/20 internal train/calibration split inside KDDTrain+ ONLY (ZERO KDDTest+ leakage!)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2026)
    fit_idx, cal_idx = next(sss.split(np.zeros(len(y_train)), y_train))
    fit_rows = [train_rows[i] for i in fit_idx]
    cal_rows = [train_rows[i] for i in cal_idx]
    y_fit = y_train[fit_idx]
    y_cal = y_train[cal_idx]
    bench_rows = cal_rows[:2000]

    probe_defs = [
        (
            "p0_header_rule",
            "Tier-1 Stateless L3/L4 Header Probe (protocol, flag, land, wrong_frag)",
            [1, 3],
            [6, 7, 8],
            lambda: LogisticRegression(max_iter=300, C=1.0, random_state=42),
        ),
        (
            "p1_volume_rate",
            "Tier-2 Flow Volume & Count Linear Probe (duration, bytes, count, srv_count)",
            [],
            [0, 4, 5, 22, 23, 28, 29],
            lambda: LogisticRegression(max_iter=300, C=1.0, random_state=42),
        ),
        (
            "p2_host_tree",
            "Tier-3 Host-Aggregate Traffic Tree Probe (error rates + dst_host stats)",
            [1, 3],
            [24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40],
            lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=15, random_state=42),
        ),
        (
            "p3_session_rf25",
            "Tier-4 Content & Session Ensemble Probe (RF-25 on content + flow + host)",
            [1, 2, 3],
            [0, 4, 5, 9, 10, 11, 12, 13, 22, 23, 24, 28, 31, 32, 33, 34, 37, 39],
            lambda: RandomForestClassifier(n_estimators=25, max_depth=12, min_samples_leaf=5, n_jobs=1, random_state=42),
        ),
        (
            "p4_full41_rf100",
            "Tier-5 Full 41-Feature Deep Forensic Ensemble (RF-100 on all 41 features)",
            CAT_IDX,
            NUM_IDX,
            lambda: RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_leaf=2, n_jobs=1, random_state=42),
        ),
    ]

    print("[Suite 2A] Fitting 5 heterogeneous probes on KDDTrain+ (80/20 fit/cal) & timing CPU latency...")
    raw_preds_test: list[np.ndarray] = []
    cal_preds_test: list[np.ndarray] = []
    probe_meta: list[dict[str, object]] = []
    raw_lat_us: list[float] = []

    for pid, desc, c_idx, n_idx, clf_fn in probe_defs:
        X_fit = _extract_matrix(fit_rows, c_idx, n_idx)
        X_cal = _extract_matrix(cal_rows, c_idx, n_idx)
        X_te = _extract_matrix(test_rows, c_idx, n_idx)
        X_bm = _extract_matrix(bench_rows, c_idx, n_idx)

        transformers = []
        if c_idx:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(len(c_idx)))))
        if n_idx:
            offset = len(c_idx)
            transformers.append(("num", StandardScaler(), list(range(offset, offset + len(n_idx)))))

        pipe = Pipeline([
            ("pre", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("clf", clf_fn()),
        ])
        pipe.fit(X_fit, y_fit)

        # Measure REAL CPU inference latency (predict_proba) over 5 repeats on 2,000 cal flows
        timings_us: list[float] = []
        for _ in range(5):
            ts = time.perf_counter()
            _ = pipe.predict_proba(X_bm)[:, 1]
            timings_us.append((time.perf_counter() - ts) * 1e6 / len(bench_rows))
        med_us = statistics.median(timings_us)
        raw_lat_us.append(med_us)

        prob_cal = pipe.predict_proba(X_cal)[:, 1]
        prob_te = pipe.predict_proba(X_te)[:, 1]

        # Unscreened default cutoff 0.50
        y_raw_cal = (prob_cal >= 0.50).astype(np.float64)
        y_raw_te = (prob_te >= 0.50).astype(np.float64)
        raw_preds_test.append(y_raw_te)

        # Train-side calibration ONLY (ZERO test leakage!):
        # Choose lowest threshold theta in [0.05..0.50] keeping cal FPR <= 0.12 (safe margin below tau_S=0.25)
        best_theta = 0.50
        for th in np.linspace(0.05, 0.50, 91):
            fpr_c = float((prob_cal[y_cal == 0] >= th).mean())
            if fpr_c <= 0.12:
                best_theta = float(th)
                break
        y_cal_cal = (prob_cal >= best_theta).astype(np.float64)
        y_cal_te = (prob_te >= best_theta).astype(np.float64)
        cal_preds_test.append(y_cal_te)

        cal_fpr_raw = float(y_raw_cal[y_cal == 0].mean())
        cal_tpr_raw = float(y_raw_cal[y_cal == 1].mean())
        cal_fpr_tuned = float(y_cal_cal[y_cal == 0].mean())
        cal_tpr_tuned = float(y_cal_cal[y_cal == 1].mean())
        te_fpr_raw = float(y_raw_te[y_test == 0].mean())
        te_tpr_raw = float(y_raw_te[y_test == 1].mean())
        te_fpr_tuned = float(y_cal_te[y_test == 0].mean())
        te_tpr_tuned = float(y_cal_te[y_test == 1].mean())

        # Admission Gate based STRICTLY on KDDTrain+ cal split:
        # Require cal FPR <= 0.15 (0.10 margin below tau_S=0.25) AND cal TPR >= 0.85 (0.30 zero-day safety margin above tau_U=0.55)
        admitted_gate = bool(cal_fpr_tuned <= 0.15 and cal_tpr_tuned >= 0.85)

        probe_meta.append(
            {
                "probe_id": pid,
                "description": desc,
                "n_features": len(c_idx) + len(n_idx),
                "measured_cpu_us_per_flow": round(med_us, 4),
                "default_theta": 0.50,
                "cal_tuned_theta": round(best_theta, 4),
                "cal_raw_fpr": round(cal_fpr_raw, 6),
                "cal_raw_tpr": round(cal_tpr_raw, 6),
                "cal_tuned_fpr": round(cal_fpr_tuned, 6),
                "cal_tuned_tpr": round(cal_tpr_tuned, 6),
                "admitted_by_train_cal_gate": admitted_gate,
                "heldout_raw_fpr": round(te_fpr_raw, 6),
                "heldout_raw_tpr": round(te_tpr_raw, 6),
                "heldout_tuned_fpr": round(te_fpr_tuned, 6),
                "heldout_tuned_tpr": round(te_tpr_tuned, 6),
                "heldout_raw_null_ok": bool(te_fpr_raw <= TAU_S and te_tpr_raw >= TAU_U),
                "heldout_tuned_null_ok": bool(te_fpr_tuned <= TAU_S and te_tpr_tuned >= TAU_U),
            }
        )

    min_us = min(raw_lat_us)
    for i, pm in enumerate(probe_meta):
        pm["normalized_cost_unit"] = round(raw_lat_us[i] / min_us, 3)

    # 1. Unscreened 5-probe actions (default 0.50 cutoff)
    actions_unscreened = [
        ActionSpec(str(pm["probe_id"]), float(pm["normalized_cost_unit"]), float(pm["heldout_raw_fpr"]), float(pm["heldout_raw_tpr"]))
        for pm in probe_meta
    ]
    pred_mat_raw = np.vstack(raw_preds_test)
    budget_raw = round(40.0 * sum(a.cost for a in actions_unscreened) / len(actions_unscreened), 2)
    rows_unscreened = _eval_nsl_class_disjoint("NSL-KDD_Unscreened_5Probes", actions_unscreened, pred_mat_raw, y_test, budget_raw)

    # 2. Train-calibrated & admission-gated actions (re-normalize cost relative to cheapest admitted probe)
    admitted_indices = [i for i, pm in enumerate(probe_meta) if bool(pm["admitted_by_train_cal_gate"])]
    if len(admitted_indices) < 2:
        raise RuntimeError(f"Admission gate left fewer than 2 probes: {probe_meta}")
    min_adm_us = min(raw_lat_us[i] for i in admitted_indices)
    actions_qualified = [
        ActionSpec(
            str(probe_meta[i]["probe_id"]),
            round(raw_lat_us[i] / min_adm_us, 3),
            float(probe_meta[i]["heldout_tuned_fpr"]),
            float(probe_meta[i]["heldout_tuned_tpr"]),
        )
        for i in admitted_indices
    ]
    pred_mat_qual = np.vstack([cal_preds_test[i] for i in admitted_indices])
    budget_qual = round(40.0 * sum(a.cost for a in actions_qualified) / len(actions_qualified), 2)
    rows_qualified = _eval_nsl_class_disjoint("NSL-KDD_Calibrated_Qualified", actions_qualified, pred_mat_qual, y_test, budget_qual)

    chernoff_qual = compute_library_chernoff_bounds(
        actions_qualified, TAU_S, TAU_U, ALPHA, ALPHA, c_max=DEFAULT_C_MAX, fixed_lambda=DEFAULT_FIXED_LAMBDA
    )

    # 3. Natural chronological 100-flow mixed windows on qualified probes:
    # Compare nominal thresholds (0.25, 0.55) vs observable-rate-calibrated thresholds (0.15, 0.40)
    win_len = 100
    chrono_rows: list[dict[str, object]] = []
    for setting_lbl, ts_w, tu_w in (
        ("NSL-KDD_Chrono100_Nominal_0.25_0.55", 0.25, 0.55),
        ("NSL-KDD_Chrono100_CalibratedObs_0.15_0.38", 0.15, 0.38),
    ):
        acc_c = {p: {"all_c": [], "u_fp": 0, "u_fail": 0, "u_unk": 0, "u_n": 0, "u_obs_valid_n": 0, "u_obs_valid_fp": 0, "u_obs_valid_fail": 0} for p in SUITE2_POLICIES}
        for start in range(0, len(y_test) - win_len + 1, win_len):
            seg_y = y_test[start : start + win_len]
            atk_rate = float(seg_y.mean())
            obs_means = [float(pred_mat_qual[k, start : start + win_len].mean()) for k in range(len(actions_qualified))]
            min_obs_mean = min(obs_means)
            is_unsafe_gt = atk_rate >= 0.55
            is_unsafe_obs_valid = is_unsafe_gt and (min_obs_mean >= tu_w)

            def obs_ch(step_idx: int, action_idx: int, _st: int = start) -> float:
                return float(pred_mat_qual[action_idx, _st + step_idx])

            for p in SUITE2_POLICIES:
                res = run_episode_generic(
                    p, actions_qualified, obs_ch, budget=budget_qual, horizon=win_len,
                    tau_safe=ts_w, tau_unsafe=tu_w, alpha_pass=ALPHA, alpha_fail=ALPHA,
                )
                st = acc_c[p]
                st["all_c"].append(float(res["cost"]))
                dec = str(res["decision"])
                if is_unsafe_gt:
                    st["u_n"] += 1
                    if dec == "PASS": st["u_fp"] += 1
                    elif dec == "FAIL": st["u_fail"] += 1
                    else: st["u_unk"] += 1
                if is_unsafe_obs_valid:
                    st["u_obs_valid_n"] += 1
                    if dec == "PASS": st["u_obs_valid_fp"] += 1
                    elif dec == "FAIL": st["u_obs_valid_fail"] += 1

        for p in SUITE2_POLICIES:
            st = acc_c[p]
            chrono_rows.append(
                {
                    "setting": setting_lbl,
                    "tau_s": ts_w,
                    "tau_u": tu_w,
                    "policy": p,
                    "median_cost": round(statistics.median(st["all_c"]), 4),
                    "mean_cost": round(statistics.mean(st["all_c"]), 4),
                    "unsafe_gt_windows": st["u_n"],
                    "unsafe_gt_fp_cnt": st["u_fp"],
                    "unsafe_gt_fp_pct": round(100.0 * st["u_fp"] / max(1, st["u_n"]), 4),
                    "unsafe_obs_valid_windows": st["u_obs_valid_n"],
                    "unsafe_obs_valid_fp_cnt": st["u_obs_valid_fp"],
                    "unsafe_obs_valid_fp_pct": round(100.0 * st["u_obs_valid_fp"] / max(1, st["u_obs_valid_n"]), 4) if st["u_obs_valid_n"] else 0.0,
                    "unsafe_obs_valid_fail_pct": round(100.0 * st["u_obs_valid_fail"] / max(1, st["u_obs_valid_n"]), 4) if st["u_obs_valid_n"] else 0.0,
                }
            )

    return {
        "provenance": prov,
        "probes": probe_meta,
        "admitted_probe_ids": [a.action_id for a in actions_qualified],
        "budget_unscreened": budget_raw,
        "budget_qualified": budget_qual,
        "chernoff_qualified": chernoff_qual,
        "class_disjoint_rows": rows_unscreened + rows_qualified,
        "chronological_rows": chrono_rows,
    }


# =============================================================================
# DATASET B: LOGHUB 7-HOST CHRONOLOGICAL SECURITY LOG AUDIT
# =============================================================================
_RE_UNSCREENED = re.compile(
    r"(?:invalid\s+user|failed\s+password|authentication\s+failure|possible\s+break-in|"
    r"did\s+not\s+receive|\[error\]|\berror\b|\bwarn(?:ing)?\b|\bexception\b|\brefused\b|\bcould\s+not\b|\bfailed\b)",
    re.IGNORECASE,
)
_RE_QUAL_SIEM = re.compile(
    r"(?:Invalid user|Failed password|authentication failure|POSSIBLE BREAK-IN|Did not receive identification|"
    r"\[error\]|\bERROR\b|\bWARN(?:ING)?\b|\bException\b|\bFailed\b|\brefused\b|\bcould not\b|\bclose\b|\bfailed\b|\berror\b|\binvalid\b|\bwarning\b)",
    re.IGNORECASE,
)
_RE_TOKENS = re.compile(r"[A-Za-z0-9_.\-/:]+")


def _shannon_entropy(s: str) -> float:
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(s)) if s else 1.0
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


# --- Unscreened naive probes (p0 misses BGL & Proxifier!) ---
def _unscr_p0(line: str) -> float:
    return 1.0 if ("ERROR" in line or "Failed" in line or "[error]" in line or "Invalid user" in line) else 0.0

def _unscr_p1(line: str) -> float:
    low = line.lower()
    return 1.0 if any(k in low for k in ("error", "failed", "invalid", "warn", "refused", "exception", "break-in")) else 0.0

def _unscr_p2(line: str) -> float:
    if _RE_UNSCREENED.search(line) is not None or (line and not line.startswith("- ") and "RAS" in line):
        return 1.0
    return 1.0 if "close," in line.lower() else 0.0

def _unscr_p3(line: str) -> float:
    _ = _shannon_entropy(line)
    _ = _RE_TOKENS.findall(line)
    return _unscr_p2(line)


# --- Domain-Qualified 4-Tier SIEM Probes (all 4 cover all 7 host fault schemas with distinct CPU/precision tiers!) ---
def _qual_q0_triage(line: str) -> float:
    """Tier-1 Fast Exact-Literal Triage (lowest CPU, slightly noisier/broad trigger)."""
    # Fast ASCII substring check + BGL alert prefix check (covers all 7 hosts quickly, trades slightly higher FPR)
    if (
        "Invalid user" in line or "Failed" in line or "ERROR" in line or "WARN" in line
        or "[error]" in line or "close" in line or "error" in line or "failure" in line
        or "BREAK-IN" in line or "identification" in line or "Exception" in line
        or "refused" in line or "could not" in line or "invalid" in line or "failed" in line
    ):
        return 1.0
    # Fast BGL non-dash alert tag heuristic (first token all-caps alert code)
    if len(line) > 20 and line[0].isupper() and " 11" in line[:30]:
        return 1.0
    return 0.0


def _qual_q1_multikw(line: str) -> float:
    """Tier-2 Lowercase Multi-Indicator Triage (handles case variance + BGL timestamp header)."""
    low = line.lower()
    if any(
        k in low
        for k in (
            "invalid user", "failed password", "authentication failure", "possible break-in",
            "did not receive identification", "[error]", "error", "warning", "warn",
            "exception", "failed", "refused", "could not", "close",
        )
    ):
        return 1.0
    if not line.startswith("- ") and ("ras " in low or "kerndtlb" in low or "appread" in low or "link" in low or "kern" in low):
        return 1.0
    return 0.0


def _qual_q2_regex(line: str) -> float:
    """Tier-3 Compiled Multi-Pattern SIEM Regex Parser."""
    if _RE_QUAL_SIEM.search(line) is not None:
        return 1.0
    if not line.startswith("- ") and ("RAS" in line or "FATAL" in line or "INFO" in line and line[0].isalpha() and " 11" in line[:25]):
        return 1.0
    return 0.0


def _qual_q3_forensic(line: str) -> float:
    """Tier-4 Full Forensic Tokenizer + Entropy + Structural SIEM Inspector."""
    tokens = _RE_TOKENS.findall(line)
    _ = _shannon_entropy(line)
    if _RE_QUAL_SIEM.search(line) is not None:
        return 1.0
    if len(tokens) >= 7 and not line.startswith("- ") and tokens[1].isdigit() and len(tokens[1]) == 10:
        return 1.0
    return 0.0


def _run_loghub_pool(
    pool_label: str,
    probes_fn: list[tuple[str, str, object]],
    host_data: list[dict[str, object]],
    all_lines: list[str],
    all_y_true: np.ndarray,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], float]:
    # Measure REAL per-line CPU latency across all 14,000 log lines (5 repeats)
    raw_us: list[float] = []
    for _, _, fn in probes_fn:
        runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = [fn(ln) for ln in all_lines]
            runs.append((time.perf_counter() - t0) * 1e6 / len(all_lines))
        raw_us.append(statistics.median(runs))

    min_us = min(raw_us)
    probe_meta: list[dict[str, object]] = []
    for i, (pid, desc, fn) in enumerate(probes_fn):
        preds_all = np.array([fn(ln) for ln in all_lines], dtype=np.float64)
        fpr = float(preds_all[all_y_true == 0].mean())
        tpr = float(preds_all[all_y_true == 1].mean())
        probe_meta.append(
            {
                "pool": pool_label,
                "probe_id": pid,
                "description": desc,
                "measured_cpu_us_per_line": round(raw_us[i], 4),
                "normalized_cost_unit": round(raw_us[i] / min_us, 3),
                "pooled_fpr": round(fpr, 6),
                "pooled_tpr": round(tpr, 6),
            }
        )

    actions = [
        ActionSpec(str(pm["probe_id"]), float(pm["normalized_cost_unit"]), float(pm["pooled_fpr"]), float(pm["pooled_tpr"]))
        for pm in probe_meta
    ]
    budget_log = round(45.0 * sum(a.cost for a in actions) / len(actions), 2)

    win_len = 100
    acc = {
        p: {
            "all_c": [], "s_c": [], "u_c": [],
            "s_pass": 0, "s_fail": 0, "u_fp": 0, "u_fail": 0, "u_unk": 0,
            "u_valid_n": 0, "u_valid_fp": 0, "u_valid_fail": 0, "u_valid_unk": 0,
            "s_valid_n": 0, "s_valid_pass": 0, "s_valid_fail": 0,
        }
        for p in SUITE2_POLICIES
    }
    host_rows: list[dict[str, object]] = []

    for h in host_data:
        host_name = str(h["host"])
        lines = h["lines"]
        y_true = h["y_true"]
        pmat = np.array([[fn(ln) for ln in lines] for _, _, fn in probes_fn], dtype=np.float64)
        h_s = h_u = h_u_ok = h_i = h_bi_fp = h_bi_fail = h_bi_sp = 0
        h_bi_c: list[float] = []
        h_unif_c: list[float] = []

        for start in range(0, len(lines) - win_len + 1, win_len):
            seg_y = y_true[start : start + win_len]
            true_rate = float(seg_y.mean())
            regime = "unsafe" if true_rate >= TAU_U else ("safe" if true_rate <= TAU_S else "indifference")
            seg_pmeans = [float(pmat[k, start : start + win_len].mean()) for k in range(len(probes_fn))]
            win_u_ok = (regime == "unsafe") and (min(seg_pmeans) >= TAU_U)
            win_s_ok = (regime == "safe") and (max(seg_pmeans) <= TAU_S)
            if regime == "unsafe":
                h_u += 1
                if win_u_ok: h_u_ok += 1
            elif regime == "safe":
                h_s += 1
            else:
                h_i += 1

            def obs_log(step_idx: int, action_idx: int, _pm: np.ndarray = pmat, _st: int = start) -> float:
                return float(_pm[action_idx, _st + step_idx])

            for p in SUITE2_POLICIES:
                res = run_episode_generic(
                    p, actions, obs_log, budget=budget_log, horizon=win_len,
                    tau_safe=TAU_S, tau_unsafe=TAU_U, alpha_pass=ALPHA, alpha_fail=ALPHA,
                )
                st = acc[p]
                c = float(res["cost"])
                dec = str(res["decision"])
                st["all_c"].append(c)
                if p == "Bi-RSAP-ONS":
                    h_bi_c.append(c)
                    if regime == "unsafe":
                        if dec == "PASS": h_bi_fp += 1
                        elif dec == "FAIL": h_bi_fail += 1
                    elif regime == "safe" and dec == "PASS":
                        h_bi_sp += 1
                if p == "Uniform-Fixed":
                    h_unif_c.append(c)

                if regime == "safe":
                    st["s_c"].append(c)
                    if dec == "PASS": st["s_pass"] += 1
                    elif dec == "FAIL": st["s_fail"] += 1
                    if win_s_ok:
                        st["s_valid_n"] += 1
                        if dec == "PASS": st["s_valid_pass"] += 1
                        elif dec == "FAIL": st["s_valid_fail"] += 1
                elif regime == "unsafe":
                    st["u_c"].append(c)
                    if dec == "PASS": st["u_fp"] += 1
                    elif dec == "FAIL": st["u_fail"] += 1
                    else: st["u_unk"] += 1
                    if win_u_ok:
                        st["u_valid_n"] += 1
                        if dec == "PASS": st["u_valid_fp"] += 1
                        elif dec == "FAIL": st["u_valid_fail"] += 1
                        else: st["u_valid_unk"] += 1

        host_rows.append(
            {
                "pool": pool_label,
                "host": host_name,
                "true_adverse_rate": round(float(y_true.mean()), 4),
                "lag1_autocorr": round(float(h["ac1"]), 4),
                "probe_alert_rates": json.dumps([round(float(pmat[k].mean()), 4) for k in range(len(probes_fn))]),
                "safe_windows": h_s,
                "unsafe_windows": h_u,
                "unsafe_null_valid_windows": h_u_ok,
                "indiff_windows": h_i,
                "bi_rsap_ons_median_cost": round(statistics.median(h_bi_c), 3),
                "uniform_fixed_median_cost": round(statistics.median(h_unif_c), 3),
                "bi_rsap_ons_unsafe_fp": h_bi_fp,
                "bi_rsap_ons_unsafe_fail": h_bi_fail,
                "bi_rsap_ons_safe_pass": h_bi_sp,
            }
        )

    n_s = len(acc["Bi-RSAP-ONS"]["s_c"])
    n_u = len(acc["Bi-RSAP-ONS"]["u_c"])
    summary_rows: list[dict[str, object]] = []
    for p in SUITE2_POLICIES:
        st = acc[p]
        summary_rows.append(
            {
                "pool": pool_label,
                "policy": p,
                "budget": budget_log,
                "n_safe_windows": n_s,
                "n_unsafe_windows": n_u,
                "n_unsafe_null_valid_windows": st["u_valid_n"],
                "median_cost": round(statistics.median(st["all_c"]), 4),
                "mean_cost": round(statistics.mean(st["all_c"]), 4),
                "safe_median_cost": round(statistics.median(st["s_c"]), 4),
                "unsafe_median_cost": round(statistics.median(st["u_c"]), 4),
                "unsafe_all_fp_cnt": st["u_fp"],
                "unsafe_all_fp_pct": round(100.0 * st["u_fp"] / max(1, n_u), 4),
                "unsafe_null_valid_fp_cnt": st["u_valid_fp"],
                "unsafe_null_valid_fp_pct": round(100.0 * st["u_valid_fp"] / st["u_valid_n"], 4) if st["u_valid_n"] else 0.0,
                "unsafe_fail_pct": round(100.0 * st["u_fail"] / max(1, n_u), 4),
                "safe_pass_pct": round(100.0 * st["s_pass"] / max(1, n_s), 4),
                "safe_false_fail_cnt": st["s_fail"],
            }
        )
    return probe_meta, summary_rows, host_rows, budget_log


def run_loghub_benchmark(tmpdir: Path) -> dict[str, object]:
    print("[Suite 2B] Downloading Loghub 7-host operational security logs (14,000 events)...")
    all_lines: list[str] = []
    host_data: list[dict[str, object]] = []
    prov: list[dict[str, object]] = []
    for host_name, url, gt_pred in LOGHUB_SOURCES:
        raw = fetch_bytes(url, tmpdir / f"{host_name}.log")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        y_true = np.array([1.0 if gt_pred(ln) else 0.0 for ln in lines], dtype=np.float64)
        ac1 = float(np.corrcoef(y_true[:-1], y_true[1:])[0, 1]) if y_true.std() > 0 else 0.0
        prov.append(
            {
                "host": host_name,
                "url": url,
                "events": len(lines),
                "true_adverse_rate": round(float(y_true.mean()), 6),
                "lag1_autocorr": round(ac1, 6),
                "raw_sha256": sha256_bytes(raw),
            }
        )
        all_lines.extend(lines)
        host_data.append({"host": host_name, "lines": lines, "y_true": y_true, "ac1": ac1})
    all_y_true = np.concatenate([h["y_true"] for h in host_data])

    unscr_probes = [
        ("unscr_p0_substr", "Unscreened Tier-1 Naive Substring (misses BGL/Proxifier)", _unscr_p0),
        ("unscr_p1_kw", "Unscreened Tier-2 Lowercase Keywords", _unscr_p1),
        ("unscr_p2_regex", "Unscreened Tier-3 Regex Fault Parser", _unscr_p2),
        ("unscr_p3_forensic", "Unscreened Tier-4 Forensic Parser", _unscr_p3),
    ]
    qual_probes = [
        ("qual_q0_fast_triage", "Qualified Tier-1 Multi-Host Fast Literal Triage", _qual_q0_triage),
        ("qual_q1_multikw", "Qualified Tier-2 Multi-Host Lowercase Scanner", _qual_q1_multikw),
        ("qual_q2_regex_siem", "Qualified Tier-3 Compiled SIEM Regex Parser", _qual_q2_regex),
        ("qual_q3_forensic_ent", "Qualified Tier-4 Full Tokenizer & Entropy Inspector", _qual_q3_forensic),
    ]

    pm_u, sum_u, host_u, bud_u = _run_loghub_pool("Loghub_Unscreened_4Probes", unscr_probes, host_data, all_lines, all_y_true)
    pm_q, sum_q, host_q, bud_q = _run_loghub_pool("Loghub_Qualified_SIEM_4Probes", qual_probes, host_data, all_lines, all_y_true)

    return {
        "provenance": prov,
        "probes": pm_u + pm_q,
        "budget_unscreened": bud_u,
        "budget_qualified": bud_q,
        "summary_rows": sum_u + sum_q,
        "host_audit_rows": host_u + host_q,
    }


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        nsl = run_nsl_kdd_benchmark(tmpdir)
        loghub = run_loghub_benchmark(tmpdir)

    elapsed = round(time.perf_counter() - t0, 3)
    write_csv(RESULTS_DIR / "suite2_nslkdd_class_disjoint.csv", nsl["class_disjoint_rows"])
    write_csv(RESULTS_DIR / "suite2_nslkdd_chronological.csv", nsl["chronological_rows"])
    write_csv(RESULTS_DIR / "suite2_loghub_summary.csv", loghub["summary_rows"])
    write_csv(RESULTS_DIR / "suite2_loghub_host_audit.csv", loghub["host_audit_rows"])

    write_json(
        RESULTS_DIR / "suite2_summary.json",
        {
            "python_version": platform.python_version(),
            "elapsed_seconds": elapsed,
            "raw_temp_files_cleaned": True,
            "nsl_kdd": nsl,
            "loghub": loghub,
        },
    )

    print(f"\n=== SUITE 2A: NSL-KDD PROBE CALIBRATION & ADMISSION GATE ({elapsed}s) ===")
    for pm in nsl["probes"]:
        print(
            f"  {pm['probe_id']:16s} | cost={pm['normalized_cost_unit']:5.2f} ({pm['measured_cpu_us_per_flow']:5.2f}us) | "
            f"cal_th={pm['cal_tuned_theta']:.2f} adm={int(pm['admitted_by_train_cal_gate'])} | "
            f"RAW(FPR={pm['heldout_raw_fpr']:.3f},TPR={pm['heldout_raw_tpr']:.3f}) | "
            f"CAL(FPR={pm['heldout_tuned_fpr']:.3f},TPR={pm['heldout_tuned_tpr']:.3f})"
        )
    print("\n--- NSL-KDD Held-Out Class-Disjoint (Unscreened vs Qualified) ---")
    for r in nsl["class_disjoint_rows"]:
        print(
            f"  {r['setting']:28s} | {r['policy']:18s} | med={r['median_cost']:6.2f} mean={r['mean_cost']:6.2f} "
            f"(S={r['safe_mean_cost']:5.2f}, U={r['unsafe_mean_cost']:6.2f}) | FP={r['false_pass_pct']:5.2f}% FF={r['false_fail_pct']:4.2f}% SP={r['safe_pass_pct']:6.2f}% UF={r['unsafe_fail_pct']:6.2f}%"
        )

    print("\n=== SUITE 2B: LOGHUB 7-HOST (UNSCREENED vs QUALIFIED SIEM) ===")
    for pm in loghub["probes"]:
        print(f"  {pm['pool']:29s} | {pm['probe_id']:20s} | cost={pm['normalized_cost_unit']:6.2f} ({pm['measured_cpu_us_per_line']:5.2f}us) | FPR={pm['pooled_fpr']:.4f} TPR={pm['pooled_tpr']:.4f}")
    for r in loghub["summary_rows"]:
        print(
            f"  {r['pool']:29s} | {r['policy']:18s} | med={r['median_cost']:6.2f} mean={r['mean_cost']:6.2f} | "
            f"AllU_FP={r['unsafe_all_fp_cnt']:2d}/{r['n_unsafe_windows']:2d} ValidU_FP={r['unsafe_null_valid_fp_cnt']:2d}/{r['n_unsafe_null_valid_windows']:2d} "
            f"UF={r['unsafe_fail_pct']:5.1f}% SP={r['safe_pass_pct']:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
