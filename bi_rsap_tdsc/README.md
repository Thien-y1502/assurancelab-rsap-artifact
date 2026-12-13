# Bi-RSAP-ONS (IEEE TDSC Artifact Package)

This directory contains the self-contained, fail-closed reproducibility artifact for **Bi-RSAP-ONS: Bidirectional Risk-Sensitive Evidence Acquisition with Anytime-Valid Assurance Decisions**.

## Directory Contents

- `code/bi_rsap_core.py` — Anytime dual e-process certificate, Exact-Curvature Normalized ONS betting (`V_t` accumulator), all 12 distinct acquisition policies, and the exhaustive $2^{10}=1{,}024$ binary-sequence proof and regret verifier.
- `code/chernoff_bounds.py` — Exact Bernoulli KL divergences, capped Kelly maximizers, non-asymptotic data-processing lower bounds, asymptotic Chernoff–KL lower bounds, and capped-ONS / fixed-stake floors.
- `code/run_suite1_controlled.py` — Legacy 5-seed bit-for-bit parity check, formal proof audit, 10-seed 12-policy benchmark (240,000 episodes), paired statistical tests, 9-cell budget-by-shift grid, and representative trajectory export.
- `code/run_suite2_real_telemetry.py` — Held-out NSL-KDD (unscreened vs. train-calibrated Probe Admission Gate; class-disjoint and 100-flow chronological windows) and Loghub 7-host operational security log evaluation (14,000 events).
- `code/run_suite3_stress.py` — Probe-library scaling ($K\in\{5,10,20\}$ with deceptive cheap probes), lag-1 Markovian autocorrelation phase transitions & MarkovGuard, and $\varepsilon$-contamination shifted-null guardrails.
- `code/build_manifest.py` — Fail-closed NaN/schema auditor and SHA-256 manifest builder.
- `results/` — Complete verified CSV/JSON tables and `results/SHA256SUMS.txt`.
- `figures_studio/generate_all_figures.py` — Data-driven vector figure generator reading strictly from `results/` with zero hardcoded metrics.
- `figures_studio/fig1.pdf` .. `fig7.pdf` — All 7 publication-ready 100% vector figures (byte-for-byte SHA-256 identical to the Overleaf submission package).
- `SHA256SUMS.txt` — Unified SHA-256 integrity manifest covering `code/`, `results/`, and `figures_studio/`.
