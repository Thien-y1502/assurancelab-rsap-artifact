# Bi-RSAP-ONS: Bidirectional Risk-Sensitive Evidence Acquisition with Anytime-Valid Assurance Decisions

**Reproducibility Code, Verified Experimental Outputs, and 100% Vector Figures (`bi_rsap_tdsc/`)**

Companion research artifact for:

> **Bidirectional Risk-Sensitive Evidence Acquisition with Anytime-Valid Assurance Decisions: Exact-Curvature Betting, Cost Lower Bounds, and Security Telemetry Validation**  
> Nguyen Minh Tuan, Bui Phi Hung, Nguyen Quang Sang, Nguyen Van Mui, and Phayung Meesad  
> *Target Venue: IEEE Transactions on Dependable and Secure Computing (IEEE TDSC)*

---

## Repository Organization

- **`bi_rsap_tdsc/`** — Complete upgraded **Bi-RSAP-ONS** research artifact:
  - `bi_rsap_tdsc/code/` — Core dual e-process certificate, exact-curvature normalized Online Newton Step (ONS) betting engine, Chernoff–KL lower-bound solver, exhaustive $2^{10}$ formal proof & regret verifier, controlled 10-seed 12-policy benchmark, NSL-KDD and Loghub real-telemetry evaluation pipelines, and scaling/Markov/contamination stress suites.
  - `bi_rsap_tdsc/results/` — All 16 verified CSV/JSON experimental output tables and `SHA256SUMS.txt`.
  - `bi_rsap_tdsc/figures_studio/` — Fail-closed Matplotlib vector figure generator (`generate_all_figures.py`) and all 7 publication-grade vector PDF figures (`fig1.pdf`–`fig7.pdf`), byte-for-byte SHA-256 matched to the manuscript submission package.
  - `bi_rsap_tdsc/SHA256SUMS.txt` — Complete SHA-256 integrity manifest covering code, results, and vector figures.
- **`RSAP/`**, **`experiments/`**, **`figures_studio/`**, **`src/assurance_lab/`** — Preserved legacy baseline (`v1.0.0`) reproducibility package for backward compatibility and bit-for-bit parity verification.

---

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

To run a 1-command offline CPU verification exercising the live `Bi-RSAP-ONS` dual e-process engine (`bi_rsap_tdsc/code/bi_rsap_core.py`), auditing all archived Suite 1 and Suite 2 (NSL-KDD / Loghub) results, and saving martingale wealth & allocation plots (zero PyTorch, zero internet download required):

```bash
pip install -r requirements_cpu.txt
py -3.12 run_sklearn_repro.py
```

Verified metrics and summary plots are saved into `outputs_cpu/` in under 5 seconds.

## Quick Reproduction (`bi_rsap_tdsc/`)

```bash
pip install numpy scipy pandas scikit-learn matplotlib pymupdf

# 1. Formal 2^10 arithmetic, supermartingale & ONS regret audit + 10-seed 12-policy benchmark
python bi_rsap_tdsc/code/run_suite1_controlled.py

# 2. Real security telemetry validation (NSL-KDD 22,544 held-out flows & Loghub 7-host 14,000 events)
python bi_rsap_tdsc/code/run_suite2_real_telemetry.py

# 3. Scalability (K=5,10,20), Markovian autocorrelation, and shifted-null contamination stress
python bi_rsap_tdsc/code/run_suite3_stress.py

# 4. Regenerate all 7 vector PDF figures directly from verified results/
python bi_rsap_tdsc/figures_studio/generate_all_figures.py

# 5. Verify cryptographic SHA-256 checksums
cd bi_rsap_tdsc && sha256sum -c SHA256SUMS.txt
```

---

## Key Verified Results Summary

| Evaluation Study | Headline Metric | Bi-RSAP-ONS | Legacy RSAP | Uniform-Fixed | Safety / Boundary Audit |
|---|---|---:|---:|---:|---|
| Controlled 10-Seed (20,000 ep./policy) | Mean / Med. Cost | **12.43 / 9.5** | 31.10 / 27.0 | 39.08 / 37.0 | FP 0.27%, UNK 0.07% vs 3.66%, $1.65\times$ Chernoff LB (7.53), $p=0.00195$ |
| NSL-KDD Qualified 4-Probe (22,544 flows) | Mean Cost (CPU-norm) | **9.55** | 41.29 | 52.82 | FP 0.08% (after Admission Gate; unscreened trap 12.03%) |
| NSL-KDD Chrono 100-Flow ($\tau_U=0.38$) | Mean Cost (CPU-norm) | **26.01** | 119.67 | 82.81 | 0/103 (0.00%) valid-window FP, 100.0% FAIL completion |
| Loghub 7-Host Qualified SIEM (14,000 logs) | Mean Cost (CPU-norm) | **15.86** | 362.73 | 571.09 | 1/26 (3.85%) FP (sole FP on bursty Linux $\rho_1=+0.633$) |
| Deceptive Scaling ($K=20$, $20\times$ cost) | Mean Cost | **24.04** | 29.78 | 77.06 | FP 1.65%, FF 1.45% (+5.5% cost from $K=5$ to $K=20$) |
| Contamination Sweep ($\delta\in[-0.15,+0.20]$) | Guard ($\varepsilon=0.10$) Max Error | **$\le 0.90\%$** | 5.45% (Nom.) | 2.05% (Nom.) | Restores strict $<\alpha=5\%$ validity across all 12 shifts |

## License

Released under the [MIT License](LICENSE).
