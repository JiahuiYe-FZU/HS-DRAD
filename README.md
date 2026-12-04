# Risk-Aware Threshold Adaptation for Frozen Anomaly Detectors under Distribution Shift and Limited Feedback (HS-DRAD)

Code and reproducibility materials accompanying the HS-DRAD research manuscript.

## 1. Research Problem

Deployed anomaly detectors emit continuous anomaly scores calibrated at a source threshold $\tau_s = Q_{0.95}(s_{\mathrm{src}})$. Under operational distribution shift (illumination changes, sensor drift, cross-subject variation, or network traffic shift), $\tau_s$ frequently degrades while model retraining is infeasible and target labels are scarce ($B \le 20$ queries). Post-hoc threshold adaptation therefore requires solving two coupled problems:
1. **Boundary estimation:** locating a better threshold from limited target annotations; and
2. **Adaptation justification:** deciding whether posterior evidence justifies replacing $\tau_s$ without inducing negative transfer.

## 2. Method Overview (HS-DRAD)

**HS-DRAD** (*Hilbert-Space Spectral-Shrinkage Downside-Risk Adaptive Decision*, implemented in `CandidateNeonAdaptor`) operates on frozen scalar detector outputs without modifying detector weights:
- **Anchor-aligned rank grid (`hs_drad/common_math.py`):** Maps target scores via tie-aware midranks into $(0,1)$ and partitions $\mathcal{I}_L=\{s \le \tau_s\}$ and $\mathcal{I}_H=\{s > \tau_s\}$ into up to $M \le 24$ micro-bins preserving $\tau_s$ as an exact candidate split $j_0$.
- **Spectral Bayesian inference (`hs_drad/candidate_neon.py`):** Models target anomaly probabilities using an orthonormal Neumann cosine basis ($K=7$) with Matérn-$3/2$ spectral shrinkage ($\ell = 0.25$) across five Gaussian scale hypotheses ($\tau_m \in \{0.0, 0.6, 1.3, 2.5, 4.5\}$), including an intercept-only null and Dirichlet-regularized Bayesian bootstrap for small pools ($n_u \le 48$).
- **Decision-oriented active querying (M-DUQ):** Follows a deterministic balanced pilot schedule with Marginalized Decision-Boundary Uncertainty Querying near the estimated cost-optimal probability cutoff $\eta^*$.
- **Downside-risk threshold selection:** Evaluates candidate splits via paired net risk reductions relative to $\tau_s$, subtracting a first-order lower partial moment penalty ($\lambda_{\mathrm{down}} = 1.20$ offline; $1.25$ streaming) and a conditional $\chi^2$ operational-prevalence guard, retaining $\tau_s$ unless utility exceeds $u_{\min}$.
- **Zero-positive & streaming safeguards (`hs_drad/streaming_neon.py`):** Handles $k_+ = 0$ offline pools via Contamination-Certified Normal Quantile Transport (CCNQT), and supports strictly causal predict-before-observe streaming via a five-state hysteresis/dormant-reserve controller.

## 3. Repository Structure

```text
HS-DRAD/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── frozen_protocol_config.json        # Frozen splits, entities, and hyperparameters
│   └── dataset_catalog.json               # Official dataset URLs, DOIs, and license notes
├── hs_drad/
│   ├── __init__.py
│   ├── candidate_neon.py                  # Core HS-DRAD algorithm (CandidateNeonAdaptor)
│   ├── common_math.py                     # Rank grid, risk decomposition, LPM utility, CCNQT
│   ├── streaming_neon.py                  # Predict-before-observe streaming controller
│   └── ablations_neon.py                  # Single-factor mechanism and streaming ablations
├── baselines/
│   ├── __init__.py
│   ├── interface.py                       # BaseDecisionAdaptor & BudgetedLabelOracle contract
│   ├── streaming_monitor.py               # Unlabeled rank-KS drift monitor
│   ├── baselines.py                       # Frozen reference & SimpleBayes empirical Bayes binning
│   └── public_baselines.py                # IsotonicBayes, Sun (ICML 2024), Almeida (COPA 2025)
├── evaluation/
│   ├── __init__.py
│   ├── splits.py                          # Deterministic SeedSequence(2026) split generator
│   ├── metrics_integrity.py               # Hierarchical aggregation & exact CVaR_10
│   └── statistical_toolkit.py             # Paired t-test, Wilcoxon-Pratt, Holm-Bonferroni, BCa CI
├── data/
│   ├── DATASET_PROVENANCE_REGISTRY.csv    # 192-entity provenance and physical-source mapping
│   ├── manifest_v2.csv                    # Canonical evaluation entity order
│   ├── prepare_datasets.py                # Cache verification & official dataset catalog CLI
│   └── frozen_scores/                     # 192 pre-computed scalar-score .npz caches (10.46 MB)
├── experiments/
│   ├── run_benchmark.py                   # Offline, control, budget, cost, and streaming runner
│   ├── run_paired_downside_ablation.py    # Strict paired downside-risk ablation (lambda=1.20 vs 0)
│   ├── run_matched_prior_and_acquisition.py # Matched-prior spectral & acquisition comparisons
│   ├── run_synthetic_evaluation.py        # 8-regime controlled synthetic probability reconstruction
│   ├── run_complexity_benchmark.py        # Offline and scaling runtime breakdown
│   └── run_statistical_analysis.py        # Confirmatory 17-source & sensitivity statistical tests
├── results/
│   ├── raw/                               # Master run-level CSVs (13,824 main/control + streaming)
│   └── aggregated/                        # Source-level, dataset-level, ablation, and plot CSVs
├── visualization/
│   ├── pub_style.py                       # Publication figure styling
│   ├── plot_fig2_cross_domain.py          # Fig. 2: 17-source heatmap & paired forest plot
│   ├── plot_fig3_budget_sensitivity.py    # Fig. 3: Budget scaling (B in {4, 8, 12, 16, 20})
│   ├── plot_fig4_spectral_shrinkage.py    # Fig. 4: Matched-prior spectral shrinkage
│   ├── plot_fig5_synthetic_reconstruction.py # Fig. 5: 8-regime synthetic reconstruction
│   ├── plot_fig6_downside_risk.py         # Fig. 6: Paired downside-risk ablation
│   ├── plot_fig7_cost_sensitivity.py      # Fig. 7 / Online Resource Fig. S1: Cost sensitivity
│   └── build_all_figures.py               # Reproduces Figures 2-7 from results/
└── figures/                               # Publication-ready vector PDF figures (Fig. 1-7)
```

## 4. Installation and Environment Requirements

- **Operating System:** Linux / Windows / macOS (x86_64)
- **Python:** `>= 3.10` (verified on Python `3.13.6`)
- **Hardware:** Standard CPU; single-threaded execution (`OMP_NUM_THREADS=1`)

```bash
git clone https://github.com/JiahuiYe-FZU/HS-DRAD.git
cd HS-DRAD
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 5. Dataset Preparation and Frozen Score Caches

The evaluation covers **9 public benchmarks**, **19 physical acquisition sources** (17 operational-shift sources + 2 control sources), **65 clusters**, **192 evaluation entities**, and **6 frozen anomaly scorers** (`dinov2_vits14`, `wide_resnet50_2`, `efficientad`, `iforest`, `mahalanobis_pca`, `ecod`), calibrated on normal source data with $\tau_s = Q_{0.95}(s_{\mathrm{src}})$.

To respect upstream data licenses (e.g., MVTec AD 2 CC BY-NC-SA 4.0) and keep the repository lightweight, raw images and raw sensor payloads are **not** redistributed. Instead:
1. `data/frozen_scores/` provides the 192 pre-computed scalar anomaly-score `.npz` files (`10.46 MB` total), each containing only anonymous 1D arrays (`s_src`, `s_stream`, `y_stream`, `run_ids`, `s_good`, `s_bad`).
2. `configs/dataset_catalog.json` and `data/prepare_datasets.py --list-sources` document the official upstream repositories, citations, DOIs, and license terms for all nine datasets (including the five constituent series of `mTSBench`: `CalIt2`, `Room Occupancy`, `Genesis`, `GECCO`, and `Metro`).

Verify cache integrity and `SeedSequence(2026)` split-manifest parity:

```bash
python data/prepare_datasets.py --list-sources
python data/prepare_datasets.py --verify-cache
```

## 6. Quick Start

Run a fast end-to-end verification on `AeBAD_S` (24 entities x 12 seeds = 288 runs) and reproduce the confirmatory statistical summary:

```bash
python experiments/run_benchmark.py --method hs_drad --mode single_dataset --dataset AeBAD_S --budget 16 --cost_ratio 1.0 --output_dir outputs/quickstart
python experiments/run_statistical_analysis.py
```

## 7. Full Experimental Reproduction

All benchmark protocols use `SeedSequence(2026)` deterministic splits (12 runs/entity offline; 3 runs/entity streaming with `batch_size=16`, capped at 15,000 steps).

### 7.1 Main Offline Evaluation and Controls ($B=16, c=1.0$)

```bash
python experiments/run_benchmark.py --method hs_drad --mode full_static --budget 16 --cost_ratio 1.0 --output_dir outputs/main_b16
python experiments/run_benchmark.py --method hs_drad --mode controls --budget 16 --cost_ratio 1.0 --output_dir outputs/controls_b16
```

### 7.2 Label-Budget and Asymmetric Cost-Ratio Sweeps

```bash
python experiments/run_benchmark.py --method hs_drad --mode budget_sweep --cost_ratio 1.0 --output_dir outputs/budget_sweep
python experiments/run_benchmark.py --method hs_drad --mode cost_sweep --budget 16 --output_dir outputs/cost_sweep
```

### 7.3 Streaming Evaluation (Native Continuous & Constructed Temporal)

```bash
python experiments/run_benchmark.py --method hs_drad --mode real_stream --budget 16 --cost_ratio 1.0 --output_dir outputs/stream_native
python experiments/run_benchmark.py --method hs_drad --mode constructed_stream --budget 16 --cost_ratio 1.0 --output_dir outputs/stream_constructed
```

### 7.4 Single-Factor & Streaming Ablations

Available `--method` keys for ablations: `abl_no_orient`, `abl_legendre_basis`, `abl_no_null_scale`, `abl_no_bootstrap`, `abl_risk_neutral`, `abl_stratified_query`, `abl_smw_voi_query`, `abl_no_ccnqt`, `abl_no_op_guard`, `abl_stream_oriented`, `abl_stream_no_null_gate`, `abl_stream_no_op_guard`.

```bash
python experiments/run_benchmark.py --method abl_no_ccnqt --mode full_static --budget 16 --output_dir outputs/ablations
python experiments/run_benchmark.py --method abl_stream_no_null_gate --mode real_stream --budget 16 --output_dir outputs/stream_ablations
```

### 7.5 Paired Downside-Risk, Matched-Prior, Acquisition, Synthetic, and Complexity Experiments

```bash
# Strictly paired downside-risk ablation (lambda_down=1.20 vs 0.0)
python experiments/run_paired_downside_ablation.py --budgets 4 8 16 --output_dir outputs/paired_downside

# Matched-prior spectral shrinkage & acquisition-policy comparison
python experiments/run_matched_prior_and_acquisition.py --task both --budget 16 --output_dir outputs/mechanisms

# 8-regime controlled synthetic probability reconstruction
python experiments/run_synthetic_evaluation.py --n_seeds 20 --budget 16 --output_dir outputs/synthetic

# Single-threaded runtime breakdown and scaling benchmark
python experiments/run_complexity_benchmark.py --output_dir outputs/complexity
```

## 8. Baselines

All baseline adaptors implement `BaseDecisionAdaptor` in `baselines/interface.py` and interact with target labels solely through `BudgetedLabelOracle`:
- `frozen`: Unadapted source threshold $\tau_s$ (`baselines/baselines.py`)
- `simple_bayes`: Empirical Bayes binning with safety gate (`baselines/baselines.py`)
- `isotonic`: PAVA isotonic calibration with Laplace smoothing (`baselines/public_baselines.py`)
- `almeida`: Importance-weighted Learn-then-Test threshold search adapted from Almeida et al., COPA 2025 (`baselines/public_baselines.py`)
- `sun`: Confidence-sequence thresholding adapted from Sun et al., ICML 2024 (`baselines/public_baselines.py`)

```bash
for m in frozen simple_bayes isotonic almeida sun; do
  python experiments/run_benchmark.py --method $m --mode full_static --budget 16 --output_dir outputs/baselines
done
```

## 9. Statistical Analysis and Figure Reproduction

Verify all 17-source macro averages, Holm-Bonferroni adjusted paired $t$-tests, Wilcoxon-Pratt tests, BCa 95% intervals, 13-source non-PAMAP2 sensitivity, and paired downside-risk statistics:

```bash
python experiments/run_statistical_analysis.py --output_dir outputs/stats
```

Re-render vector PDF, SVG, and 600 DPI PNG figures (Figures 2–7; Figure 1 is a schematic provided directly in `figures/Fig1_HS_DRAD_Framework.pdf`):

```bash
python visualization/build_all_figures.py --output_dir outputs/reproduced_figures
```

## 10. Expected Outputs and Computational Requirements

Key benchmark results verified in `results/aggregated/` and `experiments/run_statistical_analysis.py`:
- **17-source macro $\Delta\mathrm{BA}$ at $B=16, c=1.0$:** `+5.3056 pp` (`+5.31 pp`), outperforming 3 of 4 adaptive baselines after Holm correction (`p_Holm = 0.0360` against Almeida-inspired, Isotonic, and SimpleBayes; `p_Holm = 0.0515` against Sun-adapted).
- **13-source non-PAMAP2 sensitivity:** `+5.0051 pp` (`p_Holm = 0.1445`).
- **Paired downside-risk ablation ($B=16$):** source-macro harm decreases from `15.16%` to `12.44%` (`p_Holm = 0.0411`) with a non-significant `-0.052 pp` difference in mean $\Delta\mathrm{BA}$.
- **Runtime:** Single-threaded Python/NumPy execution averages `~4.47 ms` per entity offline and `0.18–0.24 ms` per batch amortized in streaming. Running the full 156-entity offline suite for one method typically completes within a few minutes on a modern desktop CPU.

## 11. Dataset and Third-Party Acknowledgments

All nine benchmarks (`AeBAD-S`, `CICIoMT2024`, `MVTec AD 2`, `PAMAP2`, `causRCA`, `mTSBench` and its five constituent series, `SKAB`, `MPDD`, and `VisA`) and pretrained backbone architectures (`DINOv2`, `WideResNet-50-2`, `EfficientAD`, `Isolation Forest`, `ECOD`) are the intellectual property of their respective authors and institutions. Baseline algorithms (`SunICML24CSBaseline`, `AlmeidaCOPA25LTTBaseline`) are clean-room reimplementations based on the published papers.

## 12. License and Usage Conditions

- **Original code (`hs_drad/`, `evaluation/`, `experiments/`, `visualization/`):** Currently provided solely for academic peer review and experimental reproducibility verification. No permissive open-source license (such as MIT or Apache-2.0) has been assigned yet; final licensing terms are pending author confirmation upon publication.
- **Pre-computed score caches and upstream datasets:** Governed by the respective upstream dataset licenses and citation requirements listed in `configs/dataset_catalog.json`.
