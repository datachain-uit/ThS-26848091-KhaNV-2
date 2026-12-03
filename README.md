# ThS-26848091-KhaNV-2: Causal Machine Learning in Retail Marketing

**Author:** Nguyễn Viết Kha (`26848091`)  
**Institution:** University of Information Technology - VNU-HCM (UIT)  
**Research Topic:** *Chọn tập biến điều chỉnh dựa trên đồ thị nhân quả có ràng buộc thời gian để ước lượng tác động can thiệp marketing: đánh giá bằng dữ liệu thí nghiệm ngẫu nhiên trong bán lẻ*

---

## 1. Repository Structure (Code, Configs, Tests, Notebooks & Results)

```text
ThS-26848091-KhaNV-2/
├── configs/
│   └── experiment_config.yaml                  # Central YAML config (K=20, R=50, beta in {0.5, 1.0, 2.0}, normalized weights)
├── data/                                       # Local raw/processed dataset cache (gitignored)
├── notebooks/                                  # All 7 notebooks executed genuinely via jupyter nbconvert (dirty: False)
│   ├── 00_hillstrom_eda_and_rct_ate.ipynb      # Hillstrom EDA, SMD balance, pool ground truth, B->Y check
│   ├── 00b_x5_eda_and_rct_ate.ipynb            # X5 RetailHero EDA, temporal audit, SMD balance, B->Y check
│   ├── 01_osrct_power_pilot.ipynb              # Hillstrom OSRCT power pilot (K=10, R=20, S0/S1/S2/S6, sensitivity, placebo)
│   ├── 01b_x5_osrct_power_pilot.ipynb          # X5 RetailHero OSRCT power pilot (K=10, R=20, S0/S2/S6, sensitivity, placebo)
│   ├── 02_hillstrom_s0_to_s6_discovery_benchmark.ipynb  # Hillstrom S0-S6 benchmark (K=20, PC/GES/BOSS K0-K2, OAL, HTE-FS, Haggstrom)
│   ├── 02b_x5_s0_to_s6_discovery_benchmark.ipynb        # X5 S0-S6 benchmark (K=20, PC/GES/BOSS K0-K2, LinearDML, semi-synthetic H1)
│   └── 03_cate_uplift_holdout_benchmark.ipynb  # Multi-split CATE Holdout (H3: DR/X/CausalForestDML), H4 Friedman-Nemenyi & Figures
├── results/
│   ├── figures/                                # 4 publication-ready figures (300 DPI PNG + vector PDF)
│   ├── raw/                                    # Per-iteration raw estimates (tracked CSVs with commit & config_md5)
│   └── tables/                                 # Summary tables generated strictly from results/raw/
├── scripts/
│   ├── run_notebook_00.py                      # Batch CLI helper (writes to results/tables/ only)
│   └── verify_oset_pcalg.py                    # Cross-verifies O-set vs R pcalg::optAdjSet on 150 random DAGs
├── src/
│   ├── data/
│   │   ├── datasets.py                         # 3-tier partitioning, chunked X5 RFM aggregator, one-time log1p
│   │   └── osrct.py                            # Pool-anchored OSRCT sampler with unit-norm weights & 50/50 balancer
│   ├── discovery/
│   │   ├── tiered_discovery.py                 # TemporalTierSpec (K0-K2) and Hillstrom/X5 Expert DAG builders
│   │   └── causal_discovery.py                 # Tiered PC, GES, BOSS (memoized) + Meek rules R1-R4 -> MPDAG/CPDAG
│   ├── adjustment/
│   │   ├── strategies.py                       # Exact O-set, Outcome-Adaptive Lasso (OAL), S0-S6 dispatcher
│   │   └── cpdag_and_baselines.py              # Generalized CPDAG O-set (`unidentifiable` status), HTE-FS, Haggstrom
│   ├── estimation/
│   │   └── estimators.py                       # Cross-fitted AIPW, LinearDML & two-stage DRLearner / XLearner / CausalForestDML
│   ├── evaluation/
│   │   ├── metrics.py                          # SMD, Morris (2019), Wilcoxon+Holm, AUUC/Qini, Placebo, Friedman-Nemenyi
│   │   └── plotting.py                         # Publication-ready figures (PNG 300 DPI + PDF)
│   └── utils/
│       └── reproducibility.py                  # Global seed, YAML loader, MD5 checksums
├── tests/
│   ├── test_osrct_sanity.py                    # O-set (120 DAGs + 150-DAG pcalg::optAdjSet), OAL (50 runs), Morris, AUUC
│   ├── test_week7_discovery_and_baselines.py   # CPDAG amenability, PC/GES/BOSS K0-K2, HTE-FS & Haggstrom frequency tests
│   └── test_cate_and_dml.py                    # LinearDML, X5 tiers, Time-Zero CATE learners (H3), Friedman-Nemenyi (H4)
└── requirements.txt                            # UTF-8 pinned Python dependencies (includes nbconvert, ipykernel, pytest)
```

---

## 2. Raw Experiment Artifacts (`results/raw/`)

| File | Scope | Size (bytes) | MD5 Checksum |
|:---|:---|---:|---|
| `results/raw/osrct_pilot_hillstrom_8dda008.csv` | Hillstrom power pilot (`K=10, R=20`, 16,800 AIPW runs) | 4,576,910 | `c16c06ab1aa1e6c5daffc9e1404c9493` |
| `results/raw/osrct_pilot_x5_e850c0c.csv` | X5 RetailHero power pilot (`K=10, R=20`, 2,200 AIPW runs) | 608,144 | `e95ff58755f2be066f22243e1dcc0ad6` |
| `results/raw/osrct_hillstrom_benchmark_7a105f1.csv` | Hillstrom S0–S6 + discovery `K0–K2` (`K=20, R=10`, 7,200 runs) | 1,835,847 | `297628c9fa6bb73f2d5bf65f1755386f` |
| `results/raw/osrct_x5_benchmark_7b3d468.csv` | X5 S0–S6 + LinearDML + semi-synthetic H1 (`K=20, R=2`, 1,760 runs) | 558,524 | `7956c4b3fbc3c337cf2529445c97a6a3` |
| `results/raw/osrct_cate_holdout_eada2a7.csv` | Multi-split CATE Holdout H3 (`K=20`, 4 testbeds, DR/X/CausalForestDML) | 935,572 | `110b26802518c1d51cda3716e4a16b91` |

---

## 3. Publication Figures (`results/figures/`)

- `fig1_ate_bias_rmse_hillstrom_x5.png` / `.pdf`: Signed Bias ($\pm 1.96\text{ MCSE}$) and RMSE across $\beta \in \{0.5, 1.0, 2.0\}$ on Hillstrom & X5.
- `fig2_knowledge_tiers_k0_k1_k2.png` / `.pdf`: Identifiability & post-treatment bias across background knowledge levels `K0 -> K1 -> K2` (Hillstrom & X5 semi-synthetic mediator).
- `fig3_cate_holdout_qini_auuc.png` / `.pdf`: Holdout Qini ($\pm \text{SE}$ over `K=20` splits) across the 4 high-signal H3 configurations.
- `fig4_h4_critical_difference_ranks.png` / `.pdf`: Hypothesis H4 multi-domain Friedman–Nemenyi mean ranks (`CD(0.05) = 1.24`).

---

## 4. Quickstart & Verification

```powershell
# 1. Run all unit tests (18/18 passing, including 150-DAG R pcalg::optAdjSet verification)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Re-execute any notebook cleanly via nbconvert
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_cate_uplift_holdout_benchmark.ipynb
```
