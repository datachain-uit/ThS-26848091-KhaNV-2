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
├── notebooks/                                  # Executed genuinely via jupyter nbconvert (dirty: False)
│   ├── 00_hillstrom_eda_and_rct_ate.ipynb      # Hillstrom EDA, SMD balance, pool ground truth, B->Y check
│   ├── 00b_x5_eda_and_rct_ate.ipynb            # X5 RetailHero EDA, temporal audit, SMD balance, B->Y check
│   ├── 01_osrct_power_pilot.ipynb              # Hillstrom OSRCT power pilot (K=10, R=20, S0/S1/S2/S6, sensitivity, placebo)
│   ├── 01b_x5_osrct_power_pilot.ipynb          # X5 RetailHero OSRCT power pilot (K=10, R=20, S0/S2/S6, sensitivity, placebo)
│   └── 02_hillstrom_s0_to_s6_discovery_benchmark.ipynb  # S0-S6 benchmark (K=20, PC/GES/BOSS K0-K2, OAL, HTE-FS, Haggstrom)
├── results/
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
│   │   ├── tiered_discovery.py                 # TemporalTierSpec (K0-K2) and Expert DAG builder
│   │   └── causal_discovery.py                 # Tiered PC, GES, BOSS + Meek rules R1-R4 -> MPDAG/CPDAG
│   ├── adjustment/
│   │   ├── strategies.py                       # Exact O-set, Outcome-Adaptive Lasso (OAL), S0-S6 dispatcher
│   │   └── cpdag_and_baselines.py              # Generalized CPDAG O-set (`unidentifiable` status), HTE-FS, Haggstrom
│   ├── estimation/
│   │   └── estimators.py                       # Cross-fitted AIPW with per-fold standardization & clip_share tracking
│   ├── evaluation/
│   │   └── metrics.py                          # SMD, Morris (2019) split-level summary, Wilcoxon+Holm, AUUC/Qini, Placebo
│   └── utils/
│       └── reproducibility.py                  # Global seed, YAML loader, MD5 checksums
├── tests/
│   ├── test_osrct_sanity.py                    # O-set (120 DAGs + 150-DAG pcalg::optAdjSet), OAL (50 runs), Morris, AUUC
│   └── test_week7_discovery_and_baselines.py   # CPDAG amenability, PC/GES/BOSS K0-K2, HTE-FS & Haggstrom frequency tests
└── requirements.txt                            # UTF-8 pinned Python dependencies (includes nbconvert, ipykernel, pytest)
```

---

## 2. Raw Experiment Artifacts (`results/raw/`)

| File | Scope | Size (bytes) | MD5 Checksum |
|:---|:---|---:|---|
| `results/raw/osrct_pilot_hillstrom_8dda008.csv` | Hillstrom power pilot (`K=10, R=20`, 16,800 AIPW runs) | 4,576,910 | `c16c06ab1aa1e6c5daffc9e1404c9493` |
| `results/raw/osrct_pilot_x5_e850c0c.csv` | X5 RetailHero power pilot (`K=10, R=20`, 2,200 AIPW runs) | 608,144 | `e95ff58755f2be066f22243e1dcc0ad6` |
| `results/raw/osrct_hillstrom_benchmark_7a105f1.csv` | Hillstrom S0–S6 + discovery `K0–K2` (`K=20, R=10`, 7,200 runs) | 1,835,847 | `297628c9fa6bb73f2d5bf65f1755386f` |

---

## 3. Quickstart & Verification

```powershell
# 1. Run all unit tests (12/12 passing)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Re-execute any notebook cleanly via nbconvert
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/00_hillstrom_eda_and_rct_ate.ipynb
```
