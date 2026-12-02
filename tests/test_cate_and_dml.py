"""Unit tests for Week 8+ extensions:
- Cross-fitted LinearDML ATE estimator vs AIPW
- Time-Zero two-stage CATE estimators (DRLearner, XLearner, CausalForestDML) & H3 Qini/AUUC signal
- X5 TemporalTierSpec (K0-K2), Expert DAG, and Hillstrom outcome='visit' guard
- Friedman-Nemenyi ranking for H4
"""

import numpy as np
import pandas as pd

from src.data.datasets import prepare_hillstrom_three_tier
from src.data.osrct import split_rct_and_compute_ground_truth
from src.discovery.causal_discovery import build_x5_tier_spec, run_tiered_pc
from src.discovery.tiered_discovery import build_x5_expert_dag
from src.adjustment.cpdag_and_baselines import cpdag_optimal_adjustment_set
from src.adjustment.strategies import optimal_adjustment_set
from src.estimation.estimators import (
    estimate_ate_aipw,
    estimate_ate_linear_dml,
    predict_cate,
)
from src.evaluation.metrics import (
    compare_cate_strategies_split_level,
    compute_auuc,
    compute_friedman_nemenyi_ranks,
    compute_qini,
    summarize_cate_splits,
)


def test_linear_dml_matches_aipw_and_exposes_mediator_bias():
    rng = np.random.default_rng(42)
    n = 4000
    C = rng.normal(0, 1, size=n)
    P = rng.normal(0, 1, size=n)
    p_t = 1.0 / (1.0 + np.exp(-(0.8 * C)))
    T = rng.binomial(1, p_t, size=n)
    M = 1.2 * T + 0.5 * C + rng.normal(0, 0.5, size=n)
    Y = 0.5 * T + 1.0 * M + 0.8 * C + 0.7 * P + rng.normal(0, 0.4, size=n)
    # True total ATE = 0.5 + 1.0 * 1.2 = 1.7
    df = pd.DataFrame({"C": C, "P": P, "M": M, "T": T, "Y": Y})

    aipw_valid = estimate_ate_aipw(df, "T", "Y", ["C", "P"], seed=42)
    dml_valid = estimate_ate_linear_dml(df, "T", "Y", ["C", "P"], seed=42)
    dml_leak = estimate_ate_linear_dml(df, "T", "Y", ["C", "P", "M"], seed=42)

    assert abs(dml_valid.ate - 1.7) < 0.08
    assert abs(dml_valid.ate - aipw_valid.ate) < 0.05
    # Conditioning on post-treatment mediator M removes indirect effect 1.2 -> leaves ~0.5
    assert abs(dml_leak.ate - 0.5) < 0.12
    assert abs(dml_leak.ate - 1.7) > abs(dml_valid.ate - 1.7) + 0.8


def test_hillstrom_visit_outcome_clears_post_treatment():
    df_raw = pd.DataFrame(
        {
            "recency": [2, 5, 1, 8],
            "history": [100.0, 250.0, 50.0, 300.0],
            "mens": [1, 0, 1, 0],
            "womens": [0, 1, 0, 1],
            "zip_code": ["Urban", "Surburban", "Rural", "Urban"],
            "newbie": [0, 1, 0, 1],
            "channel": ["Web", "Phone", "Web", "Multichannel"],
            "segment": ["Mens E-Mail", "No E-Mail", "Mens E-Mail", "No E-Mail"],
            "visit": [1, 0, 1, 0],
            "conversion": [0, 0, 1, 0],
        }
    )
    ds_visit = prepare_hillstrom_three_tier(df_raw, "Mens E-Mail", "No E-Mail", outcome_col="visit")
    assert ds_visit.tier_post_treatment == []
    ds_conv = prepare_hillstrom_three_tier(df_raw, "Mens E-Mail", "No E-Mail", outcome_col="conversion")
    assert ds_conv.tier_post_treatment == ["visit"]


def test_x5_tier_spec_and_expert_dag():
    pre = ["age", "gender_M", "recency_days", "tx_frequency", "log_monetary_total"]
    dag = build_x5_expert_dag(pre, treatment_col="treatment_flg", outcome_col="target")
    assert set(optimal_adjustment_set(dag, "treatment_flg", "target")) == set(pre)

    spec_k0 = build_x5_tier_spec(pre, mediator_col="m_post", knowledge_level="K0")
    spec_k1 = build_x5_tier_spec(pre, mediator_col="m_post", knowledge_level="K1")
    spec_k2 = build_x5_tier_spec(pre, mediator_col="m_post", knowledge_level="K2")
    assert len(spec_k0.get_forbidden_by_tiers()) == 0
    assert ("m_post", "treatment_flg") not in spec_k1.get_forbidden_by_tiers()
    assert ("m_post", "treatment_flg") in spec_k2.get_forbidden_by_tiers()

    rng = np.random.default_rng(7)
    n = 1500
    age = rng.normal(0, 1, size=n)
    rfm = rng.normal(0, 1, size=n)
    t = 0.7 * age + 0.9 * rfm + rng.normal(0, 0.7, size=n)
    m_post = 1.0 * t + 0.5 * rfm + rng.normal(0, 0.5, size=n)
    y = 0.5 * t + 0.9 * m_post + 0.7 * age + 0.8 * rfm + rng.normal(0, 0.5, size=n)
    df = pd.DataFrame({"age": age, "recency_days": rfm, "treatment_flg": t, "m_post": m_post, "target": y})
    forb_k2 = build_x5_tier_spec(["age", "recency_days"], mediator_col="m_post", knowledge_level="K2").get_forbidden_by_tiers()
    cpdag = run_tiered_pc(df, ["age", "recency_days", "treatment_flg", "m_post", "target"], forbidden_edges=forb_k2, alpha=0.01)
    adj = cpdag_optimal_adjustment_set(cpdag, "treatment_flg", "target")
    assert adj.identifiable and "m_post" not in adj.adjustment_set


def test_cate_learners_degrade_under_mediator_contamination():
    """Verify DR/X/CausalForest learners suffer Qini/AUUC loss under S1 mediator leakage vs S3/S6."""
    rng = np.random.default_rng(123)
    n = 8000
    Z1 = rng.normal(0, 1, size=n)  # Pre-treatment effect modifier (responsive via mediator visit)
    Z2 = rng.normal(0, 1, size=n)
    T = rng.binomial(1, 0.5, size=n)

    p_m = 1.0 / (1.0 + np.exp(-(-1.4 + 2.6 * T * (Z1 > 0) + 0.3 * Z2)))
    M = rng.binomial(1, p_m, size=n).astype(float)
    p_y = np.clip(
        0.10 + 0.45 * M - 0.08 * T * (Z1 > 0) + 0.06 * T * (Z1 <= 0) + 0.04 * Z2,
        0.01,
        0.99,
    )
    Y = rng.binomial(1, p_y, size=n)

    df = pd.DataFrame({"Z1": Z1, "Z2": Z2, "treatment": T, "visit": M, "conversion": Y})
    rows = []
    for k in range(10):
        sp = split_rct_and_compute_ground_truth(df, "treatment", "conversion", holdout_ratio=0.30, seed=100 + k)
        obs = sp.rct_pool_df
        hold = sp.rct_holdout_df
        for est_name in ["DRLearner", "XLearner", "CausalForestDML"]:
            pred_s3 = predict_cate(
                est_name, obs, hold, "treatment", "conversion",
                adjustment_cols=["Z1", "Z2"], pre_treatment_cols=["Z1", "Z2"], seed=42 + k
            )
            pred_s1 = predict_cate(
                est_name, obs, hold, "treatment", "conversion",
                adjustment_cols=["Z1", "Z2", "visit"], pre_treatment_cols=["Z1", "Z2"], seed=42 + k
            )
            for strat, pred in [("S3", pred_s3), ("S1", pred_s1)]:
                rows.append(
                    {
                        "dataset": "Synth",
                        "outcome": "conversion",
                        "estimator": est_name,
                        "beta": 1.0,
                        "split": k,
                        "rep": 0,
                        "strategy": strat,
                        "auuc": compute_auuc(hold["conversion"].to_numpy(), hold["treatment"].to_numpy(), pred),
                        "qini": compute_qini(hold["conversion"].to_numpy(), hold["treatment"].to_numpy(), pred),
                    }
                )
    raw_cate = pd.DataFrame(rows)
    summary = summarize_cate_splits(raw_cate)
    assert len(summary) == 6
    for est_name in ["DRLearner", "XLearner", "CausalForestDML"]:
        sub = raw_cate[raw_cate["estimator"] == est_name]
        diff_q, p_q = compare_cate_strategies_split_level(sub, "S3", "S1", metric="qini")
        assert diff_q > 0.0, f"{est_name}: expected S3 Qini > S1 Qini, got diff={diff_q:.4f}"
        assert p_q < 0.05, f"{est_name}: expected p < 0.05, got p={p_q:.4f}"


def test_friedman_nemenyi_ranks():
    rows = []
    for block in range(10):
        vals = {"S0": 0.50, "S1": 0.60, "S2": 0.20, "S4": 0.15, "S5": 0.25}
        for s, v in vals.items():
            rows.append({"block": f"b{block}", "strategy": s, "rmse": v + 0.001 * block})
    ranks_df, info = compute_friedman_nemenyi_ranks(
        pd.DataFrame(rows), block_col="block", strategy_col="strategy", value_col="rmse", higher_is_better=False
    )
    assert ranks_df.iloc[0]["strategy"] == "S4"
    assert np.isclose(ranks_df.iloc[0]["mean_rank"], 1.0)
    assert info["cd_alpha_05"] > 0.0
    assert info["friedman_p"] < 1e-4
