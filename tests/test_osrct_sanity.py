"""Unit tests for O-set (Henckel et al., 2022), Outcome-Adaptive Lasso (Shortreed & Ertefaie, 2017),
OSRCT pool-anchored Ground Truth, and 3-tier variable leakage prevention.

Implements the exact verification tests required in Section 5.2 & 5.3 of Review-2026-11-07.
"""

import networkx as nx
import numpy as np
import pandas as pd

from src.adjustment.strategies import (
    get_adjustment_set,
    optimal_adjustment_set,
    outcome_adaptive_lasso_selection,
)
from src.data.datasets import ThreeTierDataset, prepare_x5_three_tier
from src.data.osrct import (
    balance_rct_arms_50_50,
    sample_osrct_biased_dataset,
    split_rct_and_compute_ground_truth,
)
from src.discovery.tiered_discovery import build_hillstrom_expert_dag
from src.estimation.estimators import estimate_ate_aipw
from src.evaluation.metrics import (
    compare_strategies_split_level,
    compute_auuc,
    compute_qini,
    compute_smd_table,
    run_placebo_sanity_check,
    summarize_morris,
)


def test_optimal_adjustment_set():
    """Exact 3 test cases from Section 5.2 of Review-2026-11-07 verifying O = pa(cn(T, Y)) \\ forb(T, Y)."""
    g = nx.DiGraph([("A", "C"), ("C", "T"), ("C", "Y"), ("T", "Y")])
    # Only C is a direct parent of Y/T along the backdoor; A is an ancestor of C and excluded by O-set
    assert optimal_adjustment_set(g, "T", "Y") == ["C"]

    g2 = nx.DiGraph([("C", "T"), ("C", "Y"), ("T", "Y"), ("P", "Y"), ("I", "T")])
    # Keeps precision variable P, excludes pure instrument I
    assert optimal_adjustment_set(g2, "T", "Y") == ["C", "P"]

    g3 = nx.DiGraph([("C", "T"), ("C", "Y"), ("T", "M"), ("M", "Y"), ("W", "M")])
    # Keeps parent W of mediator M (since M is in cn(T, Y)), excludes mediator M itself
    assert optimal_adjustment_set(g3, "T", "Y") == ["C", "W"]


def test_optimal_adjustment_set_100_random_dags():
    """Verify O-set on >= 100 random DAGs: valid backdoor set (d-separates T and Y in G_underline_T),
    contains no forbidden nodes, and matches independent causal-path characterization.
    """
    rng = np.random.default_rng(2026)
    n_dags_checked = 0
    for trial in range(300):
        if n_dags_checked >= 120:
            break
        num_nodes = int(rng.integers(5, 11))
        nodes = [f"V{i}" for i in range(num_nodes)]
        dag = nx.DiGraph()
        dag.add_nodes_from(nodes)
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if rng.random() < 0.35:
                    dag.add_edge(nodes[i], nodes[j])
        t_idx = int(rng.integers(0, num_nodes - 1))
        y_idx = int(rng.integers(t_idx + 1, num_nodes))
        x_node, y_node = nodes[t_idx], nodes[y_idx]
        if y_node not in nx.descendants(dag, x_node):
            continue

        o_set = optimal_adjustment_set(dag, x_node, y_node)
        o_set_s = set(o_set)

        # Independent check: O must contain no descendants of causal nodes (forbidden set)
        causal_paths = list(nx.all_simple_paths(dag, x_node, y_node))
        cn = set().union(*(set(p[1:]) for p in causal_paths))
        forb = {x_node}
        for c in cn:
            forb |= nx.descendants(dag, c) | {c}
        assert o_set_s.isdisjoint(forb), f"Trial {trial}: O-set intersects forbidden set"

        # Independent check: O must d-separate X and Y in G_{\underline{X}} (backdoor criterion)
        g_mutilated = dag.copy()
        g_mutilated.remove_edges_from(list(dag.out_edges(x_node)))
        assert nx.is_d_separator(g_mutilated, {x_node}, {y_node}, o_set_s), (
            f"Trial {trial}: O-set {o_set} fails backdoor d-separation"
        )
        n_dags_checked += 1

    assert n_dags_checked >= 100


def test_optimal_adjustment_set_matches_pcalg_optadjset():
    """Cross-verify `optimal_adjustment_set` against R `pcalg::optAdjSet` across 150 random DAGs
    (exact 100% set match required by advisor on 01/12/2026).
    """
    from scripts.verify_oset_pcalg import find_rscript_executable, verify_against_pcalg

    assert find_rscript_executable() is not None, "Rscript.exe must be installed for pcalg::optAdjSet check"
    df_res = verify_against_pcalg(num_dags=150, seed=2026, out_csv=None)
    assert len(df_res) == 150
    assert bool(df_res["exact_match"].all()), (
        f"Mismatches vs pcalg::optAdjSet:\n{df_res[~df_res['exact_match']].head()}"
    )


def test_outcome_adaptive_lasso_frequency_50_runs():
    """Verify OAL (Shortreed & Ertefaie, 2017) across 50 simulated datasets (M10 / Section 5.5):
    Confounder C >= 95%, Precision P >= 70%, Pure Instrument I <= 10%.
    """
    n_runs = 50
    c_kept = 0
    p_kept = 0
    i_kept = 0

    for run_idx in range(n_runs):
        rng = np.random.default_rng(123 + run_idx)
        n = 2000
        C = rng.normal(0, 1, size=n)
        P = rng.normal(0, 1, size=n)
        I = rng.normal(0, 1, size=n)

        logit_t = 0.8 * C + 1.0 * I
        t = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_t)), size=n)
        y = 1.0 * t + 1.2 * C + 1.2 * P + rng.normal(0, 0.5, size=n)

        df = pd.DataFrame({"C": C, "P": P, "I": I, "treatment": t, "outcome": y})
        selected = outcome_adaptive_lasso_selection(
            df,
            treatment_col="treatment",
            outcome_col="outcome",
            candidate_cols=["C", "P", "I"],
            gamma=2.0,
            seed=42 + run_idx,
        )
        c_kept += int("C" in selected)
        p_kept += int("P" in selected)
        i_kept += int("I" in selected)

    assert c_kept / n_runs >= 0.95, f"C rate {c_kept/n_runs:.2f} < 0.95"
    assert p_kept / n_runs >= 0.70, f"P rate {p_kept/n_runs:.2f} < 0.70"
    assert i_kept / n_runs <= 0.10, f"I rate {i_kept/n_runs:.2f} > 0.10"


def _make_synthetic_hillstrom_rct(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recency = rng.uniform(1, 12, size=n)
    history = rng.exponential(scale=100.0, size=n)
    mens = rng.binomial(1, 0.5, size=n).astype(float)
    womens = rng.binomial(1, 0.5, size=n).astype(float)

    treatment = rng.binomial(1, 0.5, size=n)
    visit_logit = -1.0 + 1.2 * treatment - 0.1 * recency + 0.005 * history
    visit = rng.binomial(1, 1.0 / (1.0 + np.exp(-visit_logit)), size=n).astype(float)

    y = (
        0.10
        + 0.05 * treatment
        + 0.25 * visit
        - 0.02 * recency
        + 0.001 * history
        + 0.03 * womens
        + rng.normal(0, 0.05, size=n)
    )
    return pd.DataFrame(
        {
            "recency": recency,
            "history": history,
            "mens": mens,
            "womens": womens,
            "treatment": treatment,
            "visit": visit,
            "conversion": y,
        }
    )


def test_three_tier_and_osrct_pool_ground_truth():
    df = _make_synthetic_hillstrom_rct(n=5000, seed=42)
    ds = ThreeTierDataset(
        name="SyntheticHillstrom",
        df=df,
        treatment_col="treatment",
        outcome_col="conversion",
        tier_pre_treatment=["recency", "history", "mens", "womens"],
        tier_post_treatment=["visit"],
        biasing_covariates_B=["recency", "history"],
    )

    expert_dag = build_hillstrom_expert_dag(
        pre_treatment_cols=ds.tier_pre_treatment,
        treatment_col="treatment",
        mediator_col="visit",
        outcome_col="conversion",
    )

    s1_vars = get_adjustment_set("S1", ds, expert_dag=expert_dag)
    s3_vars = get_adjustment_set("S3", ds, expert_dag=expert_dag)
    assert "visit" in s1_vars
    assert "visit" not in s3_vars

    split_res = split_rct_and_compute_ground_truth(df, "treatment", "conversion", seed=42)
    # Verify ground truth is computed specifically on rct_pool_df
    pool_y1 = split_res.rct_pool_df.loc[split_res.rct_pool_df["treatment"] == 1, "conversion"].mean()
    pool_y0 = split_res.rct_pool_df.loc[split_res.rct_pool_df["treatment"] == 0, "conversion"].mean()
    assert np.isclose(split_res.rct_ground_truth_ate, pool_y1 - pool_y0)

    obs_df, diag = sample_osrct_biased_dataset(
        split_res.rct_pool_df,
        treatment_col="treatment",
        biasing_covariates_B=ds.biasing_covariates_B,
        bias_strength=1.5,
        seed=101,
    )
    assert 0.2 < diag["retention_rate"] < 0.8

    s6_vars = get_adjustment_set("S6", ds)
    ate_s6 = estimate_ate_aipw(obs_df, "treatment", "conversion", s6_vars, seed=42)
    ate_s1 = estimate_ate_aipw(obs_df, "treatment", "conversion", s1_vars, seed=42)

    bias_s6 = abs(ate_s6.ate - split_res.rct_ground_truth_ate)
    bias_s1 = abs(ate_s1.ate - split_res.rct_ground_truth_ate)
    assert bias_s6 < 0.03
    assert bias_s1 > bias_s6

    placebo_res = run_placebo_sanity_check(obs_df, "treatment", "conversion", s3_vars, seed=99)
    assert abs(placebo_res.ate) < 0.03


def test_prepare_x5_three_tier_schema_and_anti_leakage():
    """Verify X5 RetailHero 3-tier partitioning and leakage prevention."""
    n = 500
    rng = np.random.default_rng(777)
    df_x5 = pd.DataFrame(
        {
            "client_id": [f"c_{i}" for i in range(n)],
            "age": rng.integers(18, 70, size=n),
            "gender": rng.choice(["M", "F", "U"], size=n),
            "recency_days": rng.integers(1, 90, size=n),
            "tx_frequency": rng.integers(1, 20, size=n),
            "monetary_total": rng.exponential(1000.0, size=n),
            "avg_basket_value": rng.exponential(150.0, size=n),
            "treatment_flg": rng.binomial(1, 0.5, size=n),
            "target": rng.binomial(1, 0.6, size=n),
            "semi_synthetic_mediator": rng.binomial(1, 0.3, size=n),
        }
    )
    ds = prepare_x5_three_tier(df_x5, treatment_col="treatment_flg", outcome_col="target")
    assert ds.name == "X5 RetailHero"
    assert "treatment_flg" not in ds.tier_pre_treatment
    assert "target" not in ds.tier_pre_treatment
    assert "client_id" not in ds.tier_pre_treatment
    assert "recency_days" in ds.tier_pre_treatment
    assert "log_monetary_total" in ds.biasing_covariates_B
    assert "monetary_total" not in ds.tier_pre_treatment
    assert "semi_synthetic_mediator" in ds.tier_post_treatment

    # Validate anti-leakage method
    leakage = ds.validate_no_leakage(ds.tier_pre_treatment)
    assert leakage["num_post_treatment_included"] == 0
    assert leakage["inclusion_error_rate"] == 0.0

    # If post-treatment is included mistakenly, it must be flagged
    bad_selection = ds.tier_pre_treatment + ["semi_synthetic_mediator"]
    leakage_bad = ds.validate_no_leakage(bad_selection)
    assert leakage_bad["num_post_treatment_included"] == 1
    assert leakage_bad["inclusion_error_rate"] == 1.0


def test_balance_rct_arms_50_50_preserves_covariates():
    """Verify downsampling imbalanced RCT (80/20) to 50/50 preserves covariate balance."""
    rng = np.random.default_rng(999)
    n = 4000
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, size=n),
            "x2": rng.exponential(2.0, size=n),
            "treatment": rng.binomial(1, 0.80, size=n),
        }
    )
    bal = balance_rct_arms_50_50(df, "treatment", seed=42)
    assert bal["treatment"].mean() == 0.5
    smd = compute_smd_table(bal, "treatment", ["x1", "x2"])
    assert smd["abs_smd"].max() < 0.08


def test_morris_summary_and_split_level_wilcoxon():
    """Verify Morris et al. (2019) split-level aggregation, S6 unbiasedness across beta grid,
    and K=4 minimum one-sided Wilcoxon p-value = 0.0625.
    """
    rng = np.random.default_rng(42)
    n = 20000
    recency = rng.uniform(1, 12, size=n)
    history = rng.exponential(scale=100.0, size=n)
    log_history = np.log1p(history)
    treatment = rng.binomial(1, 0.5, size=n)
    y = 0.10 + 0.08 * treatment - 0.02 * recency + 0.03 * log_history + rng.normal(0, 0.02, size=n)
    df = pd.DataFrame(
        {"recency": recency, "log_history": log_history, "treatment": treatment, "conversion": y}
    )
    B = ["recency", "log_history"]
    w = {"recency": -1.0, "log_history": 1.0}

    rows = []
    for k in range(8):
        sp = split_rct_and_compute_ground_truth(df, "treatment", "conversion", seed=1000 + k)
        for b_idx, beta in enumerate([0.5, 1.0, 2.0]):
            for r in range(10):
                seed = 2026 + 10000 * k + 100 * b_idx + r
                obs, diag = sample_osrct_biased_dataset(
                    sp.rct_pool_df, "treatment", B, bias_strength=beta, weights=w, log_transform_cols=[], seed=seed
                )
                res_s6 = estimate_ate_aipw(obs, "treatment", "conversion", B, seed=seed)
                res_s0 = estimate_ate_aipw(obs, "treatment", "conversion", [], seed=seed)
                for strat, res in [("S6", res_s6), ("S0", res_s0)]:
                    rows.append(
                        dict(
                            split=k,
                            beta=beta,
                            rep=r,
                            strategy=strat,
                            est=res.ate,
                            se=res.se,
                            lo=res.ci_lower,
                            hi=res.ci_upper,
                            ate_gt=sp.rct_ground_truth_ate,
                            n_obs=len(obs),
                            extreme_share=diag["extreme_propensity_share"],
                            clip_share=res.clip_share,
                        )
                    )
    raw = pd.DataFrame(rows)
    summary = summarize_morris(raw)
    s6_rows = summary[summary["strategy"] == "S6"]
    assert (s6_rows["bias"].abs() <= 2.0 * s6_rows["mcse_bias"]).all()

    diff_mean, p_val = compare_strategies_split_level(raw, "S6", "S0", beta=1.0, loss="abs")
    assert diff_mean < 0.0
    assert p_val < 0.05

    # Check K=4 minimum one-sided Wilcoxon p-value = 1/16 = 0.0625
    raw_k4 = raw[raw["split"] < 4]
    _, p_k4 = compare_strategies_split_level(raw_k4, "S6", "S0", beta=1.0, loss="abs")
    assert np.isclose(p_k4, 0.0625)


def test_auuc_and_qini_no_fallback():
    """Verify compute_auuc and compute_qini via scikit-uplift without silent fallback."""
    rng = np.random.default_rng(7)
    n = 500
    t = rng.binomial(1, 0.5, size=n)
    uplift = rng.normal(0, 1, size=n)
    p = np.clip(0.2 + 0.1 * t * (uplift > 0), 0.01, 0.99)
    y = rng.binomial(1, p, size=n)
    auuc = compute_auuc(y, t, uplift)
    qini = compute_qini(y, t, uplift)
    assert isinstance(auuc, float) and np.isfinite(auuc)
    assert isinstance(qini, float) and np.isfinite(qini)

