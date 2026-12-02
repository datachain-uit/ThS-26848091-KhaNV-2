"""Step 5 of Pipeline: Evaluation Metrics, Statistical Tests & Sanity Checks.

Implements Section 5.2b, 5.2e & 5.3 of Review-2026-11-07:
- ATE Metrics: |Bias|, Monte Carlo SE of |Bias| (Morris, White & Crowther, 2019), RMSE, 95% CI Coverage, CI Width
- CATE/Uplift Metrics on Held-out RCT Test Set: Normalized AUUC & Qini Coefficient (cross-checked with scikit-uplift)
- Statistical Hypothesis Testing: One-sided / two-sided Paired Wilcoxon signed-rank test + Holm step-down adjustment
"""

from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon

from src.estimation.estimators import ATEResult, estimate_ate_aipw


def compute_smd_table(df: pd.DataFrame, treatment_col: str, feature_cols: List[str]) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) between treated and control arms."""
    rows = []
    t_mask = df[treatment_col] == 1
    c_mask = df[treatment_col] == 0
    for col in feature_cols:
        x1 = df.loc[t_mask, col].to_numpy(dtype=float)
        x0 = df.loc[c_mask, col].to_numpy(dtype=float)
        m1, m0 = np.mean(x1), np.mean(x0)
        v1, v0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
        pooled_sd = np.sqrt(0.5 * (v1 + v0))
        smd = (m1 - m0) / pooled_sd if pooled_sd > 0 else 0.0
        rows.append(
            {
                "feature": col,
                "mean_treated": float(m1),
                "mean_control": float(m0),
                "smd": float(smd),
                "abs_smd": float(abs(smd)),
            }
        )
    return pd.DataFrame(rows)


def summarize_morris(
    raw: pd.DataFrame,
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Aggregate multi-split OSRCT results following Morris, White & Crowther (2019).

    Computes split-level MCSE for signed bias and 95% CI coverage (over K splits),
    alongside empirical SE, mean model SE, SE ratio, and RMSE across all K * R runs.
    """
    keys = list(group_cols) if group_cols is not None else ["beta", "strategy"]
    d = raw.assign(
        err=raw["est"] - raw["ate_gt"],
        cover=raw["lo"].le(raw["ate_gt"]) & raw["hi"].ge(raw["ate_gt"]),
    )
    per = (
        d.groupby(keys + ["split"], observed=True)
        .agg(bias=("err", "mean"), cover=("cover", "mean"))
        .reset_index()
    )
    k_splits = per["split"].nunique()
    out = per.groupby(keys, observed=True).agg(
        bias=("bias", "mean"),
        mcse_bias=("bias", lambda x: float(x.std(ddof=1) / np.sqrt(k_splits)) if k_splits > 1 else 0.0),
        coverage=("cover", "mean"),
        mcse_cov=("cover", lambda x: float(x.std(ddof=1) / np.sqrt(k_splits)) if k_splits > 1 else 0.0),
    )

    tot_aggs = {
        "emp_se": ("err", "std"),
        "mod_se": ("se", "mean"),
        "rmse": ("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
    }
    if "n_obs" in d.columns:
        tot_aggs["mean_n_obs"] = ("n_obs", "mean")
    if "extreme_share" in d.columns:
        tot_aggs["mean_extreme_share"] = ("extreme_share", "mean")
    if "clip_share" in d.columns:
        tot_aggs["mean_clip_share"] = ("clip_share", "mean")

    tot = d.groupby(keys, observed=True).agg(**tot_aggs)
    out = out.join(tot)
    out["se_ratio"] = out["mod_se"] / out["emp_se"]
    out["n_splits"] = int(k_splits)
    return out.reset_index()


def compare_strategies_split_level(
    raw: pd.DataFrame,
    strategy_a: str,
    strategy_b: str,
    beta: float,
    loss: Literal["abs", "sq"] = "abs",
) -> Tuple[float, float]:
    """One-sided paired Wilcoxon test at the split level: H1: loss(strategy_a) < loss(strategy_b)."""
    d = raw[raw["beta"] == beta].assign(err=lambda x: x["est"] - x["ate_gt"])
    e = d.pivot_table(index=["split", "rep"], columns="strategy", values="err")
    loss_df = e.abs() if loss == "abs" else e ** 2
    diff = (loss_df[strategy_a] - loss_df[strategy_b]).groupby(level="split").mean()
    return float(diff.mean()), float(wilcoxon(diff, alternative="less").pvalue)


def summarize_ate_iterations(
    results: List[ATEResult],
    ground_truth_ate: float,
) -> Dict[str, float]:
    """Aggregate ATE estimation metrics across R OSRCT iterations, including Monte Carlo SE (Morris et al., 2019)."""
    ates = np.array([r.ate for r in results], dtype=float)
    lowers = np.array([r.ci_lower for r in results], dtype=float)
    uppers = np.array([r.ci_upper for r in results], dtype=float)
    r_count = len(ates)

    errors = ates - ground_truth_ate
    abs_biases = np.abs(errors)
    covered = (lowers <= ground_truth_ate) & (ground_truth_ate <= uppers)
    widths = uppers - lowers

    std_abs_bias = float(np.std(abs_biases, ddof=1)) if r_count > 1 else 0.0
    mcse_abs_bias = float(std_abs_bias / np.sqrt(r_count)) if r_count > 1 else 0.0

    return {
        "num_iterations": int(r_count),
        "mean_ate": float(np.mean(ates)),
        "std_ate": float(np.std(ates, ddof=1)) if r_count > 1 else 0.0,
        "mean_abs_bias": float(np.mean(abs_biases)),
        "std_abs_bias": std_abs_bias,
        "mcse_abs_bias": mcse_abs_bias,
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "ci_coverage_95": float(np.mean(covered)),
        "mean_ci_width": float(np.mean(widths)),
    }


def compute_auuc(
    y_true: np.ndarray,
    t_true: np.ndarray,
    uplift_pred: np.ndarray,
) -> float:
    """Compute Area Under the Uplift Curve (AUUC) on the held-out RCT test set
    using `sklift.metrics.uplift_auc_score` (no silent fallback per M11).
    """
    from sklift.metrics import uplift_auc_score

    return float(uplift_auc_score(y_true=y_true, uplift=uplift_pred, treatment=t_true))


def compute_qini(
    y_true: np.ndarray,
    t_true: np.ndarray,
    uplift_pred: np.ndarray,
) -> float:
    """Compute Normalized Qini Area Under Curve (`sklift.metrics.qini_auc_score`)."""
    from sklift.metrics import qini_auc_score

    return float(qini_auc_score(y_true=y_true, uplift=uplift_pred, treatment=t_true))


def run_placebo_sanity_check(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    seed: int = 42,
) -> ATEResult:
    """Permute the treatment assignment column randomly (Placebo treatment)."""
    rng = np.random.default_rng(seed)
    placebo_df = df.copy()
    placebo_df[treatment_col] = rng.permutation(placebo_df[treatment_col].to_numpy())
    return estimate_ate_aipw(
        placebo_df,
        treatment_col=treatment_col,
        outcome_col=outcome_col,
        adjustment_cols=adjustment_cols,
        seed=seed,
    )


def paired_wilcoxon_test(
    errors_a: List[float],
    errors_b: List[float],
    alternative: Literal["two-sided", "less", "greater"] = "less",
) -> Dict[str, float]:
    """Run paired Wilcoxon signed-rank test (default one-sided `alternative='less'` testing if A < B)."""
    stat, p_val = wilcoxon(errors_a, errors_b, zero_method="wilcox", alternative=alternative)
    return {"statistic": float(stat), "p_value": float(p_val)}


def holm_bonferroni_correction(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiple testing correction to a list of p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj_p = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, adj_p)
        adjusted[idx] = running_max
    return adjusted.tolist()


def summarize_cate_splits(
    raw_cate: pd.DataFrame,
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Aggregate holdout AUUC and Qini over K independent RCT pool/holdout splits."""
    keys = list(group_cols) if group_cols is not None else ["dataset", "outcome", "estimator", "beta", "strategy"]
    agg_dict = {
        "auuc": ("auuc", "mean"),
        "qini": ("qini", "mean"),
    }
    if "holdout_ate" in raw_cate.columns:
        agg_dict["holdout_ate"] = ("holdout_ate", "mean")
    per_split = (
        raw_cate.groupby(keys + ["split"], observed=True)
        .agg(**agg_dict)
        .reset_index()
    )
    k_splits = per_split["split"].nunique()
    summary_aggs = {
        "mean_auuc": ("auuc", "mean"),
        "se_auuc": ("auuc", lambda x: float(x.std(ddof=1) / np.sqrt(k_splits)) if k_splits > 1 else 0.0),
        "mean_qini": ("qini", "mean"),
        "se_qini": ("qini", lambda x: float(x.std(ddof=1) / np.sqrt(k_splits)) if k_splits > 1 else 0.0),
    }
    if "holdout_ate" in per_split.columns:
        summary_aggs["mean_holdout_ate"] = ("holdout_ate", "mean")
    out = per_split.groupby(keys, observed=True).agg(**summary_aggs)
    out["n_splits"] = int(k_splits)
    return out.reset_index()


def compare_cate_strategies_split_level(
    raw_cate: pd.DataFrame,
    strategy_a: str,
    strategy_b: str,
    metric: Literal["qini", "auuc"] = "qini",
) -> Tuple[float, float]:
    """One-sided paired Wilcoxon test across K split means: H1: metric(strategy_a) > metric(strategy_b)."""
    per = (
        raw_cate[raw_cate["strategy"].isin([strategy_a, strategy_b])]
        .groupby(["split", "strategy"], observed=True)[metric]
        .mean()
        .unstack("strategy")
        .dropna(subset=[strategy_a, strategy_b])
    )
    diff = per[strategy_a] - per[strategy_b]
    if len(diff) == 0 or np.allclose(diff.to_numpy(dtype=float), 0.0):
        return 0.0, 1.0
    stat = wilcoxon(diff, zero_method="wilcox", alternative="greater")
    return float(diff.mean()), float(stat.pvalue)


def compute_friedman_nemenyi_ranks(
    block_metric_df: pd.DataFrame,
    block_col: str,
    strategy_col: str,
    value_col: str,
    higher_is_better: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute average Friedman ranks (rank 1 = best) across blocks and Nemenyi CD at alpha=0.05."""
    pivot = block_metric_df.pivot(index=block_col, columns=strategy_col, values=value_col).dropna(axis=0)
    n_blocks, k_strats = pivot.shape
    if n_blocks < 2 or k_strats < 2:
        raise ValueError("Need at least 2 complete blocks and 2 strategies for Friedman test.")

    ranks_df = pivot.rank(axis=1, ascending=not higher_is_better, method="average")
    mean_ranks = ranks_df.mean(axis=0).sort_values(ascending=True)

    f_stat, f_pval = friedmanchisquare(*[pivot[col].to_numpy(dtype=float) for col in pivot.columns])
    q_alpha = float(studentized_range.isf(0.05, k_strats, np.inf) / np.sqrt(2.0))
    cd_05 = float(q_alpha * np.sqrt(k_strats * (k_strats + 1) / (6.0 * n_blocks)))

    out_ranks = pd.DataFrame(
        {
            "strategy": mean_ranks.index.tolist(),
            "mean_rank": mean_ranks.to_numpy(dtype=float),
            "n_blocks": int(n_blocks),
            "friedman_stat": float(f_stat),
            "friedman_p": float(f_pval),
            "nemenyi_cd_05": cd_05,
        }
    )
    info = {
        "n_blocks": int(n_blocks),
        "k_strategies": int(k_strats),
        "friedman_stat": float(f_stat),
        "friedman_p": float(f_pval),
        "q_alpha_05": q_alpha,
        "cd_alpha_05": cd_05,
    }
    return out_ranks, info
