"""Step 4 of Pipeline: ATE and CATE/Uplift Estimation.

Addresses Issue M5 & Section 5.1 of Review-2026-10-30:
- ATE via Augmented Inverse Probability Weighting (AIPW / Doubly Robust) and LinearDML.
- CATE/Uplift via CausalForestDML, DRLearner, and XLearner.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold


@dataclass
class ATEResult:
    """Container for point estimate, standard error, 95% confidence interval, and propensity clip share."""

    ate: float
    se: float
    ci_lower: float
    ci_upper: float
    clip_share: float = 0.0


def estimate_ate_aipw(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> ATEResult:
    """Cross-fitted Doubly Robust (AIPW) ATE estimator.
    If `adjustment_cols` is empty (Strategy S0), computes the unadjusted difference in means.
    """
    t = df[treatment_col].to_numpy(dtype=float)
    y = df[outcome_col].to_numpy(dtype=float)
    n = len(df)

    if not adjustment_cols:
        y1 = y[t == 1]
        y0 = y[t == 0]
        ate = float(np.mean(y1) - np.mean(y0))
        se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
        return ATEResult(
            ate=ate,
            se=se,
            ci_lower=ate - 1.96 * se,
            ci_upper=ate + 1.96 * se,
            clip_share=0.0,
        )

    X = df[adjustment_cols].to_numpy(dtype=float)
    psi = np.zeros(n, dtype=float)
    clipped = np.zeros(n, dtype=bool)
    clip_low, clip_high = propensity_clip
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for train_idx, val_idx in kf.split(X):
        X_tr_raw, t_tr, y_tr = X[train_idx], t[train_idx], y[train_idx]
        X_va_raw, t_va, y_va = X[val_idx], t[val_idx], y[val_idx]

        # Standardize covariates using training-fold statistics only (no leakage; improves
        # LBFGS conditioning and ensures scale-invariant Ridge regularization).
        tr_mean = np.mean(X_tr_raw, axis=0)
        tr_std = np.std(X_tr_raw, axis=0)
        tr_std = np.where(tr_std < 1e-8, 1.0, tr_std)
        X_tr = (X_tr_raw - tr_mean) / tr_std
        X_va = (X_va_raw - tr_mean) / tr_std

        # Propensity model e(X) = P(T=1 | X)
        prop_model = LogisticRegression(max_iter=1000, random_state=seed)
        prop_model.fit(X_tr, t_tr)
        e_raw = prop_model.predict_proba(X_va)[:, 1]
        clipped[val_idx] = (e_raw < clip_low) | (e_raw > clip_high)
        e_hat = np.clip(e_raw, clip_low, clip_high)

        # Outcome models mu_1(X), mu_0(X)
        mu1_model = Ridge(alpha=1.0, random_state=seed)
        mu0_model = Ridge(alpha=1.0, random_state=seed)
        mu1_model.fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
        mu0_model.fit(X_tr[t_tr == 0], y_tr[t_tr == 0])

        mu1_hat = mu1_model.predict(X_va)
        mu0_hat = mu0_model.predict(X_va)

        # Doubly robust pseudo-outcome
        psi[val_idx] = (
            (mu1_hat - mu0_hat)
            + t_va * (y_va - mu1_hat) / e_hat
            - (1.0 - t_va) * (y_va - mu0_hat) / (1.0 - e_hat)
        )

    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(n))
    return ATEResult(
        ate=ate,
        se=se,
        ci_lower=ate - 1.96 * se,
        ci_upper=ate + 1.96 * se,
        clip_share=float(np.mean(clipped)),
    )


def _standardize_train_val(X_tr_raw: np.ndarray, X_va_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize feature arrays using training statistics only."""
    tr_mean = np.mean(X_tr_raw, axis=0)
    tr_std = np.std(X_tr_raw, axis=0)
    tr_std = np.where(tr_std < 1e-8, 1.0, tr_std)
    return (X_tr_raw - tr_mean) / tr_std, (X_va_raw - tr_mean) / tr_std


def estimate_ate_linear_dml(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> ATEResult:
    """Cross-fitted Linear Double Machine Learning (Chernozhukov et al., 2018) ATE estimator."""
    t = df[treatment_col].to_numpy(dtype=float)
    y = df[outcome_col].to_numpy(dtype=float)
    n = len(df)

    if not adjustment_cols:
        return estimate_ate_aipw(
            df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            adjustment_cols=[],
            n_splits=n_splits,
            propensity_clip=propensity_clip,
            seed=seed,
        )

    X = df[adjustment_cols].to_numpy(dtype=float)
    t_res = np.zeros(n, dtype=float)
    y_res = np.zeros(n, dtype=float)
    clipped = np.zeros(n, dtype=bool)
    clip_low, clip_high = propensity_clip
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for train_idx, val_idx in kf.split(X):
        X_tr, X_va = _standardize_train_val(X[train_idx], X[val_idx])
        t_tr, y_tr = t[train_idx], y[train_idx]
        t_va, y_va = t[val_idx], y[val_idx]

        prop_model = LogisticRegression(max_iter=1000, random_state=seed)
        prop_model.fit(X_tr, t_tr)
        e_raw = prop_model.predict_proba(X_va)[:, 1]
        clipped[val_idx] = (e_raw < clip_low) | (e_raw > clip_high)
        e_hat = np.clip(e_raw, clip_low, clip_high)

        m_model = Ridge(alpha=1.0, random_state=seed)
        m_model.fit(X_tr, y_tr)
        m_hat = m_model.predict(X_va)

        t_res[val_idx] = t_va - e_hat
        y_res[val_idx] = y_va - m_hat

    denom = float(np.mean(t_res ** 2))
    if denom <= 1e-12:
        raise ValueError("LinearDML residual treatment variance is zero.")
    ate = float(np.mean(t_res * y_res) / denom)
    psi = (t_res * (y_res - ate * t_res)) / denom
    se = float(np.std(psi, ddof=1) / np.sqrt(n))
    return ATEResult(
        ate=ate,
        se=se,
        ci_lower=ate - 1.96 * se,
        ci_upper=ate + 1.96 * se,
        clip_share=float(np.mean(clipped)),
    )


def _resolve_cate_cols(adjustment_cols: List[str], pre_treatment_cols: List[str]) -> List[str]:
    """Select Time-Zero pre-treatment features Z_S for Stage 2 CATE projection."""
    pre_set = set(pre_treatment_cols)
    selected_pre = [c for c in adjustment_cols if c in pre_set]
    return selected_pre if selected_pre else list(pre_treatment_cols)


def _cross_fit_aipw_pseudo_outcome(
    obs_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> np.ndarray:
    """Stage 1 cross-fitted AIPW doubly-robust pseudo-outcome on `obs_df`."""
    t = obs_df[treatment_col].to_numpy(dtype=float)
    y = obs_df[outcome_col].to_numpy(dtype=float)
    n = len(obs_df)
    psi = np.zeros(n, dtype=float)
    clip_low, clip_high = propensity_clip
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    if not adjustment_cols:
        idx_all = np.arange(n)
        for train_idx, val_idx in kf.split(idx_all):
            t_tr, y_tr = t[train_idx], y[train_idx]
            t_va, y_va = t[val_idx], y[val_idx]
            e_hat = float(np.clip(np.mean(t_tr), clip_low, clip_high))
            mu1_hat = float(np.mean(y_tr[t_tr == 1]))
            mu0_hat = float(np.mean(y_tr[t_tr == 0]))
            psi[val_idx] = (
                (mu1_hat - mu0_hat)
                + t_va * (y_va - mu1_hat) / e_hat
                - (1.0 - t_va) * (y_va - mu0_hat) / (1.0 - e_hat)
            )
        return psi

    X = obs_df[adjustment_cols].to_numpy(dtype=float)
    for train_idx, val_idx in kf.split(X):
        X_tr, X_va = _standardize_train_val(X[train_idx], X[val_idx])
        t_tr, y_tr = t[train_idx], y[train_idx]
        t_va, y_va = t[val_idx], y[val_idx]

        prop_model = LogisticRegression(max_iter=1000, random_state=seed)
        prop_model.fit(X_tr, t_tr)
        e_hat = np.clip(prop_model.predict_proba(X_va)[:, 1], clip_low, clip_high)

        mu1_model = Ridge(alpha=1.0, random_state=seed).fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
        mu0_model = Ridge(alpha=1.0, random_state=seed).fit(X_tr[t_tr == 0], y_tr[t_tr == 0])
        mu1_hat = mu1_model.predict(X_va)
        mu0_hat = mu0_model.predict(X_va)

        psi[val_idx] = (
            (mu1_hat - mu0_hat)
            + t_va * (y_va - mu1_hat) / e_hat
            - (1.0 - t_va) * (y_va - mu0_hat) / (1.0 - e_hat)
        )
    return psi


def predict_cate_dr_learner(
    obs_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    pre_treatment_cols: List[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> np.ndarray:
    """Two-stage DR-Learner (Kennedy, 2023): Stage 1 deconfounds with `adjustment_cols`;
    Stage 2 projects the pseudo-outcome onto Time-Zero `pre_treatment_cols` subset.
    """
    psi = _cross_fit_aipw_pseudo_outcome(
        obs_df,
        treatment_col=treatment_col,
        outcome_col=outcome_col,
        adjustment_cols=adjustment_cols,
        n_splits=n_splits,
        propensity_clip=propensity_clip,
        seed=seed,
    )
    z_cols = _resolve_cate_cols(adjustment_cols, pre_treatment_cols)
    Z_obs = obs_df[z_cols].to_numpy(dtype=float)
    Z_hold = holdout_df[z_cols].to_numpy(dtype=float)
    min_leaf = max(50, len(obs_df) // 80)
    n_trees = 80 if len(obs_df) > 30_000 else 100
    reg = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=4,
        min_samples_leaf=min_leaf,
        max_features=None,
        max_samples=0.5,
        n_jobs=1,
        random_state=seed,
    )
    reg.fit(Z_obs, psi)
    return reg.predict(Z_hold)


def predict_cate_x_learner(
    obs_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    pre_treatment_cols: List[str],
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> np.ndarray:
    """Two-stage X-Learner (Künzel et al., 2019) separating Stage 1 adjustment and Stage 2 Time-Zero features."""
    t = obs_df[treatment_col].to_numpy(dtype=float)
    y = obs_df[outcome_col].to_numpy(dtype=float)
    mask1 = t == 1
    mask0 = t == 0

    if not adjustment_cols:
        mu1_on_0 = np.full(int(np.sum(mask0)), float(np.mean(y[mask1])), dtype=float)
        mu0_on_1 = np.full(int(np.sum(mask1)), float(np.mean(y[mask0])), dtype=float)
    else:
        X = obs_df[adjustment_cols].to_numpy(dtype=float)
        mean_x = np.mean(X, axis=0)
        std_x = np.where(np.std(X, axis=0) < 1e-8, 1.0, np.std(X, axis=0))
        X_std = (X - mean_x) / std_x
        mu1_model = Ridge(alpha=1.0, random_state=seed).fit(X_std[mask1], y[mask1])
        mu0_model = Ridge(alpha=1.0, random_state=seed).fit(X_std[mask0], y[mask0])
        mu1_on_0 = mu1_model.predict(X_std[mask0])
        mu0_on_1 = mu0_model.predict(X_std[mask1])

    d1 = y[mask1] - mu0_on_1
    d0 = mu1_on_0 - y[mask0]

    z_cols = _resolve_cate_cols(adjustment_cols, pre_treatment_cols)
    Z_obs = obs_df[z_cols].to_numpy(dtype=float)
    Z_hold = holdout_df[z_cols].to_numpy(dtype=float)
    min_leaf = max(40, len(obs_df) // 120)
    n_trees = 80 if len(obs_df) > 30_000 else 100

    tau1 = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=4,
        min_samples_leaf=min_leaf,
        max_features=None,
        max_samples=0.5,
        n_jobs=1,
        random_state=seed,
    ).fit(Z_obs[mask1], d1)
    tau0 = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=4,
        min_samples_leaf=min_leaf,
        max_features=None,
        max_samples=0.5,
        n_jobs=1,
        random_state=seed,
    ).fit(Z_obs[mask0], d0)

    Z_tr_std, Z_hold_std = _standardize_train_val(Z_obs, Z_hold)
    g_model = LogisticRegression(max_iter=1000, random_state=seed).fit(Z_tr_std, t)
    g_hat = np.clip(g_model.predict_proba(Z_hold_std)[:, 1], propensity_clip[0], propensity_clip[1])

    return g_hat * tau0.predict(Z_hold) + (1.0 - g_hat) * tau1.predict(Z_hold)


def predict_cate_causal_forest_dml(
    obs_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    pre_treatment_cols: List[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> np.ndarray:
    """Orthogonal R-Learner Forest (CausalForestDML-style; Nie & Wager, 2021)."""
    t = obs_df[treatment_col].to_numpy(dtype=float)
    y = obs_df[outcome_col].to_numpy(dtype=float)
    n = len(obs_df)
    t_res = np.zeros(n, dtype=float)
    y_res = np.zeros(n, dtype=float)
    clip_low, clip_high = propensity_clip
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    if not adjustment_cols:
        idx_all = np.arange(n)
        for train_idx, val_idx in kf.split(idx_all):
            e_hat = float(np.clip(np.mean(t[train_idx]), clip_low, clip_high))
            m_hat = float(np.mean(y[train_idx]))
            t_res[val_idx] = t[val_idx] - e_hat
            y_res[val_idx] = y[val_idx] - m_hat
    else:
        X = obs_df[adjustment_cols].to_numpy(dtype=float)
        for train_idx, val_idx in kf.split(X):
            X_tr, X_va = _standardize_train_val(X[train_idx], X[val_idx])
            prop_model = LogisticRegression(max_iter=1000, random_state=seed)
            prop_model.fit(X_tr, t[train_idx])
            e_hat = np.clip(prop_model.predict_proba(X_va)[:, 1], clip_low, clip_high)
            m_model = Ridge(alpha=1.0, random_state=seed).fit(X_tr, y[train_idx])
            t_res[val_idx] = t[val_idx] - e_hat
            y_res[val_idx] = y[val_idx] - m_model.predict(X_va)

    r_target = y_res / t_res
    r_weights = t_res ** 2

    z_cols = _resolve_cate_cols(adjustment_cols, pre_treatment_cols)
    Z_obs = obs_df[z_cols].to_numpy(dtype=float)
    Z_hold = holdout_df[z_cols].to_numpy(dtype=float)
    min_leaf = max(50, len(obs_df) // 80)
    n_trees = 80 if len(obs_df) > 30_000 else 100
    forest = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=4,
        min_samples_leaf=min_leaf,
        max_features=None,
        max_samples=0.5,
        n_jobs=1,
        random_state=seed,
    )
    forest.fit(Z_obs, r_target, sample_weight=r_weights)
    return forest.predict(Z_hold)


def predict_cate(
    estimator_name: str,
    obs_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    adjustment_cols: List[str],
    pre_treatment_cols: List[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> np.ndarray:
    """Dispatch CATE estimation to `DRLearner`, `XLearner`, or `CausalForestDML`."""
    key = estimator_name.strip().lower()
    if key == "drlearner":
        return predict_cate_dr_learner(
            obs_df,
            holdout_df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            adjustment_cols=adjustment_cols,
            pre_treatment_cols=pre_treatment_cols,
            n_splits=n_splits,
            propensity_clip=propensity_clip,
            seed=seed,
        )
    if key == "xlearner":
        return predict_cate_x_learner(
            obs_df,
            holdout_df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            adjustment_cols=adjustment_cols,
            pre_treatment_cols=pre_treatment_cols,
            propensity_clip=propensity_clip,
            seed=seed,
        )
    if key == "causalforestdml":
        return predict_cate_causal_forest_dml(
            obs_df,
            holdout_df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            adjustment_cols=adjustment_cols,
            pre_treatment_cols=pre_treatment_cols,
            n_splits=n_splits,
            propensity_clip=propensity_clip,
            seed=seed,
        )
    raise ValueError(f"Unknown CATE estimator: {estimator_name}")

