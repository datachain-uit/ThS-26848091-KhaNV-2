"""Data loading and 3-tier variable partitioning (Addresses Issue N5 & Q5 in Review-2026-10-30)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class ThreeTierDataset:
    """Container for a causal dataset with explicit 3-tier variable partitioning.

    Why 3 tiers? (Review-2026-10-30, Issue N5):
    If the candidate feature pool only contains pre-treatment variables, then
    adjusting for all variables (S2) is already a valid backdoor adjustment set.
    To test Hypothesis H1 (bias reduction via causal graph filtering out mediators/colliders)
    and Hypothesis H2 (variance/RMSE reduction via optimal adjustment O-set filtering out
    instruments/pure treatment predictors), we explicitly track:
      - tier_pre_treatment: valid pre-treatment covariates (demographics + historical RFM)
      - tier_treatment_only: instruments or pure treatment predictors (excluded in O-set)
      - tier_post_treatment: mediators / descendants of treatment (e.g., `visit` in Hillstrom,
                             `exposure` and `visit` in Criteo) that induce post-treatment bias if adjusted.
    """

    name: str
    df: pd.DataFrame
    treatment_col: str
    outcome_col: str
    tier_pre_treatment: List[str]
    tier_post_treatment: List[str] = field(default_factory=list)
    tier_treatment_only: List[str] = field(default_factory=list)
    biasing_covariates_B: List[str] = field(default_factory=list)

    @property
    def all_available_features(self) -> List[str]:
        """Return all available candidate features (Pre-treatment + Treatment-only + Post-treatment).
        Used by naive strategy S1 ('kitchen-sink' adjustment).
        """
        return (
            self.tier_pre_treatment
            + self.tier_treatment_only
            + self.tier_post_treatment
        )

    @property
    def all_pretreatment_features(self) -> List[str]:
        """Return all variables measured prior to treatment (time zero).
        Used by traditional valid strategy S2 (VanderWeele, 2019).
        """
        return self.tier_pre_treatment + self.tier_treatment_only

    def validate_no_leakage(self, selected_features: List[str]) -> Dict[str, float | int]:
        """Check whether any post-treatment variables were mistakenly included (inclusion error)."""
        post_set = set(self.tier_post_treatment)
        included_post = [f for f in selected_features if f in post_set]
        return {
            "num_post_treatment_included": len(included_post),
            "inclusion_error_rate": (
                len(included_post) / len(post_set) if post_set else 0.0
            ),
            "included_post_vars": included_post,
        }


def prepare_hillstrom_three_tier(
    raw_df: pd.DataFrame,
    treatment_arm: str = "Womens E-Mail",
    control_arm: str = "No E-Mail",
    outcome_col: str = "conversion",
) -> ThreeTierDataset:
    """Prepare the Hillstrom (MineThatData) RCT dataset for a single treatment-control pair.

    Follows Section 5.2a & 5.2c of Review-2026-10-30:
    - Analyzes each arm pair separately (e.g. Womens E-Mail vs No E-Mail) rather than pooling.
    - Encodes categorical variables (`zip_code`, `channel`, `history_segment`) into numeric dummies.
    - Retains `visit` as the explicit post-treatment mediator between email and conversion/spend.
    """
    sub = raw_df[raw_df["segment"].isin([treatment_arm, control_arm])].copy()
    sub["treatment"] = (sub["segment"] == treatment_arm).astype(int)

    # One-hot encode categorical pre-treatment variables (drop_first=True to avoid collinearity)
    cat_cols = ["zip_code", "channel"]
    existing_cats = [c for c in cat_cols if c in sub.columns]
    sub_encoded = pd.get_dummies(sub, columns=existing_cats, drop_first=True, dtype=float)

    # Apply log1p once at data preparation so OSRCT and all strategies share the same scale (Q12)
    if "history" in sub_encoded.columns:
        sub_encoded["log_history"] = np.log1p(np.maximum(sub_encoded["history"].to_numpy(dtype=float), 0.0))

    history_col = "log_history" if "log_history" in sub_encoded.columns else "history"
    base_pre = ["recency", history_col, "mens", "womens", "newbie"]
    dummy_pre = [
        c
        for c in sub_encoded.columns
        if any(c.startswith(f"{cat}_") for cat in existing_cats)
    ]
    pre_treatment_cols = [c for c in base_pre if c in sub_encoded.columns] + dummy_pre
    post_treatment_cols = ["visit"] if ("visit" in sub_encoded.columns and outcome_col != "visit") else []
    biasing_B = [c for c in ["recency", history_col, "mens", "womens"] if c in sub_encoded.columns]

    return ThreeTierDataset(
        name=f"Hillstrom ({treatment_arm} vs {control_arm})",
        df=sub_encoded.reset_index(drop=True),
        treatment_col="treatment",
        outcome_col=outcome_col,
        tier_pre_treatment=pre_treatment_cols,
        tier_post_treatment=post_treatment_cols,
        tier_treatment_only=[],
        biasing_covariates_B=biasing_B,
    )


def aggregate_x5_pretreatment_features(
    raw_x5_dir: str | Path,
    cache_path: Optional[str | Path] = None,
    chunksize: int = 2_000_000,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Stream X5 RetailHero raw gzip files (`uplift_train.csv.gz`, `clients.csv.gz`,
    `purchases.csv.gz`) in memory-safe chunks, deduplicate receipt-level transactions
    by `(client_id, transaction_id)`, and compute strictly pre-treatment RFM features.

    Also returns a timestamp audit dict recording global purchase datetime bounds
    and counts of `first_issue_date` / `first_redeem_date` occurring after `max_tx_dt`
    (documenting why `first_redeem_date` is excluded as potential post-treatment leakage).
    """
    raw_dir = Path(raw_x5_dir)
    cache = Path(cache_path) if cache_path is not None else None

    train = pd.read_csv(raw_dir / "uplift_train.csv.gz")
    clients = pd.read_csv(raw_dir / "clients.csv.gz")
    train_ids = set(train["client_id"].to_numpy())

    if cache is not None and cache.exists():
        merged = pd.read_csv(cache)
        audit = {
            "source": f"cached:{cache.name}",
            "n_clients_train": str(len(merged)),
            "purchases_min_dt": str(merged.attrs.get("purchases_min_dt", "cached")),
            "purchases_max_dt": str(merged.attrs.get("purchases_max_dt", "cached")),
        }
        return merged, audit

    tx_chunks = []
    usecols = [
        "client_id",
        "transaction_id",
        "transaction_datetime",
        "purchase_sum",
        "regular_points_received",
        "store_id",
    ]
    for chunk in pd.read_csv(
        raw_dir / "purchases.csv.gz", usecols=usecols, chunksize=chunksize
    ):
        sub = chunk[chunk["client_id"].isin(train_ids)]
        if not sub.empty:
            tx_chunks.append(sub.drop_duplicates(subset=["client_id", "transaction_id"]))

    tx_df = pd.concat(tx_chunks, ignore_index=True).drop_duplicates(
        subset=["client_id", "transaction_id"]
    )
    tx_df["transaction_datetime"] = pd.to_datetime(tx_df["transaction_datetime"])
    min_tx_dt = tx_df["transaction_datetime"].min()
    max_tx_dt = tx_df["transaction_datetime"].max()

    tx_agg = (
        tx_df.groupby("client_id", sort=False)
        .agg(
            last_tx_dt=("transaction_datetime", "max"),
            tx_frequency=("transaction_id", "count"),
            monetary_total=("purchase_sum", "sum"),
            avg_basket_value=("purchase_sum", "mean"),
            regular_points_received=("regular_points_received", "sum"),
            unique_stores_visited=("store_id", "nunique"),
        )
        .reset_index()
    )
    tx_agg["recency_days"] = (max_tx_dt - tx_agg["last_tx_dt"]).dt.total_seconds() / 86400.0
    tx_agg = tx_agg.drop(columns=["last_tx_dt"])

    merged = train.merge(clients, on="client_id", how="left").merge(
        tx_agg, on="client_id", how="left"
    )

    # Audit temporal bounds of first_issue_date and first_redeem_date vs max_tx_dt
    issue_dt = pd.to_datetime(merged["first_issue_date"], errors="coerce")
    redeem_dt = pd.to_datetime(merged["first_redeem_date"], errors="coerce")
    issue_after_tx = int((issue_dt > max_tx_dt).sum())
    redeem_after_tx = int((redeem_dt > max_tx_dt).sum())

    # Clean missing/outlier values strictly from pre-treatment data
    for col in [
        "recency_days",
        "tx_frequency",
        "monetary_total",
        "avg_basket_value",
        "regular_points_received",
        "unique_stores_visited",
    ]:
        merged[col] = merged[col].fillna(0.0).astype(float)

    # Clip implausible age values (<14 or >100) to median
    valid_age = merged["age"].where((merged["age"] >= 14) & (merged["age"] <= 100))
    merged["age"] = valid_age.fillna(valid_age.median()).astype(float)
    merged["gender"] = merged["gender"].fillna("U").astype(str)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(cache, index=False, compression="gzip")

    audit = {
        "n_clients_train": str(len(merged)),
        "n_unique_tx_train": str(len(tx_df)),
        "purchases_min_dt": str(min_tx_dt),
        "purchases_max_dt": str(max_tx_dt),
        "first_issue_after_max_tx": str(issue_after_tx),
        "first_redeem_after_max_tx": str(redeem_after_tx),
    }
    return merged, audit


def prepare_x5_three_tier(
    df: pd.DataFrame,
    treatment_col: str = "treatment_flg",
    outcome_col: str = "target",
    post_treatment_cols: Optional[List[str]] = None,
) -> ThreeTierDataset:
    """Prepare X5 RetailHero dataset into a ThreeTierDataset container.

    Follows Section 5.2 & Data Card 2 of Review-2026-11-07 and Q12 of Review-2026-11-12:
    - Applies `np.log1p` once at data preparation to skewed monetary covariates
      (`monetary_total` -> `log_monetary_total`, `avg_basket_value` -> `log_avg_basket_value`)
      so OSRCT and all adjustment strategies share the exact same scale.
    - Excludes `first_issue_date` and `first_redeem_date` (potential post-treatment leakage).
    """
    df_clean = df.copy()
    if df_clean[treatment_col].dtype != int:
        df_clean[treatment_col] = df_clean[treatment_col].astype(int)
    if df_clean[outcome_col].dtype != int:
        df_clean[outcome_col] = df_clean[outcome_col].astype(int)

    # Encode categorical gender if present
    if "gender" in df_clean.columns and (
        df_clean["gender"].dtype == object or pd.api.types.is_string_dtype(df_clean["gender"])
    ):
        df_clean = pd.get_dummies(df_clean, columns=["gender"], drop_first=True, dtype=float)

    # Apply log1p once to skewed monetary columns (Q12 alignment)
    raw_skewed_replaced = set()
    if "monetary_total" in df_clean.columns:
        df_clean["log_monetary_total"] = np.log1p(
            np.maximum(df_clean["monetary_total"].to_numpy(dtype=float), 0.0)
        )
        raw_skewed_replaced.add("monetary_total")
    if "avg_basket_value" in df_clean.columns:
        df_clean["log_avg_basket_value"] = np.log1p(
            np.maximum(df_clean["avg_basket_value"].to_numpy(dtype=float), 0.0)
        )
        raw_skewed_replaced.add("avg_basket_value")

    exclude_non_features = {
        "client_id",
        "customer_id",
        treatment_col,
        outcome_col,
        "first_issue_date",
        "first_redeem_date",
        "treatment_datetime",
    } | raw_skewed_replaced
    post_cols = list(post_treatment_cols) if post_treatment_cols is not None else []
    if not post_cols and "semi_synthetic_mediator" in df_clean.columns:
        post_cols = ["semi_synthetic_mediator"]

    all_candidate_cols = [
        c
        for c in df_clean.columns
        if c not in exclude_non_features and c not in post_cols
    ]

    # Pre-treatment variables are all non-excluded columns not in post_cols
    pre_treatment_cols = all_candidate_cols

    # Core biasing candidates in retail RFM (using log-transformed monetary scale)
    preferred_biasing = [
        "recency_days",
        "tx_frequency",
        "log_monetary_total",
        "age",
    ]
    biasing_B = [c for c in preferred_biasing if c in pre_treatment_cols]
    if not biasing_B:
        biasing_B = pre_treatment_cols[: min(4, len(pre_treatment_cols))]

    return ThreeTierDataset(
        name="X5 RetailHero",
        df=df_clean.reset_index(drop=True),
        treatment_col=treatment_col,
        outcome_col=outcome_col,
        tier_pre_treatment=pre_treatment_cols,
        tier_post_treatment=post_cols,
        tier_treatment_only=[],
        biasing_covariates_B=biasing_B,
    )


