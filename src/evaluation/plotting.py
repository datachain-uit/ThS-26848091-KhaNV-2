"""Publication-ready visualization utilities for thesis & paper figures."""

from pathlib import Path
from typing import Dict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_STRATEGY_ORDER = [
    "S0",
    "S1",
    "S1_LEAK",
    "S2",
    "S3",
    "S4_PC_K2",
    "S4_GES_K2",
    "S4_BOSS_K2",
    "S4_GES_K1",
    "S5_OAL",
    "S5_HTE_FS",
    "S5_HAGGSTROM",
    "S6",
]


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_ate_bias_rmse_panels(
    hillstrom_morris_df: pd.DataFrame,
    x5_morris_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Figure 1: Signed Bias (+/- 1.96 MCSE) and RMSE across strategies and beta for Hillstrom & X5."""
    out_p = Path(out_path)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    datasets = [
        ("Hillstrom (Mens E-Mail / conversion)", hillstrom_morris_df),
        ("X5 RetailHero (target)", x5_morris_df),
    ]
    betas = sorted(set(hillstrom_morris_df["beta"].unique()) & set(x5_morris_df["beta"].unique()))
    colors = ["#2563EB", "#D97706", "#DC2626"]

    for row_idx, (title, df) in enumerate(datasets):
        df_plot = df[~df["strategy"].str.endswith("_DML")].copy()
        ordered = [s for s in _STRATEGY_ORDER if s in set(df_plot["strategy"])]
        x = np.arange(len(ordered))
        width = 0.25

        ax_bias = axes[row_idx, 0]
        ax_rmse = axes[row_idx, 1]
        ax_bias.axhline(0.0, color="#111827", linestyle="--", linewidth=1.0)

        for b_idx, beta in enumerate(betas):
            sub = df_plot[df_plot["beta"] == beta].set_index("strategy").reindex(ordered)
            offset = (b_idx - (len(betas) - 1) / 2.0) * width
            c = colors[b_idx % len(colors)]
            ax_bias.errorbar(
                x + offset,
                sub["bias"],
                yerr=1.96 * sub["mcse_bias"],
                fmt="o",
                capsize=3,
                color=c,
                label=f"beta={beta}",
            )
            ax_rmse.bar(
                x + offset,
                sub["rmse"],
                width=width,
                color=c,
                alpha=0.85,
                label=f"beta={beta}",
            )

        ax_bias.set_title(f"{title} — Signed Bias (+/- 1.96 MCSE)", fontsize=10.5, fontweight="bold")
        ax_rmse.set_title(f"{title} — RMSE", fontsize=10.5, fontweight="bold")
        ax_bias.set_ylabel("Signed Bias")
        ax_rmse.set_ylabel("RMSE")
        for ax in (ax_bias, ax_rmse):
            ax.set_xticks(x)
            ax.set_xticklabels(ordered, rotation=32, ha="right", fontsize=8.5)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(fontsize=8, frameon=True)

    _save_fig(fig, out_p)


def plot_knowledge_tiers_identifiability(
    hillstrom_bench_morris: pd.DataFrame,
    x5_semi_h1_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Figure 2: Identifiability & Signed Bias across Background Knowledge tiers K0 -> K1 -> K2."""
    out_p = Path(out_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)

    # Panel A: Hillstrom beta=1.0 S1 vs K1 vs K2
    sub_h = hillstrom_bench_morris[
        (hillstrom_bench_morris["beta"] == 1.0)
        & (hillstrom_bench_morris["strategy"].isin(["S1", "S4_GES_K1", "S4_PC_K2", "S4_GES_K2", "S4_BOSS_K2", "S3"]))
    ].copy()
    order_h = [s for s in ["S1", "S4_GES_K1", "S4_PC_K2", "S4_GES_K2", "S4_BOSS_K2", "S3"] if s in set(sub_h["strategy"])]
    sub_h = sub_h.set_index("strategy").reindex(order_h)
    x_h = np.arange(len(order_h))
    bars = axes[0].bar(x_h, sub_h["identifiable_rate"] * 100.0, color=["#DC2626", "#F59E0B", "#10B981", "#059669", "#047857", "#1D4ED8"])
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Identifiable Rate (%)")
    axes[0].set_title("Hillstrom (beta=1.0): Identifiability & Bias across Tiers", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x_h)
    axes[0].set_xticklabels(order_h, rotation=25, ha="right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    for bar, (_, row) in zip(bars, sub_h.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"bias={row['bias']:+.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel B: X5 semi-synthetic mediator check (H1)
    order_x = [s for s in ["S1_LEAK", "S4_GES_K1", "S2", "S4_PC_K2", "S4_GES_K2"] if s in set(x5_semi_h1_df["strategy"])]
    sub_x = x5_semi_h1_df.set_index("strategy").reindex(order_x)
    x_x = np.arange(len(order_x))
    axes[1].axhline(0.0, color="#111827", linestyle="--", linewidth=1.0)
    axes[1].errorbar(
        x_x,
        sub_x["bias"],
        yerr=1.96 * sub_x["mcse_bias"],
        fmt="s",
        color="#1D4ED8",
        ecolor="#1E3A8A",
        capsize=4,
        markersize=7,
    )
    axes[1].set_title("X5 Semi-Synthetic Mediator (beta=1.0): Post-Treatment Bias vs K1/K2", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Signed Bias (+/- 1.96 MCSE)")
    axes[1].set_xticks(x_x)
    axes[1].set_xticklabels(order_x, rotation=25, ha="right", fontsize=8.5)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    _save_fig(fig, out_p)


def plot_cate_holdout_comparison(
    cate_summary_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Figure 3: Multi-split Holdout Qini (+/- SE) across High-Signal Configurations (H3)."""
    out_p = Path(out_path)
    sub = cate_summary_df[
        (cate_summary_df["beta"] == 1.0) & (cate_summary_df["estimator"] == "DRLearner")
    ].copy()
    configs = list(sub[["dataset", "outcome"]].drop_duplicates().itertuples(index=False, name=None))
    n_cfg = len(configs)
    fig, axes = plt.subplots(1, n_cfg, figsize=(4.2 * n_cfg, 4.6), constrained_layout=True)
    if n_cfg == 1:
        axes = [axes]

    for ax, (ds_name, outcome) in zip(axes, configs):
        part = sub[(sub["dataset"] == ds_name) & (sub["outcome"] == outcome)]
        order = [s for s in ["S0", "S1", "S2", "S3", "S4_PC_K2", "S4_GES_K2", "S5_OAL", "S5_HTE_FS", "S6"] if s in set(part["strategy"])]
        part = part.set_index("strategy").reindex(order)
        x = np.arange(len(order))
        bar_colors = ["#DC2626" if s == "S1" else ("#059669" if s.startswith("S4") else "#2563EB") for s in order]
        ax.bar(x, part["mean_qini"], yerr=part["se_qini"], capsize=3, color=bar_colors, alpha=0.88)
        ax.axhline(0.0, color="#111827", linestyle="--", linewidth=0.9)
        ax.set_title(f"{ds_name}\n({outcome}, Holdout Qini)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Mean Qini (+/- SE)")
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=32, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    _save_fig(fig, out_p)


def plot_critical_difference_diagram(
    ranks_df: pd.DataFrame,
    cd_info: Dict[str, float],
    out_path: str | Path,
) -> None:
    """Figure 4: Friedman-Nemenyi Mean Rank & Critical Difference plot for Hypothesis H4."""
    out_p = Path(out_path)
    df_sorted = ranks_df.sort_values("mean_rank", ascending=True).reset_index(drop=True)
    cd = float(cd_info["cd_alpha_05"])
    k = len(df_sorted)

    fig, ax = plt.subplots(figsize=(9.5, 4.4), constrained_layout=True)
    y = np.arange(k)[::-1]
    colors = ["#059669" if s.startswith("S4") or s == "S3" else ("#DC2626" if s == "S1" else "#2563EB") for s in df_sorted["strategy"]]
    ax.barh(y, df_sorted["mean_rank"], color=colors, height=0.55, alpha=0.9)

    best_rank = float(df_sorted["mean_rank"].iloc[0])
    ax.axvline(best_rank + cd, color="#111827", linestyle="--", linewidth=1.3, label=f"Best + CD(0.05) = {best_rank + cd:.2f} (CD={cd:.2f})")

    for yi, (_, row) in zip(y, df_sorted.iterrows()):
        ax.text(row["mean_rank"] + 0.08, yi, f"{row['mean_rank']:.2f}", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(df_sorted["strategy"], fontsize=9.5)
    ax.set_xlim(0, k + 1.0)
    ax.set_xlabel("Average Friedman Rank across Evaluation Blocks (Lower is Better)")
    ax.set_title(
        f"Hypothesis H4: Friedman Mean Ranks (chi2={cd_info['friedman_stat']:.2f}, p={cd_info['friedman_p']:.2e}, N={int(cd_info['n_blocks'])})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    _save_fig(fig, out_p)

