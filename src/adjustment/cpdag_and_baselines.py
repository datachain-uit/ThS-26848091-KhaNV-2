"""Generalized Adjustment Criterion on CPDAG/MPDAG (S4) and S5 SOTA Baselines.

Implements Week 7 requirements from Review-2026-11-07 & Review-2026-11-12:
- `cpdag_optimal_adjustment_set`: Generalized adjustment / amenability check and optimal
  adjustment set O(X, Y, G) on a CPDAG / MPDAG (Perković et al., JMLR 2018;
  Henckel, Perković & Maathuis, JRSS-B 2022), returning an explicit `unidentifiable` status
  when amenability or backdoor identifiability fails.
- `hte_feature_selection`: HTE-FS (Tran & Zheleva, KDD 2022) data-driven covariate selector
  retaining confounders, effect modifiers, and precision variables while filtering out instruments.
- `haggstrom_covariate_selection`: Häggström (Biometrics 2018) Markov-blanket data-driven
  confounder selector (IAMB / Q-hat algorithm).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Set
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, RidgeCV

from src.discovery.causal_discovery import (
    fisher_z_p_value,
    is_directed_edge,
    is_undirected_edge,
)


@dataclass
class AdjustmentResult:
    """Result of generalized adjustment criterion on a CPDAG / MPDAG."""

    identifiable: bool
    adjustment_set: List[str]
    status: str  # "identifiable" or "unidentifiable"
    reason: str
    causal_nodes: List[str] = field(default_factory=list)
    forbidden_set: List[str] = field(default_factory=list)


def _possible_descendants(cpdag: nx.DiGraph, start_nodes: Set[str]) -> Set[str]:
    """Return all possible descendants of `start_nodes` in a CPDAG/MPDAG
    (reachable via paths using directed `u -> v` or undirected `u - v` edges).
    """
    visited: Set[str] = set(start_nodes)
    stack = list(start_nodes)
    while stack:
        curr = stack.pop()
        for nxt in cpdag.successors(curr):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return visited


def _proper_possibly_directed_paths(
    cpdag: nx.DiGraph,
    x: str,
    y: str,
    max_depth: int = 12,
) -> List[List[str]]:
    """Enumerate all simple proper possibly directed paths from `x` to `y` in `cpdag`.
    In our representation, both `u -> v` and `u - v` have `(u, v) in cpdag.edges()`.
    """
    if x not in cpdag or y not in cpdag:
        return []
    return list(nx.all_simple_paths(cpdag, source=x, target=y, cutoff=max_depth))


def cpdag_optimal_adjustment_set(
    cpdag: nx.DiGraph,
    x: str,
    y: str,
) -> AdjustmentResult:
    """Generalized adjustment criterion & optimal adjustment set O(X, Y, G) on a CPDAG/MPDAG
    (Perković et al., JMLR 2018; Henckel, Perković & Maathuis, JRSS-B 2022).

    Returns `status="unidentifiable"` if:
    - The CPDAG is NOT amenable relative to `(x, y)` (i.e., some proper possibly directed path
      from `x` to `y` starts with an undirected edge `x - v`).
    - Or an undirected edge adjacent to `x` belongs to a non-causal path that cannot be blocked
      without conditioning on forbidden nodes.
    """
    if x not in cpdag or y not in cpdag:
        return AdjustmentResult(
            identifiable=False,
            adjustment_set=[],
            status="unidentifiable",
            reason=f"Treatment `{x}` or outcome `{y}` missing from CPDAG.",
        )

    pdp_list = _proper_possibly_directed_paths(cpdag, x, y)
    if not pdp_list:
        return AdjustmentResult(
            identifiable=True,
            adjustment_set=[],
            status="identifiable",
            reason="No possibly directed path from X to Y (structural effect is 0).",
            causal_nodes=[],
            forbidden_set=[x],
        )

    # 1. Amenability check: every proper possibly directed path from X to Y must begin with X -> v
    for path in pdp_list:
        first_step = path[1]
        if is_undirected_edge(cpdag, x, first_step):
            return AdjustmentResult(
                identifiable=False,
                adjustment_set=[],
                status="unidentifiable",
                reason=f"CPDAG is not amenable for ({x}, {y}): undirected edge {x} - {first_step} starts a possibly directed path to {y}.",
            )

    # 2. Causal nodes cn(X, Y) and forbidden set forb(X, Y) = {X} U possDe(cn(X, Y))
    cn: Set[str] = set().union(*(set(p[1:]) for p in pdp_list))
    forb: Set[str] = {x} | _possible_descendants(cpdag, cn)

    # 3. Check for any undirected edge incident to cn \ {y} that could orient into a cycle/ambiguous parent
    # In an amenable MPDAG, O = pa(cn(X, Y)) \ forb(X, Y) where pa are definite (directed) parents
    # Also include undirected neighbors of cn if not forbidden? Per Henckel et al. (2022) Theorem 3.10,
    # for any amenable MPDAG, every edge on a proper possibly directed path is directed, and
    # O(X, Y, G) = pa(cn(X, Y, G)) \ forb(X, Y, G) is valid and asymptotically optimal whenever
    # every undirected neighbor of X is not on an unblocked non-causal path.
    pa_cn: Set[str] = set()
    for v in cn:
        for u in cpdag.predecessors(v):
            if is_directed_edge(cpdag, u, v):
                pa_cn.add(u)
            elif is_undirected_edge(cpdag, u, v) and u not in forb:
                # Undirected neighbor of a causal node could be a parent in some DAG of the MEC
                pa_cn.add(u)

    o_set = sorted(pa_cn - forb)

    # 4. Verify generalized backdoor criterion on a conservative orientation of remaining undirected edges:
    # Build DAG-like mutilated graph removing definite outgoing edges of X along causal paths,
    # checking that O blocks all backdoor paths in the skeleton of definite directed edges.
    g_directed = nx.DiGraph()
    g_directed.add_nodes_from(cpdag.nodes())
    for u, v in cpdag.edges():
        if is_directed_edge(cpdag, u, v):
            g_directed.add_edge(u, v)

    # Remove outgoing edges of X
    g_mutilated = g_directed.copy()
    g_mutilated.remove_edges_from(list(g_directed.out_edges(x)))
    if not nx.is_d_separator(g_mutilated, {x}, {y}, set(o_set)):
        # Fall back to generalized adjust(X, Y, G) = possAn(cn) \ forb if pa(cn) didn't block
        # (can happen in non-maximal PDAGs); if still not blocking, mark unidentifiable.
        anc_y = nx.ancestors(g_mutilated, y) - forb
        if nx.is_d_separator(g_mutilated, {x}, {y}, anc_y):
            o_set = sorted(anc_y)
        else:
            return AdjustmentResult(
                identifiable=False,
                adjustment_set=[],
                status="unidentifiable",
                reason="No valid non-forbidden adjustment set blocks all non-causal paths.",
                causal_nodes=sorted(cn),
                forbidden_set=sorted(forb),
            )

    return AdjustmentResult(
        identifiable=True,
        adjustment_set=o_set,
        status="identifiable",
        reason="CPDAG is amenable and O-set satisfies generalized adjustment criterion.",
        causal_nodes=sorted(cn),
        forbidden_set=sorted(forb),
    )


def hte_feature_selection(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    candidate_cols: List[str],
    alpha_ci: float = 0.05,
    rel_coef_threshold: float = 0.05,
    seed: int = 42,
) -> List[str]:
    """S5 Baseline: HTE-FS (Tran & Zheleva, KDD 2022) — Data-driven feature selection
    for Heterogeneous Treatment Effect estimation under structure uncertainty.

    Selects covariates that predict the outcome Y in either arm (T=1 or T=0) or modify
    the treatment effect (|beta_1 - beta_0|), then prunes pure instruments that are
    conditionally independent of Y given T and the remaining selected outcome predictors.
    """
    if not candidate_cols:
        return []

    X_raw = df[candidate_cols].to_numpy(dtype=float)
    t = df[treatment_col].to_numpy(dtype=int)
    y = df[outcome_col].to_numpy(dtype=float)

    means = np.mean(X_raw, axis=0)
    stds = np.std(X_raw, axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    X_std = (X_raw - means) / stds

    # Step 1: Arm-specific regularized outcome regressions (captures main effects + HTE modifiers)
    mask1 = t == 1
    mask0 = t == 0
    if np.sum(mask1) < 20 or np.sum(mask0) < 20:
        return []

    m1 = LassoCV(cv=5, random_state=seed, max_iter=5000).fit(X_std[mask1], y[mask1])
    m0 = LassoCV(cv=5, random_state=seed, max_iter=5000).fit(X_std[mask0], y[mask0])

    # Relevance score = max(|beta_1|, |beta_0|, |beta_1 - beta_0|)
    rel_scores = np.maximum.reduce([np.abs(m1.coef_), np.abs(m0.coef_), np.abs(m1.coef_ - m0.coef_)])
    max_score = float(np.max(rel_scores))
    if max_score < 1e-8:
        # Fall back to RidgeCV if LassoCV shrunk everything to 0 on rare binary outcomes
        r1 = RidgeCV(alphas=np.logspace(-2, 3, 10)).fit(X_std[mask1], y[mask1])
        r0 = RidgeCV(alphas=np.logspace(-2, 3, 10)).fit(X_std[mask0], y[mask0])
        rel_scores = np.maximum.reduce([np.abs(r1.coef_), np.abs(r0.coef_), np.abs(r1.coef_ - r0.coef_)])
        max_score = float(np.max(rel_scores))
        if max_score < 1e-8:
            return []

    selected_idx = [i for i, sc in enumerate(rel_scores) if sc >= rel_coef_threshold * max_score]
    if not selected_idx:
        return []

    # Step 2: Conditional independence pruning against pure instruments (Y _|_ X_j | T, S \ {X_j})
    all_mat = np.column_stack([X_std, t.astype(float), y])
    corr = np.corrcoef(all_mat, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    t_idx = len(candidate_cols)
    y_idx = len(candidate_cols) + 1
    n = len(df)

    pruned: List[int] = list(selected_idx)
    changed = True
    while changed and pruned:
        changed = False
        for j in list(pruned):
            cond = [t_idx] + [k for k in pruned if k != j]
            p_val = fisher_z_p_value(corr, n, j, y_idx, cond)
            if p_val > alpha_ci:
                pruned.remove(j)
                changed = True

    return sorted(candidate_cols[i] for i in pruned)


def haggstrom_covariate_selection(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    candidate_cols: List[str],
    alpha: float = 0.05,
) -> List[str]:
    """S5 Baseline: Häggström (Biometrics, 2018) data-driven confounder selection (Q-hat).

    Estimates the Markov blanket of the outcome Y excluding treatment T (MB(Y) \\ {T})
    among candidate covariates via Incremental Association Markov Blanket (IAMB):
    - Growing phase: greedily adds the covariate with smallest conditional independence
      p-value with Y given S U {T} while p < alpha.
    - Shrinking phase: removes any covariate in S that is conditionally independent of Y
      given (S \\ {X_j}) U {T} at significance level alpha.
    Provably retains confounders and precision variables while dropping pure instruments.
    """
    if not candidate_cols:
        return []

    X_raw = df[candidate_cols].to_numpy(dtype=float)
    t = df[treatment_col].to_numpy(dtype=float)
    y = df[outcome_col].to_numpy(dtype=float)
    n = len(df)
    p = len(candidate_cols)

    all_mat = np.column_stack([X_raw, t, y])
    stds = np.std(all_mat, axis=0)
    stds = np.where(stds < 1e-10, 1.0, stds)
    Z = (all_mat - np.mean(all_mat, axis=0)) / stds
    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    t_idx = p
    y_idx = p + 1

    # Growing phase
    mb: List[int] = []
    while True:
        best_p = alpha
        best_cand: Optional[int] = None
        cond = [t_idx] + mb
        for j in range(p):
            if j in mb:
                continue
            pv = fisher_z_p_value(corr, n, j, y_idx, cond)
            if pv < best_p:
                best_p = pv
                best_cand = j
        if best_cand is None:
            break
        mb.append(best_cand)

    # Shrinking phase
    changed = True
    while changed and mb:
        changed = False
        for j in list(mb):
            cond = [t_idx] + [k for k in mb if k != j]
            pv = fisher_z_p_value(corr, n, j, y_idx, cond)
            if pv >= alpha:
                mb.remove(j)
                changed = True

    return sorted(candidate_cols[i] for i in mb)
