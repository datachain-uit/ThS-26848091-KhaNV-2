"""Unit tests for Week 7 components:
- Generalized adjustment criterion on CPDAG/MPDAG with explicit `unidentifiable` status (S4)
- Tiered Causal Discovery (PC, GES, BOSS) across background knowledge levels K0, K1, K2
- S5 SOTA baselines: HTE-FS (Tran & Zheleva, 2022) and Häggström (2018)
"""

import networkx as nx
import numpy as np
import pandas as pd

from src.adjustment.cpdag_and_baselines import (
    cpdag_optimal_adjustment_set,
    haggstrom_covariate_selection,
    hte_feature_selection,
)
from src.discovery.causal_discovery import (
    build_hillstrom_tier_spec,
    dag_to_cpdag,
    run_tiered_boss,
    run_tiered_ges,
    run_tiered_pc,
)


def _make_causal_discovery_df(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    C = rng.normal(0, 1, size=n)  # Confounder: C -> T, C -> Y
    P = rng.normal(0, 1, size=n)  # Precision: P -> Y
    I = rng.normal(0, 1, size=n)  # Pure instrument: I -> T
    T = 0.8 * C + 0.9 * I + rng.normal(0, 0.7, size=n)
    M = 1.0 * T + 0.4 * C + rng.normal(0, 0.6, size=n)  # Post-treatment mediator
    Y = 0.6 * T + 0.9 * M + 0.8 * C + 0.9 * P + rng.normal(0, 0.6, size=n)
    return pd.DataFrame({"C": C, "P": P, "I": I, "T": T, "M": M, "Y": Y})


def test_cpdag_generalized_adjustment_amenable_and_unidentifiable():
    """Verify CPDAG O-set returns exact O-set when amenable, and `unidentifiable` when non-amenable."""
    # 1. Amenable MPDAG: C -> T, C -> Y, P -> Y, I -> T, T -> M -> Y, plus undirected C - P
    g = nx.DiGraph([("C", "T"), ("C", "Y"), ("P", "Y"), ("I", "T"), ("T", "M"), ("M", "Y")])
    g.add_edge("C", "P")
    g.add_edge("P", "C")  # undirected C - P
    res = cpdag_optimal_adjustment_set(g, "T", "Y")
    assert res.identifiable is True
    assert res.status == "identifiable"
    assert res.adjustment_set == ["C", "P"]
    assert "M" in res.forbidden_set
    assert "I" not in res.adjustment_set

    # 2. Non-amenable CPDAG: undirected edge T - M on possibly directed path T - M -> Y
    g_non_amen = nx.DiGraph([("C", "T"), ("C", "Y"), ("M", "Y")])
    g_non_amen.add_edge("T", "M")
    g_non_amen.add_edge("M", "T")
    res_bad = cpdag_optimal_adjustment_set(g_non_amen, "T", "Y")
    assert res_bad.identifiable is False
    assert res_bad.status == "unidentifiable"
    assert res_bad.adjustment_set == []

    # 3. Non-amenable CPDAG: undirected edge T - Y directly
    g_ty = nx.DiGraph([("T", "Y"), ("Y", "T")])
    res_ty = cpdag_optimal_adjustment_set(g_ty, "T", "Y")
    assert res_ty.identifiable is False
    assert res_ty.status == "unidentifiable"


def test_dag_to_cpdag_preserves_v_structures_and_tier_knowledge():
    """Verify dag_to_cpdag leaves unshielded non-colliders undirected under K0
    but directs them under K2 background knowledge.
    """
    dag = nx.DiGraph([("T", "M"), ("M", "Y")])
    cpdag_k0 = dag_to_cpdag(dag, forbidden_edges=set())
    # In Markov equivalence class of T -> M -> Y without background knowledge, edges are undirected
    assert cpdag_k0.has_edge("T", "M") and cpdag_k0.has_edge("M", "T")
    res_k0 = cpdag_optimal_adjustment_set(cpdag_k0, "T", "Y")
    assert res_k0.status == "unidentifiable"

    # With K2 knowledge forbidding backward edges (M, T) and (Y, M), edges become directed
    cpdag_k2 = dag_to_cpdag(dag, forbidden_edges={("M", "T"), ("Y", "M"), ("Y", "T")})
    assert cpdag_k2.has_edge("T", "M") and not cpdag_k2.has_edge("M", "T")
    res_k2 = cpdag_optimal_adjustment_set(cpdag_k2, "T", "Y")
    assert res_k2.status == "identifiable"
    assert res_k2.adjustment_set == []


def test_tiered_pc_ges_boss_recover_valid_oset_under_k2():
    """Verify PC, GES, and BOSS recover amenable CPDAGs with valid O-sets (keeping C, P;
    excluding instrument I and post-treatment mediator M) under K2 temporal tiers.
    """
    df = _make_causal_discovery_df(n=3000, seed=2026)
    cols = ["C", "P", "I", "T", "M", "Y"]
    spec_k2 = build_hillstrom_tier_spec(
        pre_treatment_cols=["C", "P", "I"],
        treatment_col="T",
        mediator_col="M",
        outcome_col="Y",
        knowledge_level="K2",
    )
    forb_k2 = spec_k2.get_forbidden_by_tiers()

    for name, fn in [
        ("PC", lambda: run_tiered_pc(df, cols, forbidden_edges=forb_k2, alpha=0.01)),
        ("GES", lambda: run_tiered_ges(df, cols, forbidden_edges=forb_k2)),
        ("BOSS", lambda: run_tiered_boss(df, cols, forbidden_edges=forb_k2, n_restarts=2, seed=42)),
    ]:
        cpdag = fn()
        adj = cpdag_optimal_adjustment_set(cpdag, "T", "Y")
        assert adj.identifiable is True, f"{name} under K2 should be identifiable: {adj.reason}"
        assert "C" in adj.adjustment_set, f"{name} missed confounder C: {adj.adjustment_set}"
        assert "P" in adj.adjustment_set, f"{name} missed precision P: {adj.adjustment_set}"
        assert "M" not in adj.adjustment_set, f"{name} leaked mediator M: {adj.adjustment_set}"
        assert "I" not in adj.adjustment_set, f"{name} included pure instrument I: {adj.adjustment_set}"

    # Verify K0 and K1 also execute cleanly without error
    spec_k0 = build_hillstrom_tier_spec(["C", "P", "I"], "T", "M", "Y", knowledge_level="K0")
    spec_k1 = build_hillstrom_tier_spec(["C", "P", "I"], "T", "M", "Y", knowledge_level="K1")
    g_k0 = run_tiered_pc(df, cols, forbidden_edges=spec_k0.get_forbidden_by_tiers(), alpha=0.01)
    g_k1 = run_tiered_ges(df, cols, forbidden_edges=spec_k1.get_forbidden_by_tiers())
    assert set(g_k0.nodes()) == set(cols)
    assert set(g_k1.nodes()) == set(cols)


def test_hte_fs_and_haggstrom_frequency():
    """Verify HTE-FS (Tran & Zheleva, 2022) and Häggström (2018) retain confounders C,
    precision P, and HTE modifiers while excluding pure instruments I across 20 runs.
    """
    n_runs = 20
    hte_counts = {"C": 0, "P": 0, "H": 0, "I": 0}
    hag_counts = {"C": 0, "P": 0, "I": 0}

    for i in range(n_runs):
        rng = np.random.default_rng(500 + i)
        n = 2000
        C = rng.normal(0, 1, size=n)
        P = rng.normal(0, 1, size=n)
        H = rng.normal(0, 1, size=n)  # Pure HTE modifier (affects Y only when T=1)
        I = rng.normal(0, 1, size=n)
        logit_t = 0.8 * C + 1.0 * I
        t = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_t)), size=n)
        y = 0.8 * t + 1.0 * t * H + 1.1 * C + 1.0 * P + rng.normal(0, 0.6, size=n)
        df = pd.DataFrame({"C": C, "P": P, "H": H, "I": I, "treatment": t, "outcome": y})

        sel_hte = hte_feature_selection(df, "treatment", "outcome", ["C", "P", "H", "I"], seed=42 + i)
        sel_hag = haggstrom_covariate_selection(df, "treatment", "outcome", ["C", "P", "I"], alpha=0.05)

        for k in hte_counts:
            hte_counts[k] += int(k in sel_hte)
        for k in hag_counts:
            hag_counts[k] += int(k in sel_hag)

    assert hte_counts["C"] / n_runs >= 0.95
    assert hte_counts["P"] / n_runs >= 0.85
    assert hte_counts["H"] / n_runs >= 0.90
    assert hte_counts["I"] / n_runs <= 0.15

    assert hag_counts["C"] / n_runs >= 0.95
    assert hag_counts["P"] / n_runs >= 0.85
    assert hag_counts["I"] / n_runs <= 0.15
