"""Tiered Causal Discovery algorithms (PC, GES, BOSS) with Background Knowledge K0-K2.

Implements Week 7 requirements from Review-2026-11-07 & Review-2026-11-12:
- Background knowledge levels K0 (no temporal knowledge), K1 (partial temporal knowledge),
  and K2 (full temporal tier ordering).
- Constraint-based discovery: Tiered PC with Fisher-z conditional independence tests
  and Meek orientation rules R1-R4 producing an MPDAG/CPDAG.
- Score-based discovery: Tiered GES (Chickering, 2002) and Tiered BOSS
  (Best Order Score Search; Andrews et al., UAI 2023) using Gaussian BIC score,
  converted to an MPDAG/CPDAG respecting background knowledge.
"""

from itertools import combinations
import math
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import networkx as nx
import numpy as np
import pandas as pd

from src.discovery.tiered_discovery import TemporalTierSpec


Edge = Tuple[str, str]


def build_hillstrom_tier_spec(
    pre_treatment_cols: List[str],
    treatment_col: str = "treatment",
    mediator_col: Optional[str] = "visit",
    outcome_col: str = "conversion",
    knowledge_level: str = "K2",
) -> TemporalTierSpec:
    """Build TemporalTierSpec for Hillstrom under Background Knowledge level K0, K1, or K2.

    - K0: No temporal constraints (all edges allowed in either direction).
    - K1: Partial temporal knowledge — demographics (Tier 0) cannot be caused by later variables,
          and outcome Y is a terminal sink (cannot cause any variable), while the timing of
          post-treatment candidate `visit` relative to `treatment` is left unknown for discovery.
    - K2: Full temporal tier ordering:
          Tier 0 (demographics) < Tier 1 (pre-treatment RFM) < Tier 2 (treatment)
          < Tier 3 (post-treatment mediator) < Tier 4 (outcome).
    """
    level = knowledge_level.upper()
    demo_prefixes = ("zip_code", "channel", "newbie")
    tier_map: Dict[str, int] = {}
    for col in pre_treatment_cols:
        is_demo = any(col == p or col.startswith(f"{p}_") for p in demo_prefixes)
        tier_map[col] = 0 if is_demo else 1
    tier_map[treatment_col] = 2
    if mediator_col:
        tier_map[mediator_col] = 3
    tier_map[outcome_col] = 4

    all_nodes = list(tier_map.keys())
    if level == "K0":
        return TemporalTierSpec(
            tier_map={n: 0 for n in all_nodes},
            required_edges=[],
            forbidden_edges=[],
        )

    if level == "K1":
        # Partial knowledge: Y is sink, demographics (Tier 0) have no incoming edges from non-demo,
        # and Tier 1 pre-treatment cannot be caused by Y. Timing between T and mediator is UNKNOWN.
        partial_tiers: Dict[str, int] = {}
        for col in pre_treatment_cols:
            is_demo = any(col == p or col.startswith(f"{p}_") for p in demo_prefixes)
            partial_tiers[col] = 0 if is_demo else 1
        partial_tiers[treatment_col] = 1
        if mediator_col:
            partial_tiers[mediator_col] = 1
        partial_tiers[outcome_col] = 2
        return TemporalTierSpec(
            tier_map=partial_tiers,
            required_edges=[],
            forbidden_edges=[],
        )

    if level == "K2":
        return TemporalTierSpec(
            tier_map=tier_map,
            required_edges=[],
            forbidden_edges=[],
        )

    raise ValueError(f"Unknown background knowledge level: {knowledge_level}. Expected K0, K1, or K2.")


def build_x5_tier_spec(
    pre_treatment_cols: List[str],
    treatment_col: str = "treatment_flg",
    mediator_col: Optional[str] = None,
    outcome_col: str = "target",
    knowledge_level: str = "K2",
) -> TemporalTierSpec:
    """Build TemporalTierSpec for X5 RetailHero under Background Knowledge level K0, K1, or K2."""
    level = knowledge_level.upper()
    tier_map: Dict[str, int] = {}
    for col in pre_treatment_cols:
        is_demo = col == "age" or col.startswith("gender_")
        tier_map[col] = 0 if is_demo else 1
    tier_map[treatment_col] = 2
    if mediator_col:
        tier_map[mediator_col] = 3
    tier_map[outcome_col] = 4

    all_nodes = list(tier_map.keys())
    if level == "K0":
        return TemporalTierSpec(
            tier_map={n: 0 for n in all_nodes},
            required_edges=[],
            forbidden_edges=[],
        )

    if level == "K1":
        partial_tiers: Dict[str, int] = {}
        for col in pre_treatment_cols:
            is_demo = col == "age" or col.startswith("gender_")
            partial_tiers[col] = 0 if is_demo else 1
        partial_tiers[treatment_col] = 1
        if mediator_col:
            partial_tiers[mediator_col] = 1
        partial_tiers[outcome_col] = 2
        return TemporalTierSpec(
            tier_map=partial_tiers,
            required_edges=[],
            forbidden_edges=[],
        )

    if level == "K2":
        return TemporalTierSpec(
            tier_map=tier_map,
            required_edges=[],
            forbidden_edges=[],
        )

    raise ValueError(f"Unknown background knowledge level: {knowledge_level}. Expected K0, K1, or K2.")


def is_directed_edge(g: nx.DiGraph, u: str, v: str) -> bool:
    """Return True iff `u -> v` is directed in PDAG/CPDAG `g`."""
    return g.has_edge(u, v) and not g.has_edge(v, u)


def is_undirected_edge(g: nx.DiGraph, u: str, v: str) -> bool:
    """Return True iff `u - v` is undirected in PDAG/CPDAG `g`."""
    return g.has_edge(u, v) and g.has_edge(v, u)


def is_adjacent(g: nx.DiGraph, u: str, v: str) -> bool:
    """Return True iff `u` and `v` are adjacent (directed or undirected) in `g`."""
    return g.has_edge(u, v) or g.has_edge(v, u)


def _would_create_directed_cycle(g: nx.DiGraph, u: str, v: str) -> bool:
    """Check whether orienting `u -> v` creates a directed cycle among directed edges of `g`."""
    # BFS along directed edges only from v to see if u is reachable
    visited: Set[str] = {v}
    stack = [v]
    while stack:
        curr = stack.pop()
        if curr == u:
            return True
        for nxt in g.successors(curr):
            if is_directed_edge(g, curr, nxt) and nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return False


def _orient_edge(g: nx.DiGraph, u: str, v: str, forbidden: Set[Edge]) -> bool:
    """Orient undirected edge `u - v` as `u -> v` if permitted by `forbidden` and acyclicity."""
    if not is_undirected_edge(g, u, v):
        return False
    if (u, v) in forbidden:
        return False
    if _would_create_directed_cycle(g, u, v):
        return False
    g.remove_edge(v, u)
    return True


def apply_meek_rules(
    pdag: nx.DiGraph,
    forbidden_edges: Optional[Iterable[Edge]] = None,
) -> nx.DiGraph:
    """Apply background knowledge and Meek's orientation rules R1-R4 until convergence."""
    g = pdag.copy()
    forbidden: Set[Edge] = set(forbidden_edges) if forbidden_edges else set()
    nodes = list(g.nodes())

    # Step 0: Enforce background knowledge on undirected edges
    for u in nodes:
        for v in list(g.successors(u)):
            if is_undirected_edge(g, u, v) and (v, u) in forbidden and (u, v) not in forbidden:
                _orient_edge(g, u, v, forbidden)

    changed = True
    while changed:
        changed = False
        for a in nodes:
            for b in list(g.successors(a)):
                if not is_undirected_edge(g, a, b):
                    continue

                # R1: c -> a - b with c not adjacent to b => a -> b
                r1_hit = any(
                    is_directed_edge(g, c, a) and not is_adjacent(g, c, b)
                    for c in g.predecessors(a)
                )
                if r1_hit and _orient_edge(g, a, b, forbidden):
                    changed = True
                    continue

                # R2: a -> c -> b and a - b => a -> b
                r2_hit = any(
                    is_directed_edge(g, a, c) and is_directed_edge(g, c, b)
                    for c in g.successors(a)
                )
                if r2_hit and _orient_edge(g, a, b, forbidden):
                    changed = True
                    continue

                # R3: a - c -> b and a - d -> b with c, d non-adjacent => a -> b
                cands = [
                    c
                    for c in g.successors(a)
                    if c != b and is_undirected_edge(g, a, c) and is_directed_edge(g, c, b)
                ]
                r3_hit = False
                for i in range(len(cands)):
                    for j in range(i + 1, len(cands)):
                        if not is_adjacent(g, cands[i], cands[j]):
                            r3_hit = True
                            break
                    if r3_hit:
                        break
                if r3_hit and _orient_edge(g, a, b, forbidden):
                    changed = True
                    continue

                # R4: a - c -> d -> b with c, b non-adjacent and a adjacent to d => a -> b
                r4_hit = False
                for c in g.successors(a):
                    if c == b or not is_undirected_edge(g, a, c) or is_adjacent(g, c, b):
                        continue
                    for d in g.successors(c):
                        if d != a and d != b and is_directed_edge(g, c, d) and is_directed_edge(g, d, b) and is_adjacent(g, a, d):
                            r4_hit = True
                            break
                    if r4_hit:
                        break
                if r4_hit and _orient_edge(g, a, b, forbidden):
                    changed = True
                    continue

    return g


def dag_to_cpdag(
    dag: nx.DiGraph,
    forbidden_edges: Optional[Iterable[Edge]] = None,
) -> nx.DiGraph:
    """Convert a DAG into its maximally oriented PDAG (CPDAG / MPDAG) given background knowledge."""
    forbidden: Set[Edge] = set(forbidden_edges) if forbidden_edges else set()
    pdag = nx.DiGraph()
    pdag.add_nodes_from(dag.nodes())

    # Start with undirected skeleton
    for u, v in dag.edges():
        pdag.add_edge(u, v)
        pdag.add_edge(v, u)

    # Orient all unshielded v-structures u -> z <- v
    for z in dag.nodes():
        parents = list(dag.predecessors(z))
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                u, v = parents[i], parents[j]
                if not dag.has_edge(u, v) and not dag.has_edge(v, u):
                    _orient_edge(pdag, u, z, forbidden)
                    _orient_edge(pdag, v, z, forbidden)

    return apply_meek_rules(pdag, forbidden_edges=forbidden)


def fisher_z_p_value(
    corr_matrix: np.ndarray,
    n: int,
    i: int,
    j: int,
    cond_indices: Sequence[int],
) -> float:
    """Two-sided Fisher-z conditional independence p-value from sample correlation matrix."""
    if len(cond_indices) == 0:
        r = float(corr_matrix[i, j])
    else:
        idx = [i, j] + list(cond_indices)
        sub = corr_matrix[np.ix_(idx, idx)]
        prec = np.linalg.pinv(sub)
        denom = np.sqrt(max(prec[0, 0] * prec[1, 1], 1e-12))
        r = float(-prec[0, 1] / denom)

    r = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
    dof = max(n - len(cond_indices) - 3, 1)
    z = 0.5 * np.sqrt(dof) * np.log((1.0 + r) / (1.0 - r))
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _standardize_df(df: pd.DataFrame, cols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = df[cols].to_numpy(dtype=float)
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds = np.where(stds < 1e-10, 1.0, stds)
    Z = (X - means) / stds
    cov = np.nan_to_num((Z.T @ Z) / len(Z), nan=0.0)
    corr = cov.copy()
    np.fill_diagonal(corr, 1.0)
    return Z, corr, cov


def run_tiered_pc(
    df: pd.DataFrame,
    cols: List[str],
    forbidden_edges: Optional[Iterable[Edge]] = None,
    alpha: float = 0.05,
    max_cond_size: int = 3,
) -> nx.DiGraph:
    """Tiered PC algorithm producing an MPDAG/CPDAG respecting background knowledge."""
    forbidden: Set[Edge] = set(forbidden_edges) if forbidden_edges else set()
    n = len(df)
    p = len(cols)
    _, corr, _ = _standardize_df(df, cols)

    # Complete undirected graph initially
    adj: Dict[int, Set[int]] = {i: set(range(p)) - {i} for i in range(p)}
    # Remove pairs where BOTH directions are forbidden
    for i in range(p):
        for j in range(i + 1, p):
            if (cols[i], cols[j]) in forbidden and (cols[j], cols[i]) in forbidden:
                adj[i].discard(j)
                adj[j].discard(i)

    sep_sets: Dict[Tuple[int, int], Set[int]] = {}
    for cond_size in range(max_cond_size + 1):
        # Snapshot adjacencies for order-independent (PC-stable) skeleton
        adj_snapshot = {i: set(adj[i]) for i in range(p)}
        for i in range(p):
            for j in list(adj_snapshot[i]):
                if j <= i or j not in adj[i]:
                    continue
                # Tiered PC conditioning restriction (Andrews et al., 2020; Bang & Didelez, 2023):
                # Never condition on nodes strictly in the future of both i and j
                # (i.e., w where both (w -> i) and (w -> j) are forbidden by temporal background knowledge).
                def _allowed_cond(w_idx: int) -> bool:
                    w_name = cols[w_idx]
                    return not ((w_name, cols[i]) in forbidden and (w_name, cols[j]) in forbidden)

                nbrs_i = sorted(w for w in (adj_snapshot[i] - {j}) if _allowed_cond(w))
                nbrs_j = sorted(w for w in (adj_snapshot[j] - {i}) if _allowed_cond(w))
                cand_sets = []
                if len(nbrs_i) >= cond_size:
                    cand_sets.extend(combinations(nbrs_i, cond_size))
                if len(nbrs_j) >= cond_size:
                    cand_sets.extend(combinations(nbrs_j, cond_size))

                separated = False
                seen: Set[Tuple[int, ...]] = set()
                for s_tuple in cand_sets:
                    if s_tuple in seen:
                        continue
                    seen.add(s_tuple)
                    p_val = fisher_z_p_value(corr, n, i, j, s_tuple)
                    if p_val > alpha:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sep_sets[(i, j)] = set(s_tuple)
                        sep_sets[(j, i)] = set(s_tuple)
                        separated = True
                        break
                if separated:
                    continue

    # Build undirected skeleton graph
    pdag = nx.DiGraph()
    pdag.add_nodes_from(cols)
    for i in range(p):
        for j in adj[i]:
            pdag.add_edge(cols[i], cols[j])

    # Apply background knowledge first
    for i in range(p):
        for j in range(i + 1, p):
            u, v = cols[i], cols[j]
            if is_undirected_edge(pdag, u, v):
                if (v, u) in forbidden and (u, v) not in forbidden:
                    _orient_edge(pdag, u, v, forbidden)
                elif (u, v) in forbidden and (v, u) not in forbidden:
                    _orient_edge(pdag, v, u, forbidden)

    # Orient unshielded colliders u -> z <- v when z not in sep_set(u, v)
    for z in range(p):
        nbrs = sorted(adj[z])
        for idx_a in range(len(nbrs)):
            for idx_b in range(idx_a + 1, len(nbrs)):
                u_idx, v_idx = nbrs[idx_a], nbrs[idx_b]
                if v_idx in adj[u_idx]:
                    continue
                if z not in sep_sets.get((u_idx, v_idx), set()):
                    u, v, z_name = cols[u_idx], cols[v_idx], cols[z]
                    if (u, z_name) not in forbidden and (v, z_name) not in forbidden:
                        _orient_edge(pdag, u, z_name, forbidden)
                        _orient_edge(pdag, v, z_name, forbidden)

    return apply_meek_rules(pdag, forbidden_edges=forbidden)


def bic_score_node(
    cov: np.ndarray,
    n: int,
    node_idx: int,
    parent_indices: Sequence[int],
    penalty_discount: float = 1.0,
) -> float:
    """Local Gaussian BIC score for `node_idx` given `parent_indices`."""
    var_y = float(cov[node_idx, node_idx])
    if len(parent_indices) == 0:
        rss_over_n = var_y
    else:
        pa = list(parent_indices)
        cov_pp = cov[np.ix_(pa, pa)]
        cov_py = cov[pa, node_idx]
        beta = np.linalg.lstsq(cov_pp + 1e-8 * np.eye(len(pa)), cov_py, rcond=None)[0]
        rss_over_n = float(var_y - cov_py @ beta)
    rss_over_n = max(rss_over_n, 1e-12)
    return float(-0.5 * n * np.log(rss_over_n) - 0.5 * penalty_discount * (len(parent_indices) + 1) * np.log(n))


def run_tiered_ges(
    df: pd.DataFrame,
    cols: List[str],
    forbidden_edges: Optional[Iterable[Edge]] = None,
    penalty_discount: float = 1.0,
) -> nx.DiGraph:
    """Tiered Greedy Equivalence Search (GES) with Gaussian BIC score + MPDAG conversion."""
    forbidden: Set[Edge] = set(forbidden_edges) if forbidden_edges else set()
    n = len(df)
    p = len(cols)
    _, _, cov = _standardize_df(df, cols)
    idx_map = {c: i for i, c in enumerate(cols)}

    dag = nx.DiGraph()
    dag.add_nodes_from(cols)

    def node_score(v_name: str) -> float:
        pa = [idx_map[u] for u in dag.predecessors(v_name)]
        return bic_score_node(cov, n, idx_map[v_name], pa, penalty_discount=penalty_discount)

    scores = {c: node_score(c) for c in cols}

    # Forward phase: greedily add best valid edge
    while True:
        best_gain = 1e-9
        best_edge: Optional[Edge] = None
        for u in cols:
            for v in cols:
                if u == v or dag.has_edge(u, v) or (u, v) in forbidden:
                    continue
                if nx.has_path(dag, v, u):
                    continue
                new_pa = [idx_map[x] for x in dag.predecessors(v)] + [idx_map[u]]
                gain = bic_score_node(cov, n, idx_map[v], new_pa, penalty_discount=penalty_discount) - scores[v]
                if gain > best_gain:
                    best_gain = gain
                    best_edge = (u, v)
        if best_edge is None:
            break
        u, v = best_edge
        dag.add_edge(u, v)
        scores[v] += best_gain

    # Backward phase: greedily remove edges that improve BIC
    while True:
        best_gain = 1e-9
        best_edge = None
        for u, v in list(dag.edges()):
            new_pa = [idx_map[x] for x in dag.predecessors(v) if x != u]
            gain = bic_score_node(cov, n, idx_map[v], new_pa, penalty_discount=penalty_discount) - scores[v]
            if gain > best_gain:
                best_gain = gain
                best_edge = (u, v)
        if best_edge is None:
            break
        u, v = best_edge
        dag.remove_edge(u, v)
        scores[v] += best_gain

    return dag_to_cpdag(dag, forbidden_edges=forbidden)


def _grow_shrink_parents(
    cov: np.ndarray,
    n: int,
    node_idx: int,
    allowed_predecessors: List[int],
    penalty_discount: float = 1.0,
) -> Tuple[List[int], float]:
    """Greedy forward-backward BIC parent selection among `allowed_predecessors`."""
    parents: List[int] = []
    curr_score = bic_score_node(cov, n, node_idx, parents, penalty_discount=penalty_discount)

    # Grow
    while True:
        best_gain = 1e-9
        best_cand = None
        for cand in allowed_predecessors:
            if cand in parents:
                continue
            sc = bic_score_node(cov, n, node_idx, parents + [cand], penalty_discount=penalty_discount)
            if sc - curr_score > best_gain:
                best_gain = sc - curr_score
                best_cand = cand
        if best_cand is None:
            break
        parents.append(best_cand)
        curr_score += best_gain

    # Shrink
    while len(parents) > 0:
        best_gain = 1e-9
        best_rem = None
        for cand in parents:
            rem_pa = [x for x in parents if x != cand]
            sc = bic_score_node(cov, n, node_idx, rem_pa, penalty_discount=penalty_discount)
            if sc - curr_score > best_gain:
                best_gain = sc - curr_score
                best_rem = cand
        if best_rem is None:
            break
        parents.remove(best_rem)
        curr_score += best_gain

    return parents, curr_score


def run_tiered_boss(
    df: pd.DataFrame,
    cols: List[str],
    forbidden_edges: Optional[Iterable[Edge]] = None,
    penalty_discount: float = 1.0,
    n_restarts: int = 3,
    seed: int = 42,
) -> nx.DiGraph:
    """Tiered Best Order Score Search (BOSS; Andrews et al., UAI 2023) + MPDAG conversion."""
    forbidden: Set[Edge] = set(forbidden_edges) if forbidden_edges else set()
    n = len(df)
    p = len(cols)
    _, _, cov = _standardize_df(df, cols)
    rng = np.random.default_rng(seed)
    pa_cache: Dict[Tuple[int, FrozenSet[int]], Tuple[List[int], float]] = {}

    def eval_order(order: List[int]) -> Tuple[float, Dict[int, List[int]]]:
        total = 0.0
        pa_map: Dict[int, List[int]] = {}
        for pos, v_idx in enumerate(order):
            allowed = [
                u_idx
                for u_idx in order[:pos]
                if (cols[u_idx], cols[v_idx]) not in forbidden
            ]
            cache_key = (v_idx, frozenset(allowed))
            if cache_key in pa_cache:
                pa, sc = pa_cache[cache_key]
            else:
                pa, sc = _grow_shrink_parents(cov, n, v_idx, allowed, penalty_discount=penalty_discount)
                pa_cache[cache_key] = (pa, sc)
            pa_map[v_idx] = pa
            total += sc
        return total, pa_map

    best_global_score = -float("inf")
    best_global_pa: Dict[int, List[int]] = {}

    for restart in range(n_restarts):
        order = list(range(p)) if restart == 0 else rng.permutation(p).tolist()
        curr_score, curr_pa = eval_order(order)

        improved = True
        while improved:
            improved = False
            for node_idx in list(order):
                old_pos = order.index(node_idx)
                base_order = [x for x in order if x != node_idx]
                best_pos_score = curr_score
                best_order = order
                best_pa = curr_pa
                for new_pos in range(len(base_order) + 1):
                    if new_pos == old_pos:
                        continue
                    cand_order = base_order[:new_pos] + [node_idx] + base_order[new_pos:]
                    sc, pa = eval_order(cand_order)
                    if sc > best_pos_score + 1e-9:
                        best_pos_score = sc
                        best_order = cand_order
                        best_pa = pa
                if best_pos_score > curr_score + 1e-9:
                    curr_score = best_pos_score
                    order = best_order
                    curr_pa = best_pa
                    improved = True

        if curr_score > best_global_score:
            best_global_score = curr_score
            best_global_pa = curr_pa

    dag = nx.DiGraph()
    dag.add_nodes_from(cols)
    for v_idx, pa_list in best_global_pa.items():
        for u_idx in pa_list:
            dag.add_edge(cols[u_idx], cols[v_idx])

    return dag_to_cpdag(dag, forbidden_edges=forbidden)
