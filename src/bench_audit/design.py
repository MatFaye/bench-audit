"""Connectivity, cycle space and effective resistance of a source-condition graph.

Sources ``I`` and conditions ``J`` are the two vertex sets; each distinct
(source, condition) pair is one edge, so with ``E`` distinct pairs and ``K``
components the cycle rank is ``q = E - |I| - |J| + K``. Repeated rows (or
``count_col``) do not add edges: they set the edge conductance ``w_e``.

The leverage of an edge is ``h_e = w_e * R_e`` with ``R_e`` the effective
resistance between its endpoints. It equals 1 exactly on cut edges, and the
leverages sum to ``|I| + |J| - K`` (Foster's theorem).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._unionfind import UnionFind
from .table import InputError, Table, distinct_columns

#: Largest dense system solved, and most sources compared pairwise, per component.
MAX_DENSE = 2000

FloatArray = NDArray[np.float64]


def _bridges(n_nodes: int, edges: list[tuple[int, int]]) -> set[int]:
    """Indices of cut edges in a simple graph (iterative low-link search)."""
    adjacent: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for e, (u, v) in enumerate(edges):
        adjacent[u].append((v, e))
        adjacent[v].append((u, e))
    order = [-1] * n_nodes
    low = [0] * n_nodes
    out: set[int] = set()
    clock = 0
    for start in range(n_nodes):
        if order[start] != -1:
            continue
        order[start] = low[start] = clock
        clock += 1
        stack = [(start, -1, iter(adjacent[start]))]
        while stack:
            u, via, neighbours = stack[-1]
            for v, e in neighbours:
                if e == via:
                    continue
                if order[v] == -1:
                    order[v] = low[v] = clock
                    clock += 1
                    stack.append((v, e, iter(adjacent[v])))
                    break
                low[u] = min(low[u], order[v])
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[u])
                    if low[u] > order[parent]:
                        out.add(via)
    return out


def _resistance_matrix(conductance: FloatArray) -> FloatArray:
    """All-pairs effective resistance of a connected graph from its conductance matrix.

    Vertices are eliminated one at a time by the star-mesh transform, which only
    adds, multiplies and divides positive numbers, and are then put back in
    reverse order. Inverting the Laplacian instead subtracts nearly equal numbers
    and loses all accuracy once conductances differ by many orders of magnitude.
    """
    c = conductance.copy()
    n = len(c)
    totals = np.zeros(n)
    for k in range(n - 1, 0, -1):
        star = c[k, :k].copy()
        totals[k] = star.sum()
        c[k, :k] = star / totals[k]  # keep the shares for the way back
        c[:k, :k] += np.outer(star, c[k, :k])
        np.fill_diagonal(c[:k, :k], 0.0)
    r = np.zeros((n, n))
    for k in range(1, n):
        r[k, :k] = r[:k, k] = _attach(r[:k, :k], c[k, :k], totals[k])
    return r


def _attach(r: FloatArray, share: FloatArray, total: float) -> FloatArray:
    """Resistances from a new vertex to old ones, given its conductance shares and total."""
    mean = r @ share
    out: FloatArray = 1.0 / total + mean - 0.5 * float(share @ mean)
    return out


def _component_resistance(
    n_left: int, n_right: int, u: NDArray[np.intp], v: NDArray[np.intp], w: FloatArray
) -> tuple[FloatArray, FloatArray | None] | None:
    """``(edge leverages, source-by-source resistance)`` of one connected component.

    Vertices on the larger side are only joined to the smaller side, so they are
    eliminated first and only a dense problem on the smaller side remains. Returns
    ``None`` when even that side exceeds :data:`MAX_DENSE`; the pairwise matrix is
    ``None`` when there are too many sources to compare.
    """
    left_is_small = n_left <= n_right
    small, large = (u, v) if left_is_small else (v, u)
    n_small, n_large = (n_left, n_right) if left_is_small else (n_right, n_left)
    if n_small > MAX_DENSE:
        return None
    total = np.bincount(large, weights=w, minlength=n_large)
    share = w / total[large]
    by_large = np.argsort(large, kind="stable")
    stars = np.split(by_large, np.cumsum(np.bincount(large, minlength=n_large))[:-1])

    conductance = np.zeros((n_small, n_small))
    for idx in stars:
        conductance[np.ix_(small[idx], small[idx])] += np.outer(w[idx], share[idx])
    np.fill_diagonal(conductance, 0.0)
    r = _resistance_matrix(conductance)

    leverage = np.empty(len(w))
    for j, idx in enumerate(stars):
        s = small[idx]
        leverage[idx] = w[idx] * _attach(r[np.ix_(s, s)], share[idx], total[j])
    if n_left > MAX_DENSE:
        return leverage, None
    if left_is_small:
        return leverage, r
    shares = np.zeros((n_large, n_small))
    shares[large, small] = share
    mean = shares @ r @ shares.T
    own = 1.0 / total - 0.5 * np.diag(mean)
    pairs = mean + own[:, None] + own[None, :]
    np.fill_diagonal(pairs, 0.0)
    return leverage, pairs


def audit_design(
    table: Table, source_col: str, cond_col: str, count_col: str | None = None
) -> dict[str, Any]:
    """Audit how sources are linked through shared conditions.

    Rows with a blank source or condition are skipped and counted. With
    ``count_col`` each row stands for that many observations (positive integer).
    """
    distinct_columns(source_col, cond_col, count_col)
    sources, conds = table.column(source_col), table.column(cond_col)
    counts = [1] * len(table) if count_col is None else _counts(table, count_col)

    weight: Counter[tuple[str, str]] = Counter()
    n_used = 0
    for s, c, n in zip(sources, conds, counts):
        if s and c:
            weight[s, c] += n
            n_used += 1
    if not weight:
        raise InputError("no row has both a source and a condition")

    pairs = sorted(weight)
    source_ids = sorted({s for s, _ in pairs})
    cond_ids = sorted({c for _, c in pairs})
    source_node = {s: i for i, s in enumerate(source_ids)}
    cond_node = {c: len(source_ids) + j for j, c in enumerate(cond_ids)}
    edges = [(source_node[s], cond_node[c]) for s, c in pairs]
    n_nodes = len(source_ids) + len(cond_ids)

    uf = UnionFind(n_nodes)
    for a, b in edges:
        uf.union(a, b)
    members: dict[int, list[int]] = {}
    for node in range(n_nodes):
        members.setdefault(uf.find(node), []).append(node)
    component_edges: dict[int, list[int]] = {root: [] for root in members}
    for e, (a, _) in enumerate(edges):
        component_edges[uf.find(a)].append(e)

    bridges = _bridges(n_nodes, edges)
    leverages: list[float | None] = [None] * len(edges)
    components: list[dict[str, Any]] = []
    for root, nodes in members.items():
        left = [x for x in nodes if x < len(source_ids)]
        right = [x for x in nodes if x >= len(source_ids)]
        idx = component_edges[root]
        solved = _component_resistance(
            len(left),
            len(right),
            np.searchsorted(left, [edges[e][0] for e in idx]),
            np.searchsorted(right, [edges[e][1] for e in idx]),
            np.array([weight[pairs[e]] for e in idx], dtype=np.float64),
        )
        resistance: dict[str, Any] | None = None
        if solved is not None:
            edge_leverage, matrix = solved
            for e, h in zip(idx, edge_leverage):
                leverages[e] = 1.0 if e in bridges else min(float(h), 1.0)
            if matrix is not None and len(left) > 1:
                rows, cols = np.triu_indices(len(left), 1)
                values = matrix[rows, cols]
                worst = int(np.argmax(values))
                resistance = {
                    "n_source_pairs": len(values),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "max": float(values[worst]),
                    "max_pair": [source_ids[left[rows[worst]]], source_ids[left[cols[worst]]]],
                }
        components.append(
            {
                "n_sources": len(left),
                "n_conditions": len(right),
                "n_edges": len(idx),
                "n_observations": sum(weight[pairs[e]] for e in idx),
                "cycle_rank": len(idx) - len(nodes) + 1,
                "sources": [source_ids[x] for x in left],
                "resistance_status": (
                    "ok"
                    if resistance
                    else "single_source"
                    if len(left) == 1
                    else "skipped_too_large"
                ),
                "source_resistance": resistance,
            }
        )
    components.sort(key=lambda c: (-c["n_sources"], -c["n_observations"], c["sources"]))
    known = [h for e, h in enumerate(leverages) if h is not None and e not in bridges]
    k = len(components)
    return {
        "n_rows": len(table),
        "n_rows_skipped": len(table) - n_used,
        "n_observations": sum(weight.values()),
        "n_sources": len(source_ids),
        "n_conditions": len(cond_ids),
        "n_edges": len(edges),
        "n_components": k,
        "connected": k == 1,
        "min_anchor_budget": k - 1,
        "cycle_rank": len(edges) - n_nodes + k,
        "isolated_sources": sorted(c["sources"][0] for c in components if c["n_sources"] == 1),
        "n_cut_edges": len(bridges),
        "cut_edges": [
            {
                "source": pairs[e][0],
                "condition": pairs[e][1],
                "n_observations": weight[pairs[e]],
                "leverage": 1.0,
            }
            for e in sorted(bridges)
        ],
        "max_non_cut_leverage": max(known, default=None),
        "components": components,
    }


def _counts(table: Table, count_col: str) -> list[int]:
    out = []
    for value, line in zip(table.floats(count_col), table.lines):
        if not 1 <= value <= 2**53 or value != int(value):
            raise InputError(
                f"line {line}: column {count_col!r} needs a positive integer up to 2**53"
            )
        out.append(int(value))
    return out
