from __future__ import annotations

import random
from fractions import Fraction

import numpy as np
import pytest

import bench_audit.design as design
from bench_audit import InputError, Table, audit_design


def make(pairs, counts=None):
    columns = {"s": [p[0] for p in pairs], "c": [p[1] for p in pairs]}
    if counts is not None:
        columns["n"] = [str(n) for n in counts]
    return Table(columns, list(range(2, len(pairs) + 2)))


def cuts(result):
    return {(e["source"], e["condition"]) for e in result["cut_edges"]}


def test_four_cycle_with_pendant_edge():
    r = audit_design(make([("A", "x"), ("A", "y"), ("B", "x"), ("B", "y"), ("B", "z")]), "s", "c")
    assert (r["n_edges"], r["n_components"], r["cycle_rank"]) == (5, 1, 1)
    assert cuts(r) == {("B", "z")}
    assert r["max_non_cut_leverage"] == pytest.approx(0.75)
    # Two parallel paths of two unit resistors between A and B.
    assert r["components"][0]["source_resistance"]["max"] == pytest.approx(1.0)


def test_components_anchor_budget_and_isolated_sources():
    r = audit_design(make([("A", "x"), ("B", "x"), ("C", "y"), ("D", "z")]), "s", "c")
    assert r["n_components"] == 3
    assert r["min_anchor_budget"] == 2
    assert r["cycle_rank"] == 0
    assert r["isolated_sources"] == ["C", "D"]
    assert r["n_cut_edges"] == 4
    assert r["components"][0]["source_resistance"]["max"] == pytest.approx(2.0)


def test_same_label_on_both_sides_is_two_vertices():
    r = audit_design(make([("A", "A"), ("B", "A")]), "s", "c")
    assert (r["n_sources"], r["n_conditions"], r["n_components"]) == (2, 1, 1)


def test_repeats_change_conductance_not_cycle_rank():
    pairs = [("A", "x"), ("B", "x")]
    repeated = audit_design(make([pairs[0]] * 4 + [pairs[1]]), "s", "c")
    counted = audit_design(make(pairs, [4, 1]), "s", "c", "n")
    for r in (repeated, counted):
        assert (r["cycle_rank"], r["n_cut_edges"], r["n_observations"]) == (0, 2, 5)
        assert r["components"][0]["source_resistance"]["max"] == pytest.approx(1.25)


def test_blank_keys_are_skipped_and_bad_counts_rejected():
    r = audit_design(make([("A", "x"), ("", "x"), ("B", "")]), "s", "c")
    assert (r["n_rows"], r["n_rows_skipped"], r["n_sources"]) == (3, 2, 1)
    with pytest.raises(InputError):
        audit_design(make([("", "x")]), "s", "c")
    for bad in ("0", "1.5", "nan", "k", "1e308"):
        with pytest.raises(InputError):
            audit_design(make([("A", "x")], [bad]), "s", "c", "n")


def brute_force(pairs, weights):
    """Component count, cut edges and dense-Laplacian resistances from first principles."""
    nodes = sorted({(0, s) for s, _ in pairs} | {(1, c) for _, c in pairs})
    index = {v: i for i, v in enumerate(nodes)}

    def laplacian(edges):
        lap = np.zeros((len(nodes), len(nodes)))
        for (s, c), w in edges:
            i, j = index[0, s], index[1, c]
            lap[[i, j], [i, j]] += w
            lap[[i, j], [j, i]] -= w
        return lap

    def components(edges):
        return len(nodes) - np.linalg.matrix_rank(laplacian(edges))

    edges = list(zip(pairs, weights))
    k = components([(p, 1) for p in pairs])
    cut = {p for p in pairs if components([(q, 1) for q in pairs if q != p]) > k}
    pinv = np.linalg.pinv(laplacian(edges), hermitian=True)

    def resistance(a, b):
        i, j = index[a], index[b]
        return pinv[i, i] + pinv[j, j] - 2 * pinv[i, j]

    leverage = {(s, c): w * resistance((0, s), (1, c)) for (s, c), w in edges}
    return k, cut, leverage, resistance


@pytest.mark.parametrize("seed", range(30))
def test_against_brute_force(seed):
    rng = random.Random(seed)
    n_s, n_c = rng.choice([(3, 8), (8, 3), (5, 5)])
    cells = [(f"s{i}", f"c{j}") for i in range(n_s) for j in range(n_c)]
    pairs = sorted(rng.sample(cells, rng.randint(3, 14)))
    weights = [rng.randint(1, 9) for _ in pairs]
    k, cut, leverage, resistance = brute_force(pairs, weights)

    r = audit_design(make(pairs, weights), "s", "c", "n")
    assert r["n_components"] == k
    assert r["cycle_rank"] == len(pairs) - r["n_sources"] - r["n_conditions"] + k
    assert cuts(r) == cut
    assert all(leverage[p] == pytest.approx(1.0) for p in cut)
    rest = [h for p, h in leverage.items() if p not in cut]
    if rest:
        assert max(rest) < 1 - 1e-9
        assert r["max_non_cut_leverage"] == pytest.approx(max(rest))
    else:
        assert r["max_non_cut_leverage"] is None
    # Foster's theorem.
    assert sum(leverage.values()) == pytest.approx(r["n_sources"] + r["n_conditions"] - k)
    for comp in r["components"]:
        names = comp["sources"]
        if len(names) > 1:
            values = [
                resistance((0, a), (0, b)) for i, a in enumerate(names) for b in names[i + 1 :]
            ]
            got = comp["source_resistance"]
            assert got["max"] == pytest.approx(max(values))
            assert got["mean"] == pytest.approx(np.mean(values))
            assert got["median"] == pytest.approx(np.median(values))


def rank_eight_pairs():
    """8 sources, 16 conditions, 30 cells: two components of 4 + 8 vertices and 15 edges."""
    pairs = []
    for part in "PQ":
        # A ring over 4 sources and 4 conditions, 4 pendant conditions and 3 ring chords.
        pairs += [(f"{part}{i}", f"{part}c{j % 4}") for i in range(4) for j in (i, i + 1)]
        pairs += [(f"{part}{i}", f"{part}c{i + 4}") for i in range(4)]
        pairs += [(f"{part}{i}", f"{part}c{(i + 2) % 4}") for i in range(3)]
    return pairs


def test_two_component_design_with_cycle_rank_eight():
    pairs = rank_eight_pairs()
    k, cut, leverage, _ = brute_force(pairs, [1] * 30)
    r = audit_design(make(pairs), "s", "c")
    assert (r["n_edges"], r["n_sources"], r["n_conditions"]) == (30, 8, 16)
    assert (r["n_components"], r["cycle_rank"], r["min_anchor_budget"]) == (k, 8, 1) == (2, 8, 1)
    assert [c["cycle_rank"] for c in r["components"]] == [4, 4]
    assert r["isolated_sources"] == []
    assert cuts(r) == cut == {(f"{p}{i}", f"{p}c{i + 4}") for p in "PQ" for i in range(4)}
    assert r["max_non_cut_leverage"] == pytest.approx(
        max(h for p, h in leverage.items() if p not in cut)
    )
    # One anchor joins the components, is itself a cut edge and adds no cycle.
    joined = audit_design(make([*pairs, ("P0", "Qc0")]), "s", "c")
    assert (joined["n_components"], joined["cycle_rank"]) == (1, 8)
    assert cuts(joined) == cut | {("P0", "Qc0")}


def exact_edge_leverages(pairs, weights):
    """Leverages of one connected graph in rational arithmetic (grounded Laplacian inverse)."""
    nodes = sorted({(0, s) for s, _ in pairs} | {(1, c) for _, c in pairs})
    index = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    lap = [[Fraction(0)] * n for _ in range(n)]
    for (s, c), w in zip(pairs, weights):
        i, j = index[0, s], index[1, c]
        lap[i][i] += w
        lap[j][j] += w
        lap[i][j] -= w
        lap[j][i] -= w
    m = n - 1
    rows = [lap[i][:m] + [Fraction(int(i == j)) for j in range(m)] for i in range(m)]
    for k in range(m):
        rows[k] = [x / rows[k][k] for x in rows[k]]
        for i in range(m):
            if i != k:
                rows[i] = [x - rows[i][k] * y for x, y in zip(rows[i], rows[k])]
    inverse = [row[m:] + [Fraction(0)] for row in rows] + [[Fraction(0)] * n]
    out = {}
    for (s, c), w in zip(pairs, weights):
        i, j = index[0, s], index[1, c]
        out[s, c] = w * (inverse[i][i] + inverse[j][j] - 2 * inverse[i][j])
    return out


@pytest.mark.parametrize("spread", [10**6, 10**9, 2**53])
@pytest.mark.parametrize("seed", range(6))
def test_wide_count_spreads_keep_leverage_accurate(spread, seed):
    pairs = rank_eight_pairs()
    rng = random.Random(seed)
    if seed == 0:
        weights = [spread if i % 2 else 1 for i in range(30)]
    else:
        weights = [rng.choice([1, spread, int(spread ** rng.random())]) for _ in pairs]
    r = audit_design(make(pairs, weights), "s", "c", "n")
    assert (r["n_components"], r["cycle_rank"]) == (2, 8)
    cut = {(f"{p}{i}", f"{p}c{i + 4}") for p in "PQ" for i in range(4)}
    assert cuts(r) == cut

    exact = {}
    for part in "PQ":
        mine = [(p, w) for p, w in zip(pairs, weights) if p[0][0] == part]
        exact |= exact_edge_leverages([p for p, _ in mine], [w for _, w in mine])
        # Check the raw solver too: the report clips rounding above 1.
        left = sorted({p[0] for p, _ in mine})
        right = sorted({p[1] for p, _ in mine})
        raw, _ = design._component_resistance(
            len(left),
            len(right),
            np.array([left.index(p[0]) for p, _ in mine]),
            np.array([right.index(p[1]) for p, _ in mine]),
            np.array([w for _, w in mine], dtype=float),
        )
        assert raw.max() <= 1.0 + 1e-12
        assert raw == pytest.approx([float(exact[p]) for p, _ in mine], rel=1e-12)
    assert all(exact[p] == 1 for p in cut)
    assert r["max_non_cut_leverage"] <= 1.0
    assert r["max_non_cut_leverage"] == pytest.approx(
        float(max(h for p, h in exact.items() if p not in cut)), rel=1e-12
    )


def test_oversized_component_still_reports_topology(monkeypatch):
    monkeypatch.setattr(design, "MAX_DENSE", 1)
    r = audit_design(make([("A", "x"), ("A", "y"), ("B", "x"), ("B", "y")]), "s", "c")
    assert r["cycle_rank"] == 1
    assert r["max_non_cut_leverage"] is None
    assert r["components"][0]["resistance_status"] == "skipped_too_large"


def test_long_path_does_not_hit_the_recursion_limit():
    pairs = [(f"s{i}", f"c{i + d}") for i in range(1500) for d in (0, 1)]
    r = audit_design(make(pairs), "s", "c")
    assert (r["n_components"], r["cycle_rank"], r["n_cut_edges"]) == (1, 0, 3000)
