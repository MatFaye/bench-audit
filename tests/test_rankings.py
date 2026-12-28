from __future__ import annotations

import random

import pytest

from bench_audit import InputError, Table, audit_rankings

COLUMNS = ("model", "group", "y", "yhat")


def make(rows, extra=()):
    names = (*COLUMNS, *extra)
    return Table(
        {c: [str(r[i]) for r in rows] for i, c in enumerate(names)},
        list(range(2, len(rows) + 2)),
    )


def rows_for(model, errors_by_group):
    return [(model, g, 0.0, e) for g, errors in errors_by_group.items() for e in errors]


# A wins on the large group; B wins on both small ones.
FLIP = make(
    rows_for("A", {"g1": [1.0] * 8, "g2": [4.0], "g3": [6.0]})
    + rows_for("B", {"g1": [2.0] * 8, "g2": [1.0], "g3": [1.0]})
)


def test_rank_reversal_and_covariance_identity():
    r = audit_rankings(FLIP, *COLUMNS)
    a, b = r["models"]
    assert a["mae"]["row_weighted"] == {"value": pytest.approx(1.8), "rank": 1}
    assert b["mae"]["row_weighted"] == {"value": pytest.approx(1.8), "rank": 1}
    # An exact tie under one weighting is not a reversal in MAE; MedAE does reverse.
    assert [f["metric"] for f in r["rank_flips"]] == ["medae"]

    worse = make(
        rows_for("A", {"g1": [1.0] * 9, "g2": [4.0], "g3": [6.0]})
        + rows_for("B", {"g1": [2.0] * 9, "g2": [1.0], "g3": [1.0]})
    )
    r = audit_rankings(worse, *COLUMNS)
    a, b = r["models"]
    assert (a["mae"]["row_weighted"]["rank"], b["mae"]["row_weighted"]["rank"]) == (1, 2)
    assert (a["mae"]["group_macro"]["rank"], b["mae"]["group_macro"]["rank"]) == (2, 1)
    assert {f["metric"] for f in r["rank_flips"]} == {"mae", "medae"}
    assert r["any_rank_flip"] and r["pairs"][0]["rank_flip"]

    delta = r["pairs"][0]["mae_delta"]
    assert delta["row_weighted"] == pytest.approx((19 - 20) / 11)
    assert delta["group_macro"] == pytest.approx((-1 + 3 + 5) / 3)
    # sizes (9, 1, 1), contrasts (-1, 3, 5): the covariance by hand.
    cov = (
        (9 - 11 / 3) * (-1 - 7 / 3) + (1 - 11 / 3) * (3 - 7 / 3) + (1 - 11 / 3) * (5 - 7 / 3)
    ) / 3
    assert delta["cov_size_error"] == pytest.approx(cov)
    assert delta["row_minus_macro"] == pytest.approx(delta["cov_over_mean_size"])


def test_lofo_math():
    r = audit_rankings(FLIP, *COLUMNS)
    lofo = r["pairs"][0]["lofo"]
    # d = (-1, 3, 5), macro 7/3; deleting each group gives 4, 2 and 1.
    assert [t["group"] for t in lofo["top"]] == ["g1", "g3", "g2"]
    assert [t["macro_without_group"] for t in lofo["top"]] == pytest.approx([4.0, 1.0, 2.0])
    assert [t["shift"] for t in lofo["top"]] == pytest.approx([5 / 3, -4 / 3, -1 / 3])
    assert lofo["n_sign_changes"] == 0

    fragile = make(rows_for("A", {"g1": [1], "g2": [1], "g3": [9]})
                   + rows_for("B", {"g1": [2], "g2": [2], "g3": [1]}))  # fmt: skip
    lofo = audit_rankings(fragile, *COLUMNS)["pairs"][0]["lofo"]
    assert lofo["n_sign_changes"] == 1
    assert lofo["top"][0]["group"] == "g3"


def test_lofo_keeps_three_and_needs_two_groups():
    many = make(rows_for("A", {f"g{i}": [i] for i in range(6)}))
    assert len(audit_rankings(many, *COLUMNS)["models"][0]["lofo_top"]) == 3
    one = make(rows_for("A", {"g": [1, 2]}) + rows_for("B", {"g": [2, 3]}))
    assert audit_rankings(one, *COLUMNS)["pairs"][0]["lofo"]["top"] == []


def test_identity_holds_with_random_seeds_and_clusters():
    rng = random.Random(1)
    rows = []
    for model in "ABC":
        for seed in range(3):
            for g, n in enumerate((1, 3, 17, 40)):
                for i in range(n):
                    rows.append((model, g, float(i), rng.gauss(i, 1 + g), seed, f"{g}-{i % 2}"))
    r = audit_rankings(make(rows, ("seed", "cluster")), *COLUMNS, "cluster", "seed")
    assert (r["n_rows_per_run"], r["n_clusters"], r["warnings"]) == (61, 7, [])
    for m in r["models"]:
        part = m["mae_decomposition"]
        assert m["n_seeds"] == 3
        assert part["row_weighted"] == pytest.approx(m["mae"]["row_weighted"]["value"])
        assert part["group_macro"] == pytest.approx(m["mae"]["group_macro"]["value"])
    for part in [m["mae_decomposition"] for m in r["models"]] + [
        p["mae_delta"] for p in r["pairs"]
    ]:
        assert part["row_minus_macro"] == pytest.approx(part["cov_over_mean_size"], abs=1e-12)


def test_unequal_support_is_rejected():
    rows = rows_for("A", {"g1": [1, 1], "g2": [1]}) + rows_for("B", {"g1": [1], "g2": [1]})
    with pytest.raises(InputError, match="same rows"):
        audit_rankings(make(rows), *COLUMNS)


def test_different_targets_are_flagged():
    rows = [("A", "g", 1.0, 1.0), ("B", "g", 2.0, 2.0)]
    assert "B" in audit_rankings(make(rows), *COLUMNS)["warnings"][0]


def test_overflowing_errors_are_rejected():
    with pytest.raises(InputError, match="line 2"):
        audit_rankings(make([("A", "g", 0.0, 1.7e308), ("A", "g", 0.0, 1.0)]), *COLUMNS)


def test_non_finite_and_blank_cells_are_rejected():
    for bad in ("nan", "inf", "", "x"):
        with pytest.raises(InputError, match="line 2"):
            audit_rankings(make([("A", "g", 1.0, bad)]), *COLUMNS)
    with pytest.raises(InputError, match="line 2"):
        audit_rankings(make([("A", "", 1.0, 1.0)]), *COLUMNS)
