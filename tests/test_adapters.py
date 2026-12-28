from __future__ import annotations

import pytest

from bench_audit import InputError, Table, audit_contract, audit_leverage, audit_rankings
from bench_audit.adapters import (
    AdapterWarning,
    legacy_aliases,
    legacy_contract_options,
    legacy_sizes,
    roster_sizes,
    single_track_predictions,
)

ROSTER = ("track", "row_id", "family_id", "outer_role")
PREDICTIONS = ("track", "seed", "model", "row_id", "family_id", "y_true", "y_pred")
MAIN = "s5_leave_family"


def make(names, rows):
    columns = {name: [str(r[i]) for r in rows] for i, name in enumerate(names)}
    return Table(columns, list(range(2, len(rows) + 2)))


ROWS = [
    (MAIN, "r1", "A", "test"),
    (MAIN, "r2", "B", "test"),
    (MAIN, "r3", "B", "test"),
    (MAIN, "r1", "A", "train"),
    ("other", "r1", "A", "test"),
]


def test_roster_counts_one_track_and_role():
    sizes = roster_sizes(make(ROSTER, ROWS))
    assert sizes == {"A": 1, "B": 2}
    assert audit_leverage(sizes)["max_leverage"] == pytest.approx(1.5)
    assert roster_sizes(make(ROSTER, ROWS), track="other") == {"A": 1}


def test_roster_duplicates_are_errors_or_warnings():
    table = make(ROSTER, [*ROWS, ROWS[1]])
    with pytest.raises(InputError, match=r"line.* 7"):
        roster_sizes(table)
    with pytest.warns(AdapterWarning, match="counted once"):
        assert roster_sizes(table, on_duplicate="warn") == {"A": 1, "B": 2}
    with pytest.raises(InputError, match="on_duplicate"):
        roster_sizes(table, on_duplicate="ignore")


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ((MAIN, "r1", "B", "train"), "two family_id"),
        ((MAIN, "r9", "B", "train"), "never have"),
        ((MAIN, "", "B", "test"), "blank"),
    ],
)
def test_inconsistent_rosters_are_rejected_even_when_duplicates_only_warn(extra, message):
    with pytest.raises(InputError, match=message):
        roster_sizes(make(ROSTER, [*ROWS, extra]), on_duplicate="warn")


def test_roster_without_matching_rows_is_rejected():
    with pytest.raises(InputError, match="no row"):
        roster_sizes(make(ROSTER, ROWS), track="absent")


def predictions(*tracks):
    return [
        (t, seed, model, f"r{i}", f"g{i % 2}", i, i + (model == "B"))
        for t in tracks
        for seed in (1, 2)
        for model in "AB"
        for i in range(3)
    ]


def rank(table):
    return audit_rankings(table, "model", "family_id", "y_true", "y_pred", seed_col="seed")


def test_multi_track_predictions_need_a_choice():
    both = make(PREDICTIONS, predictions("1", "2"))
    assert rank(both)["n_rows_per_run"] == 6  # the generic audit pools them silently
    with pytest.raises(InputError, match="several tracks"):
        single_track_predictions(both)
    with pytest.raises(InputError, match="not found"):
        single_track_predictions(both, "3")
    one = single_track_predictions(both, "2")
    assert rank(one)["n_rows_per_run"] == 3
    assert one.lines[0] == 14
    assert not {"track", "row_id"} & set(one.columns)


def test_repeated_prediction_keys_are_rejected():
    rows = predictions("1")
    assert rank(make(PREDICTIONS, rows + rows))["n_rows_per_run"] == 6  # invisible downstream
    with pytest.raises(InputError, match=r"12 repeated .* 14, 15, 16, 17, 18, \.\.\."):
        single_track_predictions(make(PREDICTIONS, rows + rows))


@pytest.mark.parametrize("token", ["", "NA", "nan", "Null", "none"])
def test_missing_predictions_are_surfaced(token):
    rows = predictions("1")
    rows[4] = (*rows[4][:-1], token)
    with pytest.raises(InputError, match=r"1 NA value.* 'y_pred' at line.* 6"):
        single_track_predictions(make(PREDICTIONS, rows))


def test_legacy_sizes_renames_the_group_column():
    assert legacy_sizes(make(("family_id", "n_g"), [("a", 1), ("b", 3)])) == {"a": 1, "b": 3}
    with pytest.raises(InputError):
        legacy_sizes(make(("group_id", "n_g"), [("a", 1)]))


def test_legacy_contract_options_are_opt_in():
    table = make(
        ("s", "i", "v"),
        [("A", "ttttttttttttttt", 1.0001), ("B", "UUUUUUUUUUUUUUU", 1.0), ("B", "x", 400)],
    )
    plain = audit_contract(table, "v", "s", "i")
    assert (plain["counts"]["in_range"], plain["overlaps"]["pairs"]) == (3, [])
    legacy = audit_contract(table, "v", "s", "i", **legacy_contract_options(t_to_u=True))
    assert legacy["counts"]["in_range"] == 2
    assert legacy["overlaps"]["pairs"][0]["shared_item_values"] == 1
    assert legacy["gram_clusters"]["k"] == 15
    assert (
        audit_contract(table, "v", "s", "i", **legacy_contract_options())["overlaps"]["pairs"] == []
    )
    assert audit_contract(table, "v", **legacy_contract_options(items=False))["n_rows"] == 3
    assert "gram_k" not in legacy_contract_options(grams=False)


def test_aliases():
    assert legacy_aliases()["t"] == "T"
    assert "T" not in legacy_aliases()
    assert {legacy_aliases(t_to_u=True)[c] for c in "tT"} == {"U"}
