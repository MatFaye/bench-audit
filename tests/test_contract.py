from __future__ import annotations

import gzip

import pytest

from bench_audit import (
    InputError,
    Table,
    audit_contract,
    cluster_kgrams,
    parse_alias_map,
    read_table,
)


def make(**columns):
    n = len(next(iter(columns.values())))
    return Table({k: [str(v) for v in col] for k, col in columns.items()}, list(range(2, n + 2)))


@pytest.mark.parametrize(
    "header", ["a,b,a", "a, a ,b", "\ufeffa,b,a", "a,b,\ufeffa", '"\ufeffa",a', "a,b,,"]
)
def test_duplicate_headers_are_rejected(write, header):
    with pytest.raises(InputError, match="duplicate column names"):
        read_table(write(header + "\n" + ",".join("1" * (header.count(",") + 1)) + "\n"))


def test_bom_and_whitespace_are_stripped(write):
    table = read_table(write("\ufeff a ,b\t\n 1 ,2\n\n3,4\n"))
    assert table.columns == {"a": ["1", "3"], "b": ["2", "4"]}
    assert table.lines == [2, 4]


def test_delimiters_and_gzip(write, tmp_path):
    assert read_table(write("a\tb\n1\t2,5\n", "x.tsv")).column("b") == ["2,5"]
    assert read_table(write("a\tb\n1\t2\n", "x.txt")).column("b") == ["2"]
    path = tmp_path / "x.csv.gz"
    path.write_bytes(gzip.compress(b"a,b\n1,2\n"))
    assert read_table(path).column("b") == ["2"]


@pytest.mark.parametrize("text", ["", "a,b\n", "a,b\n1\n", "a,b\n1,2,3\n", 'a,b\n"1,2\n'])
def test_malformed_tables_are_rejected(write, text):
    with pytest.raises(InputError):
        read_table(write(text))


def test_undecodable_and_missing_files_are_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"a,b\n\xff,1\n")
    broken = tmp_path / "bad.csv.gz"
    broken.write_bytes(b"not gzip")
    for path in (bad, broken, tmp_path / "absent.csv"):
        with pytest.raises(InputError):
            read_table(path)


def test_value_classes_are_disjoint():
    cells = ["", "x", "1_0", "nan", "-inf", "-1e9", "-20", "0", "50", "100", "120", "201"]
    r = audit_contract(make(v=cells), "v", lo=0, hi=100)
    assert r["bounds"] == {"hard_lo": -100, "lo": 0, "hi": 100, "hard_hi": 200}
    assert r["counts"] == {
        "missing": 1, "non_numeric": 2, "non_finite": 2, "extreme_low": 1, "extreme_high": 1,
        "mild_low": 1, "mild_high": 1, "in_range": 3,
    }  # fmt: skip
    assert sum(r["counts"].values()) == r["n_rows"]
    assert (r["n_hard_violations"], r["n_mild_violations"]) == (6, 2)
    assert r["hard_violations"][0] == {"line": 3, "value": "x", "class": "non_numeric"}
    assert r["stats_in_range"] == {"min": 0, "median": 50, "mean": 50, "max": 100}


def test_partial_and_invalid_bounds():
    table = make(v=[-5, 5, 50])
    assert audit_contract(table, "v")["counts"]["in_range"] == 3
    assert audit_contract(table, "v", lo=0)["counts"]["mild_low"] == 1
    assert audit_contract(table, "v", hard_hi=20)["counts"]["extreme_high"] == 1
    for bad in ({"lo": 1, "hi": 0}, {"lo": 0, "hard_lo": 1}, {"lo": float("nan")}):
        with pytest.raises(InputError):
            audit_contract(table, "v", **bad)


def test_cross_source_overlaps():
    table = make(
        s=["A", "A", "A", "B", "B", "C", ""],
        i=["p", "q", "r", "p", "q", "zz", "p"],
        v=[1.0, 2.0, 3.0, 1.0, 2.04, 1.0, 1.0],
    )
    r = audit_contract(table, "v", "s", "i")["overlaps"]
    assert r["pairs"] == [
        {
            "source_a": "A",
            "source_b": "B",
            "shared_items": 2,
            "shared_item_values": 1,
            "shared_pct_of_smaller": 100.0,
        }
    ]
    assert (r["n_rows_skipped"], r["n_shared_items"], r["n_shared_item_values"]) == (1, 2, 1)
    rounded = audit_contract(table, "v", "s", "i", value_decimals=1)["overlaps"]
    assert rounded["n_shared_item_values"] == 2
    bare = audit_contract(table, "v", "s")["overlaps"]
    assert {(p["source_a"], p["source_b"]) for p in bare["pairs"]} == {
        ("A", "B"), ("A", "C"), ("B", "C"),
    }  # fmt: skip


def test_kgram_clusters_are_transitive():
    assert cluster_kgrams(["abcd", "cdef", "efgh", "zz", "a"], 2) == [
        ["a"], ["abcd", "cdef", "efgh"], ["zz"],
    ]  # fmt: skip
    with pytest.raises(InputError):
        cluster_kgrams(["a"], 0)


def test_gram_clusters_with_aliases():
    table = make(s=["A", "B", "B"], i=["abxd", "abyd", "qrst"], v=[1, 2, 3])
    plain = audit_contract(table, "v", "s", "i", gram_k=3)["gram_clusters"]
    assert (plain["n_clusters"], plain["n_cross_source_clusters"]) == (3, 0)
    aliased = audit_contract(table, "v", "s", "i", gram_k=3, alias_map=parse_alias_map("x=y"))
    assert aliased["gram_clusters"]["n_cross_source_clusters"] == 1
    assert aliased["overlaps"]["n_shared_items"] == 1


def test_alias_map_parsing():
    assert parse_alias_map("x=y, y=x") == {"x": "y", "y": "x"}
    for bad in ("", "x", "xx=y", "x=", "x=y,x=z"):
        with pytest.raises(InputError):
            parse_alias_map(bad)
