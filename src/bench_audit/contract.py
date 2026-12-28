"""Value-range checks, cross-source overlaps and shared k-gram clusters."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping
from itertools import combinations
from typing import Any

import numpy as np

from ._unionfind import UnionFind
from .table import InputError, Table, distinct_columns, parse_float


def parse_alias_map(spec: str) -> dict[str, str]:
    """Parse ``"x=y,u=v"`` into single-character replacements.

    Replacements are applied simultaneously, so ``"x=y,y=x"`` swaps characters.
    """
    aliases: dict[str, str] = {}
    for part in spec.split(","):
        old, sep, new = part.strip().partition("=")
        if not sep or len(old) != 1 or len(new) != 1:
            raise InputError(f"bad alias {part!r}: expected single characters as 'x=y,u=v'")
        if aliases.setdefault(old, new) != new:
            raise InputError(f"character {old!r} has two different aliases")
    return aliases


def cluster_kgrams(items: Iterable[str], k: int) -> list[list[str]]:
    """Group distinct strings connected by shared contiguous ``k``-grams.

    Clusters are the transitive closure of "shares a length-``k`` substring".
    Strings shorter than ``k`` stay on their own. Output order is deterministic:
    members sorted, clusters ordered by their smallest member.
    """
    if k < 1:
        raise InputError(f"the k-gram length must be at least 1, got {k}")
    ordered = sorted(set(items))
    uf = UnionFind(len(ordered))
    owner: dict[str, int] = {}
    for i, text in enumerate(ordered):
        for start in range(len(text) - k + 1):
            uf.union(owner.setdefault(text[start : start + k], i), i)
    clusters: dict[int, list[str]] = {}
    for i, text in enumerate(ordered):
        clusters.setdefault(uf.find(i), []).append(text)
    return list(clusters.values())


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.array(values)
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "mean": math.fsum(v / len(values) for v in values),
        "max": float(arr.max()),
    }


def _bounds(
    lo: float | None, hi: float | None, hard_lo: float | None, hard_hi: float | None
) -> tuple[float, float, float, float]:
    """Resolve nominal and hard limits; hard defaults are one range width further out."""
    if any(b is not None and math.isnan(b) for b in (lo, hi, hard_lo, hard_hi)):
        raise InputError("bounds must not be NaN")
    width = hi - lo if lo is not None and hi is not None else math.inf
    low = -math.inf if lo is None else lo
    high = math.inf if hi is None else hi
    outer_low = hard_lo if hard_lo is not None else low - width
    outer_high = hard_hi if hard_hi is not None else high + width
    # A missing nominal bound falls back to the hard one, so nothing beyond it is "in range".
    low, high = (outer_low if lo is None else low), (outer_high if hi is None else high)
    if not outer_low <= low <= high <= outer_high:
        raise InputError("bounds must satisfy hard-lo <= lo <= hi <= hard-hi")
    return outer_low, low, high, outer_high


def _overlap(keys: dict[str, set[Any]]) -> tuple[dict[tuple[str, str], int], int]:
    """Shared-key counts per source pair, and the number of keys held by 2+ sources."""
    holders: dict[Hashable, list[str]] = defaultdict(list)
    for source in sorted(keys):
        for key in keys[source]:
            holders[key].append(source)
    counts: Counter[tuple[str, str]] = Counter()
    shared = 0
    for sources in holders.values():
        if len(sources) > 1:
            shared += 1
            counts.update(combinations(sources, 2))
    return counts, shared


def audit_contract(
    table: Table,
    val_col: str,
    source_col: str | None = None,
    item_col: str | None = None,
    *,
    lo: float | None = None,
    hi: float | None = None,
    hard_lo: float | None = None,
    hard_hi: float | None = None,
    value_decimals: int | None = None,
    gram_k: int | None = None,
    alias_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Classify a numeric column and report overlaps between sources.

    Each cell falls in exactly one class: missing, non-numeric, non-finite,
    extreme (outside the hard limits), mild (outside the nominal range but
    inside the hard limits) or in range. Limits are inclusive.
    """
    distinct_columns(val_col, source_col, item_col)
    if item_col is None and (gram_k is not None or alias_map):
        raise InputError("k-gram clustering and alias maps need an item column")
    outer_low, low, high, outer_high = _bounds(lo, hi, hard_lo, hard_hi)

    n = dict.fromkeys(
        (
            "missing", "non_numeric", "non_finite", "extreme_low", "extreme_high",
            "mild_low", "mild_high", "in_range",
        ),
        0,
    )  # fmt: skip
    finite: list[float] = []
    in_range: list[float] = []
    parsed: list[float | None] = []
    hard_examples: list[dict[str, Any]] = []
    for cell, line in zip(table.column(val_col), table.lines):
        value = parse_float(cell) if cell else None
        if not cell:
            kind = "missing"
        elif value is None:
            kind = "non_numeric"
        elif not math.isfinite(value):
            kind, value = "non_finite", None
        elif value < outer_low:
            kind = "extreme_low"
        elif value > outer_high:
            kind = "extreme_high"
        elif value < low:
            kind = "mild_low"
        elif value > high:
            kind = "mild_high"
        else:
            kind = "in_range"
            in_range.append(value)
        n[kind] += 1
        if value is not None:
            finite.append(value)
        if kind in {"non_numeric", "non_finite", "extreme_low", "extreme_high"}:
            hard_examples.append({"line": line, "value": cell, "class": kind})
        parsed.append(value)

    result: dict[str, Any] = {
        "n_rows": len(table),
        "bounds": {"hard_lo": outer_low, "lo": low, "hi": high, "hard_hi": outer_high},
        "counts": n,
        "n_hard_violations": len(hard_examples),
        "n_mild_violations": n["mild_low"] + n["mild_high"],
        "hard_violations": hard_examples,
        "stats_all_finite": _stats(finite),
        "stats_in_range": _stats(in_range),
        "overlaps": None,
        "gram_clusters": None,
    }

    items: list[str] | None = None
    if item_col is not None:
        translation = str.maketrans(dict(alias_map or {}))
        items = [cell.translate(translation) for cell in table.column(item_col)]
    sources = table.column(source_col) if source_col is not None else None
    if sources is not None:
        result["overlaps"] = _audit_overlaps(sources, items, parsed, value_decimals)
    if items is not None and gram_k is not None:
        result["gram_clusters"] = _audit_grams(items, sources, gram_k)
    return result


def _audit_overlaps(
    sources: list[str],
    items: list[str] | None,
    values: list[float | None],
    decimals: int | None,
) -> dict[str, Any]:
    """Pairs of sources sharing items and (item, value) keys, or bare values without items."""
    by_item: dict[str, set[Any]] = defaultdict(set)
    by_value: dict[str, set[Any]] = defaultdict(set)
    skipped = 0
    for i, source in enumerate(sources):
        item = items[i] if items is not None else None
        if not source or item == "":
            skipped += 1
            continue
        if item is not None:
            by_item[source].add(item)
        value = values[i]
        if value is not None:
            by_value[source].add((item, value if decimals is None else round(value, decimals)))
    item_pairs, shared_items = _overlap(by_item)
    value_pairs, shared_values = _overlap(by_value)
    pairs = []
    for a, b in item_pairs.keys() | value_pairs.keys():
        row: dict[str, Any] = {"source_a": a, "source_b": b}
        if items is not None:
            row["shared_items"] = item_pairs.get((a, b), 0)
            row["shared_item_values"] = value_pairs.get((a, b), 0)
            row["shared_pct_of_smaller"] = (
                100.0 * row["shared_items"] / min(len(by_item[a]), len(by_item[b]))
            )
        else:
            row["shared_values"] = value_pairs[a, b]
        pairs.append(row)
    rank = ("shared_item_values", "shared_items") if items is not None else ("shared_values",)
    pairs.sort(key=lambda r: (*(-r[c] for c in rank), r["source_a"], r["source_b"]))
    return {
        "key": "item" if items is not None else "value_only",
        "value_decimals": decimals,
        "n_rows_skipped": skipped,
        "n_sources": len({s for s in sources if s}),
        "n_shared_items": shared_items if items is not None else None,
        "n_shared_item_values": shared_values if items is not None else None,
        "n_shared_values": shared_values if items is None else None,
        "pairs": pairs,
    }


def _audit_grams(items: list[str], sources: list[str] | None, k: int) -> dict[str, Any]:
    held_by: dict[str, set[str]] = defaultdict(set)
    rows: Counter[str] = Counter()
    for i, item in enumerate(items):
        if item:
            rows[item] += 1
            if sources is not None and sources[i]:
                held_by[item].add(sources[i])
    clusters = cluster_kgrams(rows, k)
    linked: list[dict[str, Any]] = []
    n_cross_source = 0
    for members in clusters:
        held = sorted(set().union(*(held_by[m] for m in members)))
        n_cross_source += len(held) > 1
        if len(members) > 1:
            linked.append(
                {
                    "n_items": len(members),
                    "n_rows": sum(rows[m] for m in members),
                    "sources": held if sources is not None else None,
                    "items": members,
                }
            )
    linked.sort(key=lambda c: (-c["n_items"], c["items"]))
    return {
        "k": k,
        "n_distinct_items": len(rows),
        "n_items_shorter_than_k": sum(len(item) < k for item in rows),
        "n_clusters": len(clusters),
        "n_multi_item_clusters": len(linked),
        "n_cross_source_clusters": n_cross_source if sources is not None else None,
        "largest_cluster_items": max(map(len, clusters), default=0),
        "clusters": linked,
    }
