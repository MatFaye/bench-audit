"""How much a group-weighted average amplifies small groups, from group sizes alone.

With sizes ``n_g`` summing to ``N`` and a working variance ratio ``tau2``,

    w_g = 1 / (1/n_g + tau2),   s_g = w_g / sum(w),   leverage_g = s_g / (n_g / N).

``tau2 = 0`` weights every row equally (all leverages are 1); ``tau2 = inf``
weights every group equally (leverage ``mean(n) / n_g``).

The largest leverage always belongs to the smallest group and never decreases
in ``tau2``. The values of ``tau2`` that respect a cap therefore form an
interval ``[0, t]``: its lower end is always 0, and the informative answer is
the upper end ``t``, the weighting closest to equal-group that still obeys it.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from .table import InputError, Table

GROUPING_NOTE = (
    "Size-only leverage auditing assumes the group definitions were formed "
    "independently of the target labels; it cannot detect label-dependent grouping."
)


def _check_sizes(sizes: Mapping[str, int]) -> None:
    if not sizes:
        raise InputError("expected at least one group")
    for group, n in sizes.items():
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InputError(f"group {group!r}: size must be a positive integer, got {n!r}")


def _check_tau2(tau2: float) -> None:
    if math.isnan(tau2) or tau2 < 0:
        raise InputError("tau2 must be nonnegative or inf")


def _weight(n: int, tau2: float) -> float:
    return 1.0 if math.isinf(tau2) else 1.0 / (1.0 / n + tau2)


def _weight_sum(size_counts: Mapping[int, int], tau2: float) -> float:
    return math.fsum(k * _weight(n, tau2) for n, k in size_counts.items())


def _leverage(n: int, tau2: float, weight_sum: float, total: int) -> float:
    """Shared by the forward and inverse calculations, so a solved cap holds exactly."""
    return 1.0 if tau2 == 0 else (_weight(n, tau2) / weight_sum) / (n / total)


def group_leverage(sizes: Mapping[str, int], tau2: float = math.inf) -> dict[str, dict[str, Any]]:
    """Per-group size, row share, weight share and leverage at a fixed ``tau2``."""
    _check_sizes(sizes)
    _check_tau2(tau2)
    total = sum(sizes.values())
    norm = _weight_sum(Counter(sizes.values()), tau2)
    return {
        g: {
            "n": n,
            "row_share": n / total,
            "weight_share": _weight(n, tau2) / norm,
            "leverage": _leverage(n, tau2, norm, total),
        }
        for g, n in sizes.items()
    }


def solve_leverage_cap(sizes: Mapping[str, int], cap: float) -> dict[str, Any]:
    """Find the ``tau2`` interval whose maximum leverage is at most ``cap``.

    ``largest_feasible_tau2`` is the answer: the upper end of the interval,
    bisected to adjacent floats and always on the feasible side.
    ``smallest_feasible_tau2`` is always 0 when the cap is feasible, and
    ``max_leverage`` is the leverage at the largest feasible value. ``status`` is
    ``"infeasible"`` (``cap < 1``: even row weighting has leverage 1),
    ``"not_binding"`` (equal-group weighting already obeys the cap, so the
    answer is ``inf``) or ``"solved"``.
    """
    _check_sizes(sizes)
    if math.isnan(cap) or cap <= 0:
        raise InputError("the leverage cap must be a positive number")
    total = sum(sizes.values())
    n_min = min(sizes.values())
    size_counts = Counter(sizes.values())

    def peak(tau2: float) -> float:
        return _leverage(n_min, tau2, _weight_sum(size_counts, tau2), total)

    result: dict[str, Any] = {"cap": cap, "smallest_feasible_tau2": 0.0}
    if cap < 1.0:
        return {
            **result,
            "status": "infeasible",
            "smallest_feasible_tau2": None,
            "largest_feasible_tau2": None,
            "max_leverage": None,
        }
    if peak(math.inf) <= cap:
        return {
            **result,
            "status": "not_binding",
            "largest_feasible_tau2": math.inf,
            "max_leverage": peak(math.inf),
        }
    if cap == 1.0:
        return {**result, "status": "solved", "largest_feasible_tau2": 0.0, "max_leverage": 1.0}

    lo = hi = 1.0
    while peak(hi) <= cap:
        lo, hi = hi, hi * 2.0
        if math.isinf(hi):  # the cap is within rounding error of the equal-group value
            return {
                **result,
                "status": "solved",
                "largest_feasible_tau2": lo,
                "max_leverage": peak(lo),
            }
    while peak(lo) > cap:
        lo, hi = lo / 2.0, lo
    while True:
        mid = lo + (hi - lo) / 2.0
        if mid in (lo, hi):
            break
        if peak(mid) <= cap:
            lo = mid
        else:
            hi = mid
    return {**result, "status": "solved", "largest_feasible_tau2": lo, "max_leverage": peak(lo)}


def audit_leverage(
    sizes: Mapping[str, int],
    tau2: float = math.inf,
    cap: float | None = None,
    n_rows_skipped: int = 0,
) -> dict[str, Any]:
    """Summarise group sizes and leverages at ``tau2``; optionally invert a cap."""
    groups = group_leverage(sizes, tau2)
    total, g = sum(sizes.values()), len(sizes)
    ranked = sorted(groups.items(), key=lambda kv: (-kv[1]["leverage"], kv[1]["n"], kv[0]))
    return {
        "n_rows": total,
        "n_rows_skipped": n_rows_skipped,
        "n_groups": g,
        "harmonic_mean_size": g / math.fsum(1.0 / n for n in sizes.values()),
        "arithmetic_mean_size": total / g,
        "size_biased_mean_size": sum(n * n for n in sizes.values()) / total,
        "tau2": tau2,
        "max_leverage": ranked[0][1]["leverage"],
        "max_leverage_group": ranked[0][0],
        "cap_leverage": None if cap is None else solve_leverage_cap(sizes, cap),
        "groups": [{"group": name, **entry} for name, entry in ranked],
        "note": GROUPING_NOTE,
    }


def sizes_from_rows(table: Table, group_col: str) -> tuple[dict[str, int], int]:
    """Count rows per group; returns ``(sizes, rows skipped for a blank group)``."""
    counts = Counter(table.column(group_col))
    skipped = counts.pop("", 0)
    if not counts:
        raise InputError(f"column {group_col!r} has no non-blank group")
    return dict(counts), skipped


def sizes_from_summary(table: Table) -> dict[str, int]:
    """Read a pre-aggregated two-column ``group_id,n_g`` table."""
    if set(table.columns) != {"group_id", "n_g"}:
        raise InputError("a sizes table must have exactly the columns group_id,n_g")
    sizes: dict[str, int] = {}
    for group, n, line in zip(table.required("group_id"), table.column("n_g"), table.lines):
        if group in sizes:
            raise InputError(f"line {line}: duplicate group_id {group!r}")
        if not (n.isascii() and n.isdigit() and int(n) > 0):
            raise InputError(f"line {line}: n_g must be a positive integer, got {n!r}")
        sizes[group] = int(n)
    return sizes
