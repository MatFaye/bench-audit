"""Opt-in read-side adapters for tables written for the older audit tools.

Nothing here runs unless it is called: the command line and the ``audit_*``
functions keep their own defaults. Each adapter takes a :class:`Table` and
returns what an audit function accepts, and raises :class:`InputError` rather
than guess when rows would be counted twice or lost.
"""

from __future__ import annotations

import string
import warnings
from typing import Any, Literal

from .leverage import sizes_from_summary
from .table import InputError, Table

#: Cells the older tools read as a missing number (compared case-insensitively).
NA_TOKENS = frozenset({"", "na", "nan", "null", "none"})


class AdapterWarning(UserWarning):
    """An adapter dropped rows because the caller allowed it."""


def _lines(table: Table, rows: list[int]) -> str:
    shown = ", ".join(str(table.lines[i]) for i in rows[:5])
    return f"line(s) {shown}" + (", ..." if len(rows) > 5 else "")


def legacy_sizes(table: Table) -> dict[str, int]:
    """Read a ``family_id,n_g`` table as group sizes (``family_id`` becomes ``group_id``)."""
    if set(table.columns) != {"family_id", "n_g"}:
        raise InputError("a legacy sizes table must have exactly the columns family_id,n_g")
    columns = {"group_id": table.columns["family_id"], "n_g": table.columns["n_g"]}
    return sizes_from_summary(Table(columns, table.lines))


def roster_sizes(
    table: Table,
    *,
    track: str = "s5_leave_family",
    role: str = "test",
    on_duplicate: Literal["error", "warn"] = "error",
) -> dict[str, int]:
    """Group sizes from a split roster, counting each ``row_id`` once.

    Needs the columns ``track``, ``row_id``, ``family_id`` and ``outer_role``. Only
    rows of ``track`` are read, and only those with ``role`` are counted. A
    ``row_id`` counted twice is an error, or with ``on_duplicate="warn"`` is kept
    once with an :class:`AdapterWarning`. A ``row_id`` that changes family, or never
    has ``role``, is always an error.
    """
    if on_duplicate not in ("error", "warn"):
        raise InputError(f"on_duplicate must be 'error' or 'warn', got {on_duplicate!r}")
    tracks, roles = table.required("track"), table.required("outer_role")
    row_ids, families = table.required("row_id"), table.required("family_id")
    family_of: dict[str, str] = {}
    counted: set[str] = set()
    repeats: list[int] = []
    sizes: dict[str, int] = {}
    for i, row_id in enumerate(row_ids):
        if tracks[i] != track:
            continue
        if family_of.setdefault(row_id, families[i]) != families[i]:
            raise InputError(f"{_lines(table, [i])}: row_id {row_id!r} has two family_id values")
        if roles[i] != role:
            continue
        if row_id in counted:
            repeats.append(i)
            continue
        counted.add(row_id)
        sizes[families[i]] = sizes.get(families[i], 0) + 1
    if not counted:
        raise InputError(f"no row has track {track!r} and outer_role {role!r}")
    if len(counted) != len(family_of):
        raise InputError(
            f"{len(family_of) - len(counted)} row_id value(s) of track {track!r} never have "
            f"outer_role {role!r}"
        )
    if repeats:
        message = f"{len(repeats)} repeated {role!r} row_id entries at {_lines(table, repeats)}"
        if on_duplicate == "error":
            raise InputError(message)
        warnings.warn(f"{message}; each row_id was counted once", AdapterWarning, stacklevel=2)
    return sizes


def single_track_predictions(table: Table, track: str | None = None) -> Table:
    """One track of a prediction table, checked before ``row_id`` stops being visible.

    Needs ``track``, ``seed``, ``model``, ``row_id``, ``y_true`` and ``y_pred``.
    A table holding several tracks is an error unless ``track`` picks one, because
    pooling them would double every group. A repeated ``(seed, model, row_id)`` and
    any NA in ``y_true`` or ``y_pred`` are errors that name the lines. The result
    has no ``track`` or ``row_id`` column and suits :func:`audit_rankings`.
    """
    tracks = table.required("track")
    present = sorted(set(tracks))
    if track is None:
        if len(present) > 1:
            raise InputError(f"several tracks present, choose one: {', '.join(present)}")
        track = present[0]
    elif track not in present:
        raise InputError(f"track {track!r} not found; present: {', '.join(present)}")
    keep = [i for i, t in enumerate(tracks) if t == track]

    keys = [table.required(name) for name in ("seed", "model", "row_id")]
    seen: set[tuple[str, ...]] = set()
    repeats = []
    for i in keep:
        key = tuple(column[i] for column in keys)
        if key in seen:
            repeats.append(i)
        seen.add(key)
    if repeats:
        raise InputError(
            f"{len(repeats)} repeated (seed, model, row_id) at {_lines(table, repeats)}"
        )
    for name in ("y_true", "y_pred"):
        cells = table.column(name)
        missing = [i for i in keep if cells[i].lower() in NA_TOKENS]
        if missing:
            raise InputError(f"{len(missing)} NA value(s) in {name!r} at {_lines(table, missing)}")
    return Table(
        {
            name: [cells[i] for i in keep]
            for name, cells in table.columns.items()
            if name not in ("track", "row_id")
        },
        [table.lines[i] for i in keep],
    )


def legacy_aliases(*, t_to_u: bool = False) -> dict[str, str]:
    """Character aliases that upper-case ASCII letters, optionally also mapping T to U."""
    aliases = dict(zip(string.ascii_lowercase, string.ascii_uppercase))
    if t_to_u:
        aliases.update({"t": "U", "T": "U"})
    return aliases


def legacy_contract_options(
    *, items: bool = True, grams: bool = True, t_to_u: bool = False
) -> dict[str, Any]:
    """Keyword arguments giving :func:`audit_contract` the older tools' defaults.

    Bounds 0 to 100, values matched to 3 decimals, upper-cased items and 15-grams.
    Pass ``items=False`` without an item column, or ``grams=False`` to skip clustering.
    """
    options: dict[str, Any] = {"lo": 0.0, "hi": 100.0, "value_decimals": 3}
    if items:
        options["alias_map"] = legacy_aliases(t_to_u=t_to_u)
        if grams:
            options["gram_k"] = 15
    return options
