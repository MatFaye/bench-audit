"""JSON, compact-table and Markdown rendering of audit reports."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

#: Rows shown per table in the summary and Markdown formats. JSON is never truncated.
MAX_ROWS = 10


@dataclass(frozen=True)
class Section:
    title: str
    headers: Sequence[str]
    rows: Sequence[Sequence[Any]]
    truncate: bool = True

    def visible(self) -> list[list[str]]:
        rows = self.rows[:MAX_ROWS] if self.truncate else self.rows
        return [[_cell(v) for v in row] for row in rows]

    def more(self) -> str | None:
        hidden = len(self.rows) - MAX_ROWS
        return f"... {hidden} more (see --format json)" if self.truncate and hidden > 0 else None


def _json_safe(value: Any) -> Any:
    """Replace infinities with the strings ``"inf"``/``"-inf"`` so the output is strict JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        shown = ", ".join(map(str, value[:5]))
        return (shown + (f", ... ({len(value)} total)" if len(value) > 5 else "")) or "-"
    return " ".join(str(value).split())


def _design(r: dict[str, Any]) -> list[Section]:
    keys = (
        "n_observations", "n_rows_skipped", "n_sources", "n_conditions", "n_edges",
        "n_components", "min_anchor_budget", "cycle_rank", "n_cut_edges",
        "max_non_cut_leverage", "isolated_sources",
    )  # fmt: skip
    components = []
    for i, c in enumerate(r["components"], 1):
        res = c["source_resistance"] or {}
        components.append(
            [i, c["n_sources"], c["n_conditions"], c["n_edges"], c["cycle_rank"],
             res.get("mean"), res.get("max"), res.get("max_pair"), c["resistance_status"]]
        )  # fmt: skip
    return [
        Section("Design", ("quantity", "value"), [(k, r[k]) for k in keys], truncate=False),
        Section(
            "Components (effective resistance between sources)",
            ("#", "sources", "conditions", "edges", "q", "mean R", "max R", "max pair", "status"),
            components,
        ),
        Section(
            "Cut edges (leverage 1)",
            ("source", "condition", "observations"),
            [(e["source"], e["condition"], e["n_observations"]) for e in r["cut_edges"]],
        ),
    ]


def _leverage(r: dict[str, Any]) -> list[Section]:
    keys = (
        "n_rows", "n_rows_skipped", "n_groups", "harmonic_mean_size", "arithmetic_mean_size",
        "size_biased_mean_size", "tau2", "max_leverage", "max_leverage_group",
    )  # fmt: skip
    out = [
        Section("Leverage", ("quantity", "value"), [(k, r[k]) for k in keys], truncate=False),
        Section(
            "Groups by leverage",
            ("group", "n", "row share", "weight share", "leverage"),
            [
                (g["group"], g["n"], g["row_share"], g["weight_share"], g["leverage"])
                for g in r["groups"]
            ],
        ),
    ]
    cap = r["cap_leverage"]
    if cap is not None:
        out.insert(1, Section("Cap", ("quantity", "value"), list(cap.items()), truncate=False))
    return out


def _rankings(r: dict[str, Any]) -> list[Section]:
    schemes = list(r["models"][0]["mae"])
    models = [
        [m["model"], m["n_seeds"]]
        + [
            f"{m[metric][s]['value']:.6g} (#{m[metric][s]['rank']})"
            for metric in ("mae", "medae")
            for s in schemes
        ]
        for m in r["models"]
    ]
    short = {"row_weighted": "row", "group_macro": "group", "cluster_macro": "cluster"}
    metric_headers = [f"{name} {short[s]}" for name in ("MAE", "MedAE") for s in schemes]
    return [
        Section("Models: value (rank)", ("model", "seeds", *metric_headers), models),
        Section(
            "Rank flips",
            ("model a", "model b", "metric", "versus", "row delta", "versus delta"),
            [
                (f["model_a"], f["model_b"], f["metric"], f["versus"], f["row_weighted_delta"],
                 f["versus_delta"])
                for f in r["rank_flips"]
            ],
        ),
        Section(
            "MAE contrasts (a - b)",
            ("model a", "model b", "row", "group", "Cov/mean n", "top LOFO groups",
             "LOFO sign changes"),
            [
                (p["model_a"], p["model_b"], p["mae_delta"]["row_weighted"],
                 p["mae_delta"]["group_macro"], p["mae_delta"]["cov_over_mean_size"],
                 [f"{t['group']} ({t['shift']:+.3g})" for t in p["lofo"]["top"]],
                 p["lofo"]["n_sign_changes"])
                for p in r["pairs"]
            ],
        ),
    ]  # fmt: skip


def _contract(r: dict[str, Any]) -> list[Section]:
    b = r["bounds"]
    out = [
        Section(
            f"Values (nominal {b['lo']:g} to {b['hi']:g}, hard {b['hard_lo']:g} to "
            f"{b['hard_hi']:g})",
            ("class", "rows"),
            [("n_rows", r["n_rows"]), *r["counts"].items()],
            truncate=False,
        ),
        Section(
            "Statistics",
            ("subset", "min", "median", "mean", "max"),
            [
                (name, *s.values())
                for name in ("stats_all_finite", "stats_in_range")
                if (s := r[name]) is not None
            ],
        ),
        Section(
            "Hard violations",
            ("line", "value", "class"),
            [(v["line"], v["value"], v["class"]) for v in r["hard_violations"]],
        ),
    ]
    if r["overlaps"] is not None:
        pairs = r["overlaps"]["pairs"]
        headers = tuple(pairs[0]) if pairs else ("source_a", "source_b")
        rows = [tuple(p.values()) for p in pairs]
        out.append(Section("Cross-source overlaps", headers, rows))
    if r["gram_clusters"] is not None:
        grams = r["gram_clusters"]
        rows = [(k, v) for k, v in grams.items() if k != "clusters"]
        out.append(Section("Shared k-gram clusters", ("quantity", "value"), rows, truncate=False))
    return out


_SECTIONS: dict[str, Callable[[dict[str, Any]], list[Section]]] = {
    "design": _design,
    "leverage": _leverage,
    "rankings": _rankings,
    "contract": _contract,
}


def _sections(report: dict[str, Any]) -> tuple[list[Section], list[str]]:
    result = report["result"]
    sections = _SECTIONS[report["command"]](result)
    if report["gates"]:
        sections.append(
            Section(
                "Gates",
                ("gate", "threshold", "observed", "result"),
                [
                    (g["gate"], g["threshold"], g["observed"], "PASS" if g["passed"] else "FAIL")
                    for g in report["gates"]
                ],
            )
        )
    notes = [f"Note: {result['note']}"] if "note" in result else []
    notes += [f"Warning: {w}" for w in result.get("warnings", [])]
    return sections, notes


def to_summary(report: dict[str, Any]) -> str:
    sections, notes = _sections(report)
    lines: list[str] = []
    for section in sections:
        lines.append(section.title)
        if not section.rows:
            lines += ["  none", ""]
            continue
        cells = section.visible()
        if section.truncate:  # key-value blocks read better without a header line
            cells.insert(0, list(section.headers))
        widths = [max(map(len, column)) for column in zip(*cells)]
        for row in cells:
            lines.append("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if more := section.more():
            lines.append(f"  {more}")
        lines.append("")
    return "\n".join([*lines, *notes]).rstrip()


def to_markdown(report: dict[str, Any]) -> str:
    sections, notes = _sections(report)
    lines = [f"# bench-audit {report['command']}", ""]
    for section in sections:
        lines += [f"## {section.title}", ""]
        if not section.rows:
            lines += ["None.", ""]
            continue
        lines.append("| " + " | ".join(section.headers) + " |")
        lines.append("|" + " --- |" * len(section.headers))
        for row in section.visible():
            escaped = (v.replace("\\", "\\\\").replace("|", "\\|") for v in row)
            lines.append("| " + " | ".join(escaped) + " |")
        lines.append("")
        if more := section.more():
            lines += [more, ""]
    lines += [f"> {note}" for note in notes]
    return "\n".join(lines).rstrip()


RENDERERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "json": to_json,
    "summary": to_summary,
    "markdown": to_markdown,
}
