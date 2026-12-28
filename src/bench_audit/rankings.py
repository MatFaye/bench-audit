"""How model rankings depend on weighting rows, groups or clusters equally.

For per-group mean absolute errors ``m_g`` and sizes ``n_g``,

    row_MAE - group_macro_MAE = Cov_G(n_g, m_g) / mean(n_g)

exactly, with the population covariance over groups. The same identity holds
for a contrast between two models, with ``d_g = m_g(A) - m_g(B)``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .table import InputError, Table, distinct_columns

FloatArray = NDArray[np.float64]
#: Larger absolute errors could overflow the sums and products below.
MAX_ERROR = 1e150
METRICS = ("mae", "medae")
TOP = 3


def _sign(delta: float, scale: float) -> int:
    """Sign of a difference, treating rounding-level differences as ties."""
    return 0 if abs(delta) <= 1e-12 * scale else (1 if delta > 0 else -1)


def _ranks(scores: dict[str, float]) -> dict[str, int]:
    """Competition ranks (1 = lowest error; ties share the best rank)."""
    return {
        m: 1 + sum(_sign(s - other, max(s, other)) > 0 for other in scores.values())
        for m, s in scores.items()
    }


def _lofo(d: FloatArray, sizes: FloatArray, groups: list[str], scale: float) -> dict[str, Any]:
    """Leave-one-group-out shifts of the unweighted group mean of ``d``."""
    if len(d) < 2:
        return {"top": [], "n_sign_changes": 0}
    macro = float(d.mean())
    left_out = (math.fsum(d) - d) / (len(d) - 1)
    order = sorted(range(len(d)), key=lambda i: (-abs(left_out[i] - macro), groups[i]))
    base = _sign(macro, scale)
    return {
        "top": [
            {
                "group": groups[i],
                "n": int(sizes[i]),
                "group_value": float(d[i]),
                "macro_without_group": float(left_out[i]),
                "shift": float(left_out[i] - macro),
            }
            for i in order[:TOP]
        ],
        "n_sign_changes": sum(_sign(float(x), scale) * base < 0 for x in left_out),
    }


def _decomposition(values: FloatArray, sizes: FloatArray) -> dict[str, float]:
    macro = float(values.mean())
    row = float(sizes @ values / sizes.sum())
    covariance = float(np.mean((sizes - sizes.mean()) * (values - macro)))
    return {
        "row_weighted": row,
        "group_macro": macro,
        "row_minus_macro": row - macro,
        "cov_size_error": covariance,
        "cov_over_mean_size": covariance / float(sizes.mean()),
    }


def audit_rankings(
    table: Table,
    model_col: str,
    group_col: str,
    y_true_col: str,
    y_pred_col: str,
    cluster_col: str | None = None,
    seed_col: str | None = None,
) -> dict[str, Any]:
    """Compare model rankings under row, group-macro and (optionally) cluster-macro weighting.

    Metrics are computed within each seed and then averaged over a model's
    seeds; predictions are never ensembled. Every model and seed must cover the
    same number of rows per group (and cluster), otherwise the averages would
    not be comparable and :class:`InputError` is raised.
    """
    distinct_columns(model_col, group_col, y_true_col, y_pred_col, cluster_col, seed_col)
    models = table.required(model_col)
    groups = table.required(group_col)
    clusters = table.required(cluster_col) if cluster_col else None
    seeds = table.required(seed_col) if seed_col else [""] * len(table)
    y_true = np.array(table.floats(y_true_col))
    with np.errstate(over="ignore"):
        errors = np.abs(y_true - np.array(table.floats(y_pred_col)))
    if errors.max() > MAX_ERROR:
        line = table.lines[int(np.argmax(errors))]
        raise InputError(f"line {line}: the absolute error exceeds {MAX_ERROR:g}")

    runs: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (m, s) in enumerate(zip(models, seeds)):
        runs[m][s].append(i)
    names = sorted(runs)
    schemes: dict[str, list[str]] = {"group_macro": groups}
    if clusters is not None:
        schemes["cluster_macro"] = clusters

    group_ids = sorted(set(groups))
    reference: dict[str, dict[str, int]] = {}
    reference_truth: dict[str, FloatArray] | None = None
    truth_differs: set[str] = set()
    scores: dict[str, dict[str, dict[str, float]]] = {
        metric: {scheme: {} for scheme in ("row_weighted", *schemes)} for metric in METRICS
    }
    group_mae: dict[str, FloatArray] = {}
    for m in names:
        per_seed: dict[tuple[str, str], list[float]] = defaultdict(list)
        per_seed_group: list[list[float]] = []
        for s, rows in sorted(runs[m].items()):
            run = f"model {m!r}" + (f", seed {s!r}" if seed_col else "")
            run_errors = errors[rows]
            per_seed["mae", "row_weighted"].append(float(run_errors.mean()))
            per_seed["medae", "row_weighted"].append(float(np.median(run_errors)))
            for scheme, labels in schemes.items():
                units: dict[str, list[int]] = defaultdict(list)
                for i in rows:
                    units[labels[i]].append(i)
                counts = {u: len(idx) for u, idx in units.items()}
                expected = reference.setdefault(scheme, counts)
                if counts != expected:
                    bad = min(
                        u
                        for u in counts.keys() | expected.keys()
                        if counts.get(u) != expected.get(u)
                    )
                    raise InputError(
                        f"{run} has {counts.get(bad, 0)} rows in {scheme.split('_')[0]} {bad!r} "
                        f"but the first run has {expected.get(bad, 0)}; every model and seed must "
                        "be scored on the same rows (are repeated seeds missing a seed column?)"
                    )
                means = [float(errors[units[u]].mean()) for u in sorted(units)]
                medians = [float(np.median(errors[units[u]])) for u in sorted(units)]
                per_seed["mae", scheme].append(math.fsum(means) / len(means))
                per_seed["medae", scheme].append(math.fsum(medians) / len(medians))
                if scheme == "group_macro":
                    per_seed_group.append(means)
                    truth = {u: np.sort(y_true[idx]) for u, idx in units.items()}
                    reference_truth = reference_truth or truth
                    if any(
                        not np.allclose(truth[u], reference_truth[u], rtol=1e-9, atol=0.0)
                        for u in truth
                    ):
                        truth_differs.add(m)
        for (metric, scheme), values in per_seed.items():
            scores[metric][scheme][m] = math.fsum(values) / len(values)
        group_mae[m] = np.array(per_seed_group).mean(axis=0)

    sizes = np.array([reference["group_macro"][g] for g in group_ids], dtype=np.float64)
    ranks = {
        metric: {scheme: _ranks(by_model) for scheme, by_model in by_scheme.items()}
        for metric, by_scheme in scores.items()
    }

    pairs = []
    flips: list[dict[str, Any]] = []
    for a, b in combinations(names, 2):
        scale = max(scores["mae"]["row_weighted"][a], scores["mae"]["row_weighted"][b])
        d = group_mae[a] - group_mae[b]
        pair_flips = []
        for metric in METRICS:
            delta = {
                scheme: by_model[a] - by_model[b] for scheme, by_model in scores[metric].items()
            }
            signs = {
                scheme: _sign(delta[scheme], max(by_model[a], by_model[b]))
                for scheme, by_model in scores[metric].items()
            }
            for scheme in schemes:
                if signs["row_weighted"] * signs[scheme] < 0:
                    pair_flips.append(
                        {
                            "metric": metric,
                            "versus": scheme,
                            "row_weighted_delta": delta["row_weighted"],
                            "versus_delta": delta[scheme],
                        }
                    )
        flips.extend({"model_a": a, "model_b": b, **f} for f in pair_flips)
        pairs.append(
            {
                "model_a": a,
                "model_b": b,
                "rank_flip": bool(pair_flips),
                "mae_delta": _decomposition(d, sizes),
                "lofo": _lofo(d, sizes, group_ids, scale),
            }
        )

    warnings = []
    if truth_differs:
        warnings.append(
            "target values differ from the first run's within at least one group for: "
            + ", ".join(sorted(truth_differs))
        )
    return {
        "n_rows": len(table),
        "n_models": len(names),
        "n_groups": len(group_ids),
        "n_clusters": len(reference["cluster_macro"]) if clusters is not None else None,
        "n_rows_per_run": int(sizes.sum()),
        "any_rank_flip": bool(flips),
        "rank_flips": flips,
        "models": [
            {
                "model": m,
                "n_seeds": len(runs[m]),
                **{
                    metric: {
                        scheme: {
                            "value": scores[metric][scheme][m],
                            "rank": ranks[metric][scheme][m],
                        }
                        for scheme in scores[metric]
                    }
                    for metric in METRICS
                },
                "mae_decomposition": _decomposition(group_mae[m], sizes),
                "lofo_top": _lofo(group_mae[m], sizes, group_ids, 0.0)["top"],
            }
            for m in names
        ],
        "pairs": pairs,
        "warnings": warnings,
    }
