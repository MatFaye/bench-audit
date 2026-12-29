"""Offline check of how the reference set affects ranks in the lab Track 1 archive."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from itertools import combinations
from pathlib import Path
import sys

from bench_audit import Table, audit_rankings
from bench_audit.adapters import single_track_predictions

DIGEST = "5dfcdd847e8f83664b8ed0caefa390def0b31cddf1b3d3479f154396ea83a0bb"
TRACK = "s5_leave_family"
FOCUS = "M1_ModGNN_Full"
PANEL = {FOCUS, "B3_MLP_SeqMod", "B4_Pos1D_SeqMod", "M2_ModGNN_NoMod", "M3_ModGNN_NoCrossEdge"}
REFERENCES = {"B0_ConstMedian", "B1_DoseSeq_Ridge", "B2_DoseSeqMod_Ridge"}
WEIGHTS = ("group_macro", "row_weighted", "cluster_macro")


def track_one(path: Path) -> Table:
    """Keep only Track 1 and intern repeated IDs to limit memory use."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise SystemExit("This example requires the pinned lab OOF archive. SHA-256 mismatch.")
    names = ("model", "seed", "row_id", "family_id", "cluster_id", "track", "y_true", "y_pred")
    columns: dict[str, list[str]] = {name: [] for name in names}
    lines = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        indices = [header.index(name) for name in names]
        track_index = header.index("track")
        for row in reader:
            if row[track_index] == TRACK:
                lines.append(reader.line_num)
                for name, i in zip(names, indices):
                    columns[name].append(row[i] if name == "y_pred" else sys.intern(row[i]))
    return single_track_predictions(Table(columns, lines), track=TRACK)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oof", type=Path)
    args = parser.parse_args()
    all_rows = track_one(args.oof)
    if set(all_rows.column("model")) != PANEL | REFERENCES:
        raise SystemExit("Unexpected reference set")
    ix = [i for i, m in enumerate(all_rows.column("model")) if m in PANEL]
    five = Table({k: [v[i] for i in ix] for k, v in all_rows.columns.items()},
                 [all_rows.lines[i] for i in ix])
    # Count strict MAE order changes across all three pairs of weightings.
    # The API rank_flips list also includes MedAE and uses rows as its reference.
    original_scores: dict[str, tuple[float, ...]] = {}
    for table, expected in ((five, (5, 4, 1)), (all_rows, (6, 5, 1))):
        result = audit_rankings(table, "model", "family_id", "y_true", "y_pred",
                                cluster_col="cluster_id", seed_col="seed")
        models = {m["model"]: m for m in result["models"]}
        if (result["warnings"] or result["n_rows_per_run"] != 31_138
                or result["n_groups"] != 45 or result["n_clusters"] != 1253
                or any(m["n_seeds"] != (9 if k in PANEL else 1) for k, m in models.items())):
            raise SystemExit("Unexpected Track 1 coverage or warning")
        ranks = tuple(models[FOCUS]["mae"][w]["rank"] for w in WEIGHTS)
        scores = {k: tuple(models[k]["mae"][w]["value"] for w in WEIGHTS) for k in PANEL}
        if ranks != expected or (original_scores and scores != original_scores):
            raise SystemExit("Rank or score mismatch")
        orders = {key: tuple(m["mae"][w]["rank"] for w in WEIGHTS) for key, m in models.items()}
        if any(len(set(col)) != len(models) for col in zip(*orders.values())):
            raise SystemExit("Expected strict MAE orders on this archive")
        pairs = list(combinations(sorted(orders), 2))
        changed = [(a, b) for a, b in pairs
                   if len({x < y for x, y in zip(orders[a], orders[b])}) == 2]
        involving_m1 = sum(FOCUS in pair for pair in changed)
        counts = (len(changed), involving_m1)
        if counts != ((5, 4) if table is five else (14, 6)):
            raise SystemExit("Unexpected pair reversal counts")
        print(f"{len(changed)}/{len(pairs)} distinct pairs reverse MAE order, "
              f"{involving_m1} involving M1")
        original_scores = scores
        print(f"{len(models)} candidates: M1 MAE ranks {ranks} (family, row, cluster)")
    print("All 15 original model-by-weighting MAEs are unchanged.")


if __name__ == "__main__":
    main()
