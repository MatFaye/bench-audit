# bench-audit

**Check a tabular regression benchmark before training and test a leaderboard with predictions you already have.** Use this offline tool when sources, groups or repeated items make a row average hard to interpret. It reads CSV/TSV (including `.gz`), treats IDs as opaque strings and needs only NumPy at runtime. It never trains models or uploads data.

| Question | Command | What you get |
| --- | --- | --- |
| Which sources share comparable conditions in the design? | `design` | Components, anchor budget, cycles and cut edges under an additive design |
| Which groups dominate the score? | `leverage` | Weight shares and a group-size leverage cap |
| Which pairs change order under different weightings? | `rankings` | Descriptive MAE and MedAE ranks, reversals and group influence |
| Where do labels or items violate a declared rule? | `contract` | Range flags and shared items for inspection |

Install the [**benchlint** distribution](https://pypi.org/project/benchlint/0.1.0/) on Python 3.10+. It provides the **bench-audit** command and the **bench_audit** Python package.

```bash
python -m pip install benchlint==0.1.0
bench-audit --help
```

**Start with the [executed Track 1 notebook](examples/replay_lab_audit.ipynb)** for a worked example using 1,494,624 frozen predictions. The [companion paper](https://doi.org/10.64898/2026.12.30.777652), *When Do Benchmark Rankings Survive Scrutiny?* (bioRxiv v1, posted December 31, 2026; not peer reviewed), and the [study repository](https://github.com/MatFaye/lab) describe the siRNA-specific preprocessing, split-roster checks and prespecified statistical decisions. The [Arm C dataset v1](https://doi.org/10.5281/zenodo.25760333) contains the retrospective row-level predictions and split manifest; it is distinct from the historical Track 1 example here. The [v1.2.2 study archive](https://doi.org/10.5281/zenodo.25652557) predates this example. For current replay files use the linked GitHub repository.

Use bench-audit to diagnose a claim. A reversal in point estimates alone cannot establish statistical superiority. A connected graph alone cannot show that assays are biologically comparable.

## Commands

### `design`: which source contrasts are estimable?

```bash
bench-audit design data.csv --source-col source --cond-col condition --require-connected
```

Each distinct (source, condition) pair is one edge of a bipartite graph. The report gives connected components `K`, isolated sources, the minimum anchor budget `K - 1`, the cycle rank `q = E - |I| - |J| + K`, cut edges, and effective resistance between sources in each component.

A connected tree has `K=1` and `q=0`. All source contrasts are estimable in the additive model, but no cycle is available to test non-additivity. Connecting components requires feasible cross-component cells.

Repeated rows do not add edges. They, or `--count-col`, set the edge's conductance, so more observations mean lower resistance. Leverage is conductance times resistance and equals 1 exactly on cut edges. Numerical resistance is skipped for a component with more than 2000 vertices on its smaller side, and the source-by-source summary for one with more than 2000 sources; the graph counts are always exact.

### `leverage`: how much does equal-group weighting amplify small groups?

```bash
bench-audit leverage data.csv --group-col group --max-leverage 20
bench-audit leverage data.csv --group-col group --cap-leverage 20
bench-audit leverage --sizes sizes.csv --tau2 0.05     # sizes.csv: group_id,n_g
```

Group weights are `1 / (1/n_g + tau2)`. `--tau2 0` weights rows equally and `--tau2 inf` (default) weights groups equally. Leverage is a group's weight share divided by its row share.

`--cap-leverage M` returns the **largest** `tau2` whose maximum leverage is at most `M`. Maximum leverage never decreases in `tau2`, so the smallest feasible value is always 0 (plain row weighting); the upper end is the informative one. In JSON they are `cap_leverage.largest_feasible_tau2` and `cap_leverage.smallest_feasible_tau2`. The status is `solved`, `not_binding` (equal-group weighting already obeys the cap, so the answer is `inf`) or `infeasible` (`0 < M < 1`, exit code 1). `M <= 0` is a usage error (exit code 2).

`--max-leverage` checks the weighting at `--tau2`, not the one solved for by `--cap-leverage`.

**Breaking change:** the solved value used to be `cap_leverage.tau2`. That key no longer exists; read `cap_leverage.largest_feasible_tau2`.

**Hard cap and display precision.** For the 45-family Track 1 roster below, a fixed cap of 42.48 gives the boundary shown in the first row. Pass the solver output back at full precision. The final row uses the paper's separate DerSimonian–Laird (DL) estimate. The two calculations answer different questions.

| `--tau2` | Max leverage | `--max-leverage 42.48` |
| --- | --- | --- |
| `0.05149586804068377` (solved) | 42.48 | exit 0 |
| `0.0514958` (rounded down) | just under 42.48 | exit 0 |
| `0.0514959` (rounded to 6 digits) | just over 42.48 | exit 1 |
| `0.051497` (DL estimate) | 42.4808 | exit 1 |

For a display check, 42.4808 rounds to 42.48. For a prespecified cap, retain the original limit and test the unrounded leverage. The DL estimate exceeds that cap.

Leverage is conditional on the group sizes. The historical lab grouping used an outcome-matching rule. For a prospective outcome-blind audit, define groups without target labels.

### `rankings`: does the winner depend on the weighting?

```bash
bench-audit rankings preds.csv --model-col model --group-col group \
    --y-true-col y --y-pred-col yhat --seed-col seed --fail-on-rank-flip
```

Reports MAE and MedAE averaged over rows and over groups (and over `--cluster-col` units), order reversals relative to row weighting, and the three groups whose removal moves each group-macro MAE contrast most. A tie under one weighting is not a reversal. The gap between the two MAE averages is decomposed exactly as `row - macro = Cov(n_g, m_g) / mean(n_g)`.

Each item in `rank_flips` identifies a model pair, a metric (`mae` or `medae`) and an alternative weighting (`versus`). The reference is always row weighting. For a count of distinct MAE pairs, filter by metric and deduplicate the two model IDs. For the direct group-versus-cluster comparison, compare the two reported orders separately.

With `--seed-col`, each seed is scored separately and the scores are averaged. Every model and seed must have the same number of rows in every group (and cluster); anything else is an input error. Targets that differ between models only add an entry to `warnings`, so check it.

### `contract`: are the values and items what they claim to be?

```bash
bench-audit contract data.csv --val-col y --lo 0 --hi 100 \
    --source-col source --item-col item --gram-k 12 --alias-map "x=y"
```

Every value is put in one class: missing, non-numeric, non-finite, extreme, mild (outside `--lo/--hi` but within the hard limits) or in range. If both `--lo` and `--hi` are given, hard limits default to one range width beyond them. Otherwise nothing is classed as extreme until you set `--hard-lo/--hard-hi`. Write negative bounds in scientific notation with an equals sign: `--lo=-1e3`.

With `--source-col`, it lists source pairs sharing items and identical (item, value) pairs, or just values if there is no `--item-col`. Values match exactly unless `--value-decimals` is given. `--gram-k` clusters items connected by a shared contiguous substring of that length. `--alias-map` replaces characters in items first. Matching is case-sensitive.

These findings are reported, not gated: `contract` exits 0 unless the input is unusable.

## Output and exit codes

`--format json` (default, complete), `summary` or `markdown` (tables cut to 10 rows). Output is UTF-8. Infinite values are written as the string `"inf"` in JSON. `--delimiter` overrides the separator implied by the file extension. Options go after the subcommand.

| Code | Meaning |
| --- | --- |
| 0 | Report produced and every requested gate passed |
| 1 | A gate failed: `--require-connected`, `--max-leverage`, `--fail-on-rank-flip`, or an infeasible `--cap-leverage` |
| 2 | Input or usage error, including column names that collide after stripping BOM and whitespace |

The older audit tools accepted some malformed files with exit code 0. Here they are errors, so a script that relied on the old behaviour will now stop:

| Input | Older tools | `bench-audit` |
| --- | --- | --- |
| Header but no records, or no usable keys | 0 | 2 |
| Rows with too few or too many fields, or an unclosed quote | 0 | 2 |
| Duplicate column names | 0 or 2, depending on the tool | 2 |
| Tab-separated file with an unknown extension such as `.txt` | 2 | 0 (the header is checked for tabs) |

A disconnected design is reported with exit 0 by `bench-audit design` unless you pass `--require-connected`. That flag belongs to this CLI.

## Reading tables from the older tools

`bench_audit.adapters` is opt-in and available from Python only. It changes no command-line default.

```python
from bench_audit import audit_contract, audit_leverage, audit_rankings, read_table
from bench_audit.adapters import (
    legacy_contract_options, legacy_sizes, roster_sizes, single_track_predictions,
)

audit_leverage(roster_sizes(read_table("roster.csv.gz")), cap=42.48)
audit_leverage(legacy_sizes(read_table("sizes.csv")))      # family_id,n_g

preds = single_track_predictions(read_table("preds.csv"), track="s5_leave_family")
audit_rankings(preds, "model", "family_id", "y_true", "y_pred",
               seed_col="seed", cluster_col="cluster_id")

audit_contract(read_table("data.csv"), "y", "source", "item", **legacy_contract_options())
```

- `roster_sizes` keeps `track == "s5_leave_family"` and `outer_role == "test"` (both can be changed) and counts each `row_id` once. A repeat is an error, or an `AdapterWarning` with `on_duplicate="warn"`.
- `single_track_predictions` rejects a file with several tracks unless you choose one, repeated `(seed, model, row_id)`, and NA values, naming the lines. The `rankings` command cannot see these problems, because it never reads `track` or `row_id`.
- `legacy_contract_options` sets bounds 0 to 100, 3 decimals, 15-grams and upper-cased items. `t_to_u=True` also maps T to U. The command-line equivalent is `--lo 0 --hi 100 --value-decimals 3 --gram-k 15` plus `--alias-map`.

### Replay the candidate sets in lab Table 2

With a local [lab checkout](https://github.com/MatFaye/lab) beside this repository, run from the bench-audit root after installing the package. Set `LAB` to the checkout root if it lives elsewhere.

```bash
LAB=../lab
python examples/replay_lab_panel.py "$LAB/methods/multi-source-regression/stage5_eval/unblinded_out/stage5_oof_predictions.csv.gz"
```

For the step-by-step version, open [replay_lab_audit.ipynb](examples/replay_lab_audit.ipynb) in a Jupyter kernel with `benchlint==0.1.0`. It also checks the adjacent `sap_unblinded_analysis.json` (L4). Set `BENCH_AUDIT_OOF` to an absolute predictions path if needed. No raw corpora are needed.

The script verifies the input digest (lab manifest L2), selects `s5_leave_family`, and checks the original mean losses in both candidate sets. The adapter alone retains **all** models on the track. Use the scheduled five for Table 2.

| Candidates | M1 Equal-Family rank | Equal-Row | Equal-Cluster |
| --- | ---: | ---: | ---: |
| B3, B4, M1, M2, M3 (nine seeds each) | 5 | 4 | 1 |
| Same five plus B0, B1, B2 (one run each) | 6 | 5 | 1 |

All 15 original MAEs stay fixed. Adding candidates can change rank numbers while preserving every contrast among the original five. This example checks descriptive ranks. Use `make replay-oof` in lab for outer-roster alignment and the two locked statistical decisions. The adapter drops row IDs after its duplicate checks, so matching group counts alone cannot certify row pairing.

**What changes?** In the original five-model panel, 5 of 10 pairs reverse under at least one of the three MAE weightings. Four of these involve M1. Only B4 versus M3 changes among the other six pairs. Adding B0–B2 gives 14 of 28 distinct reversing pairs, six involving M1. These are descriptive results for the original parser.

The eight-model notebook shows two different totals of 28. The API reports 20 MAE and 8 MedAE records relative to rows. Comparing all three pairs of MAE weightings gives 10 family–row, 10 row–cluster and 8 family–cluster events. There are no ties here, so each unstable pair contributes two events to this second total.

## Checking a real `K=2, q=8` design

The tests cover a synthetic graph of this shape. The real table was checked by hand on 2026-12-28 and gave every value in step 4. It is third-party data and is not included here. To repeat the check:

1. Use the **all-dosed** table. The nM-only subset is a different graph (`K=1, q=3`).
2. Normalise labels first: one spelling per source, and the same condition labels as the published census. A variant spelling can leave `K` and `q` unchanged, so they do not prove the labels are clean.
3. Run `bench-audit design table.csv --source-col source --cond-col condition`, adding `--count-col count` if rows are already aggregated.
4. Expect `n_sources` 8, `n_conditions` 16, `n_edges` 30, `n_components` 2, `cycle_rank` 8, `min_anchor_budget` 1, no `isolated_sources`, and `n_observations` 10200.
5. Use the mapping below for comparisons with lab. Its optional `reviewer/replay_gene_census.py` replays the 28 census rows from the full export.

| Quantity | bench-audit | lab |
| --- | --- | --- |
| Independent cycles on distinct cells | `cycle_rank` | Census `q_cycle_rank`, or `sap_evaluator.graph` field `q_simple` |
| Cycles counting parallel observations | Not reported | `sap_evaluator.graph` field `q` on repeated rows |
| Resistance conductance | Observation count per cell | Match weights first. The design simulation uses unit or precision weights, including variance and replication choices. |

## Library

```python
from bench_audit import audit_design, read_table, solve_leverage_cap

audit_design(read_table("data.csv"), "source", "condition")["cycle_rank"]
solve_leverage_cap({"a": 1, "b": 9, "c": 90}, cap=5.0)["largest_feasible_tau2"]
```

## Development

```bash
pip install -e ".[test,typecheck]"
pytest
mypy
```

## Companion paper citation

Liu, B., & Tang, D. (2026). *When Do Benchmark Rankings Survive Scrutiny? Identifiability, Leakage, and Estimand Sensitivity in Multi-Source siRNA Potency Prediction*. bioRxiv [Preprint]. https://doi.org/10.64898/2026.12.30.777652

For software use, also record the `benchlint` package version and repository commit. The study software archive and Arm C dataset retain their own DOIs; the bioRxiv DOI identifies the paper, not the package release.
