"""Command line interface. Exit codes: 0 pass, 1 gate failure, 2 input or usage error."""

from __future__ import annotations

import argparse
import io
import math
import sys
from collections.abc import Sequence
from typing import Any

from ._version import __version__
from .contract import audit_contract, parse_alias_map
from .design import audit_design
from .leverage import audit_leverage, sizes_from_rows, sizes_from_summary
from .rankings import audit_rankings
from .render import RENDERERS
from .table import InputError, read_table

Outcome = tuple[dict[str, Any], list[dict[str, Any]]]


def _gate(name: str, threshold: Any, observed: Any, passed: bool) -> dict[str, Any]:
    return {"gate": name, "threshold": threshold, "observed": observed, "passed": passed}


def _run_design(args: argparse.Namespace) -> Outcome:
    table = read_table(args.input, args.delimiter)
    result = audit_design(table, args.source_col, args.cond_col, args.count_col)
    gates = []
    if args.require_connected:
        k = result["n_components"]
        gates.append(_gate("require-connected", 1, k, k == 1))
    return result, gates


def _run_leverage(args: argparse.Namespace) -> Outcome:
    skipped = 0
    if args.sizes is not None:
        if args.input is not None or args.group_col is not None:
            raise InputError("use either INPUT with --group-col, or --sizes, not both")
        sizes = sizes_from_summary(read_table(args.sizes, args.delimiter))
    elif args.input is None or args.group_col is None:
        raise InputError("give INPUT with --group-col, or --sizes FILE")
    else:
        sizes, skipped = sizes_from_rows(read_table(args.input, args.delimiter), args.group_col)
    result = audit_leverage(sizes, args.tau2, args.cap_leverage, skipped)
    gates = []
    if args.max_leverage is not None:
        if math.isnan(args.max_leverage):
            raise InputError("--max-leverage must not be NaN")
        observed = result["max_leverage"]
        gates.append(
            _gate("max-leverage", args.max_leverage, observed, observed <= args.max_leverage)
        )
    if args.cap_leverage is not None:
        status = result["cap_leverage"]["status"]
        gates.append(_gate("cap-leverage", args.cap_leverage, status, status != "infeasible"))
    return result, gates


def _run_rankings(args: argparse.Namespace) -> Outcome:
    result = audit_rankings(
        read_table(args.input, args.delimiter),
        args.model_col,
        args.group_col,
        args.y_true_col,
        args.y_pred_col,
        args.cluster_col,
        args.seed_col,
    )
    gates = []
    if args.fail_on_rank_flip:
        n = len(result["rank_flips"])
        gates.append(_gate("fail-on-rank-flip", 0, n, n == 0))
    return result, gates


def _run_contract(args: argparse.Namespace) -> Outcome:
    result = audit_contract(
        read_table(args.input, args.delimiter),
        args.val_col,
        args.source_col,
        args.item_col,
        lo=args.lo,
        hi=args.hi,
        hard_lo=args.hard_lo,
        hard_hi=args.hard_hi,
        value_decimals=args.value_decimals,
        gram_k=args.gram_k,
        alias_map=None if args.alias_map is None else parse_alias_map(args.alias_map),
    )
    return result, []


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--format", choices=sorted(RENDERERS), default="json")
    common.add_argument(
        "--delimiter", type=lambda s: "\t" if s in ("tab", "\\t") else s,
        help="field delimiter (default: from the file extension, else the header line)",
    )  # fmt: skip

    parser = argparse.ArgumentParser(
        prog="bench-audit",
        description="Offline data-contract and evaluation-sensitivity audits for tabular "
        "regression data.",
        epilog="exit codes: 0 pass, 1 gate failure, 2 input or usage error",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("design", parents=[common], help="source-condition connectivity")
    p.add_argument("input")
    p.add_argument("--source-col", required=True)
    p.add_argument("--cond-col", required=True)
    p.add_argument("--count-col", help="observations per row (positive integers)")
    p.add_argument("--require-connected", action="store_true", help="exit 1 unless K = 1")
    p.set_defaults(run=_run_design)

    p = commands.add_parser("leverage", parents=[common], help="group-weighting leverage")
    p.add_argument("input", nargs="?", help="raw table, one row per observation")
    p.add_argument("--group-col")
    p.add_argument("--sizes", metavar="FILE", help="pre-aggregated table: group_id,n_g")
    p.add_argument(
        "--tau2", type=float, default=math.inf,
        help="working variance ratio: 0 = equal rows, inf = equal groups (default)",
    )  # fmt: skip
    p.add_argument(
        "--cap-leverage", type=float, metavar="MAX_LEV",
        help="solve for the largest tau2 whose max leverage is <= MAX_LEV (exit 1 if none)",
    )  # fmt: skip
    p.add_argument(
        "--max-leverage", type=float, metavar="LIMIT",
        help="exit 1 if the max leverage at --tau2 exceeds LIMIT",
    )  # fmt: skip
    p.set_defaults(run=_run_leverage)

    p = commands.add_parser("rankings", parents=[common], help="weighting-sensitive rankings")
    p.add_argument("input")
    p.add_argument("--model-col", required=True)
    p.add_argument("--group-col", required=True)
    p.add_argument("--y-true-col", required=True)
    p.add_argument("--y-pred-col", required=True)
    p.add_argument("--cluster-col", help="also report equal-cluster averages")
    p.add_argument("--seed-col", help="score each seed separately, then average")
    p.add_argument(
        "--fail-on-rank-flip", action="store_true",
        help="exit 1 if any model pair changes order between weightings",
    )  # fmt: skip
    p.set_defaults(run=_run_rankings)

    p = commands.add_parser("contract", parents=[common], help="value range and overlap checks")
    p.add_argument("input")
    p.add_argument("--val-col", required=True)
    p.add_argument("--source-col")
    p.add_argument("--item-col")
    p.add_argument("--lo", type=float, help="nominal lower bound")
    p.add_argument("--hi", type=float, help="nominal upper bound")
    p.add_argument("--hard-lo", type=float, help="values below are extreme (default: lo - (hi-lo))")
    p.add_argument("--hard-hi", type=float, help="values above are extreme (default: hi + (hi-lo))")
    p.add_argument(
        "--value-decimals", type=int, metavar="D",
        help="round values to D decimals before matching (default: exact)",
    )  # fmt: skip
    p.add_argument("--gram-k", type=int, metavar="K", help="cluster items sharing a K-gram")
    p.add_argument(
        "--alias-map", metavar="x=y,u=v", help="character replacements applied to items first"
    )
    p.set_defaults(run=_run_contract)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.delimiter is not None and len(args.delimiter) != 1:
            raise InputError("--delimiter must be a single character or 'tab'")
        result, gates = args.run(args)
    except InputError as exc:
        print(f"bench-audit {args.command}: error: {exc}", file=sys.stderr)
        return 2
    passed = all(g["passed"] for g in gates)
    report = {
        "tool": "bench-audit",
        "version": __version__,
        "command": args.command,
        "input": args.sizes if getattr(args, "sizes", None) else args.input,
        "passed": passed,
        "gates": gates,
        "result": result,
    }
    if isinstance(sys.stdout, io.TextIOWrapper):  # labels may not fit the locale's encoding
        sys.stdout.reconfigure(encoding="utf-8")
    print(RENDERERS[args.format](report))
    return 0 if passed else 1
