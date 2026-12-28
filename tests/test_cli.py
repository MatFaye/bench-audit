from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bench_audit.cli import main

LINKED = "s,c\nA,x\nB,x\n"
SPLIT = "s,c\nA,x\nB,y\n"
GROUPS = "g\n" + "a\n" + "b\n" * 9
COLS = ["--model-col", "m", "--group-col", "g", "--y-true-col", "y", "--y-pred-col", "p"]
FLIP = "m,g,y,p\n" + "A,1,0,1\n" * 9 + "A,2,0,9\n" + "B,1,0,2\n" * 9 + "B,2,0,1\n"
STABLE = "m,g,y,p\nA,1,0,1\nA,2,0,1\nB,1,0,2\nB,2,0,2\n"


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_design_gate(write, capsys):
    cols = ["--source-col", "s", "--cond-col", "c"]
    assert run(capsys, "design", write(LINKED), *cols, "--require-connected")[0] == 0
    assert run(capsys, "design", write(SPLIT), *cols)[0] == 0
    code, out, _ = run(capsys, "design", write(SPLIT), *cols, "--require-connected")
    assert code == 1
    report = json.loads(out)
    assert report["passed"] is False
    assert report["gates"][0] == {
        "gate": "require-connected", "threshold": 1, "observed": 2, "passed": False,
    }  # fmt: skip


def test_leverage_gates_and_inputs(write, capsys):
    raw = write(GROUPS, "raw.csv")
    sizes = write("group_id,n_g\na,1\nb,9\n", "sizes.csv")
    code, out, _ = run(capsys, "leverage", raw, "--group-col", "g")
    from_sizes = json.loads(run(capsys, "leverage", "--sizes", sizes)[1])
    report = json.loads(out)
    assert code == 0
    assert report["result"] == from_sizes["result"]
    assert report["result"]["tau2"] == "inf"  # strict JSON has no Infinity
    assert report["result"]["max_leverage"] == pytest.approx(5.0)

    gate = ("leverage", raw, "--group-col", "g", "--max-leverage")
    assert run(capsys, *gate, 5)[0] == 0
    assert run(capsys, *gate, 4)[0] == 1
    assert run(capsys, *gate, 4, "--tau2", 0)[0] == 0
    code, out, _ = run(capsys, "leverage", "--sizes", sizes, "--cap-leverage", 0.5)
    assert code == 1
    assert json.loads(out)["result"]["cap_leverage"]["status"] == "infeasible"
    code, out, _ = run(capsys, "leverage", "--sizes", sizes, "--cap-leverage", 2)
    solved = json.loads(out)["result"]["cap_leverage"]
    assert code == 0
    # Feeding the solved tau2 back in must satisfy the same cap as a gate.
    forward = (
        "leverage",
        "--sizes",
        sizes,
        "--tau2",
        repr(solved["largest_feasible_tau2"]),
        "--max-leverage",
        2,
    )
    code, out, _ = run(capsys, *forward)
    assert code == 0
    assert json.loads(out)["result"]["max_leverage"] == pytest.approx(2.0, rel=1e-12)


def test_rankings_gate(write, capsys):
    assert run(capsys, "rankings", write(FLIP), *COLS)[0] == 0
    assert run(capsys, "rankings", write(FLIP), *COLS, "--fail-on-rank-flip")[0] == 1
    assert run(capsys, "rankings", write(STABLE), *COLS, "--fail-on-rank-flip")[0] == 0


@pytest.mark.parametrize(
    "argv",
    [
        ("design", "FILE", "--source-col", "s", "--cond-col", "absent"),
        ("design", "FILE", "--source-col", "s", "--cond-col", "s"),
        ("design", "FILE", "--source-col", "s", "--cond-col", "c", "--delimiter", "ab"),
        ("design", "FILE", "--source-col", "s", "--cond-col", "c", "--delimiter", '"'),
        ("leverage", "FILE"),
        ("leverage",),
        ("leverage", "--sizes", "FILE"),
        ("leverage", "FILE", "--group-col", "s", "--sizes", "FILE"),
        ("leverage", "FILE", "--group-col", "s", "--tau2", "-1"),
        ("leverage", "FILE", "--group-col", "s", "--cap-leverage", "nan"),
        ("contract", "FILE", "--val-col", "s", "--gram-k", "3"),
        ("contract", "FILE", "--val-col", "s", "--item-col", "c", "--gram-k", "0"),
        ("contract", "no-such-file.csv", "--val-col", "s"),
    ],
)
def test_input_errors_exit_2(write, capsys, argv):
    path = write(LINKED)
    code, out, err = run(capsys, *(path if a == "FILE" else a for a in argv))
    assert (code, out) == (2, "")
    assert "error:" in err


def test_duplicate_header_exits_2_in_every_command(write, capsys):
    path = write("\ufeffs, s,c\nA,x,1\n")
    for argv in (
        ("design", path, "--source-col", "s", "--cond-col", "c"),
        ("leverage", path, "--group-col", "s"),
        ("rankings", path, *COLS),
        ("contract", path, "--val-col", "c"),
    ):
        code, out, err = run(capsys, *argv)
        assert (code, out) == (2, "")
        assert "duplicate column names" in err


def test_argparse_usage_errors_exit_2(capsys):
    for argv in ([], ["design"], ["nope"], ["contract", "x", "--val-col", "v", "--format", "xml"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
    capsys.readouterr()


def test_every_command_renders_every_format(write, capsys):
    design = write("s,c\n" + "".join(f"A|{i},x\n" for i in range(15)), "design.csv")
    table = write("s,i,v\nA,abcd,1\nB,abce,1\nB,abcd,900\n", "contract.csv")
    commands = [
        ("design", design, "--source-col", "s", "--cond-col", "c", "--require-connected"),
        ("leverage", write(GROUPS, "g.csv"), "--group-col", "g", "--cap-leverage", 2),
        ("rankings", write(FLIP, "r.csv"), *COLS),
        ("contract", table, "--val-col", "v", "--source-col", "s", "--item-col", "i",
         "--lo", 0, "--hi", 10, "--gram-k", 3),
    ]  # fmt: skip
    for argv in commands:
        for fmt in ("json", "summary", "markdown"):
            code, out, _ = run(capsys, *argv, "--format", fmt)
            assert code == 0
            if fmt == "json":
                json.loads(out, parse_constant=pytest.fail)
            elif fmt == "markdown":
                assert out.startswith(f"# bench-audit {argv[0]}")
    out = run(capsys, *commands[0], "--format", "markdown")[1]
    assert "A\\|0" in out and "... 5 more" in out and "PASS" in out


def run_module(*argv, **env):
    src = str(Path(__file__).parents[1] / "src")
    return subprocess.run(
        [sys.executable, "-m", "bench_audit", *argv],
        env={**os.environ, "PYTHONPATH": src, **env},
        capture_output=True,
    )


def test_module_entry_point_returns_the_exit_code(write):
    argv = ["design", write(SPLIT), "--source-col", "s", "--cond-col", "c", "--require-connected"]
    done = run_module(*argv)
    assert done.returncode == 1, done.stderr


def test_non_ascii_labels_print_under_an_ascii_locale(write):
    argv = ["design", write("s,c\n\u00e9,x\n"), "--source-col", "s", "--cond-col", "c"]
    done = run_module(*argv, PYTHONIOENCODING="ascii")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.decode("utf-8"))["result"]["isolated_sources"] == ["\u00e9"]
