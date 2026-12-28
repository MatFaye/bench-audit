from __future__ import annotations

import configparser
import os
import re
import shutil
import subprocess
import sys
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_wheel_builds_without_warnings(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, project)
    shutil.copytree(
        ROOT / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
    )
    # That variable makes setuptools warn about skipped byte-compilation, not about the project.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    # Call the build backend directly: no network, and -W error turns any warning into a failure.
    # Setuptools 77-81 can trigger its own pkg_resources notice; that is not about this project.
    done = subprocess.run(
        [sys.executable, "-W", "error", "-W", "ignore:pkg_resources is deprecated", "-c",
         "from setuptools import build_meta; build_meta.build_wheel('.')"],
        cwd=project, env=env, capture_output=True, text=True,
    )  # fmt: skip
    log = done.stdout + done.stderr
    assert done.returncode == 0, log
    assert not re.search(r"warning|deprecat", log, re.IGNORECASE), log

    (wheel,) = project.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        info = next(n for n in names if n.endswith(".dist-info/METADATA")).rsplit("/", 1)[0]
        metadata = Parser().parsestr(archive.read(f"{info}/METADATA").decode())
        scripts = configparser.ConfigParser()
        scripts.read_string(archive.read(f"{info}/entry_points.txt").decode())
    assert metadata["License-Expression"] == "MIT"
    assert metadata["License"] is None
    assert not any("License" in c for c in metadata.get_all("Classifier", []))
    assert [r for r in metadata.get_all("Requires-Dist") if "extra" not in r] == ["numpy>=1.24"]
    assert dict(scripts["console_scripts"]) == {"bench-audit": "bench_audit.cli:main"}
    assert "bench_audit/py.typed" in names
    assert all(n.startswith(("bench_audit/", info)) for n in names)
