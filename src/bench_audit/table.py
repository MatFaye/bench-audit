"""Strict CSV/TSV reading. Every cell is an opaque string until a caller parses it."""

from __future__ import annotations

import csv
import gzip
import math
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import IO


class InputError(ValueError):
    """The input or the requested options are unusable (CLI exit code 2)."""


@dataclass(frozen=True)
class Table:
    """A parsed table: header names, column data and the source line of each record."""

    columns: dict[str, list[str]]
    lines: list[int]

    def __len__(self) -> int:
        return len(self.lines)

    def column(self, name: str) -> list[str]:
        """Return a column's stripped cells, or raise :class:`InputError` if absent."""
        try:
            return self.columns[name]
        except KeyError:
            known = ", ".join(repr(c) for c in self.columns)
            raise InputError(f"column {name!r} not found; available columns: {known}") from None

    def required(self, name: str) -> list[str]:
        """Like :meth:`column`, but blank cells are an error."""
        cells = self.column(name)
        for cell, line in zip(cells, self.lines):
            if not cell:
                raise InputError(f"line {line}: blank value in column {name!r}")
        return cells

    def floats(self, name: str) -> list[float]:
        """Parse a column in which every cell must be a finite number."""
        out = []
        for cell, line in zip(self.column(name), self.lines):
            value = parse_float(cell)
            if value is None or not math.isfinite(value):
                raise InputError(
                    f"line {line}: column {name!r} needs a finite number, got {cell!r}"
                )
            out.append(value)
        return out


def parse_float(text: str) -> float | None:
    """Parse a number (NaN and infinities included); ``None`` if it is not one."""
    if "_" in text:  # float() accepts digit separators; a data file should not
        return None
    try:
        return float(text)
    except ValueError:
        return None


def distinct_columns(*names: str | None) -> None:
    """Reject the same column being used for two roles."""
    given = [n for n in names if n is not None]
    repeated = sorted(n for n, k in Counter(given).items() if k > 1)
    if repeated:
        raise InputError(f"column used for more than one role: {', '.join(map(repr, repeated))}")


def _clean_header(raw: list[str]) -> list[str]:
    header = [name.strip("\ufeff \t\r\n\v\f\u00a0") for name in raw]
    repeated = sorted(n for n, k in Counter(header).items() if k > 1)
    if repeated:
        raise InputError(
            "duplicate column names after stripping BOM/whitespace: "
            + ", ".join(map(repr, repeated))
        )
    return header


def _open(path: Path) -> IO[str]:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open(encoding="utf-8-sig", newline="")


def _delimiter(path: Path, first_line: str) -> str:
    suffixes = [s.lower() for s in path.suffixes if s.lower() != ".gz"]
    if suffixes and suffixes[-1] in {".tsv", ".tab"}:
        return "\t"
    if suffixes and suffixes[-1] == ".csv":
        return ","
    return "\t" if "\t" in first_line else ","


def read_table(path: str | Path, delimiter: str | None = None) -> Table:
    """Read a UTF-8 CSV/TSV file, optionally gzipped.

    The delimiter follows the extension (``.csv``, ``.tsv``, ``.tab``); for any
    other extension it is a tab if the header line contains one, else a comma.
    Duplicate headers, ragged records and undecodable bytes raise
    :class:`InputError`. Completely blank lines are skipped.
    """
    path = Path(path)
    try:
        with _open(path) as handle:
            sep = delimiter or _delimiter(path, handle.readline())
            handle.seek(0)
            reader = csv.reader(handle, delimiter=sep, strict=True)
            header: list[str] | None = None
            records: list[list[str]] = []
            lines: list[int] = []
            for record in reader:
                if not record:
                    continue
                if header is None:
                    header = _clean_header(record)
                    continue
                if len(record) != len(header):
                    raise InputError(
                        f"line {reader.line_num}: expected {len(header)} fields, got {len(record)}"
                    )
                records.append([cell.strip() for cell in record])
                lines.append(reader.line_num)
    except InputError:
        raise
    except (OSError, EOFError, ValueError, TypeError, csv.Error, zlib.error) as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc
    if header is None:
        raise InputError(f"{path} is empty")
    if not records:
        raise InputError(f"{path} has a header but no records")
    return Table({name: [r[i] for r in records] for i, name in enumerate(header)}, lines)
