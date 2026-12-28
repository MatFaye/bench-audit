"""Offline data-contract and evaluation-sensitivity audits for tabular regression data."""

from ._version import __version__
from .contract import audit_contract, cluster_kgrams, parse_alias_map
from .design import audit_design
from .leverage import audit_leverage, group_leverage, solve_leverage_cap
from .rankings import audit_rankings
from .table import InputError, Table, read_table

__all__ = [
    "InputError",
    "Table",
    "__version__",
    "audit_contract",
    "audit_design",
    "audit_leverage",
    "audit_rankings",
    "cluster_kgrams",
    "group_leverage",
    "parse_alias_map",
    "read_table",
    "solve_leverage_cap",
]
