from __future__ import annotations

import math
import random

import pytest

from bench_audit import InputError, audit_leverage, group_leverage, solve_leverage_cap

SIZES = {"a": 1, "b": 9, "c": 90}


def peak(sizes, tau2):
    return max(g["leverage"] for g in group_leverage(sizes, tau2).values())


def test_size_means_and_endpoints():
    r = audit_leverage(SIZES)
    assert r["harmonic_mean_size"] == pytest.approx(3 / (1 + 1 / 9 + 1 / 90))
    assert r["arithmetic_mean_size"] == pytest.approx(100 / 3)
    assert r["size_biased_mean_size"] == pytest.approx((1 + 81 + 8100) / 100)
    assert r["max_leverage_group"] == "a"
    assert r["max_leverage"] == pytest.approx(100 / 3)
    assert "independently of the target labels" in r["note"]
    rows = group_leverage(SIZES, 0.0)
    assert all(g["leverage"] == 1.0 for g in rows.values())
    assert rows["c"]["weight_share"] == pytest.approx(0.9)


def test_intermediate_tau2_matches_the_definition():
    w = {g: 1 / (1 / n + 0.2) for g, n in SIZES.items()}
    got = group_leverage(SIZES, 0.2)
    for g, n in SIZES.items():
        assert got[g]["leverage"] == pytest.approx(w[g] / sum(w.values()) * 100 / n)


@pytest.mark.parametrize("tau2", [1e-9, 1e-4, 0.05, 0.3, 1.0, 7.5, 100.0])
def test_forward_inverse_round_trip(tau2):
    cap = peak(SIZES, tau2)
    solved = solve_leverage_cap(SIZES, cap)
    assert solved["status"] == "solved"
    assert solved["largest_feasible_tau2"] == pytest.approx(tau2, rel=1e-6)
    assert solved["max_leverage"] <= cap
    assert peak(SIZES, solved["largest_feasible_tau2"]) == pytest.approx(cap, rel=1e-12)


def test_round_trip_on_random_sizes():
    rng = random.Random(0)
    for _ in range(200):
        sizes = {str(i): rng.randint(1, 5000) for i in range(rng.randint(2, 60))}
        top = peak(sizes, math.inf)
        if top < 1.01:
            continue
        cap = 1 + (top - 1) * rng.uniform(0.01, 0.99)
        solved = solve_leverage_cap(sizes, cap)
        assert solved["status"] == "solved"
        assert solved["max_leverage"] <= cap
        assert peak(sizes, solved["largest_feasible_tau2"]) <= cap
        assert peak(sizes, solved["largest_feasible_tau2"]) == pytest.approx(cap, rel=1e-10)
        # It is the upper end of the feasible interval.
        assert peak(sizes, solved["largest_feasible_tau2"] * 1.001) > cap
        assert peak(sizes, solved["largest_feasible_tau2"] * 0.5) < cap


def test_a_solution_rounded_up_no_longer_meets_the_cap():
    sizes = {"a": 1, "b": 1000}
    tau2 = solve_leverage_cap(sizes, 42.48)["largest_feasible_tau2"]
    assert peak(sizes, tau2) <= 42.48
    assert peak(sizes, tau2 + 1e-6) > 42.48
    assert peak(sizes, tau2 - 1e-6) < 42.48


def test_huge_finite_tau2_is_equal_group_weighting():
    assert peak(SIZES, 1e308) == pytest.approx(peak(SIZES, math.inf))


def test_cap_edge_cases():
    infeasible = solve_leverage_cap(SIZES, 0.99)
    assert (infeasible["status"], infeasible["largest_feasible_tau2"]) == ("infeasible", None)
    at_one = solve_leverage_cap(SIZES, 1.0)
    assert (at_one["status"], at_one["largest_feasible_tau2"], at_one["max_leverage"]) == (
        "solved",
        0.0,
        1.0,
    )
    loose = solve_leverage_cap(SIZES, 1000.0)
    assert (loose["status"], loose["largest_feasible_tau2"]) == ("not_binding", math.inf)
    equal = solve_leverage_cap({"a": 5, "b": 5}, 1.0)
    assert equal["status"] == "not_binding"
    just_above = solve_leverage_cap(SIZES, math.nextafter(1.0, 2.0))
    assert just_above["max_leverage"] <= math.nextafter(1.0, 2.0)
    just_below = solve_leverage_cap(SIZES, math.nextafter(peak(SIZES, math.inf), 0.0))
    assert math.isfinite(just_below["largest_feasible_tau2"])


def test_invalid_arguments():
    for bad in (math.nan, -0.1):
        with pytest.raises(InputError):
            group_leverage(SIZES, bad)
    for bad in (math.nan, 0.0, -1.0):
        with pytest.raises(InputError):
            solve_leverage_cap(SIZES, bad)
    with pytest.raises(InputError):
        group_leverage({})
    with pytest.raises(InputError):
        group_leverage({"a": 0})
