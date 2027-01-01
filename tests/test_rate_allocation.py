"""Exact Pareto allocation verified against brute-force small discrete budgets."""
from fractions import Fraction
from itertools import product
import random

import pytest

from tensorforge.rate_allocation import RateOption, evaluate_allocation, select_rate_allocation


def brute(rows, budget):
    possible = []
    for choices in product(*rows):
        size = sum(option.payload_bytes for option in choices)
        if size <= budget:
            score = sum((Fraction(option.score) for option in choices), Fraction(0))
            possible.append((score, size, tuple(option.name for option in choices)))
    return min(possible) if possible else None


def test_exact_pareto_matches_brute_force_many_integer_budgets():
    rng = random.Random(17)
    for _ in range(20):
        rows = [[RateOption(name, rng.randrange(0, 25), rng.randrange(0, 12) / 7)
                 for name in ("d", "c", "b", "a")] for _ in range(4)]
        for budget in (0, 10, 20, 50, 100):
            expected = brute(rows, budget)
            if expected is None:
                with pytest.raises(ValueError, match="infeasible"):
                    select_rate_allocation(rows, budget)
                continue
            actual = select_rate_allocation(rows, budget)
            assert (actual.score, actual.payload_bytes, actual.choices) == (float(expected[0]), expected[1], expected[2])
            explicit = evaluate_allocation(rows, actual.choices)
            assert explicit.score == actual.score and explicit.payload_bytes == actual.payload_bytes


def test_tie_break_score_then_smaller_bytes_then_lex_and_dominance():
    rows = [[RateOption("z", 4, 1.0), RateOption("a", 8, 1.0), RateOption("b", 4, 1.0), RateOption("c", 5, 3.0)],
            [RateOption("b", 3, 0.0), RateOption("a", 3, 0.0), RateOption("c", 4, 1.0)]]
    actual = select_rate_allocation(rows, 20)
    assert actual.choices == ("b", "a") and actual.payload_bytes == 7 and actual.score == 1.0
    assert actual.frontier_sizes == (1, 1)
    assert select_rate_allocation([list(reversed(row)) for row in rows], 20) == actual


def test_exact_score_comparison_prevents_float_tie_from_hiding_better_prefix():
    rows = [[RateOption("a", 2, 1.0), RateOption("z", 2, 0.0)], [RateOption("only", 1, 1e30)]]
    result = select_rate_allocation(rows, 3)
    assert result.choices == ("z", "only") and result.score == 1e30


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "1"])
def test_invalid_option_score(value):
    with pytest.raises(ValueError, match="score"):
        RateOption("x", 1, value)


def test_invalid_geometry_duplicates_budget_and_plan():
    for value in (True, -1, 1.2):
        with pytest.raises(ValueError, match="bytes"):
            RateOption("x", value, 0.0)
        with pytest.raises(ValueError, match="budget"):
            select_rate_allocation([[RateOption("x", 1, 0.0)]], value)
    with pytest.raises(ValueError, match="name"):
        RateOption("", 1, 0.0)
    with pytest.raises(ValueError, match="distinct"):
        select_rate_allocation([[RateOption("x", 1, 0.0), RateOption("x", 2, 1.0)]], 2)
    with pytest.raises(ValueError, match="one or more"):
        select_rate_allocation([], 2)
    with pytest.raises(ValueError, match="each option row"):
        select_rate_allocation([[]], 2)
    with pytest.raises(ValueError, match="infeasible"):
        select_rate_allocation([[RateOption("x", 2, 0.0)]], 1)
    with pytest.raises(ValueError, match="one option"):
        evaluate_allocation([[RateOption("x", 1, 0.0)]], [])
    with pytest.raises(ValueError, match="belong"):
        evaluate_allocation([[RateOption("x", 1, 0.0)]], ["z"])


def test_dual_budget_exact_against_brute_force_and_units():
    rng = random.Random(31)
    for _ in range(20):
        rows = [[RateOption(name, rng.randrange(0, 15), rng.randrange(0, 15) / 7, units=rng.randrange(0, 3))
                 for name in ("d", "c", "b", "a")] for _ in range(4)]
        for budget, units in ((0, 0), (12, 2), (25, 4), (50, 7)):
            possible = []
            for choice in product(*rows):
                size, used = sum(item.payload_bytes for item in choice), sum(item.units for item in choice)
                if size <= budget and used <= units:
                    score = sum((Fraction(item.score) for item in choice), Fraction(0))
                    possible.append((score, size, tuple(item.name for item in choice), used))
            if not possible:
                with pytest.raises(ValueError, match="infeasible"):
                    select_rate_allocation(rows, budget, unit_budget=units)
                continue
            expected = min(possible)
            result = select_rate_allocation(rows, budget, unit_budget=units)
            assert (result.score, result.payload_bytes, result.choices, result.units) == (
                float(expected[0]), expected[1], expected[2], expected[3])


def test_dual_budget_tie_units_do_not_override_lex_choice():
    # Lexicographically smaller choice has more units. Retain the alternative
    # state too, because a tighter downstream unit cap can force it.
    rows = [[RateOption("z", 4, 1, units=0), RateOption("a", 4, 1, units=2)],
            [RateOption("only", 2, 0, units=1)]]
    assert select_rate_allocation(rows, 6, unit_budget=3).choices == ("a", "only")
    assert select_rate_allocation(rows, 6, unit_budget=2).choices == ("z", "only")
    unconstrained = select_rate_allocation(rows, 6)
    assert unconstrained.choices == ("a", "only") and unconstrained.units == 3
    assert evaluate_allocation(rows, ("z", "only")).units == 1
    with pytest.raises(ValueError, match="unit budget"):
        select_rate_allocation(rows, 6, unit_budget=-1)
    with pytest.raises(ValueError, match="units"):
        RateOption("bad", 1, 0, units=True)
