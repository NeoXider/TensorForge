"""Exact multiple-choice rate allocation with integer-byte budgets."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class RateOption:
    """One fixed candidate encoding for one model layer."""

    name: str
    payload_bytes: int
    score: float
    units: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("rate option needs a nonempty name")
        if type(self.payload_bytes) is not int or self.payload_bytes < 0:
            raise ValueError("rate option bytes must be a nonnegative integer")
        if type(self.units) is not int or self.units < 0:
            raise ValueError("rate option units must be a nonnegative integer")
        if type(self.score) not in (int, float) or self.score < 0:
            raise ValueError("rate option score must be finite and nonnegative")
        try:
            finite = math.isfinite(self.score)
        except OverflowError as exc:
            raise ValueError("rate option score must be finite") from exc
        if not finite:
            raise ValueError("rate option score must be finite")


@dataclass(frozen=True)
class RateAllocation:
    choices: tuple[str, ...]
    payload_bytes: int
    score: float
    frontier_sizes: tuple[int, ...] = ()
    units: int = 0


def _rows(options: Sequence[Sequence[RateOption]]) -> tuple[tuple[RateOption, ...], ...]:
    if not options:
        raise ValueError("allocation requires one or more option rows")
    result = []
    for row in options:
        if not row or any(not isinstance(option, RateOption) for option in row):
            raise ValueError("each option row must contain RateOption instances")
        names = [option.name for option in row]
        if len(set(names)) != len(names):
            raise ValueError("option names must be distinct within each row")
        result.append(tuple(sorted(row, key=lambda option: option.name)))
    return tuple(result)


def _score_float(value: Fraction) -> float:
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("allocation total score is not finite") from exc
    if not math.isfinite(result):
        raise ValueError("allocation total score is not finite")
    return result


def evaluate_allocation(options: Sequence[Sequence[RateOption]], choices: Sequence[str]) -> RateAllocation:
    """Evaluate a specified plan using the identical score/byte arithmetic."""
    rows = _rows(options)
    if len(choices) != len(rows):
        raise ValueError("allocation must choose one option per row")
    chosen = []
    for row, name in zip(rows, choices, strict=True):
        lookup = {option.name: option for option in row}
        if not isinstance(name, str) or name not in lookup:
            raise ValueError("allocation choice does not belong to its option row")
        chosen.append(lookup[name])
    score = sum((Fraction(option.score) for option in chosen), Fraction(0))
    return RateAllocation(tuple(option.name for option in chosen), sum(option.payload_bytes for option in chosen),
                          _score_float(score), units=sum(option.units for option in chosen))


def select_rate_allocation(options: Sequence[Sequence[RateOption]], budget: int, *,
                           unit_budget: int | None = None) -> RateAllocation:
    """Choose one option per row under exact integer byte and optional unit budgets.

    Minimize summed score, then total bytes, then lexicographic choice names.
    Score comparison uses the exact rational values of supplied finite Python
    numbers, preventing floating summation ties from depending on traversal.
    Neither cost is rounded or bucketed. After each row, states dominated by
    smaller/equal-byte and smaller/equal-unit states with no worse objective
    can be discarded because all remaining choices are common to both states.
    """
    rows = _rows(options)
    if type(budget) is not int or budget < 0:
        raise ValueError("allocation budget must be a nonnegative integer")
    if unit_budget is not None and (type(unit_budget) is not int or unit_budget < 0):
        raise ValueError("allocation unit budget must be a nonnegative integer")
    if sum(min(option.payload_bytes for option in row) for row in rows) > budget:
        raise ValueError("infeasible allocation budget")
    if unit_budget is not None and sum(min(option.units for option in row) for row in rows) > unit_budget:
        raise ValueError("infeasible allocation unit budget")
    # (bytes, constrained units) -> best exact score and lexicographic prefix.
    # Without a unit constraint, all state units are zero and this is the
    # ordinary one-dimensional exact byte frontier.
    frontier: dict[tuple[int, int], tuple[Fraction, tuple[str, ...]]] = {(0, 0): (Fraction(0), ())}
    sizes = []
    for row in rows:
        candidates = {}
        weighted = [(option, Fraction(option.score)) for option in row]
        for (cost, used), (score, prefix) in frontier.items():
            for option, value in weighted:
                total = cost + option.payload_bytes
                units = used + (option.units if unit_budget is not None else 0)
                if total > budget or (unit_budget is not None and units > unit_budget):
                    continue
                key = (total, units)
                state = (score + value, (*prefix, option.name))
                if key not in candidates or state < candidates[key]:
                    candidates[key] = state
        if not candidates:
            raise ValueError("infeasible allocation budget")
        frontier = {}
        # Visit states in byte order. For each exact unit count keep the best
        # objective among all cheaper/equal states, then test only counts that
        # use no more units. Equal score and bytes still require lexical prefix
        # comparison; fewer units alone must not override that tie rule.
        best_by_units = {}
        for cost, units in sorted(candidates):
            score, prefix = candidates[(cost, units)]
            objective = (score, cost, prefix)
            if any(other <= objective for used, other in best_by_units.items() if used <= units):
                continue
            frontier[(cost, units)] = (score, prefix)
            if units not in best_by_units or objective < best_by_units[units]:
                best_by_units[units] = objective
        sizes.append(len(frontier))
    (cost, _), (score, names) = min(frontier.items(), key=lambda item: (item[1][0], item[0][0], item[1][1]))
    actual_units = sum(next(option.units for option in row if option.name == name)
                       for row, name in zip(rows, names, strict=True))
    return RateAllocation(names, cost, _score_float(score), tuple(sizes), actual_units)