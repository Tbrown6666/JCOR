"""Conflict-pair coverage scores used as soft structural-search guidance.

The scores in this module never decide functional feasibility.  They estimate
how many opposite-valued truth-table row pairs can be distinguished by a raw
input projection; the exact functional Oracle remains authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .boolean import BooleanFunction, assignment_bit, project_index
from .master import GeneralStructuralDecision


@dataclass(frozen=True)
class ConflictPairCoverage:
    """Compact coverage profile for one completely specified output."""

    function: BooleanFunction
    opposite_pair_count: int
    variable_scores: tuple[float, ...]
    _projection_cache: dict[tuple[str, ...], float] = field(
        default_factory=dict, compare=False, hash=False, repr=False
    )

    @classmethod
    def build(cls, function: BooleanFunction) -> "ConflictPairCoverage":
        """Compute all singleton scores in O(n 2^n), without pair materialization."""
        zeros = sum(value == 0 for value in function.values)
        ones = len(function.values) - zeros
        total = zeros * ones
        if total == 0:
            return cls(function, 0, (0.0,) * len(function.variables))
        n = len(function.variables)
        scores: list[float] = []
        for position in range(n):
            counts = [[0, 0], [0, 0]]
            for index, value in enumerate(function.values):
                counts[int(value)][assignment_bit(index, n, position)] += 1
            distinguished = counts[0][0] * counts[1][1] + counts[0][1] * counts[1][0]
            scores.append(distinguished / total)
        return cls(function, total, tuple(scores))

    def variable_score(self, name: str) -> float:
        if name not in self.function.variables:
            return 0.0
        return self.variable_scores[self.function.variables.index(name)]

    def projection_score(self, names: Sequence[str]) -> float:
        """Fraction of opposite-valued pairs separated by this projection.

        Rows are grouped by projected address.  Only opposite-valued pairs in
        the same group remain indistinguishable, so no O(4^n) pair list is
        constructed.
        """
        if self.opposite_pair_count == 0:
            return 0.0
        selected = set(names)
        key = tuple(name for name in self.function.variables if name in selected)
        if key in self._projection_cache:
            return self._projection_cache[key]
        positions = tuple(self.function.variables.index(name) for name in key)
        if not positions:
            return 0.0
        populations: dict[int, list[int]] = {}
        n = len(self.function.variables)
        for index, value in enumerate(self.function.values):
            address = project_index(index, n, positions)
            populations.setdefault(address, [0, 0])[int(value)] += 1
        indistinguishable = sum(zeros * ones for zeros, ones in populations.values())
        score = 1.0 - indistinguishable / self.opposite_pair_count
        self._projection_cache[key] = score
        return score


def build_coverage_profiles(
    functions: Sequence[BooleanFunction],
) -> tuple[ConflictPairCoverage, ...]:
    return tuple(ConflictPairCoverage.build(function) for function in functions)


def decision_coverage_reward(
    decision: GeneralStructuralDecision,
    profiles: Sequence[ConflictPairCoverage],
    *,
    direct_weight: float,
    macro_path_weight: float,
) -> float:
    """Static functional reward for an enumerated multi-output structure."""
    if len(profiles) != len(decision.direct_sets):
        raise ValueError("coverage profiles must align with decision outputs")
    reward = 0.0
    for output, profile in enumerate(profiles):
        reward += direct_weight * profile.projection_score(decision.direct_sets[output])
        for macro in decision.output_macros[output]:
            reward += macro_path_weight * profile.projection_score(decision.supports[macro])
    return reward
