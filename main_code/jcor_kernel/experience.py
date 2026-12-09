"""Positive experience memory for structural search.

Implements the report's recommendation C/D: successful structural decisions
are recorded together with their real recursive LUT cost, and that experience
flows back into later QUBO/pSA rounds of the same synthesis run through three
channels:

- elite pool: the cheapest realized structures receive a selection bonus;
- pairwise affinity: variable pairs that co-occur in realized supports or
  direct sets reward candidates that reuse them;
- cost feedback: the realized LUT cost of an already-explored structure
  replaces the static proxy estimate for that structure.

The archive is name-based and scoped to one ``synthesize`` call: recursion
levels share the same variable-name universe (macro supports are named by
parent-level variables), so keys and pair statistics transfer across
sub-problems of one run.  It never decides functional feasibility; the exact
Oracle remains the only source of hard cuts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .master import GeneralStructuralDecision


@dataclass
class ExperienceArchive:
    """Best realized cost per structural key plus variable-pair affinity."""

    elite_size: int = 32
    costs: dict[tuple[object, ...], float] = field(default_factory=dict)
    pair_affinity: dict[tuple[str, str], float] = field(default_factory=dict)
    realizations: int = 0
    version: int = 0
    _elite_cache: frozenset[tuple[object, ...]] = frozenset()
    _elite_version: int = -1

    def record(self, decision: "GeneralStructuralDecision", luts: float) -> None:
        key = decision.key
        if key not in self.costs or luts < self.costs[key]:
            self.costs[key] = float(luts)
        self.realizations += 1
        self.version += 1
        weight = 1.0 / max(1.0, float(luts))
        for group in itertools.chain(decision.supports, decision.direct_sets):
            for left, right in itertools.combinations(sorted(set(group)), 2):
                self.pair_affinity[(left, right)] = (
                    self.pair_affinity.get((left, right), 0.0) + weight
                )

    def real_cost(self, key: tuple[object, ...]) -> float | None:
        return self.costs.get(key)

    def cost_range(self) -> tuple[float, float] | None:
        """(min, max) of archived realized costs, or None when empty."""
        if not self.costs:
            return None
        values = self.costs.values()
        return min(values), max(values)

    def affinity_range(self) -> tuple[float, float]:
        """(0, max affinity) over recorded variable pairs."""
        if not self.pair_affinity:
            return 0.0, 0.0
        return 0.0, max(self.pair_affinity.values())

    def elite_keys(self) -> frozenset[tuple[object, ...]]:
        if self._elite_version != self.version:
            cheapest = sorted(self.costs.items(), key=lambda item: (item[1], item[0]))
            self._elite_cache = frozenset(
                key for key, _ in cheapest[: self.elite_size]
            )
            self._elite_version = self.version
        return self._elite_cache

    def affinity_reward(self, decision: "GeneralStructuralDecision") -> float:
        score = 0.0
        for group in itertools.chain(decision.supports, decision.direct_sets):
            for left, right in itertools.combinations(sorted(set(group)), 2):
                score += self.pair_affinity.get((left, right), 0.0)
        return score
