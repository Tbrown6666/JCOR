"""Finite exact structural master and learned no-good cuts.

The paper permits an exact solver in place of an annealer for bounded instances.
This restricted master enumerates decoded one-macro support/direct-set decisions,
orders them by the macro LUT lower-bound proxy, and advances after adding either a
conservative Oracle-proven monotone down-set cut or an exact feasible/search-
limit enumeration block.  It is not the reduced direct structural QUBO master.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence
import itertools
import time

import numpy as np

from .symmetry import canonical_subsets


@dataclass(frozen=True)
class StructuralDecision:
    direct: tuple[str, ...]
    supports: tuple[tuple[str, ...], ...]
    macro_ids: tuple[str, ...] = ()
    proxy_cost: float = 0.0

    @property
    def key(self) -> tuple[object, ...]:
        return self.direct, self.supports, self.macro_ids

    @property
    def macro_count(self) -> int:
        return len(self.supports)

    @property
    def edge_count(self) -> int:
        return len(self.direct) + sum(map(len, self.supports)) + self.macro_count


@dataclass(frozen=True)
class NoGoodCut:
    structure_key: tuple[object, ...]
    reason: str
    alpha: int | None = None
    beta: int | None = None
    kind: str = "full-state"
    differing: tuple[str, ...] = ()
    target_index: int = -1


def structural_is_information_substructure(
    candidate: StructuralDecision, failed: StructuralDecision
) -> bool:
    """Return whether ``candidate`` only removes information from ``failed``.

    The comparison is deliberately local: macro identities/count/order are
    fixed.  Under that condition, every implementation of the weaker candidate
    extends to the stronger structure by letting the added LUT inputs be
    ignored.  Therefore an Oracle-proven-infeasible ``failed`` structure safely
    excludes this entire down-set.
    """
    return (
        candidate.macro_ids == failed.macro_ids
        and len(candidate.supports) == len(failed.supports)
        and set(candidate.direct).issubset(failed.direct)
        and all(
            set(candidate_support).issubset(failed_support)
            for candidate_support, failed_support in zip(
                candidate.supports, failed.supports
            )
        )
    )


def structural_blocked_by_repair_cut(
    decision: StructuralDecision,
    repair_cuts: Sequence[frozenset[str]],
) -> bool:
    """Whether a stored conflict witness stays indistinguishable for ``decision``.

    Each repair cut is the differing-variable set Δ of an Oracle-proven UNSAT
    witness pair (α, β) with different target values.  If the decision's whole
    observation (direct inputs plus every macro support) avoids Δ, α and β
    collapse to identical direct codes and macro-support patterns again, so the
    oracle would prove the same contradiction: probing is useless.
    """
    if not repair_cuts:
        return False
    observed = set(decision.direct)
    for support in decision.supports:
        observed.update(support)
    return any(observed.isdisjoint(differing) for differing in repair_cuts)


@dataclass
class ExactStructuralMaster:
    decisions: list[StructuralDecision]
    monotone_cuts_enabled: bool = True
    repair_cuts_enabled: bool = True
    cuts: list[NoGoodCut] = field(default_factory=list)
    _cursor: int = 0
    _blocked: set[tuple[object, ...]] = field(default_factory=set)
    _monotone_failures: list[StructuralDecision] = field(default_factory=list)
    _monotone_pruned: set[tuple[object, ...]] = field(default_factory=set)
    _repair_cuts: list[frozenset[str]] = field(default_factory=list)
    _repair_pruned: set[tuple[object, ...]] = field(default_factory=set)
    _repair_signatures: list[tuple[frozenset[str], frozenset[str]]] = field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        unique = {decision.key: decision for decision in self.decisions}
        self.decisions = sorted(
            unique.values(),
            key=lambda item: (
                item.proxy_cost,
                item.macro_count,
                item.edge_count,
                item.direct,
                item.supports,
                item.macro_ids,
            ),
        )

    def propose(self) -> StructuralDecision | None:
        while self._cursor < len(self.decisions):
            decision = self.decisions[self._cursor]
            if decision.key in self._blocked:
                self._cursor += 1
                continue
            if self.monotone_cuts_enabled and any(
                structural_is_information_substructure(decision, failed)
                for failed in self._monotone_failures
            ):
                self._monotone_pruned.add(decision.key)
                self._cursor += 1
                continue
            if self.repair_cuts_enabled and (
                structural_blocked_by_repair_cut(decision, self._repair_cuts)
                or self._blocked_by_repair_signature(decision)
            ):
                self._repair_pruned.add(decision.key)
                self._cursor += 1
                continue
            return decision
        return None

    def _blocked_by_repair_signature(self, decision: StructuralDecision) -> bool:
        """Whether a proven (direct, support) core coarsens ``decision``.

        Every restricted-engine failure is a per-output proof by construction,
        so each failed decision contributes its (direct, macro support) pair as
        a repair signature.  Feasibility is monotone under observation
        refinement, making every sub-observation infeasible as well — across
        macro identities, which the monotone cut deliberately does not cross.
        """
        direct = set(decision.direct)
        support = set(decision.supports[0]) if decision.supports else set()
        return any(
            direct.issubset(cut_direct) and support.issubset(cut_support)
            for cut_direct, cut_support in self._repair_signatures
        )

    def _insert_repair_signature(self, decision: StructuralDecision) -> None:
        direct = frozenset(decision.direct)
        support = frozenset(decision.supports[0]) if decision.supports else frozenset()
        if any(
            direct.issubset(old_direct) and support.issubset(old_support)
            for old_direct, old_support in self._repair_signatures
        ):
            return
        self._repair_signatures[:] = [
            (old_direct, old_support)
            for old_direct, old_support in self._repair_signatures
            if not (
                old_direct.issubset(direct) and old_support.issubset(support)
            )
        ]
        self._repair_signatures.append((direct, support))

    def add_no_good(
        self,
        decision: StructuralDecision,
        reason: str,
        *,
        alpha: int | None = None,
        beta: int | None = None,
        differing: Iterable[str] = (),
        target_index: int = -1,
    ) -> None:
        self._blocked.add(decision.key)
        if self.monotone_cuts_enabled:
            self._monotone_failures.append(decision)
        differing_tuple = tuple(differing)
        if self.repair_cuts_enabled and differing_tuple:
            self._repair_cuts.append(frozenset(differing_tuple))
        if self.repair_cuts_enabled:
            self._insert_repair_signature(decision)
        self.cuts.append(
            NoGoodCut(
                decision.key,
                reason,
                alpha,
                beta,
                "monotone" if self.monotone_cuts_enabled else "full-state",
                differing_tuple,
                target_index,
            )
        )

    def add_enumeration_cut(self, decision: StructuralDecision) -> None:
        """Prevent a feasible structure from being returned a second time."""
        self._blocked.add(decision.key)

    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self.decisions)

    @property
    def monotone_pruned(self) -> int:
        return len(self._monotone_pruned)

    @property
    def repair_pruned(self) -> int:
        return len(self._repair_pruned)


def structural_decision_symmetry_key(
    decision: StructuralDecision,
    variables: Sequence[str],
    symmetry_groups: Sequence[Sequence[str]],
) -> tuple[object, ...]:
    """Canonical one-output structural key under its exact input symmetry."""
    grouped = set().union(*(set(group) for group in symmetry_groups)) if symmetry_groups else set()
    direct = set(decision.direct)
    supports = tuple(set(item) for item in decision.supports)

    def row(name: str) -> tuple[int, ...]:
        return (int(name in direct), *(int(name in support) for support in supports))

    fixed_rows = tuple((name, row(name)) for name in variables if name not in grouped)
    group_rows = tuple(
        (tuple(sorted(group)), tuple(sorted(row(name) for name in group)))
        for group in symmetry_groups
    )
    return fixed_rows, group_rows, decision.macro_ids


def principal_variable_count(n: int, outputs: int, macros: int) -> int:
    """Reduced x/y/a/d count; output capacity slack is backend-dependent."""
    return n * macros + macros + macros * outputs + n * outputs


def support_lower_bound(support_size: int, k: int) -> int:
    """Paper Eq. (65)."""
    if support_size <= 1:
        return 0
    return (support_size - 1 + (k - 2)) // (k - 1)


@dataclass(frozen=True)
class GeneralStructuralDecision:
    """Decoded values of the paper's x/y/a/d variables for one structure."""

    variables: tuple[str, ...]
    supports: tuple[tuple[str, ...], ...]       # x_ir; every listed r has y_r=1
    direct_sets: tuple[tuple[str, ...], ...]    # d_io
    output_macros: tuple[tuple[int, ...], ...]  # a_ro
    proxy_cost: float

    @property
    def key(self) -> tuple[object, ...]:
        return self.supports, self.direct_sets, self.output_macros

    @property
    def edge_count(self) -> int:
        return (
            sum(map(len, self.supports))
            + sum(map(len, self.direct_sets))
            + sum(map(len, self.output_macros))
        )

    def binary_variables(self) -> dict[str, dict[tuple[int, ...], int]]:
        """Materialize only the independent x/y/a/d structural decisions."""
        x = {
            (i, r): int(name in self.supports[r])
            for i, name in enumerate(self.variables)
            for r in range(len(self.supports))
        }
        y = {(r,): 1 for r in range(len(self.supports))}
        a = {
            (r, o): int(r in self.output_macros[o])
            for r in range(len(self.supports))
            for o in range(len(self.output_macros))
        }
        d = {
            (i, o): int(name in self.direct_sets[o])
            for i, name in enumerate(self.variables)
            for o in range(len(self.direct_sets))
        }
        return {"x": x, "y": y, "a": a, "d": d}


def general_is_information_substructure(
    candidate: GeneralStructuralDecision, failed: GeneralStructuralDecision
) -> bool:
    """Check the conservative generalized monotone-cut relation.

    Macro activation and macro-to-output incidence must be identical.  Only
    macro-support and direct-input connections may be deleted.  This avoids
    generalizing across slot relabeling or a changed composition topology.
    """
    return (
        candidate.variables == failed.variables
        and candidate.output_macros == failed.output_macros
        and len(candidate.supports) == len(failed.supports)
        and len(candidate.direct_sets) == len(failed.direct_sets)
        and all(
            set(candidate_support).issubset(failed_support)
            for candidate_support, failed_support in zip(
                candidate.supports, failed.supports
            )
        )
        and all(
            set(candidate_direct).issubset(failed_direct)
            for candidate_direct, failed_direct in zip(
                candidate.direct_sets, failed.direct_sets
            )
        )
    )


def general_observation_set(
    decision: GeneralStructuralDecision, output: int
) -> frozenset[str]:
    """Variables one output can observe through its direct and macro paths."""
    observed = set(decision.direct_sets[output])
    for macro in decision.output_macros[output]:
        observed.update(decision.supports[macro])
    return frozenset(observed)


def general_blocked_by_repair_cut(
    decision: GeneralStructuralDecision,
    repair_cuts: Sequence[tuple[int, frozenset[str]]],
) -> bool:
    """Whether a stored conflict witness stays indistinguishable for ``decision``.

    A repair cut (output, Δ) comes from an Oracle-proven UNSAT witness pair
    (α, β) whose target values differ while the pair differs only on variables
    in Δ.  If that output's observation set still avoids Δ entirely, α and β
    collapse to identical direct codes and connected-macro addresses, so the
    joint oracle would return the same empty separation clause: the probe is
    provably useless and the candidate is pruned without an Oracle call.
    """
    for output, differing in repair_cuts:
        if output < len(decision.output_macros) and general_observation_set(
            decision, output
        ).isdisjoint(differing):
            return True
    return False


def _supports_inject(
    candidate_supports: Sequence[Sequence[str]],
    cut_supports: Sequence[frozenset[str]],
) -> bool:
    """Whether candidate macro supports inject into cut supports by subset.

    Slot labels are irrelevant: each connected candidate macro only needs one
    distinct cut macro whose support covers it.
    """
    order = sorted(
        range(len(candidate_supports)), key=lambda i: -len(candidate_supports[i])
    )
    used = [False] * len(cut_supports)

    def assign(index: int) -> bool:
        if index == len(order):
            return True
        support = set(candidate_supports[order[index]])
        for slot, cut_support in enumerate(cut_supports):
            if not used[slot] and support.issubset(cut_support):
                used[slot] = True
                if assign(index + 1):
                    return True
                used[slot] = False
        return False

    return assign(0)


def general_blocked_by_repair_signature(
    decision: GeneralStructuralDecision,
    signatures: Sequence[tuple[int, frozenset[str], tuple[frozenset[str], ...]]],
) -> bool:
    """Whether a proven per-output core keeps ``decision`` infeasible.

    A signature (output, D, S) records that the Oracle proved one output
    infeasible with direct set D and connected macro supports S.  Feasibility
    is monotone under observation refinement: coarsening direct inputs or any
    connected macro support cannot repair the proof.  Therefore any candidate
    whose direct set is a subset of D and whose connected supports inject into
    S — slot renaming allowed, incidence elsewhere irrelevant — is infeasible
    and is pruned without an Oracle call.
    """
    for output, direct, supports in signatures:
        if output >= len(decision.output_macros):
            continue
        if not set(decision.direct_sets[output]).issubset(direct):
            continue
        connected = tuple(
            decision.supports[macro] for macro in decision.output_macros[output]
        )
        if _supports_inject(connected, supports):
            return True
    return False


def _signature_dominates(
    stronger: tuple[int, frozenset[str], tuple[frozenset[str], ...]],
    weaker: tuple[int, frozenset[str], tuple[frozenset[str], ...]],
) -> bool:
    """Whether ``stronger`` blocks every candidate ``weaker`` blocks."""
    return (
        stronger[0] == weaker[0]
        and set(weaker[1]).issubset(stronger[1])
        and _supports_inject(weaker[2], stronger[2])
    )


def insert_repair_signature(
    signatures: list[tuple[int, frozenset[str], tuple[frozenset[str], ...]]],
    signature: tuple[int, frozenset[str], tuple[frozenset[str], ...]],
) -> bool:
    """Insert ``signature`` keeping an antichain; return whether it was new."""
    if any(_signature_dominates(existing, signature) for existing in signatures):
        return False
    signatures[:] = [
        existing
        for existing in signatures
        if not _signature_dominates(signature, existing)
    ]
    signatures.append(signature)
    return True


@dataclass
class ExactGeneralStructuralMaster:
    """Deterministic generalized master with exact monotone down-set cuts."""

    decisions: list[GeneralStructuralDecision]
    monotone_cuts_enabled: bool = True
    repair_cuts_enabled: bool = True
    cuts: list[NoGoodCut] = field(default_factory=list)
    _cursor: int = 0
    _blocked: set[tuple[object, ...]] = field(default_factory=set)
    _monotone_failures: list[GeneralStructuralDecision] = field(default_factory=list)
    _monotone_pruned: set[tuple[object, ...]] = field(default_factory=set)
    _repair_cuts: list[tuple[int, frozenset[str]]] = field(default_factory=list)
    _repair_pruned: set[tuple[object, ...]] = field(default_factory=set)
    _repair_signatures: list[tuple[int, frozenset[str], tuple[frozenset[str], ...]]] = field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        unique = {decision.key: decision for decision in self.decisions}
        self.decisions = sorted(
            unique.values(),
            key=lambda item: (item.proxy_cost, item.edge_count, item.key),
        )

    def propose(self) -> GeneralStructuralDecision | None:
        while self._cursor < len(self.decisions):
            decision = self.decisions[self._cursor]
            if decision.key in self._blocked:
                self._cursor += 1
                continue
            if self.monotone_cuts_enabled and any(
                general_is_information_substructure(decision, failed)
                for failed in self._monotone_failures
            ):
                self._monotone_pruned.add(decision.key)
                self._cursor += 1
                continue
            if self.repair_cuts_enabled and (
                general_blocked_by_repair_cut(decision, self._repair_cuts)
                or general_blocked_by_repair_signature(
                    decision, self._repair_signatures
                )
            ):
                self._repair_pruned.add(decision.key)
                self._cursor += 1
                continue
            return decision
        return None

    def add_repair_signature(
        self,
        output: int,
        direct: Iterable[str],
        supports: Sequence[Iterable[str]],
    ) -> bool:
        """Learn an Oracle-proven per-output infeasibility signature."""
        if not self.repair_cuts_enabled or output < 0:
            return False
        signature = (
            output,
            frozenset(direct),
            tuple(sorted(frozenset(support) for support in supports)),
        )
        return insert_repair_signature(self._repair_signatures, signature)

    def add_no_good(
        self,
        decision: GeneralStructuralDecision,
        reason: str,
        *,
        alpha: int | None = None,
        beta: int | None = None,
        differing: Iterable[str] = (),
        target_index: int = -1,
    ) -> None:
        self._blocked.add(decision.key)
        if self.monotone_cuts_enabled:
            self._monotone_failures.append(decision)
        differing_tuple = tuple(differing)
        if self.repair_cuts_enabled and differing_tuple and target_index >= 0:
            self._repair_cuts.append((target_index, frozenset(differing_tuple)))
        self.cuts.append(
            NoGoodCut(
                decision.key,
                reason,
                alpha,
                beta,
                "monotone" if self.monotone_cuts_enabled else "full-state",
                differing_tuple,
                target_index,
            )
        )

    def add_enumeration_cut(self, decision: GeneralStructuralDecision) -> None:
        self._blocked.add(decision.key)

    @property
    def monotone_pruned(self) -> int:
        return len(self._monotone_pruned)

    @property
    def repair_pruned(self) -> int:
        return len(self._repair_pruned)


def general_structure_symmetry_key(
    decision: GeneralStructuralDecision,
    output_symmetry_groups: Sequence[Sequence[Sequence[str]]],
) -> tuple[object, ...]:
    """Canonical topology key under safe output-local symmetry actions.

    A macro used by exactly one output may be transformed together with that
    output's direct set.  Shared macros remain exact and their incidence vectors
    color the variables, preventing an unsafe swap across distinct shared paths.
    Exclusive macro labels are interchangeable, so their few column orders are
    enumerated and the lexicographically least incidence representation is used.
    """
    if not any(output_symmetry_groups):
        return ("exact", decision.key)
    output_count = len(decision.output_macros)
    owners = tuple(
        tuple(output for output in range(output_count) if macro in decision.output_macros[output])
        for macro in range(len(decision.supports))
    )
    shared = tuple(
        sorted(
            (decision.supports[macro], owners[macro])
            for macro in range(len(decision.supports))
            if len(owners[macro]) > 1
        )
    )
    local_keys: list[tuple[object, ...]] = []
    all_variables = set(decision.variables)
    for output in range(output_count):
        groups = tuple(
            tuple(sorted(set(group).intersection(all_variables)))
            for group in output_symmetry_groups[output]
            if len(set(group).intersection(all_variables)) > 1
        )
        grouped = set().union(*(set(group) for group in groups)) if groups else set()
        fixed = tuple(name for name in decision.variables if name not in grouped)
        exclusive = tuple(
            macro for macro, macro_owners in enumerate(owners) if macro_owners == (output,)
        )
        shared_for_output = tuple(
            macro
            for macro, macro_owners in enumerate(owners)
            if output in macro_owners and len(macro_owners) > 1
        )
        direct = set(decision.direct_sets[output])

        alternatives: list[tuple[object, ...]] = []
        for column_order in itertools.permutations(exclusive):
            def row(name: str) -> tuple[int, ...]:
                # Shared incidence is an immutable color; direct/exclusive
                # incidence is the output-local portion being canonicalized.
                return (
                    *(int(name in decision.supports[macro]) for macro in shared_for_output),
                    int(name in direct),
                    *(int(name in decision.supports[macro]) for macro in column_order),
                )

            fixed_rows = tuple((name, row(name)) for name in fixed)
            group_rows = tuple(
                (tuple(group), tuple(sorted(row(name) for name in group)))
                for group in groups
            )
            alternatives.append((fixed_rows, group_rows, len(exclusive)))
        # permutations(()) yields one empty tuple.
        local_keys.append(min(alternatives))
    return ("output-local", shared, tuple(local_keys))


def enumerate_general_structures(
    variables: Iterable[str],
    essential_supports: Iterable[Iterable[str]],
    *,
    k: int,
    macro_slots: int,
    max_decisions: int | None,
    max_support_combinations: int | None = None,
    output_symmetry_groups: Sequence[Sequence[Sequence[str]]] | None = None,
    global_symmetry_groups: Sequence[Sequence[str]] = (),
    diagnostics: dict[str, int] | None = None,
) -> list[GeneralStructuralDecision]:
    """Exact decoded structural master for paper Eqs. (13)--(35).

    The routine enumerates every legal x/y/a/d assignment (with macro-label
    symmetry broken by lexicographic support order) unless either explicit bound
    is supplied.  ``p`` is implied by x AND a.  Functional feasibility remains
    the oracle's responsibility, as required by the ICG separation.
    """
    names = tuple(variables)
    essential = tuple(frozenset(item) for item in essential_supports)
    if macro_slots <= 0 or k <= 0:
        raise ValueError("k and macro_slots must be positive")
    raw_support_count = (1 << len(names)) - 1
    all_supports = list(
        canonical_subsets(names, global_symmetry_groups, minimum=1)
    )
    all_supports.sort(key=lambda item: (support_lower_bound(len(item), k), -len(item), item))
    decisions: dict[tuple[object, ...], GeneralStructuralDecision] = {}
    symmetry_groups = tuple(output_symmetry_groups or (() for _ in essential))
    if len(symmetry_groups) != len(essential):
        raise ValueError("output_symmetry_groups must match essential_supports")
    raw_candidates = 0
    symmetry_duplicates = 0
    support_checks = 0
    for count in range(1, macro_slots + 1):
        count_decisions = 0
        count_limit = (
            None
            if max_decisions is None
            else max(1, (max_decisions + macro_slots - 1) // macro_slots)
        )
        for supports in itertools.combinations_with_replacement(all_supports, count):
            if len(set(supports)) != len(supports):
                continue
            support_checks += 1
            if max_support_combinations is not None and support_checks > max_support_combinations:
                break
            per_output: list[list[tuple[tuple[str, ...], tuple[int, ...]]]] = []
            for needed in essential:
                options: list[tuple[tuple[str, ...], tuple[int, ...]]] = []
                # An output may be implemented directly by its composition LUT
                # without observing a macro; Eqs. (25)/(26) constrain active
                # macros globally, not every output individually.
                for used_count in range(0, min(count, k) + 1):
                    for used in itertools.combinations(range(count), used_count):
                        reached = set().union(*(set(supports[r]) for r in used))
                        mandatory = needed.difference(reached)
                        capacity = k - used_count
                        if len(mandatory) > capacity:
                            continue
                        optional = sorted(needed.difference(mandatory))
                        for extra_count in range(capacity - len(mandatory) + 1):
                            for extra in itertools.combinations(optional, extra_count):
                                direct = tuple(name for name in names if name in mandatory or name in extra)
                                options.append((direct, used))
                per_output.append(sorted(set(options), key=lambda x: (len(x[0]) + len(x[1]), x)))
            if any(not options for options in per_output):
                continue
            states: list[tuple[tuple[tuple[str, ...], ...], tuple[tuple[int, ...], ...]]] = [((), ())]
            for options in per_output:
                states = [
                    (directs + (direct,), uses + (used,))
                    for directs, uses in states
                    for direct, used in options
                ]
                if max_decisions is not None:
                    states = states[: max_decisions]
            support_added = 0
            per_support_limit = (
                None
                if count_limit is None
                else max(1, count_limit // min(len(all_supports), 64))
            )
            for directs, uses in states:
                if set().union(*(set(item) for item in uses)) != set(range(count)):
                    continue
                proxy = sum(support_lower_bound(len(item), k) for item in supports)
                decision = GeneralStructuralDecision(names, supports, directs, uses, proxy)
                raw_candidates += 1
                signature = general_structure_symmetry_key(decision, symmetry_groups)
                previous = decisions.get(signature)
                if previous is not None:
                    symmetry_duplicates += 1
                    if (decision.proxy_cost, decision.edge_count, decision.key) < (
                        previous.proxy_cost,
                        previous.edge_count,
                        previous.key,
                    ):
                        decisions[signature] = decision
                    continue
                decisions[signature] = decision
                count_decisions += 1
                support_added += 1
                if count_limit is not None and count_decisions >= count_limit:
                    break
                if per_support_limit is not None and support_added >= per_support_limit:
                    break
            if count_limit is not None and count_decisions >= count_limit:
                break
        if max_support_combinations is not None and support_checks > max_support_combinations:
            break
    if diagnostics is not None:
        diagnostics["raw_candidates"] = raw_candidates
        diagnostics["symmetry_duplicates"] = symmetry_duplicates
        diagnostics["retained_candidates"] = len(decisions)
        diagnostics["raw_support_subsets"] = raw_support_count
        diagnostics["generated_support_subsets"] = len(all_supports)
        diagnostics["support_subsets_avoided"] = raw_support_count - len(all_supports)
    return sorted(decisions.values(), key=lambda item: (item.proxy_cost, item.edge_count, item.key))[
        :max_decisions
    ]
