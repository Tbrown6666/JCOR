"""Reduced structural proposal QUBO with external feasibility checks.

Every p-bit represents x/y/a/d or a capacity slack bit.  No decoded structural
candidate pool and no beam enumeration are used by this master.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Iterable, Mapping, Sequence

import numpy as np

from .master import GeneralStructuralDecision, NoGoodCut, support_lower_bound

# The p-bit annealing sampler used by search_mode='direct-psa' is not part of JCOR;
# no JCOR configuration selects that mode.
TICK_NS = 5.0


def sample_qubo(*args, **kwargs):
    raise RuntimeError("search_mode='direct-psa' needs the p-bit annealing sampler, which is not part of JCOR")


class QuboBuilder:
    """Dense-QUBO assembler using ``energy = offset + z.T Q z``."""

    def __init__(self) -> None:
        self.names: list[tuple[object, ...]] = []
        self.index: dict[tuple[object, ...], int] = {}
        self.linear: dict[int, float] = {}
        self.quadratic: dict[tuple[int, int], float] = {}
        self.offset = 0.0
        # Literal (index, value) means that bit[index] == value.  Sharing
        # balanced AND gates avoids duplicating common cut subexpressions.
        self.cut_gates: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
        self._cut_gate_index: dict[tuple[object, ...], int] = {}

    def forbid_assignment(self, literals: Sequence[tuple[int, int]], weight: float) -> None:
        """Penalize the conjunction of matching literals, using bounded gates.

        Each AND gate has penalty w*(a*b - 2*a*z - 2*b*z + 3*z).
        Gate penalties and the root penalty are nonnegative on binary states.
        Thus zero energy is possible exactly when the conjunction is false,
        including when gate auxiliaries are chosen adversarially.
        """
        layer = list(literals)
        if not layer:
            self.offset += weight
            return

        def linear(lit: tuple[int, int], scale: float) -> None:
            index, value = lit
            self.offset += scale * (1 - value)
            self.add_linear(index, scale * (2 * value - 1))

        def product(a: tuple[int, int], b: tuple[int, int], scale: float) -> None:
            i, av = a
            j, bv = b
            self.offset += scale * (1 - av) * (1 - bv)
            self.add_linear(i, scale * (2 * av - 1) * (1 - bv))
            self.add_linear(j, scale * (2 * bv - 1) * (1 - av))
            self.add_product(i, j, scale * (2 * av - 1) * (2 * bv - 1))

        while len(layer) > 1:
            following = []
            for position in range(0, len(layer) - 1, 2):
                a, b = sorted(layer[position:position + 2])
                key = (a, b, weight)
                z = self._cut_gate_index.get(key)
                if z is None:
                    z = self.variable(('cut_and', len(self.cut_gates)))
                    self._cut_gate_index[key] = z
                    self.cut_gates.append((z, a, b))
                    product(a, b, weight)
                    product(a, (z, 1), -2 * weight)
                    product(b, (z, 1), -2 * weight)
                    self.add_linear(z, 3 * weight)
                following.append((z, 1))
            if len(layer) % 2:
                following.append(layer[-1])
            layer = following
        linear(layer[0], weight)

    def finalize_cut_bits(self, bits: list[int]) -> None:
        for index, a, b in self.cut_gates:
            bits[index] = int(bits[a[0]] == a[1] and bits[b[0]] == b[1])

    def variable(self, name: tuple[object, ...]) -> int:
        if name not in self.index:
            self.index[name] = len(self.names)
            self.names.append(name)
        return self.index[name]

    def add_linear(self, index: int, value: float) -> None:
        self.linear[index] = self.linear.get(index, 0.0) + value

    def add_product(self, left: int, right: int, value: float) -> None:
        if left == right:
            self.add_linear(left, value)
            return
        key = tuple(sorted((left, right)))
        self.quadratic[key] = self.quadratic.get(key, 0.0) + value

    def add_square(
        self, coefficients: Mapping[int, float], constant: float, weight: float
    ) -> None:
        """Add ``weight * (constant + sum(c_i z_i))**2`` exactly."""
        self.offset += weight * constant * constant
        items = tuple(coefficients.items())
        for index, coefficient in items:
            self.add_linear(
                index, weight * (coefficient * coefficient + 2.0 * constant * coefficient)
            )
        for position, (left, a) in enumerate(items):
            for right, b in items[position + 1 :]:
                self.add_product(left, right, 2.0 * weight * a * b)

    def matrix(self) -> tuple[np.ndarray, float]:
        q = np.zeros((len(self.names), len(self.names)), dtype=np.float64)
        for index, value in self.linear.items():
            q[index, index] += value
        for (left, right), value in self.quadratic.items():
            q[left, right] += 0.5 * value
            q[right, left] += 0.5 * value
        return q, self.offset


def binary_weights(upper: int) -> tuple[int, ...]:
    """Binary slack weights sufficient for every integer in ``[0, upper]``."""
    if upper <= 0:
        return ()
    return tuple(1 << bit for bit in range(math.ceil(math.log2(upper + 1))))


@dataclass
class DirectPsaStructuralMaster:
    """Iterative proposal sampler with external structural and ICG checks."""

    variables: tuple[str, ...]
    essential_supports: tuple[tuple[str, ...], ...]
    k: int
    macro_slots: int
    mode: str
    ticks: int
    repeats: int
    seed: int
    c: float
    tau_ns: float
    bits: int
    schedule_power: float
    hard_penalty_scale: float
    proxy_scale: float
    monotone_cuts_enabled: bool = True
    cut_aware_warm_start: bool = True
    diverse_warm_starts: bool = True
    local_symmetry_d_chains: bool = False
    repair_cuts_enabled: bool = True
    output_symmetry_groups: tuple[tuple[tuple[str, ...], ...], ...] = ()
    coverage_guidance_enabled: bool = False
    coverage_scores: tuple[tuple[float, ...], ...] = ()
    coverage_direct_weight: float = 0.0
    coverage_macro_path_weight: float = 0.0
    i0_min: float | None = None
    i0_max: float | None = None
    i0_min_factor: float | None = None
    i0_max_factor: float | None = None
    cuts: list[NoGoodCut] = field(default_factory=list)
    qubo_solves: int = 0
    selected_by_psa: int = 0
    cardinality_repairs: int = 0
    warm_start_cut_violations_avoided: int = 0
    warm_start_repairs: int = 0
    symmetry_chain_pairs: int = 0
    wall_seconds: float = 0.0
    simulated_time_ns: float = 0.0
    hamiltonian_updates: int = 0
    max_variables: int = 0
    hard_constraint_rejections: int = 0
    structural_rejected_reads: int = 0
    enumeration_rejected_reads: int = 0
    initial_state_returns: int = 0
    novel_structures: int = 0
    improved_structures: int = 0
    anneal_energy_gain: float = 0.0
    stagnation_restarts: int = 0
    last_proposal_novel: bool = False
    _consecutive_rejections: int = 0
    _enumeration_bits: list[tuple[int, ...]] = field(default_factory=list)
    _enumeration_cache: set[tuple[int, ...]] = field(default_factory=set)
    _repair_guidance: set[tuple[int, tuple[int, ...]]] = field(default_factory=set)
    _monotone_bits: list[tuple[int, ...]] = field(default_factory=list)
    _last_bits: tuple[int, ...] | None = None
    monotone_rejected_reads: int = 0
    aux_projection_recoveries: int = 0
    aux_projection_failures: int = 0

    def __post_init__(self) -> None:
        if self.k <= 0 or self.macro_slots <= 0:
            raise ValueError("k and macro_slots must be positive")
        if not self.essential_supports:
            raise ValueError("direct pSA master requires at least one output")
        domain = set(self.variables)
        if any(not set(support).issubset(domain) for support in self.essential_supports):
            raise ValueError("essential support lies outside the master domain")
        if self.output_symmetry_groups:
            if len(self.output_symmetry_groups) != len(self.essential_supports):
                raise ValueError("output symmetry groups must align with essential supports")
            for groups, support in zip(self.output_symmetry_groups, self.essential_supports):
                for group in groups:
                    if len(group) < 2:
                        raise ValueError("symmetry groups must contain at least two variables")
                    if not set(group).issubset(support):
                        raise ValueError(
                            "symmetry group members must lie in the output support"
                        )
        if self.coverage_guidance_enabled:
            if len(self.coverage_scores) != len(self.essential_supports):
                raise ValueError("coverage scores must align with output supports")
            if any(
                len(scores) != len(support)
                for scores, support in zip(self.coverage_scores, self.essential_supports)
            ):
                raise ValueError("coverage scores must align with each essential support")
        if self.coverage_direct_weight < 0 or self.coverage_macro_path_weight < 0:
            raise ValueError("coverage guidance weights cannot be negative")

    def _principal_names(self) -> tuple[tuple[object, ...], ...]:
        names: list[tuple[object, ...]] = []
        n, rmax = len(self.variables), self.macro_slots
        names.extend(("x", i, r) for i in range(n) for r in range(rmax))
        names.extend(("y", r) for r in range(rmax))
        names.extend(
            ("a", r, o)
            for r in range(rmax)
            for o in range(len(self.essential_supports))
        )
        names.extend(
            ("d", self.variables.index(name), o)
            for o, support in enumerate(self.essential_supports)
            for name in support
        )
        return tuple(names)

    @property
    def principal_count(self) -> int:
        return len(self._principal_names())

    def _independent_indices(self) -> tuple[int, ...]:
        return tuple(range(self.principal_count))

    def _enumerated(self, principal: Sequence[int]) -> bool:
        # Synchronize legacy list callers while keeping ordinary lookups O(1).
        if len(self._enumeration_cache) != len(self._enumeration_bits):
            self._enumeration_cache = set(self._enumeration_bits)
        return tuple(map(int, principal[:self.principal_count])) in self._enumeration_cache

    def _monotone_terms(
        self,
        builder: QuboBuilder,
        failed: Sequence[int],
    ) -> tuple[float, dict[int, float]]:
        """Return ``lhs - 1`` for the conservative dominance disjunction.

        A future state escapes the failed structure's down-set only by changing
        macro activation/incidence (y/a) or adding a previously absent,
        potentially relevant x/d information edge.  Removing an existing x/d
        edge deliberately contributes nothing.
        """
        constant = -1.0
        coefficients: dict[int, float] = {}
        for index, name in enumerate(self._principal_names()):
            kind = str(name[0])
            value = int(failed[index])
            if kind in {"y", "a"}:
                if value:
                    constant += 1.0
                    coefficients[index] = -1.0
                else:
                    coefficients[index] = 1.0
            elif kind == "d" and not value:
                coefficients[index] = 1.0
            elif kind == "x" and not value:
                _, variable, macro = name
                relevant = any(
                    int(failed[builder.index[("a", macro, output)]])
                    and self.variables[int(variable)] in self.essential_supports[output]
                    for output in range(len(self.essential_supports))
                )
                if relevant:
                    coefficients[index] = 1.0
        return constant, coefficients

    def _violates_monotone_cut(
        self,
        builder: QuboBuilder,
        candidate: Sequence[int],
        failed: Sequence[int],
    ) -> bool:
        constant, coefficients = self._monotone_terms(builder, failed)
        return constant + sum(
            coefficient * int(candidate[index])
            for index, coefficient in coefficients.items()
        ) < 0.0

    def _passes_cuts(self, builder: QuboBuilder, principal: Sequence[int]) -> bool:
        """Check a principal tuple against every learned cut."""
        if self._enumerated(principal):
            return False
        if self.monotone_cuts_enabled and any(
            self._violates_monotone_cut(builder, principal, failed)
            for failed in self._monotone_bits
        ):
            return False
        return True

    def _orbit_members(self, output: int, group: tuple[str, ...]) -> tuple[str, ...]:
        """Group members that are direct-input candidates for the output."""
        support = set(self.essential_supports[output])
        return tuple(name for name in group if name in support)

    def _d_chain_pairs(self) -> tuple[tuple[int, str, str], ...]:
        """Only slot-prefix symmetry is imposed on shared-macro proposals.

        Output-local input symmetry alone does not justify changing d while
        retaining the supports of macros shared with other outputs.
        """
        return ()

    def _d_chain_prerequisites(self) -> dict[tuple[int, str], tuple[str, ...]]:
        return {}

    def _canonicalize_direct_sets(self, builder: QuboBuilder, bits: list[int]) -> None:
        # Kept as a compatibility hook; never rewrite d independently of x.
        return

    def _build(self) -> tuple[QuboBuilder, tuple[int, ...], float]:
        builder = QuboBuilder()
        principal_names = self._principal_names()
        for name in principal_names:
            builder.variable(name)
        n, rmax, outputs = len(self.variables), self.macro_slots, len(self.essential_supports)
        coverage_bound = 0.0
        if self.coverage_guidance_enabled:
            coverage_bound = self.proxy_scale * sum(
                self.coverage_direct_weight * sum(scores)
                + self.coverage_macro_path_weight * self.macro_slots * sum(scores)
                for scores in self.coverage_scores
            )
        soft_bound = self.proxy_scale * (
            rmax + sum(len(delta) * (1 + rmax) for _, delta in self._repair_guidance)
        ) + coverage_bound
        hard = self.hard_penalty_scale * (1.0 + soft_bound)

        # Eqs. (20)--(22): x_ir <= y_r and a_ro <= y_r.
        for r in range(rmax):
            y = builder.index[("y", r)]
            for i in range(n):
                x = builder.index[("x", i, r)]
                builder.add_linear(x, hard)
                builder.add_product(x, y, -hard)
            for o in range(outputs):
                a = builder.index[("a", r, o)]
                builder.add_linear(a, hard)
                builder.add_product(a, y, -hard)

        # Eqs. (27)--(28): current composition LUT fan-in <= K.
        for o, support in enumerate(self.essential_supports):
            capacity = {
                builder.index[("d", self.variables.index(name), o)]: 1.0
                for name in support
            }
            capacity.update({builder.index[("a", r, o)]: 1.0 for r in range(rmax)})
            for bit, weight in enumerate(binary_weights(self.k)):
                capacity[builder.variable(("tau", o, bit))] = float(weight)
            builder.add_square(capacity, -float(self.k), hard)

        # Eqs. (32)--(33): active slots form a prefix.
        for r in range(rmax - 1):
            current = builder.index[("y", r)]
            following = builder.index[("y", r + 1)]
            builder.add_linear(following, hard)
            builder.add_product(current, following, -hard)

        # Proposal cost only; exact support lower bounds rank decoded states.
        for r in range(rmax):
            builder.add_linear(builder.index[("y", r)], self.proxy_scale)

        # Static conflict-pair coverage guidance.  d observes x_i directly;
        # x*a is already a quadratic output-specific information path.
        # These rewards are deliberately soft and never replace the Oracle.
        if self.coverage_guidance_enabled:
            for o, (support, scores) in enumerate(
                zip(self.essential_supports, self.coverage_scores)
            ):
                for name, score in zip(support, scores):
                    i = self.variables.index(name)
                    builder.add_linear(
                        builder.index[("d", i, o)],
                        -self.proxy_scale * self.coverage_direct_weight * score,
                    )
                    for r in range(rmax):
                        builder.add_product(
                            builder.index[("x", i, r)], builder.index[("a", r, o)],
                            -self.proxy_scale * self.coverage_macro_path_weight * score,
                        )

        # Output-local symmetry breaking: d_leader >= d_follower within each
        # unsigned symmetry orbit.  Hard penalty, no slack bits required.
        chain_pairs = self._d_chain_pairs()
        self.symmetry_chain_pairs = len(chain_pairs)
        for output, leader, follower in chain_pairs:
            hi = builder.index[("d", self.variables.index(leader), output)]
            lo = builder.index[("d", self.variables.index(follower), output)]
            builder.add_linear(lo, hard)
            builder.add_product(hi, lo, -hard)

        # Learned repair/core rewards are quadratic; no global path ancillas.
        for output, differing in sorted(self._repair_guidance):
            for i in differing:
                builder.add_linear(builder.index[("d", i, output)], -self.proxy_scale)
                for r in range(rmax):
                    builder.add_product(builder.index[("x", i, r)],
                                        builder.index[("a", r, output)],
                                        -self.proxy_scale)

        initial = self._initial_bits(builder)
        self.max_variables = max(self.max_variables, len(builder.names))
        return builder, initial, hard

    def _initial_bits(
        self,
        builder: QuboBuilder,
        *,
        variant: int | None = None,
        force_shared: bool = False,
        width_cap: int | None = None,
    ) -> tuple[int, ...]:
        """Create one structurally feasible warm start without candidate search.

        ``variant`` rotates the direct sets of oversized outputs,
        ``force_shared`` selects the shared-macro construction even when a
        separate-macro prefix would fit, and ``width_cap`` narrows the direct
        sets of oversized outputs (never below their default feasibility).
        """
        bits = [0] * len(builder.names)
        large = [o for o, support in enumerate(self.essential_supports) if len(support) > self.k]
        if variant is None:
            variant = len(self._enumeration_bits) + len(self._monotone_bits)
        separate = (
            bool(large) and len(large) <= self.macro_slots and not force_shared
        )
        if separate:
            # A guaranteed structurally feasible prefix of independent macros.
            # pSA can merge them because macro count is the dominant proxy.
            for r, o in enumerate(large):
                bits[builder.index[("y", r)]] = 1
                bits[builder.index[("a", r, o)]] = 1
                for name in self.essential_supports[o]:
                    bits[builder.index[("x", self.variables.index(name), r)]] = 1
        elif large:
            # When slots are fewer than oversized outputs, start from one
            # shared overlapping macro and let pSA activate additional slots.
            bits[builder.index[("y", 0)]] = 1
            shared_support = set().union(*(set(self.essential_supports[o]) for o in large))
            for name in shared_support:
                bits[builder.index[("x", self.variables.index(name), 0)]] = 1
            for o in large:
                bits[builder.index[("a", 0, o)]] = 1
        for o, support in enumerate(self.essential_supports):
            if o not in large:
                direct_names = tuple(support)
            else:
                width = min(self.k - 1, len(support) - 1)
                if width_cap is not None:
                    width = min(width, width_cap)
                # Different outputs receive different deterministic rotations;
                # learned cuts vary the warm start without constructing a pool.
                shift = (variant * (2 * o + 1) + o) % len(support)
                rotated = tuple(support[shift:]) + tuple(support[:shift])
                direct_names = rotated[:width]
                if not separate:
                    bits[builder.index[("a", 0, o)]] = 1
            for name in direct_names:
                bits[builder.index[("d", self.variables.index(name), o)]] = 1
        self._canonicalize_direct_sets(builder, bits)
        self._finalize_bits(builder, bits)
        canonical = self._project_auxiliaries(builder, bits)
        assert canonical is not None
        return canonical

    def _finalize_bits(self, builder: QuboBuilder, bits: list[int]) -> None:
        """Recompute only capacity slack from the structural bits."""
        def set_slack(prefix: tuple[object, ...], value: int) -> None:
            if value < 0:
                raise AssertionError(f"negative warm-start slack for {prefix}: {value}")
            bit = 0
            while prefix + (bit,) in builder.index:
                bits[builder.index[prefix + (bit,)]] = (value >> bit) & 1
                bit += 1

        for o, support in enumerate(self.essential_supports):
            fanin = sum(
                bits[builder.index[("d", self.variables.index(name), o)]]
                for name in support
            ) + sum(
                bits[builder.index[("a", r, o)]] for r in range(self.macro_slots)
            )
            set_slack(("tau", o), self.k - fanin)

    def _progress_initial_bits(
        self, builder: QuboBuilder, initial: tuple[int, ...], variant: int
    ) -> tuple[int, ...]:
        """Prefer LUT-sized macros while preserving every structural path.

        This is a warm-start choice, not a restriction on the search domain.
        Full-support starts remain available for decompositions needing them.
        """
        bits = list(initial)
        for r in range(self.macro_slots):
            active = [i for i in range(len(self.variables))
                      if bits[builder.index[('x', i, r)]]]
            if len(active) <= self.k:
                continue
            used = [o for o in range(len(self.essential_supports))
                    if bits[builder.index[('a', r, o)]]]
            removable = []
            for i in active:
                if all(self.variables[i] not in self.essential_supports[o]
                       or bits[builder.index[('d', i, o)]]
                       or any(s != r and bits[builder.index[('x', i, s)]]
                              and bits[builder.index[('a', s, o)]]
                              for s in range(self.macro_slots)) for o in used):
                    removable.append(i)
            if removable:
                shift = variant % len(removable)
                removable = removable[shift:] + removable[:shift]
                for i in removable[:len(active) - self.k]:
                    bits[builder.index[('x', i, r)]] = 0
        self._finalize_bits(builder, bits)
        canonical = self._project_auxiliaries(builder, bits)
        assert canonical is not None
        return canonical

    def _initial_variants(self, builder: QuboBuilder) -> list[tuple[int, ...]]:
        """Rotate compact and full-support starts without structural enumeration."""
        base = len(self._enumeration_bits) + len(self._monotone_bits) + self.qubo_solves
        large = [
            o
            for o, support in enumerate(self.essential_supports)
            if len(support) > self.k
        ]
        plans: list[dict[str, int | bool]] = [{}]
        if large:
            plans.extend({"variant": base + offset} for offset in (1, 2, 3))
            if len(large) <= self.macro_slots:
                plans.append({"force_shared": True})
            widest = min(min(self.k - 1, len(self.essential_supports[o]) - 1) for o in large)
            for cap in dict.fromkeys((1, max(1, (self.k - 1) // 2))):
                if 1 <= cap < widest:
                    plans.append({"width_cap": cap})
        variants: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for plan in plans[:8]:
            variant = self._initial_bits(
                builder,
                variant=int(plan.get("variant", base)),
                force_shared=bool(plan.get("force_shared", False)),
                width_cap=(
                    None if "width_cap" not in plan else int(plan["width_cap"])
                ),
            )
            progress = self._progress_initial_bits(builder, variant, base)
            # Regular full-support rounds preserve paths that need oversized
            # macros, even with a single repeat. Rejections keep rotating base.
            ordered = (variant, progress) if self.qubo_solves % 4 == 3 else (progress, variant)
            for candidate in ordered:
                if candidate not in seen:
                    seen.add(candidate)
                    variants.append(candidate)
        return variants

    def _repair_initial_bits(
        self, builder: QuboBuilder, bits: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        """Minimally add absent relevant x/d edges to escape every monotone cut.

        Adding information edges can only help against dominance cuts, so one
        deterministic pass over the cuts suffices.  Returns ``None`` when no
        cheap repair keeps the start within LUT fan-in capacity.
        """
        repaired = list(bits)
        names = self._principal_names()
        chain_prerequisites = self._d_chain_prerequisites()
        for failed in self._monotone_bits:
            principal = tuple(repaired[: self.principal_count])
            if not self._violates_monotone_cut(builder, principal, failed):
                continue
            _, coefficients = self._monotone_terms(builder, failed)
            options = sorted(
                index
                for index, coefficient in coefficients.items()
                if coefficient > 0
                and not repaired[index]
                and str(names[index][0]) in {"x", "d"}
            )
            applied = False
            for index in options:
                name = names[index]
                if str(name[0]) == "x":
                    macro = int(name[2])
                    if not repaired[builder.index[("y", macro)]]:
                        continue  # x on a dark macro would break x <= y
                else:
                    output = int(name[2])
                    variable = self.variables[int(name[1])]
                    if any(
                        not repaired[
                            builder.index[("d", self.variables.index(required), output)]
                        ]
                        for required in chain_prerequisites.get((output, variable), ())
                    ):
                        continue  # keep orbit prefixes: never break a d-chain
                    fanin = sum(
                        repaired[builder.index[("d", self.variables.index(n), output)]]
                        for n in self.essential_supports[output]
                    ) + sum(
                        repaired[builder.index[("a", r, output)]]
                        for r in range(self.macro_slots)
                    )
                    if fanin + 1 > self.k:
                        continue  # keep the start within LUT fan-in capacity
                repaired[index] = 1
                applied = True
                break
            if not applied:
                return None
        self._finalize_bits(builder, repaired)
        if not self._passes_cuts(builder, repaired[: self.principal_count]):
            return None
        if not self._hard_valid(builder, repaired):
            return None
        self.warm_start_repairs += 1
        return tuple(repaired)

    def _diverse_initial_bits(self, builder: QuboBuilder) -> list[np.ndarray | None]:
        """Reserve repeat zero for a fresh start passing the current cuts.

        A previous state is resumed only if it remains legal, and only after
        a fresh start. Never spend the sole repeat restarting an excluded state.
        """
        starts: list[np.ndarray | None] = []
        seen: set[tuple[int, ...]] = set()
        variants = self._initial_variants(builder)
        compliant: list[tuple[int, ...]] = []
        for variant in variants:
            if self._enumerated(variant):
                self.warm_start_cut_violations_avoided += 1
                continue
            if self.cut_aware_warm_start and not self._passes_cuts(
                builder, variant[: self.principal_count]
            ):
                self.warm_start_cut_violations_avoided += 1
                continue
            if self.cut_aware_warm_start and not self._hard_valid(builder, variant):
                continue
            compliant.append(variant)
        if not compliant and variants and self.cut_aware_warm_start:
            # Never emit a warm start known to violate a learned cut; repair
            # the last variant or fall back to a random start for that slot.
            repaired = self._repair_initial_bits(builder, variants[-1])
            if repaired is not None:
                compliant.append(repaired)
        if not compliant and self._last_bits is not None:
            # The small constructive family can be exhausted. Try a bounded
            # local structural change before requesting random spin starts.
            # Capacity slack moves with structural changes; the Oracle still has
            # sole responsibility for functional feasibility.
            indices = [i for i, name in enumerate(self._principal_names()) if name[0] in {'x', 'd'}]
            rng = np.random.default_rng(self.seed + self.qubo_solves)
            for index in rng.permutation(indices)[:32]:
                neighbor = [0] * len(builder.names)
                neighbor[:self.principal_count] = self._last_bits
                neighbor[int(index)] ^= 1
                try:
                    self._finalize_bits(builder, neighbor)
                except AssertionError:
                    continue  # negative capacity slack
                if self._hard_valid(builder, neighbor):
                    compliant.append(tuple(neighbor))
                    self.warm_start_repairs += 1
                    break
        limit = 3 if self.diverse_warm_starts else 1
        for variant in compliant:
            if len(starts) >= limit:
                break
            if variant in seen:
                continue
            starts.append(np.asarray(variant, dtype=np.int8))
            seen.add(variant)
        if self._last_bits is not None and self._passes_cuts(builder, self._last_bits):
            resumed = [0] * len(builder.names)
            resumed[: self.principal_count] = self._last_bits
            self._finalize_bits(builder, resumed)
            if starts and tuple(resumed) not in seen and not self._consecutive_rejections:
                starts.insert(1, np.asarray(resumed, dtype=np.int8))
        elif self._last_bits is not None:
            self.stagnation_restarts += 1
        while len(starts) < self.repeats:
            starts.append(None)
        return starts[: self.repeats]

    def _structural_valid(self, builder: QuboBuilder, bits: Sequence[int]) -> bool:
        n, rmax, outputs = len(self.variables), self.macro_slots, len(self.essential_supports)
        y = [int(bits[builder.index[("y", r)]]) for r in range(rmax)]
        if y != [1] * sum(y) + [0] * (rmax - sum(y)):
            return False
        for r in range(rmax):
            xs = [int(bits[builder.index[("x", i, r)]]) for i in range(n)]
            uses = [int(bits[builder.index[("a", r, o)]]) for o in range(outputs)]
            if any(value > y[r] for value in xs + uses):
                return False
            if y[r] > sum(xs) or y[r] > sum(uses):
                return False
        for o, support in enumerate(self.essential_supports):
            direct = sum(
                int(bits[builder.index[("d", self.variables.index(name), o)]])
                for name in support
            )
            used = sum(int(bits[builder.index[("a", r, o)]]) for r in range(rmax))
            if direct + used > self.k:
                return False
            for name in support:
                i = self.variables.index(name)
                paths = []
                for r in range(rmax):
                    x = int(bits[builder.index[("x", i, r)]])
                    a = int(bits[builder.index[("a", r, o)]])
                    paths.append(x * a)
                if int(bits[builder.index[("d", i, o)]]) + sum(paths) < 1:
                    return False
        for output, leader, follower in self._d_chain_pairs():
            if int(bits[builder.index[("d", self.variables.index(follower), output)]]) > int(
                bits[builder.index[("d", self.variables.index(leader), output)]]
            ):
                return False
        return True

    def _hard_valid(self, builder: QuboBuilder, bits: Sequence[int]) -> bool:
        # Validation is side-effect free: start checks must not inflate the
        # counters describing actual returned samples.
        return self._structural_valid(builder, bits) and self._passes_cuts(builder, bits)

    def _project_auxiliaries(
        self, builder: QuboBuilder, bits: Sequence[int]
    ) -> tuple[int, ...] | None:
        """Delete empty/unused macros, compact slots, and recompute y/tau.

        Empty macros carry no input information and can be absorbed as constants
        by the composition LUT. Never change nonempty support or direct inputs.
        """
        projected = [0] * len(builder.names)
        for index, name in enumerate(self._principal_names()):
            if name[0] == "d":
                projected[index] = int(bits[index])
        survivors = [r for r in range(self.macro_slots)
                     if any(bits[builder.index[("x", i, r)]] for i in range(len(self.variables)))
                     and any(bits[builder.index[("a", r, o)]] for o in range(len(self.essential_supports)))]
        # Sort by complete topology, so slot permutations share a cache key.
        survivors.sort(key=lambda r: (
            tuple(i for i in range(len(self.variables)) if bits[builder.index[("x", i, r)]]),
            tuple(o for o in range(len(self.essential_supports)) if bits[builder.index[("a", r, o)]])))
        for new, old in enumerate(survivors):
            projected[builder.index[("y", new)]] = 1
            for i in range(len(self.variables)):
                projected[builder.index[("x", i, new)]] = int(bits[builder.index[("x", i, old)]])
            for o in range(len(self.essential_supports)):
                projected[builder.index[("a", new, o)]] = int(bits[builder.index[("a", old, o)]])
        try:
            self._finalize_bits(builder, projected)
        except AssertionError:
            return None
        return tuple(projected)

    def _learn_reachability(self, builder: QuboBuilder, bits: Sequence[int]) -> None:
        for o, support in enumerate(self.essential_supports):
            for name in support:
                i = self.variables.index(name)
                if not bits[builder.index[("d", i, o)]] and not any(
                    bits[builder.index[("x", i, r)]] and bits[builder.index[("a", r, o)]]
                    for r in range(self.macro_slots)
                ):
                    self._add_guidance(o, (i,))

    def _add_guidance(self, output: int, differing: tuple[int, ...]) -> None:
        key = (output, differing)
        if differing and key not in self._repair_guidance:
            self._repair_guidance.add(key)
            self.hamiltonian_updates += 1

    def _decode(self, builder: QuboBuilder, bits: Sequence[int]) -> GeneralStructuralDecision:
        active = [r for r in range(self.macro_slots) if bits[builder.index[("y", r)]]]
        supports = tuple(
            tuple(
                name
                for i, name in enumerate(self.variables)
                if bits[builder.index[("x", i, r)]]
            )
            for r in active
        )
        direct_sets = tuple(
            tuple(
                name
                for name in support
                if bits[builder.index[("d", self.variables.index(name), o)]]
            )
            for o, support in enumerate(self.essential_supports)
        )
        output_macros = tuple(
            tuple(
                position
                for position, r in enumerate(active)
                if bits[builder.index[("a", r, o)]]
            )
            for o in range(len(self.essential_supports))
        )
        return GeneralStructuralDecision(
            self.variables,
            supports,
            direct_sets,
            output_macros,
            sum(support_lower_bound(len(item), self.k) for item in supports),
        )

    def propose(self) -> GeneralStructuralDecision | None:
        builder, initial, _ = self._build()
        q, offset = builder.matrix()
        started = time.perf_counter()
        initial_states: np.ndarray | list[np.ndarray | None]
        if (
            self._last_bits is not None
            or self.cut_aware_warm_start
            or self.diverse_warm_starts
        ):
            initial_states = self._diverse_initial_bits(builder)
        else:
            initial_states = np.asarray(initial, dtype=np.int8)
        read_candidates: list[np.ndarray] = []
        sampled, _ = sample_qubo(
            q,
            offset,
            mode=self.mode,
            ticks=self.ticks,
            c=self.c,
            tau_ns=self.tau_ns,
            bits=self.bits,
            repeats=self.repeats,
            seed=self.seed + self.qubo_solves,
            i0_min=self.i0_min,
            i0_max=self.i0_max,
            i0_min_factor=self.i0_min_factor,
            i0_max_factor=self.i0_max_factor,
            schedule_power=self.schedule_power,
            initial_bits=initial_states,
            read_candidates=read_candidates,
        )
        self.wall_seconds += time.perf_counter() - started
        self.simulated_time_ns += self.ticks * TICK_NS * self.repeats
        self.qubo_solves += 1
        self.last_proposal_novel = False
        feasible: dict[tuple[int, ...], tuple[int, ...]] = {}
        seen_reads: set[tuple[int, ...]] = set()
        for raw in [sampled, *read_candidates]:
            raw_key = tuple(map(int, raw))
            if raw_key in seen_reads:
                continue
            seen_reads.add(raw_key)
            canonical = self._project_auxiliaries(builder, raw)
            if canonical is not None:
                self._learn_reachability(builder, canonical)
            if canonical is not None and self._hard_valid(builder, canonical):
                feasible[canonical[:self.principal_count]] = canonical
                if not self._structural_valid(builder, raw):
                    self.aux_projection_recoveries += 1
            else:
                self.hard_constraint_rejections += 1
                if canonical is None or not self._structural_valid(builder, canonical):
                    self.structural_rejected_reads += 1
                    self.aux_projection_failures += 1
                elif self._enumerated(canonical):
                    self.enumeration_rejected_reads += 1
                else:
                    self.monotone_rejected_reads += 1
        if not feasible:
            self._consecutive_rejections += 1
            return None
        # Proposal energy omits ceil(LB); rank accepted candidates exactly here.
        sampled = min(feasible.values(), key=lambda state: (
            self._decode(builder, state).proxy_cost,
            self._decode(builder, state).edge_count,
            state[:self.principal_count]))
        self._consecutive_rejections = 0
        starts = initial_states if isinstance(initial_states, list) else [initial_states]
        returned_initial = any(start is not None and
            self._project_auxiliaries(builder, start) == tuple(sampled) for start in starts)
        self.last_proposal_novel = not returned_initial
        self.initial_state_returns += int(returned_initial)
        self.novel_structures += int(not returned_initial)
        valid_starts = [start for start in starts if start is not None and self._hard_valid(builder, start)]
        if valid_starts and not returned_initial:
            # Rebuild capacity slack before comparing so slack repair
            # alone cannot be misreported as structural objective improvement.
            def energy(state):
                canonical = list(map(int, state))
                self._finalize_bits(builder, canonical)
                z = np.asarray(canonical, dtype=np.float64)
                return float(offset + z @ q @ z)
            gain = min(energy(start) for start in valid_starts) - energy(sampled)
            if self._decode(builder, sampled).proxy_cost < min(
                self._decode(builder, start).proxy_cost for start in valid_starts
            ):
                self.improved_structures += 1
            if gain > 1e-7:
                self.anneal_energy_gain += gain
        self._last_bits = tuple(int(value) for value in sampled[: self.principal_count])
        self.selected_by_psa += 1
        return self._decode(builder, sampled)

    def _block_last(
        self,
        reason: str,
        alpha: int | None,
        beta: int | None,
        *,
        infeasible: bool,
    ) -> None:
        if self._last_bits is None:
            return
        target = (
            self._monotone_bits
            if infeasible and self.monotone_cuts_enabled
            else self._enumeration_bits
        )
        if self._last_bits in target:
            return
        target.append(self._last_bits)
        self.cuts.append(
            NoGoodCut(
                self._last_bits,
                reason,
                alpha,
                beta,
                "monotone"
                if infeasible and self.monotone_cuts_enabled
                else "full-state",
            )
        )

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
        self._block_last(reason, alpha, beta, infeasible=True)
        if self.repair_cuts_enabled and 0 <= target_index < len(self.essential_supports):
            delta = tuple(sorted(self.variables.index(name) for name in set(differing)
                                 if name in self.essential_supports[target_index]))
            self._add_guidance(target_index, delta)

    def add_enumeration_cut(self, decision: GeneralStructuralDecision) -> None:
        self._block_last("enumeration cut", None, None, infeasible=False)
