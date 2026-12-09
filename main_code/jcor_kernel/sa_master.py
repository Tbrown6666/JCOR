"""Structure-native simulated-annealing structural master.

Instead of encoding the decomposition as a QUBO and sampling spin vectors,
this master anneals directly on decoded decomposition structures
(``GeneralStructuralDecision``).  Hard constraints are predicates evaluated on
proposals rather than penalty terms; learned cuts are pure functions from
``master.py``; enumeration blocks are a hash set of decision keys.  Auxiliary
QUBO variables (y, p=x*a, slack bits, cut AND-trees) do not exist here.

One ``propose()`` call runs one SA epoch of ``steps_per_epoch`` Metropolis
moves and returns the epoch's best unblocked structure, so the enclosing ICG
loop (Oracle -> learn cuts -> propose) is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence
import math
import time

import numpy as np

from .feasible_starts import (
    build_decision,
    constructive_start,
    is_structurally_valid,
)
from .master import (
    GeneralStructuralDecision,
    NoGoodCut,
    general_blocked_by_repair_cut,
    general_blocked_by_repair_signature,
    general_is_information_substructure,
    insert_repair_signature,
)
from .guidance import decision_coverage_reward


def _edge_set(decision: GeneralStructuralDecision) -> frozenset[tuple[object, ...]]:
    """Principal x/a/d edges as a label-stable set for Hamming distances."""
    edges: set[tuple[object, ...]] = set()
    for r, support in enumerate(decision.supports):
        for name in support:
            edges.add(("x", name, r))
    for o, direct in enumerate(decision.direct_sets):
        for name in direct:
            edges.add(("d", name, o))
    for o, macros in enumerate(decision.output_macros):
        for r in macros:
            edges.add(("a", r, o))
    return frozenset(edges)


@dataclass
class StructuralSAMaster:
    """Simulated annealing over feasible decomposition structures."""

    variables: tuple[str, ...]
    essential_supports: tuple[tuple[str, ...], ...]
    k: int
    macro_slots: int
    steps_per_epoch: int = 200
    temp_start: float = 1.0
    temp_end: float = 0.05
    seed: int = 0
    monotone_cuts_enabled: bool = True
    repair_cuts_enabled: bool = True
    coverage_profiles: tuple = ()
    coverage_weight: float = 0.0
    warm_starts: tuple[GeneralStructuralDecision, ...] = ()
    # P3: experience feedback, conflict-guided moves, stagnation restarts.
    experience: object | None = None
    experience_cost_weight: float = 0.25
    experience_affinity_weight: float = 0.0
    conflict_guidance: float = 0.0
    stagnation_limit: int = 8
    reuse_weight: float = 0.0
    cuts: list[NoGoodCut] = field(default_factory=list)
    # Bridge attributes consumed by FullRecursiveICGGOMFD's getattr aggregation.
    qubo_solves: int = 0
    selected_by_psa: int = 0
    cardinality_repairs: int = 0
    warm_start_cut_violations_avoided: int = 0
    warm_start_repairs: int = 0
    wall_seconds: float = 0.0
    simulated_time_ns: float = 0.0
    max_variables: int = 0
    hard_constraint_rejections: int = 0
    structural_rejected_reads: int = 0
    enumeration_rejected_reads: int = 0
    initial_state_returns: int = 0
    novel_structures: int = 0
    improved_structures: int = 0
    anneal_energy_gain: float = 0.0
    stagnation_restarts: int = 0
    monotone_rejected_reads: int = 0
    aux_projection_recoveries: int = 0
    aux_projection_failures: int = 0
    experience_hits: int = 0
    last_proposal_novel: bool = False
    # SA-specific diagnostics.
    sa_proposals: int = 0
    sa_valid_proposals: int = 0
    sa_accepted_moves: int = 0
    sa_epochs_run: int = 0
    hamming_log: list[dict[str, float]] = field(default_factory=list)
    _blocked: set[tuple[object, ...]] = field(default_factory=set)
    _monotone_failures: list[GeneralStructuralDecision] = field(default_factory=list)
    _repair_cuts: list[tuple[int, frozenset[str]]] = field(default_factory=list)
    _repair_signatures: list[tuple[int, frozenset[str], tuple[frozenset[str], ...]]] = field(
        default_factory=list
    )
    _monotone_pruned: set[tuple[object, ...]] = field(default_factory=set)
    _repair_pruned: set[tuple[object, ...]] = field(default_factory=set)
    _seen: set[tuple[object, ...]] = field(default_factory=set)
    _energy_cache: dict[tuple[object, ...], float] = field(default_factory=dict)
    _energy_cache_version: int = -1
    _epoch_best: GeneralStructuralDecision | None = None
    _epoch_count: int = 0
    _start_variant: int = 0
    _warm_index: int = 0
    _initial_returned: bool = False
    _conflict_var_freq: dict[str, float] = field(default_factory=dict)
    _conflict_output_freq: dict[int, float] = field(default_factory=dict)
    _global_best: GeneralStructuralDecision | None = None
    _global_best_energy: float = math.inf
    _epochs_since_improvement: int = 0

    def __post_init__(self) -> None:
        if self.k <= 0 or self.macro_slots <= 0:
            raise ValueError("k and macro_slots must be positive")
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")
        if self.temp_start <= 0 or self.temp_end <= 0:
            raise ValueError("SA temperatures must be positive")
        self._rng = np.random.default_rng(self.seed)
        self._essential_sets = tuple(
            frozenset(support) for support in self.essential_supports
        )

    # ------------------------------------------------------------------
    # Structure helpers (mutable working form: lists of sets).

    def _unpack(
        self, decision: GeneralStructuralDecision
    ) -> tuple[list[set[str]], list[set[str]], list[set[int]]]:
        supports = [set(support) for support in decision.supports]
        direct_sets = [set(direct) for direct in decision.direct_sets]
        output_macros = [set(macros) for macros in decision.output_macros]
        return supports, direct_sets, output_macros

    def _build(
        self,
        supports: list[set[str]],
        direct_sets: list[set[str]],
        output_macros: list[set[int]],
    ) -> GeneralStructuralDecision:
        """Compact away empty/unused macros and canonically order the survivors.

        A macro whose support a move just emptied is dissolved here: its
        incidences drop with it.  This makes macro deletion reachable by the
        single-input moves and keeps the move graph connected through the
        all-direct structure.
        """
        return build_decision(self.variables, supports, direct_sets, output_macros, self.k)

    def _valid(self, decision: GeneralStructuralDecision) -> bool:
        """Decision-level equivalent of the direct master's structural checks."""
        return is_structurally_valid(decision, self.essential_supports, self.k)

    def _passes_cuts(self, decision: GeneralStructuralDecision) -> bool:
        if decision.key in self._blocked:
            self.enumeration_rejected_reads += 1
            return False
        if self.monotone_cuts_enabled and any(
            general_is_information_substructure(decision, failed)
            for failed in self._monotone_failures
        ):
            self._monotone_pruned.add(decision.key)
            self.monotone_rejected_reads += 1
            return False
        if self.repair_cuts_enabled and (
            general_blocked_by_repair_cut(decision, self._repair_cuts)
            or general_blocked_by_repair_signature(decision, self._repair_signatures)
        ):
            self._repair_pruned.add(decision.key)
            return False
        return True

    def _scored_energy(self, decision: GeneralStructuralDecision) -> float:
        """Proxy cost minus coverage reward, plus real-cost experience feedback."""
        if self.experience is not None and (
            self.experience.version != self._energy_cache_version
        ):
            self._energy_cache.clear()
            self._energy_cache_version = self.experience.version
        cached = self._energy_cache.get(decision.key)
        if cached is not None:
            return cached
        energy = decision.proxy_cost
        if self.coverage_profiles and self.coverage_weight:
            energy -= self.coverage_weight * decision_coverage_reward(
                decision,
                self.coverage_profiles,
                direct_weight=1.0,
                macro_path_weight=1.0,
            )
        if self.experience is not None:
            real = self.experience.real_cost(decision.key)
            if real is not None:
                # Normalized realized cost: the best realization so far adds
                # nothing, the worst adds experience_cost_weight.  This gives
                # the annealer a gradient the flat proxy cannot provide.
                self.experience_hits += 1
                bounds = self.experience.cost_range()
                if bounds is not None and bounds[1] > bounds[0]:
                    energy += self.experience_cost_weight * (
                        (real - bounds[0]) / (bounds[1] - bounds[0])
                    )
            if self.experience_affinity_weight:
                _, affinity_max = self.experience.affinity_range()
                if affinity_max > 0:
                    energy -= self.experience_affinity_weight * (
                        self.experience.affinity_reward(decision) / affinity_max
                    )
        if self.reuse_weight:
            energy -= self.reuse_weight * self._reuse_potential(decision)
        self._energy_cache[decision.key] = energy
        return energy

    def _reuse_potential(self, decision: GeneralStructuralDecision) -> float:
        """Reward macros whose support can be realized as an existing output.

        Exact essential-support match (S_r == E_o) is the strongest signal:
        the Oracle can then pick H_r = f_o and recursion merges it with that
        output's root for zero incremental LUTs.  A proper superset still
        allows the same realization (ignore the extras) but pays for the wider
        macro, so the reward decays with the number of extra inputs.
        """
        total = 0.0
        for support in decision.supports:
            current = frozenset(support)
            best = 0.0
            for essential in self._essential_sets:
                if current == essential:
                    best = max(best, 1.0)
                elif essential < current:
                    extra = len(current) - len(essential)
                    best = max(best, 0.5 / (1.0 + extra))
            total += best
        return total

    def _constructive_start(
        self, variant: int = 0, force_shared: bool = False, trim: bool = True
    ) -> GeneralStructuralDecision:
        """Full-support warm start: see feasible_starts.constructive_start."""
        return constructive_start(
            self.variables,
            self.essential_supports,
            self.k,
            self.macro_slots,
            variant=variant,
            force_shared=force_shared,
            trim=trim,
        )

    def _random_feasible(self) -> GeneralStructuralDecision | None:
        """Greedily build a random feasible structure, one output at a time.

        Existing macros may be reused (shared) when their support covers part
        of an output's remaining inputs; fresh macros are created only when
        slots remain.  Returns None when no feasible structure is found.
        """
        rng = self._rng
        for _ in range(64):
            supports: list[set[str]] = []
            direct_sets: list[set[str]] = []
            output_macros: list[set[int]] = []
            failed = False
            for essential in self.essential_supports:
                remaining = list(essential)
                rng.shuffle(remaining)
                direct: set[str] = set()
                macros: set[int] = set()
                guard = 0
                while len(remaining) + len(macros) > self.k:
                    guard += 1
                    if guard > 4 * (len(essential) + self.macro_slots):
                        failed = True
                        break
                    if not remaining:
                        # Over budget on macro fanins alone; more macros
                        # cannot reduce the fanin count.
                        failed = True
                        break
                    reusable = [
                        r
                        for r, support in enumerate(supports)
                        if r not in macros and any(name in support for name in remaining)
                    ]
                    if reusable and (
                        len(supports) >= self.macro_slots or rng.random() < 0.5
                    ):
                        r = reusable[int(rng.integers(len(reusable)))]
                        macros.add(r)
                        covered = supports[r]
                        remaining = [name for name in remaining if name not in covered]
                        continue
                    if len(supports) >= self.macro_slots:
                        failed = True
                        break
                    take = int(rng.integers(
                        2 if len(remaining) >= 2 else 1,
                        min(self.k, len(remaining)) + 1,
                    ))
                    supports.append(set(remaining[:take]))
                    macros.add(len(supports) - 1)
                    remaining = remaining[take:]
                if failed:
                    break
                direct.update(remaining)
                direct_sets.append(direct)
                output_macros.append(macros)
            if failed:
                continue
            decision = self._build(supports, direct_sets, output_macros)
            if self._valid(decision):
                return decision
        return None

    # ------------------------------------------------------------------
    # Moves.  Each returns mutated (supports, direct_sets, output_macros)
    # working copies, or None when the move is not applicable.

    def _pick_index(self, items: list, freq: dict) -> int:
        """Pick an index into ``items``; with probability ``conflict_guidance``
        the choice is proportional to the Oracle-conflict frequency of items."""
        if self.conflict_guidance and freq and self._rng.random() < self.conflict_guidance:
            weights = np.asarray(
                [float(freq.get(item, 0.0)) for item in items], dtype=np.float64
            )
            total = float(weights.sum())
            if total > 0:
                return int(self._rng.choice(len(items), p=weights / total))
        return int(self._rng.integers(len(items)))

    def _move_support_swap(self, supports, direct_sets, output_macros):
        if not supports:
            return None
        r = int(self._rng.integers(len(supports)))
        pool = [name for name in self.variables if name not in supports[r]]
        if not supports[r] or not pool:
            return None
        i = sorted(supports[r])[int(self._rng.integers(len(supports[r])))]
        # The added variable is conflict-guided: variables that repeatedly
        # appear in UNSAT witnesses need better observation.
        j = pool[self._pick_index(pool, self._conflict_var_freq)]
        supports[r].discard(i)
        supports[r].add(j)
        return supports, direct_sets, output_macros

    def _move_support_toggle(self, supports, direct_sets, output_macros):
        if not supports:
            return None
        r = int(self._rng.integers(len(supports)))
        if self.conflict_guidance and self._conflict_var_freq and self._rng.random() < self.conflict_guidance:
            i = self.variables[self._pick_index(list(self.variables), self._conflict_var_freq)]
        else:
            i = self.variables[int(self._rng.integers(len(self.variables)))]
        if i in supports[r]:
            supports[r].discard(i)
        else:
            supports[r].add(i)
        return supports, direct_sets, output_macros

    def _move_direct_to_macro(self, supports, direct_sets, output_macros):
        outputs = [o for o, direct in enumerate(direct_sets) if direct]
        if not outputs:
            return None
        o = outputs[self._pick_index(outputs, self._conflict_output_freq)]
        i = sorted(direct_sets[o])[int(self._rng.integers(len(direct_sets[o])))]
        options = ["existing"] if output_macros[o] else []
        if len(supports) < self.macro_slots:
            options.append("new")
        if not options:
            return None
        choice = options[int(self._rng.integers(len(options)))]
        direct_sets[o].discard(i)
        if choice == "new":
            supports.append({i})
            output_macros[o].add(len(supports) - 1)
        else:
            r = sorted(output_macros[o])[int(self._rng.integers(len(output_macros[o])))]
            supports[r].add(i)
        return supports, direct_sets, output_macros

    def _move_macro_to_direct(self, supports, direct_sets, output_macros):
        candidates = [
            (o, r)
            for o, macros in enumerate(output_macros)
            for r in macros
            if supports[r] & set(self.essential_supports[o])
        ]
        if not candidates:
            return None
        o, r = candidates[self._pick_index(
            candidates,
            {c: self._conflict_output_freq.get(c[0], 0.0) for c in candidates},
        )]
        shared = sorted(supports[r] & set(self.essential_supports[o]))
        i = shared[int(self._rng.integers(len(shared)))]
        supports[r].discard(i)
        direct_sets[o].add(i)
        return supports, direct_sets, output_macros

    def _move_sharing_toggle(self, supports, direct_sets, output_macros):
        if not supports:
            return None
        r = int(self._rng.integers(len(supports)))
        o = list(range(len(self.essential_supports)))
        o = o[self._pick_index(o, self._conflict_output_freq)]
        if r in output_macros[o]:
            output_macros[o].discard(r)
        else:
            output_macros[o].add(r)
        return supports, direct_sets, output_macros

    _MOVES = (
        "_move_support_swap",
        "_move_support_toggle",
        "_move_direct_to_macro",
        "_move_macro_to_direct",
        "_move_sharing_toggle",
    )

    # ------------------------------------------------------------------
    # SA epoch.

    def _propose_move(self, decision: GeneralStructuralDecision):
        supports, direct_sets, output_macros = self._unpack(decision)
        move = getattr(self, self._MOVES[int(self._rng.integers(len(self._MOVES)))])
        result = move(supports, direct_sets, output_macros)
        if result is None:
            return None
        return self._build(*result)

    def _run_epoch(self, start: GeneralStructuralDecision) -> GeneralStructuralDecision | None:
        current = start
        current_energy = self._scored_energy(current)
        best: GeneralStructuralDecision | None = (
            None if current.key in self._blocked else current
        )
        best_energy = current_energy if best is not None else math.inf
        start_edges = _edge_set(start)
        distances: list[int] = []
        for step in range(self.steps_per_epoch):
            temperature = self.temp_start * (self.temp_end / self.temp_start) ** (
                step / max(1, self.steps_per_epoch - 1)
            )
            candidate = self._propose_move(current)
            self.sa_proposals += 1
            if candidate is None:
                continue
            if not self._valid(candidate):
                self.structural_rejected_reads += 1
                continue
            self.sa_valid_proposals += 1
            if candidate.key not in self._seen:
                self._seen.add(candidate.key)
                self.novel_structures += 1
            if not self._passes_cuts(candidate):
                continue
            energy = self._scored_energy(candidate)
            delta = energy - current_energy
            if delta <= 0 or self._rng.random() < math.exp(-delta / temperature):
                current = candidate
                current_energy = energy
                self.sa_accepted_moves += 1
                distances.append(len(_edge_set(candidate) ^ start_edges))
            if energy < best_energy and candidate.key not in self._blocked:
                best = candidate
                best_energy = energy
        self.sa_epochs_run += 1
        entry: dict[str, float] = {
            "epoch": float(self._epoch_count),
            "start_energy": self._scored_energy(start),
            "best_energy": best_energy if best is not None else math.inf,
        }
        if distances:
            entry.update(
                hamming_min=float(min(distances)),
                hamming_mean=float(sum(distances) / len(distances)),
                hamming_max=float(max(distances)),
            )
        else:
            entry.update(hamming_min=0.0, hamming_mean=0.0, hamming_max=0.0)
        self.hamming_log.append(entry)
        self._epoch_count += 1
        return best

    def _perturb(self, decision: GeneralStructuralDecision) -> GeneralStructuralDecision | None:
        """1-3 random legal moves from ``decision``, keeping validity and cuts.

        Used for stagnation restarts: resume annealing near the best structure
        ever seen instead of restarting from scratch.
        """
        for _ in range(32):
            current = decision
            steps = int(self._rng.integers(1, 4))
            ok = True
            for _ in range(steps):
                candidate = self._propose_move(current)
                if candidate is None or not self._valid(candidate):
                    ok = False
                    break
                current = candidate
            if ok and current.key != decision.key and self._passes_cuts(current):
                return current
        return None

    def _note_returned(self, decision: GeneralStructuralDecision) -> None:
        """Track the best-energy structure ever returned for restarts."""
        energy = self._scored_energy(decision)
        if energy < self._global_best_energy - 1e-12:
            self._global_best = decision
            self._global_best_energy = energy
            self._epochs_since_improvement = 0
            self.improved_structures += 1
        else:
            self._epochs_since_improvement += 1

    # ------------------------------------------------------------------
    # Master interface used by FullRecursiveICGGOMFD.

    def propose(self) -> GeneralStructuralDecision | None:
        started = time.perf_counter()
        try:
            # External warm starts (e.g. recovered from a reference BLIF)
            # are served before the constructive family.
            while self._warm_index < len(self.warm_starts):
                warm = self.warm_starts[self._warm_index]
                self._warm_index += 1
                if not self._valid(warm) or not self._passes_cuts(warm):
                    continue
                self._epoch_best = warm
                self._seen.add(warm.key)
                self.novel_structures += 1
                self.selected_by_psa += 1
                self.last_proposal_novel = True
                self._note_returned(warm)
                return warm
            if not self._initial_returned:
                # Return the information-preserving constructive start first,
                # mirroring the direct master's valid-start-first protocol:
                # the Oracle sees a feasible structure before any annealing.
                self._initial_returned = True
                start = self._constructive_start(variant=0)
                if self._passes_cuts(start):
                    self._epoch_best = start
                    self._seen.add(start.key)
                    self.novel_structures += 1
                    self.selected_by_psa += 1
                    self.last_proposal_novel = True
                    self._note_returned(start)
                    return start
            stagnated = (
                self.stagnation_limit > 0
                and self._epochs_since_improvement >= self.stagnation_limit
                and self._global_best is not None
            )
            if stagnated:
                # Restart near the best structure ever returned instead of
                # continuing a chain that no longer improves.
                start = self._perturb(self._global_best)
                self.stagnation_restarts += 1
                self._epochs_since_improvement = 0
                if start is None:
                    start = self._constructive_start(variant=self._start_variant)
                    self._start_variant += 1
            elif self._epoch_best is not None and self._passes_cuts(self._epoch_best):
                start = self._epoch_best
            else:
                # Rotate information-preserving constructive starts before
                # falling back to random feasible structures.
                start = self._constructive_start(variant=self._start_variant)
                self._start_variant += 1
            if start.key in self._blocked or not self._passes_cuts(start):
                fallback = self._random_feasible()
                start = fallback if fallback is not None else start
            if not self._passes_cuts(start):
                self.last_proposal_novel = False
                return None
            best = self._run_epoch(start)
            self._epoch_best = best
            if best is None or best.key in self._blocked:
                return None
            self.selected_by_psa += 1
            self.last_proposal_novel = True
            self._note_returned(best)
            return best
        finally:
            self.wall_seconds += time.perf_counter() - started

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
        # Conflict-frequency bookkeeping for guided move selection: variables
        # and outputs that appear in Oracle conflict witnesses are the ones
        # whose observation the current structures fail to provide.
        if target_index >= 0:
            self._conflict_output_freq[target_index] = (
                self._conflict_output_freq.get(target_index, 0.0) + 1.0
            )
        for name in differing_tuple:
            self._conflict_var_freq[name] = self._conflict_var_freq.get(name, 0.0) + 1.0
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

    def add_repair_signature(
        self,
        output: int,
        direct: Iterable[str],
        supports: Sequence[Iterable[str]],
    ) -> bool:
        if not self.repair_cuts_enabled or output < 0:
            return False
        signature = (
            output,
            frozenset(direct),
            tuple(sorted(frozenset(support) for support in supports)),
        )
        return insert_repair_signature(self._repair_signatures, signature)

    def add_enumeration_cut(self, decision: GeneralStructuralDecision) -> None:
        self._blocked.add(decision.key)

    @property
    def sa_unique_structures(self) -> int:
        return len(self._seen)

    @property
    def monotone_pruned(self) -> int:
        return len(self._monotone_pruned)

    @property
    def repair_pruned(self) -> int:
        return len(self._repair_pruned)

