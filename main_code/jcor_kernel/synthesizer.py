"""Restricted-candidate Recursive ICG-GOMFD-inspired synthesis engine."""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

from .boolean import BooleanFunction, TruthTable, assignment_bit
from .master import (
    ExactStructuralMaster,
    StructuralDecision,
    principal_variable_count,
    structural_decision_symmetry_key,
    support_lower_bound,
)
from .network import (
    Candidate,
    LUTNode,
    Signal,
    make_lut,
    merge_nodes,
    network_metrics,
    reachable_nodes,
    verify_network,
)
from .oracle import code_characterization, find_direct_sets, solve_single_macro
from .symmetry import canonical_subsets, structural_symmetry_groups
from .tracing import DecompositionTrace
from .profiling import StageTimer, stage


@dataclass(frozen=True)
class SynthesisConfig:
    k: int = 6
    max_depth: int = 4
    macro_slots_by_depth: tuple[tuple[int, int], ...] = ((1, 4), (2, 3), (3, 2))
    macro_slots_default: int = 2
    structure_beam: int = 512        # Bs: checked one-macro structures/function
    shared_structure_beam: int = 50000
    shannon_beam: int = 128         # feasible cofactor structures/function
    encoding_beam: int = 4           # Be: encodings/structure
    candidate_beam: int = 1024       # Bn: retained candidates/function
    selection_beam: int = 512
    search_mode: str = "exact-beam"
    restricted_fallback: bool = False
    restricted_dc_optimization: bool = True
    # Backward-compatible constructor alias. New code should use search_mode.
    master_backend: str | None = None
    psa_mode: str = "sync"
    psa_ticks: int = 200
    psa_repeats: int = 4
    psa_batch_size: int = 64
    psa_seed: int = 0
    psa_c: float = 3.0
    psa_tau_ns: float = 10.0
    psa_bits: int = 10
    psa_schedule_power: float = 1.0
    psa_i0_min: float | None = None
    psa_i0_max: float | None = None
    psa_i0_min_factor: float | None = None
    psa_i0_max_factor: float | None = None
    psa_hard_penalty_scale: float = 10.0
    psa_proxy_scale: float = 1.0
    monotone_cuts: bool = True
    repair_cuts: bool = True
    cut_aware_warm_start: bool = True
    diverse_warm_starts: bool = True
    local_symmetry_d_chains: bool = True
    coverage_guidance: bool = True
    coverage_direct_weight: float = 0.005
    coverage_macro_path_weight: float = 0.005
    coverage_candidate_weight: float = 0.25
    experience_guidance: bool = True
    experience_affinity_weight: float = 0.05
    experience_cost_weight: float = 0.25
    experience_warm_start: bool = True
    experience_elite_size: int = 32
    sa_epochs: int = 32
    sa_steps_per_epoch: int = 200
    sa_temp_start: float = 1.0
    sa_temp_end: float = 0.05
    sa_coverage_weight: float = 0.02
    sa_conflict_guidance: float = 0.0
    sa_stagnation_limit: int = 8
    sa_reuse_weight: float = 0.0
    pool_warm_start: bool = True
    warm_start_blif: str | None = None
    reuse_pinning: bool = False
    reuse_constructive: bool = False
    constraint_log_interval: int = 1000
    trace_mode: str = "final"

    def __post_init__(self) -> None:
        for name in (
            "k",
            "max_depth",
            "shannon_beam",
            "encoding_beam",
            "candidate_beam",
            "selection_beam",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("structure_beam", "shared_structure_beam"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.k < 3:
            raise ValueError("this bounded prototype currently requires K >= 3")
        levels = [level for level, _ in self.macro_slots_by_depth]
        if any(level <= 0 or slots <= 0 for level, slots in self.macro_slots_by_depth):
            raise ValueError("macro slot depth keys and values must be positive")
        if len(levels) != len(set(levels)):
            raise ValueError("macro slot depth keys must be unique")
        if self.macro_slots_default <= 0:
            raise ValueError("macro_slots_default must be positive")
        # Legacy alias: the pool-level pSA modes were removed because pool
        # selection is a ranking problem (no interaction terms); the exact
        # enumeration order is the same ranking made deterministic.
        legacy_modes = {"psa": "exact-beam", "exact": "exact-beam"}
        if self.master_backend is not None:
            if self.master_backend not in legacy_modes:
                raise ValueError("master_backend must be 'psa' or 'exact'")
            legacy_mode = legacy_modes[self.master_backend]
            if self.search_mode != "exact-beam" and self.search_mode != legacy_mode:
                raise ValueError("search_mode conflicts with legacy master_backend")
            object.__setattr__(self, "search_mode", legacy_mode)
        if self.search_mode not in {"exact-beam", "direct-psa", "structural-sa"}:
            raise ValueError(
                "search_mode must be 'exact-beam', 'direct-psa', or 'structural-sa'"
            )
        if self.psa_mode not in {"sync", "async"}:
            raise ValueError("psa_mode must be 'sync' or 'async'")
        if self.psa_ticks <= 0 or self.psa_repeats <= 0 or self.psa_batch_size <= 0:
            raise ValueError("pSA ticks, repeats, and batch size must be positive")
        if self.psa_c < 1.0 or self.psa_tau_ns <= 0 or self.psa_schedule_power <= 0:
            raise ValueError("invalid pSA timing/schedule parameter")
        if self.psa_bits < 0 or self.psa_bits > 52:
            raise ValueError("psa_bits must be in 0..52")
        if self.psa_hard_penalty_scale <= 0 or self.psa_proxy_scale < 0:
            raise ValueError("invalid pSA QUBO penalty/proxy scale")
        for name in ("restricted_fallback", "restricted_dc_optimization", "monotone_cuts", "repair_cuts"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        for name in ("cut_aware_warm_start", "diverse_warm_starts"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if not isinstance(self.coverage_guidance, bool):
            raise ValueError("coverage_guidance must be boolean")
        for name in ("experience_guidance", "experience_warm_start"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        for name in ("experience_affinity_weight", "experience_cost_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            not isinstance(self.experience_elite_size, int)
            or isinstance(self.experience_elite_size, bool)
            or self.experience_elite_size <= 0
        ):
            raise ValueError("experience_elite_size must be a positive integer")
        for name in (
            "coverage_direct_weight",
            "coverage_macro_path_weight",
            "coverage_candidate_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.constraint_log_interval < 0:
            raise ValueError("constraint_log_interval cannot be negative")
        if self.sa_epochs <= 0 or self.sa_steps_per_epoch <= 0:
            raise ValueError("sa_epochs and sa_steps_per_epoch must be positive")
        if self.sa_temp_start <= 0 or self.sa_temp_end <= 0:
            raise ValueError("SA temperatures must be positive")
        if not math.isfinite(self.sa_coverage_weight) or self.sa_coverage_weight < 0:
            raise ValueError("sa_coverage_weight must be finite and nonnegative")
        if not math.isfinite(self.sa_reuse_weight) or self.sa_reuse_weight < 0:
            raise ValueError("sa_reuse_weight must be finite and nonnegative")
        if self.trace_mode not in {"final", "beam", "all", "none"}:
            raise ValueError("trace_mode must be final, beam, all, or none")

    def macro_slots_for_depth(self, depth: int) -> int:
        """Return the Rmax configured for a one-based recursion depth."""
        if depth <= 0:
            raise ValueError("recursion depth must be positive")
        return dict(self.macro_slots_by_depth).get(depth, self.macro_slots_default)

    def depth_from_remaining(self, remaining_depth: int) -> int:
        return self.max_depth - remaining_depth + 1


@dataclass
class SynthesisStats:
    constraint_log_interval: int = field(default=1000, repr=False)
    search_by_depth: dict[int, dict[str, int]] = field(default_factory=dict)
    recursive_calls: int = 0
    memo_hits: int = 0
    structural_candidates: int = 0
    symmetry_raw_structural_candidates: int = 0
    symmetry_pruned_structural_candidates: int = 0
    symmetry_candidates_avoided_during_generation: int = 0
    symmetry_support_subsets_avoided: int = 0
    structural_iterations: int = 0
    oracle_calls: int = 0
    oracle_cache_hits: int = 0
    reuse_pin_attempts: int = 0
    reuse_pin_successes: int = 0
    joint_oracle_profile: list[dict[str, object]] = field(default_factory=list)
    oracle_feasible: int = 0
    oracle_infeasible: int = 0
    explicit_no_good_cuts: int = 0
    no_good_cuts_by_depth: dict[int, int] = field(default_factory=dict)
    monotone_cuts_added: int = 0
    monotone_cuts_by_depth: dict[int, int] = field(default_factory=dict)
    monotone_pruned_structures: int = 0
    monotone_pruned_by_depth: dict[int, int] = field(default_factory=dict)
    repair_cuts_added: int = 0
    repair_cuts_by_depth: dict[int, int] = field(default_factory=dict)
    repair_pruned_structures: int = 0
    repair_pruned_by_depth: dict[int, int] = field(default_factory=dict)
    monotone_rejected_psa_reads: int = 0
    coverage_profiles_built: int = 0
    coverage_candidate_scores: int = 0
    coverage_qubo_terms: int = 0
    experience_realizations: int = 0
    experience_hits: int = 0
    rejected_structures: int = 0
    direct_set_subsets_checked: int = 0
    functional_encodings: int = 0
    shared_library_checks: int = 0
    shared_library_feasible: int = 0
    shannon_structures: int = 0
    candidates_constructed: int = 0
    candidates_retained: int = 0
    max_one_macro_principal_variable_estimate: int = 0
    qubo_solves: int = 0
    max_qubo_variables: int = 0
    psa_candidates_selected: int = 0
    psa_cardinality_repairs: int = 0
    psa_hard_constraint_rejections: int = 0
    psa_structural_rejections: int = 0
    psa_enumeration_rejections: int = 0
    psa_initial_state_returns: int = 0
    psa_novel_structures: int = 0
    psa_improved_structures: int = 0
    psa_anneal_energy_gain: float = 0.0
    psa_stagnation_restarts: int = 0
    psa_novel_realized_structures: int = 0
    psa_aux_projection_recoveries: int = 0
    psa_aux_projection_failures: int = 0
    warm_start_cut_violations_avoided: int = 0
    warm_start_repairs: int = 0
    psa_wall_seconds: float = 0.0
    psa_simulated_time_ns: float = 0.0
    sa_proposals: int = 0
    sa_valid_proposals: int = 0
    sa_accepted_moves: int = 0
    sa_unique_structures: int = 0
    sa_epochs_run: int = 0
    sa_hamming_log: list[dict[str, float]] = field(default_factory=list)
    repair_learning_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    time_breakdown: dict[str, dict[str, float | int]] = field(default_factory=dict)

    def record_no_good_cut(
        self, depth: int, reason: str, *, engine: str = "restricted"
    ) -> None:
        """Count one cut and periodically report cumulative progress."""
        self.explicit_no_good_cuts += 1
        depth_count = self.no_good_cuts_by_depth.get(depth, 0) + 1
        self.no_good_cuts_by_depth[depth] = depth_count
        if (
            self.constraint_log_interval > 0
            and self.explicit_no_good_cuts % self.constraint_log_interval == 0
        ):
            print(
                f"[ICG constraints] total={self.explicit_no_good_cuts} "
                f"by_depth={dict(sorted(self.no_good_cuts_by_depth.items()))} "
                f"monotone={self.monotone_cuts_added} "
                f"latest_engine={engine} latest_reason={reason}",
                flush=True,
            )

    def record_monotone_cut(self, depth: int) -> None:
        self.monotone_cuts_added += 1
        self.monotone_cuts_by_depth[depth] = self.monotone_cuts_by_depth.get(depth, 0) + 1

    def record_monotone_pruned(self, depth: int, count: int) -> None:
        if count <= 0:
            return
        self.monotone_pruned_structures += count
        self.monotone_pruned_by_depth[depth] = (
            self.monotone_pruned_by_depth.get(depth, 0) + count
        )

    def record_repair_cut(self, depth: int) -> None:
        self.repair_cuts_added += 1
        self.repair_cuts_by_depth[depth] = self.repair_cuts_by_depth.get(depth, 0) + 1

    def record_repair_pruned(self, depth: int, count: int) -> None:
        if count <= 0:
            return
        self.repair_pruned_structures += count
        self.repair_pruned_by_depth[depth] = (
            self.repair_pruned_by_depth.get(depth, 0) + count
        )


@dataclass(frozen=True)
class SynthesisResult:
    table: TruthTable
    roots: tuple[Signal, ...]
    nodes: Mapping[str, LUTNode]
    output_candidates: tuple[Candidate, ...]
    metrics: Mapping[str, object]
    verification: Mapping[str, object]
    stats: Mapping[str, object]
    config: SynthesisConfig
    decomposition_trace: Mapping[str, object] = field(default_factory=dict)


def _subsets(items: Sequence[str], minimum: int, maximum: int):
    maximum = min(maximum, len(items))
    for size in range(minimum, maximum + 1):
        yield from itertools.combinations(items, size)


def _candidate_sort_key(candidate: Candidate):
    method_priority = {"shared-library": 0, "single-macro-icg": 1, "shannon": 2}
    return (
        candidate.lut_count,
        candidate.depth,
        candidate.edge_count,
        method_priority.get(candidate.method, 3),
        candidate.candidate_id,
    )


class RecursiveICGGOMFD:
    """Truth-table prototype following the control flow of paper Listings 1/2.

    Structural solving uses deterministic enumeration of implemented candidate
    families; rejected one-macro decisions are certified by the exact code/pair
    oracle.  This is not the paper's general joint multi-output QUBO space.  The
    result is globally exact as a Boolean network and best-found within these
    restricted families and finite beams.  Reaching the independent lower bound
    additionally certifies LUT count under the stated cost model.
    """

    def __init__(self, config: SynthesisConfig | None = None) -> None:
        self.config = config or SynthesisConfig()
        self.stats = SynthesisStats(self.config.constraint_log_interval)
        self._timer = StageTimer()
        self._memo: dict[tuple[str, int], tuple[Candidate, ...]] = {}
        self._dc_luts: dict[tuple[Signal, ...], dict[str, LUTNode]] = {}
        self._library: tuple[BooleanFunction, ...] = ()
        self._active: set[tuple[str, int]] = set()
        self._trace = DecompositionTrace(self.config.k, "none")

    def synthesize(self, table: TruthTable) -> SynthesisResult:
        # Instances are intentionally reusable; memo entries depend on the root
        # multi-output function library and must never leak across calls.
        self.stats = SynthesisStats(self.config.constraint_log_interval)
        self._timer = StageTimer()
        self._memo.clear()
        self._dc_luts.clear()
        self._active.clear()
        self._library = ()
        self._trace = DecompositionTrace(self.config.k, self.config.trace_mode)
        started = time.perf_counter()
        functions = tuple(table.function(index) for index in range(len(table.outputs)))
        unique_by_id = {function.canonical_id: function for function in functions}
        self._library = tuple(
            sorted(unique_by_id.values(), key=lambda f: (f.support_size, f.canonical_id))
        )

        candidates_by_id: dict[str, tuple[Candidate, ...]] = {}
        # Leaf outputs first.  Their direct roots then receive zero incremental
        # cost when a larger output reuses them as a macro (global LUT pooling).
        for function in self._library:
            candidates = self._synthesize_function(function, self.config.max_depth)
            if not candidates:
                raise RuntimeError(
                    f"no bounded decomposition found for function {function.short_id} "
                    f"(support={function.support_size}, depth={self.config.max_depth})"
                )
            candidates_by_id[function.canonical_id] = candidates

        chosen = self._global_select(candidates_by_id)
        output_candidates = tuple(chosen[function.canonical_id] for function in functions)
        nodes = merge_nodes(output_candidates)
        roots = tuple(candidate.root for candidate in output_candidates)
        lut_count, depth, edges, shared = network_metrics(nodes, roots)
        verification = self._timer.call('verification', verify_network, table, nodes, roots, self.config.k)

        nontrivial = [
            function
            for function in unique_by_id.values()
            if function.support_size > 1 or function.values not in {(0,), (1,), (0, 1)}
        ]
        root_lower_bound = len(nontrivial)
        per_function_lower_bound = max(
            (
                support_lower_bound(function.support_size, self.config.k)
                for function in nontrivial
            ),
            default=0,
        )
        # Distinct nontrivial outputs require distinct root LUTs.  A root for one
        # output may legally serve as an internal macro for another output, so
        # Eq. (65)'s extra nodes must not simply be added to that root count.
        lower_bound = max(root_lower_bound, per_function_lower_bound)
        constants = sum(function.support_size == 0 for function in functions)
        wires = sum(function.support_size == 1 and function.values == (0, 1) for function in functions)
        self.stats.elapsed_seconds = time.perf_counter() - started
        self.stats.time_breakdown = dict(self._timer.rows)
        self.stats.time_breakdown['setup_and_finalize'] = dict(calls=1, inclusive_seconds=0.0,
            exclusive_seconds=max(0.0, self.stats.elapsed_seconds - sum(r['exclusive_seconds'] for r in self._timer.rows.values())))
        metrics: dict[str, object] = {
            "selected_engine": "restricted",
            "search_mode": "exact-beam",
            "physical_luts": lut_count,
            "depth": depth,
            "lut_input_edges": edges,
            "shared_luts": shared,
            "constant_outputs_free": constants,
            "wire_outputs_free": wires,
            "unique_target_functions": len(unique_by_id),
            "independent_lut_lower_bound": lower_bound,
            "lower_bound_reached": lut_count == lower_bound,
            "optimality_scope": (
                "proven for single-output-per-LUT architecture with free constants/positive "
                "wires and no free inversion"
                if lut_count == lower_bound
                else "best-found within configured finite structure/encoding/candidate beams"
            ),
        }
        return SynthesisResult(
            table,
            roots,
            nodes,
            output_candidates,
            metrics,
            verification,
            asdict(self.stats),
            self.config,
            self._trace.document(
                tuple(candidate.candidate_id for candidate in output_candidates)
            ),
        )

    @stage('recursive_management')
    def _synthesize_function(
        self, function: BooleanFunction, remaining_depth: int
    ) -> tuple[Candidate, ...]:
        function = function.normalized()
        key = (function.canonical_id, remaining_depth)
        if key in self._memo:
            self.stats.memo_hits += 1
            return self._memo[key]
        if key in self._active:
            return ()
        self.stats.recursive_calls += 1
        self._active.add(key)
        try:
            if function.support_size <= self.config.k:
                result = (self._direct_candidate(function),)
            elif remaining_depth <= 1:
                result = ()
            else:
                candidates: list[Candidate] = []
                candidates.extend(self._shared_library_candidates(function, remaining_depth))
                candidates.extend(self._single_macro_candidates(function, remaining_depth))
                candidates.extend(self._shannon_candidates(function, remaining_depth))
                result = self._retain(candidates)
                self._trace.retain_candidates(
                    tuple(candidate.candidate_id for candidate in candidates),
                    tuple(candidate.candidate_id for candidate in result),
                )
            if self.config.restricted_dc_optimization:
                for candidate in result:
                    for node in candidate.nodes.values():
                        self._dc_luts.setdefault(node.fanins, {})[node.node_id] = node
            self._memo[key] = result
            self.stats.candidates_retained += len(result)
            return result
        finally:
            self._active.remove(key)

    @stage('direct_lut')
    def _direct_candidate(self, function: BooleanFunction) -> Candidate:
        fanins = tuple(Signal.primary(name) for name in function.variables)
        root, node = make_lut(fanins, function.values, k=self.config.k)
        nodes = {} if node is None else {node.node_id: node}
        _, depth, edges, _ = network_metrics(nodes, (root,))
        self.stats.candidates_constructed += 1
        return Candidate(function, root, nodes, depth, edges, "direct")

    @stage('trace')
    def _record_legal_decomposition(
        self,
        *,
        target: BooleanFunction,
        macros: Sequence[BooleanFunction],
        direct: Sequence[str],
        remaining_depth: int,
        method: str,
        candidate: Candidate,
        parents: Sequence[Candidate],
        details: Mapping[str, object],
    ) -> None:
        self._trace.record(
            engine="restricted",
            depth=self.config.depth_from_remaining(remaining_depth),
            method=method,
            targets=(target,),
            macros=macros,
            direct_sets=(direct,),
            output_macros=(tuple(range(len(macros))),),
            candidate_luts=candidate.lut_count,
            candidate_depth=candidate.depth,
            candidate_edges=candidate.edge_count,
            candidate_id=candidate.candidate_id,
            parent_candidate_ids=tuple(parent.candidate_id for parent in parents),
            details=details,
        )

    @stage('composition_assembly')
    def _composition_candidate(
        self,
        target: BooleanFunction,
        direct: Sequence[str],
        macros: Sequence[tuple[BooleanFunction, Candidate]],
        *,
        method: str,
        decomposition: Mapping[str, object],
    ) -> Candidate | None:
        # Associate each actual signal with the exact global function it carries.
        signal_functions: dict[Signal, BooleanFunction] = {
            Signal.primary(name): BooleanFunction.input(name) for name in direct
        }
        for macro, candidate in macros:
            if candidate.root.kind == "const":
                continue
            old = signal_functions.get(candidate.root)
            if old is not None and old.canonical_id != macro.canonical_id:
                raise ValueError("one signal was assigned two different macro functions")
            signal_functions[candidate.root] = macro
        fanins = tuple(sorted(signal_functions))
        if len(fanins) > self.config.k:
            return None
        samples: list[tuple[tuple[int, ...], int]] = []
        for target_index, desired in enumerate(target.values):
            assignment = {
                name: assignment_bit(target_index, len(target.variables), position)
                for position, name in enumerate(target.variables)
            }
            bits = tuple(signal_functions[signal].value_for(assignment) for signal in fanins)
            samples.append((bits, desired))

        # Reachable codes constrain the table; all other addresses are DCs.
        # Compare every minimum-cardinality support using the actual retained
        # child DAG cost, rather than accepting the first consistent support.
        child_nodes = merge_nodes(candidate for _, candidate in macros)
        choices: list[tuple[tuple[int, ...], dict[int, int]]] = []
        for size in range(len(fanins) + 1):
            for positions in itertools.combinations(range(len(fanins)), size):
                trial: dict[int, int] = {}
                for bits, desired in samples:
                    code = 0
                    for position in positions:
                        code = (code << 1) | bits[position]
                    old = trial.get(code)
                    if old is not None and old != desired:
                        break
                    trial[code] = desired
                else:
                    choices.append((positions, trial))
                    if not self.config.restricted_dc_optimization:
                        break
            if choices:
                break
        if not choices:
            return None
        best: Candidate | None = None
        best_score: tuple[object, ...] | None = None
        for positions, code_values in choices:
            selected = tuple(fanins[p] for p in positions)
            zero_fill = tuple(code_values.get(i, 0) for i in range(1 << len(selected)))
            completions = {zero_fill}
            known = dict(self._dc_luts.get(selected, {}))
            known.update({key: node for key, node in child_nodes.items()
                          if node.fanins == selected})
            if self.config.restricted_dc_optimization:
                # Match constructed LUTs exactly instead of enumerating 2^DC
                # assignments. Reachable truth-table entries never change.
                for node in known.values():
                    if all(node.values[i] == value for i, value in code_values.items()):
                        completions.add(node.values)
            for values in sorted(completions):
                root, node = make_lut(selected, values, k=self.config.k)
                nodes = dict(child_nodes)
                if node is not None:
                    nodes[node.node_id] = node
                nodes = reachable_nodes(nodes, (root,))
                count, depth, edges, _ = network_metrics(nodes, (root,))
                score = (count, depth, edges,
                         int(node is not None and node.node_id not in known),
                         root, values)
                if best_score is None or score < best_score:
                    best_score = score
                    details = dict(decomposition)
                    details.update({
                        "composition_dc_addresses": (1 << len(selected)) - len(code_values),
                        "composition_support_choices": len(choices),
                        "composition_reused_table": node is not None and node.node_id in known,
                    })
                    best = Candidate(target, root, nodes, depth, edges, method, details)
        self.stats.candidates_constructed += 1
        return best

    @stage('shared_library_search')
    def _shared_library_candidates(
        self, target: BooleanFunction, remaining_depth: int
    ) -> list[Candidate]:
        reusable = tuple(
            function
            for function in self._library
            if 1 < function.support_size < target.support_size
            and set(function.variables).issubset(target.variables)
            and function.canonical_id != target.canonical_id
        )
        results: list[Candidate] = []
        checks = 0
        slot_limit = self.config.macro_slots_for_depth(
            self.config.depth_from_remaining(remaining_depth)
        )
        for macro_count in range(1, min(slot_limit, len(reusable)) + 1):
            max_direct = self.config.k - macro_count
            for macros in itertools.combinations(reusable, macro_count):
                if checks >= self.config.shared_structure_beam:
                    return results
                direct_sets, tested, _ = self._timer.call('shared_direct_set_search', find_direct_sets,
                    target,
                    macros,
                    max_direct=max_direct,
                    max_solutions=2,
                    max_checks=self.config.shared_structure_beam - checks,
                )
                checks += tested
                self.stats.shared_library_checks += tested
                self.stats.direct_set_subsets_checked += tested
                self.stats.oracle_calls += 1
                self.stats.rejected_structures += tested - len(direct_sets)
                if direct_sets:
                    self.stats.oracle_feasible += 1
                else:
                    self.stats.oracle_infeasible += 1
                for direct in direct_sets:
                    # Independently apply Eq. (40) to every structure returned by
                    # the hitting-set accelerator before accepting it.
                    oracle = self._timer.call('shared_code_oracle', code_characterization, target, direct, macros)
                    if not oracle.feasible:
                        raise AssertionError("direct-set accelerator violated Eq. (40)")
                    self.stats.shared_library_feasible += 1
                    macro_options = [
                        self._synthesize_function(macro, remaining_depth - 1)
                        for macro in macros
                    ]
                    if any(not options for options in macro_options):
                        continue
                    for selected in self._bounded_product(macro_options):
                        candidate = self._composition_candidate(
                            target,
                            direct,
                            tuple(zip(macros, selected)),
                            method="shared-library",
                            decomposition={
                                "direct": list(direct),
                                "macro_functions": [macro.short_id for macro in macros],
                                "macro_supports": [list(macro.variables) for macro in macros],
                                "oracle": "exact-code-characterization",
                            },
                        )
                        if candidate is not None:
                            self._record_legal_decomposition(
                                target=target,
                                macros=macros,
                                direct=direct,
                                remaining_depth=remaining_depth,
                                method="shared-library",
                                candidate=candidate,
                                parents=selected,
                                details={"oracle": "exact-code-characterization"},
                            )
                            results.append(candidate)
        self.stats.structural_candidates += checks
        self.stats.structural_iterations += checks
        return results

    @stage('single_macro_generation')
    def _one_macro_decisions(
        self, target: BooleanFunction
    ) -> tuple[list[StructuralDecision], int, int, int]:
        variables = target.variables
        groups = structural_symmetry_groups(target)
        decisions: dict[tuple[object, ...], StructuralDecision] = {}
        max_direct = min(self.config.k - 1, len(variables) - 1)
        raw_count = sum(
            math.comb(len(variables), size) * (1 << size)
            for size in range(1, max_direct + 1)
        )
        generated_count = 0
        for direct in canonical_subsets(
            variables, groups, minimum=1, maximum=max_direct
        ):
            remainder = tuple(name for name in variables if name not in direct)
            # S must contain X\\D for essential-input reachability.  Every subset
            # of D may additionally overlap S (paper equations 8 and 9).
            overlap_groups = tuple(
                tuple(name for name in group if name in direct)
                for group in groups
                if any(name in direct for name in group)
            )
            for overlap in canonical_subsets(direct, overlap_groups):
                support = tuple(name for name in variables if name in set(remainder) | set(overlap))
                lower_bound = support_lower_bound(len(support), self.config.k)
                proxy = lower_bound
                decision = StructuralDecision(tuple(direct), (support,), proxy_cost=proxy)
                generated_count += 1
                signature = structural_decision_symmetry_key(decision, variables, groups)
                previous = decisions.get(signature)
                if previous is None or (
                    decision.proxy_cost,
                    decision.edge_count,
                    decision.key,
                ) < (
                    previous.proxy_cost,
                    previous.edge_count,
                    previous.key,
                ):
                    decisions[signature] = decision
        retained = list(decisions.values())
        return retained, raw_count, raw_count - len(retained), raw_count - generated_count

    @stage('single_macro_search')
    def _single_macro_candidates(
        self, target: BooleanFunction, remaining_depth: int
    ) -> list[Candidate]:
        decisions, raw_count, pruned_count, avoided_count = self._one_macro_decisions(target)
        self.stats.symmetry_raw_structural_candidates += raw_count
        self.stats.symmetry_pruned_structural_candidates += pruned_count
        self.stats.symmetry_candidates_avoided_during_generation += avoided_count
        print(
            f"[symmetry beam] engine=restricted "
            f"depth={self.config.depth_from_remaining(remaining_depth)} "
            f"raw={raw_count} generation_avoided={avoided_count} "
            f"pruned_total={pruned_count} retained={len(decisions)}",
            flush=True,
        )
        self.stats.structural_candidates += len(decisions)
        self.stats.max_one_macro_principal_variable_estimate = max(
            self.stats.max_one_macro_principal_variable_estimate,
            principal_variable_count(target.support_size, 1, 1),
        )
        master = ExactStructuralMaster(
            decisions,
            monotone_cuts_enabled=self.config.monotone_cuts,
            repair_cuts_enabled=self.config.repair_cuts,
        )
        depth = self.config.depth_from_remaining(remaining_depth)
        results: list[Candidate] = []
        iterations = 0
        while iterations < self.config.structure_beam:
            decision = master.propose()
            if decision is None:
                break
            iterations += 1
            self.stats.structural_iterations += 1
            self.stats.oracle_calls += 1
            oracle = self._timer.call('single_macro_oracle', solve_single_macro,
                target,
                decision.direct,
                decision.supports[0],
                max_encodings=self.config.encoding_beam,
                preferred_macros=(self._library if self.config.restricted_dc_optimization else None),
            )
            if not oracle.feasible:
                self.stats.oracle_infeasible += 1
                conflict = oracle.conflict
                reason = conflict.reason if conflict else "exact oracle UNSAT"
                master.add_no_good(
                    decision,
                    reason,
                    alpha=conflict.alpha if conflict else None,
                    beta=conflict.beta if conflict else None,
                    differing=conflict.differing_variables if conflict else (),
                    target_index=conflict.target_index if conflict else -1,
                )
                if self.config.monotone_cuts:
                    self.stats.record_monotone_cut(depth)
                if self.config.repair_cuts:
                    # Every restricted failure is a per-output proof and
                    # contributes one repair-signature learning event.
                    self.stats.record_repair_cut(depth)
                self.stats.record_no_good_cut(depth, reason)
                self.stats.rejected_structures += 1
                continue
            self.stats.oracle_feasible += 1
            self.stats.functional_encodings += len(oracle.macro_functions)
            for macro in oracle.macro_functions:
                # A same-support macro could recursively reproduce the parent
                # forever.  The finite-depth paper algorithm would reject it at
                # the bottom; this progress guard avoids useless intermediate work.
                if macro.support_size >= target.support_size:
                    continue
                for child in self._synthesize_function(macro, remaining_depth - 1):
                    candidate = self._composition_candidate(
                        target,
                        decision.direct,
                        ((macro, child),),
                        method="single-macro-icg",
                        decomposition={
                            "direct": list(decision.direct),
                            "macro_functions": [macro.short_id],
                            "macro_supports": [list(macro.variables)],
                            "conflict_pairs": oracle.conflict_pair_count,
                            "oracle": "exact-bipartite-pair-separation",
                        },
                    )
                    if candidate is not None:
                        self._record_legal_decomposition(
                            target=target,
                            macros=(macro,),
                            direct=decision.direct,
                            remaining_depth=remaining_depth,
                            method="single-macro-icg",
                            candidate=candidate,
                            parents=(child,),
                            details={
                                "oracle": "exact-bipartite-pair-separation",
                                "conflict_pairs": oracle.conflict_pair_count,
                            },
                        )
                        results.append(candidate)
            master.add_enumeration_cut(decision)
        self.stats.record_monotone_pruned(depth, master.monotone_pruned)
        self.stats.record_repair_pruned(depth, master.repair_pruned)
        return results

    @stage('shannon_search')
    def _shannon_candidates(
        self, target: BooleanFunction, remaining_depth: int
    ) -> list[Candidate]:
        results: list[Candidate] = []
        structures = 0
        slot_limit = self.config.macro_slots_for_depth(
            self.config.depth_from_remaining(remaining_depth)
        )
        for direct in _subsets(
            target.variables, 1, min(self.config.k - 1, target.support_size - 1)
        ):
            cofactors: dict[str, BooleanFunction] = {}
            for direct_index in range(1 << len(direct)):
                fixed = {
                    name: assignment_bit(direct_index, len(direct), position)
                    for position, name in enumerate(direct)
                }
                cofactor = target.cofactor(fixed)
                if cofactor.support_size > 0:
                    cofactors[cofactor.canonical_id] = cofactor
            macros = tuple(cofactors.values())
            if (
                len(macros) > slot_limit
                or len(direct) + len(macros) > self.config.k
            ):
                continue
            if any(macro.support_size >= target.support_size for macro in macros):
                continue
            self.stats.shannon_structures += 1
            structures += 1
            options = [
                self._synthesize_function(macro, remaining_depth - 1) for macro in macros
            ]
            if any(not item for item in options):
                continue
            for selected in self._bounded_product(options):
                candidate = self._composition_candidate(
                    target,
                    direct,
                    tuple(zip(macros, selected)),
                    method="shannon",
                    decomposition={
                        "direct": list(direct),
                        "macro_functions": [macro.short_id for macro in macros],
                        "macro_supports": [list(macro.variables) for macro in macros],
                        "oracle": "exact-cofactor-construction",
                    },
                )
                if candidate is not None:
                    self._record_legal_decomposition(
                        target=target,
                        macros=macros,
                        direct=direct,
                        remaining_depth=remaining_depth,
                        method="shannon",
                        candidate=candidate,
                        parents=selected,
                        details={"oracle": "exact-cofactor-construction"},
                    )
                    results.append(candidate)
            if structures >= self.config.shannon_beam:
                break
        return results

    @stage('candidate_combinations')
    def _bounded_product(
        self, choices: Sequence[Sequence[Candidate]]
    ) -> list[tuple[Candidate, ...]]:
        states: list[tuple[Candidate, ...]] = [()]
        for options in choices:
            expanded = [state + (option,) for state in states for option in options]
            expanded.sort(
                key=lambda state: (
                    len(merge_nodes(state)),
                    max((candidate.depth for candidate in state), default=0),
                    sum(candidate.edge_count for candidate in state),
                )
            )
            states = expanded[: self.config.selection_beam]
        return states

    @stage('candidate_retention')
    def _retain(self, candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
        unique: dict[tuple[Signal, frozenset[str]], Candidate] = {}
        for candidate in candidates:
            key = candidate.root, candidate.lut_ids
            old = unique.get(key)
            if old is None or _candidate_sort_key(candidate) < _candidate_sort_key(old):
                unique[key] = candidate
        ordered = sorted(unique.values(), key=_candidate_sort_key)
        return tuple(ordered[: self.config.candidate_beam])

    @stage('global_selection')
    def _global_select(
        self, candidates_by_id: Mapping[str, Sequence[Candidate]]
    ) -> dict[str, Candidate]:
        functions = sorted(
            self._library,
            key=lambda function: (
                function.support_size > self.config.k,
                function.support_size,
                function.canonical_id,
            ),
        )
        states: list[tuple[dict[str, Candidate], dict[str, LUTNode]]] = [({}, {})]
        for function in functions:
            options = candidates_by_id[function.canonical_id]
            expanded: list[tuple[dict[str, Candidate], dict[str, LUTNode]]] = []
            for selected, nodes in states:
                for candidate in options:
                    merged = dict(nodes)
                    merged.update(candidate.nodes)
                    choices = dict(selected)
                    choices[function.canonical_id] = candidate
                    expanded.append((choices, merged))
            expanded.sort(
                key=lambda state: (
                    len(state[1]),
                    max((candidate.depth for candidate in state[0].values()), default=0),
                    sum(len(node.fanins) for node in state[1].values()),
                    tuple(candidate.candidate_id for candidate in state[0].values()),
                )
            )
            # Node sets with the same identity have the same future sharing value.
            deduplicated: dict[frozenset[str], tuple[dict[str, Candidate], dict[str, LUTNode]]] = {}
            for state in expanded:
                deduplicated.setdefault(frozenset(state[1]), state)
            states = list(deduplicated.values())[: self.config.selection_beam]
        if not states:
            raise RuntimeError("global candidate selection produced no solution")
        return states[0][0]
