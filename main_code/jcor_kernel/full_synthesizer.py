"""Generalized multi-output Recursive ICG-GOMFD truth-table implementation.

The engine supports deterministic beam enumeration, beam-generated candidate
selection with pSA, and direct pSA over reduced x/y/a/d variables.  All
three modes share the same exact joint conflict-pair functional oracle and
recursive LUT-network construction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import itertools
from pathlib import Path
import time
from typing import Mapping, Sequence

from .boolean import BooleanFunction, TruthTable, assignment_bit, project_index
from .direct_psa_master import DirectPsaStructuralMaster
from .experience import ExperienceArchive
from .guidance import build_coverage_profiles, decision_coverage_reward
from .master import (
    ExactGeneralStructuralMaster,
    enumerate_general_structures,
    support_lower_bound,
)
from .network import (
    Candidate,
    LUTNode,
    Signal,
    make_lut,
    network_metrics,
    reachable_nodes,
    verify_network,
)
from .oracle import JointOracleResult, solve_joint_macros
from .sa_master import StructuralSAMaster
from .blif_start import decision_from_blif
from .feasible_starts import (
    constructive_family,
    is_structurally_valid,
    reuse_constructive_start,
)
from .synthesizer import RecursiveICGGOMFD, SynthesisConfig, SynthesisResult, SynthesisStats
from .symmetry import common_direct_symmetry_groups, structural_symmetry_groups
from .tracing import DecompositionTrace
from .profiling import StageTimer, stage


@dataclass(frozen=True)
class VectorCandidate:
    functions: tuple[BooleanFunction, ...]
    roots: tuple[Signal, ...]
    nodes: Mapping[str, LUTNode]
    method: str
    decomposition: Mapping[str, object]

    @property
    def lut_count(self) -> int:
        return len(self.nodes)

    @property
    def metrics(self) -> tuple[int, int, int, int]:
        return network_metrics(self.nodes, self.roots)

    @property
    def candidate_id(self) -> str:
        payload = "|".join(
            [*(f"{root.kind}:{root.name}" for root in self.roots), *sorted(self.nodes)]
        )
        return sha256(payload.encode("utf-8")).hexdigest()[:16]


def _reorder_function(function: BooleanFunction, support: Sequence[str]) -> BooleanFunction:
    """Re-express a function over the same variables in the support's order."""
    if tuple(function.variables) == tuple(support):
        return function
    if set(function.variables) != set(support):
        raise ValueError("reorder requires identical variable sets")
    width = len(support)
    values = tuple(
        function.value_for(
            {name: assignment_bit(pattern, width, pos) for pos, name in enumerate(support)}
        )
        for pattern in range(1 << width)
    )
    return BooleanFunction(tuple(support), values)


def _vector_key(candidate: VectorCandidate) -> tuple[object, ...]:
    luts, depth, edges, _ = candidate.metrics
    return luts, depth, edges, tuple(candidate.roots), tuple(sorted(candidate.nodes))


class FullRecursiveICGGOMFD:
    """Paper-complete bounded truth-table path with an optional legacy fallback.

    The generalized path jointly searches outputs and recursively realizes all
    unique sibling macros.  The legacy candidate families remain available as a
    completeness fallback when finite beams do not return a generalized
    candidate when ``restricted_fallback`` is enabled; every returned network
    is independently exhaustively verified.
    """

    def _vector_key(self, candidate: VectorCandidate) -> tuple[object, ...]:
        """Candidate ordering hook; area-first (luts, depth, edges) by default."""
        return _vector_key(candidate)

    def _accepts_candidate_depth(self, candidate_depth: int, remaining_depth: int) -> bool:
        """Depth-budget acceptance hook for assembled candidates."""
        return candidate_depth <= remaining_depth

    def __init__(self, config: SynthesisConfig | None = None) -> None:
        self.config = config or SynthesisConfig()
        self.stats = SynthesisStats(self.config.constraint_log_interval)
        self._timer = StageTimer()
        self._memo: dict[tuple[tuple[str, ...], int], tuple[VectorCandidate, ...]] = {}
        self._active: set[tuple[tuple[str, ...], int]] = set()
        self._oracle_cache: dict[tuple[tuple[str, ...], tuple[object, ...]], object] = {}
        self._trace = DecompositionTrace(self.config.k, "none")
        self._experience = ExperienceArchive(self.config.experience_elite_size)
        self._output_names: tuple[str, ...] = ()

    def synthesize(self, table: TruthTable) -> SynthesisResult:
        self.stats = SynthesisStats(self.config.constraint_log_interval)
        self._timer = StageTimer()
        self._memo.clear()
        self._active.clear()
        self._oracle_cache.clear()
        self._trace = DecompositionTrace(self.config.k, self.config.trace_mode)
        self._experience = ExperienceArchive(self.config.experience_elite_size)
        started = time.perf_counter()
        raw = tuple(table.function(index) for index in range(len(table.outputs)))
        self._output_names = tuple(table.outputs)
        unique = tuple(
            sorted(
                {function.canonical_id: function for function in raw}.values(),
                key=lambda f: (f.support_size, f.canonical_id),
            )
        )
        candidates = self._synthesize_vector(unique, self.config.max_depth)
        full = candidates[0] if candidates else None

        # The restricted engine is an explicit opt-in comparison/fallback.  It
        # is disabled by default so a failed full search is reported directly.
        fallback_result = None
        fallback_vector = None
        if self.config.restricted_fallback:
            fallback_result = self._timer.call('fallback_total', RecursiveICGGOMFD(self.config).synthesize, table)
            fallback_cuts = {
                int(depth): int(count)
                for depth, count in fallback_result.stats.get(
                    "no_good_cuts_by_depth", {}
                ).items()
            }
            for field_name in (
                "recursive_calls",
                "memo_hits",
                "structural_candidates",
                "structural_iterations",
                "oracle_calls",
                "oracle_feasible",
                "oracle_infeasible",
                "rejected_structures",
                "direct_set_subsets_checked",
                "functional_encodings",
                "shared_library_checks",
                "shared_library_feasible",
                "shannon_structures",
                "candidates_constructed",
                "candidates_retained",
                "symmetry_raw_structural_candidates",
                "symmetry_pruned_structural_candidates",
                "symmetry_candidates_avoided_during_generation",
                "symmetry_support_subsets_avoided",
                "monotone_cuts_added",
                "monotone_pruned_structures",
                "repair_cuts_added",
                "repair_pruned_structures",
                "monotone_rejected_psa_reads",
                "coverage_profiles_built",
                "coverage_candidate_scores",
                "coverage_qubo_terms",
            ):
                setattr(
                    self.stats,
                    field_name,
                    getattr(self.stats, field_name)
                    + int(fallback_result.stats.get(field_name, 0)),
                )
            for mapping_name in (
                "monotone_cuts_by_depth",
                "monotone_pruned_by_depth",
                "repair_cuts_by_depth",
                "repair_pruned_by_depth",
            ):
                fallback_mapping = {
                    int(depth): int(count)
                    for depth, count in fallback_result.stats.get(mapping_name, {}).items()
                }
                current = getattr(self.stats, mapping_name)
                for depth, count in fallback_mapping.items():
                    current[depth] = current.get(depth, 0) + count
            self.stats.max_one_macro_principal_variable_estimate = max(
                self.stats.max_one_macro_principal_variable_estimate,
                int(
                    fallback_result.stats.get(
                        "max_one_macro_principal_variable_estimate", 0
                    )
                ),
            )
            self.stats.explicit_no_good_cuts += int(
                fallback_result.stats.get("explicit_no_good_cuts", 0)
            )
            for depth, count in fallback_cuts.items():
                self.stats.no_good_cuts_by_depth[depth] = (
                    self.stats.no_good_cuts_by_depth.get(depth, 0) + count
                )
            self._trace.merge(fallback_result.decomposition_trace)
            fallback_vector = VectorCandidate(
                raw,
                fallback_result.roots,
                fallback_result.nodes,
                "restricted-fallback",
                {"reason": "no cheaper generalized joint candidate within configured bounds"},
            )
        if full is None:
            if fallback_result is None:
                raise RuntimeError(
                    "full engine found no recursively realizable structure within "
                    "the configured search bounds; enable restricted_fallback to "
                    "run the restricted engine"
                )
            chosen_roots = fallback_result.roots
            chosen_nodes = fallback_result.nodes
            output_candidates = fallback_result.output_candidates
            chosen_method = "restricted-fallback"
        elif fallback_vector is not None and self._vector_key(fallback_vector) < self._vector_key(full):
            chosen_roots = fallback_result.roots
            chosen_nodes = fallback_result.nodes
            output_candidates = fallback_result.output_candidates
            chosen_method = "restricted-fallback"
        else:
            by_id = {function.canonical_id: index for index, function in enumerate(unique)}
            chosen_roots = tuple(full.roots[by_id[function.canonical_id]] for function in raw)
            chosen_nodes = reachable_nodes(full.nodes, chosen_roots)
            _, depth, edges, _ = network_metrics(chosen_nodes, chosen_roots)
            output_candidates = tuple(
                Candidate(
                    function,
                    chosen_roots[index],
                    reachable_nodes(chosen_nodes, (chosen_roots[index],)),
                    network_metrics(chosen_nodes, (chosen_roots[index],))[1],
                    network_metrics(chosen_nodes, (chosen_roots[index],))[2],
                    "full-joint-icg",
                    full.decomposition,
                )
                for index, function in enumerate(raw)
            )
            chosen_method = "full-joint-icg"

        lut_count, depth, edges, shared = network_metrics(chosen_nodes, chosen_roots)
        verification = self._timer.call('verification', verify_network, table, chosen_nodes, chosen_roots, self.config.k)
        nontrivial = [
            f
            for f in {x.canonical_id: x for x in raw}.values()
            if f.support_size > 1 or (f.support_size == 1 and f.values != (0, 1))
        ]
        lower_bound = max(
            len(nontrivial),
            max((support_lower_bound(f.support_size, self.config.k) for f in nontrivial), default=0),
        )
        self.stats.elapsed_seconds = time.perf_counter() - started
        self.stats.time_breakdown = {'full.' + key: dict(row) for key, row in self._timer.rows.items()}
        remainder = max(0.0, self.stats.elapsed_seconds - sum(row['exclusive_seconds'] for row in self._timer.rows.values()))
        self.stats.time_breakdown['full.setup_and_finalize'] = dict(calls=1, inclusive_seconds=remainder, exclusive_seconds=remainder)
        if fallback_result is not None:
            # Replace the inclusive fallback bucket by its disjoint sub-stages.
            elapsed = self.stats.time_breakdown.pop('full.fallback_total')['exclusive_seconds']
            parts = fallback_result.stats['time_breakdown']
            self.stats.time_breakdown.update({'restricted.' + key: dict(row) for key, row in parts.items()})
            extra = max(0.0, elapsed - sum(row['exclusive_seconds'] for row in parts.values()))
            self.stats.time_breakdown['restricted.return_and_reporting'] = dict(calls=1, inclusive_seconds=extra, exclusive_seconds=extra)
        metrics: dict[str, object] = {
            "physical_luts": lut_count,
            "depth": depth,
            "lut_input_edges": edges,
            "shared_luts": shared,
            "constant_outputs_free": sum(f.support_size == 0 for f in raw),
            "wire_outputs_free": sum(f.support_size == 1 and f.values == (0, 1) for f in raw),
            "unique_target_functions": len(unique),
            "independent_lut_lower_bound": lower_bound,
            "lower_bound_reached": lut_count == lower_bound,
            "optimality_scope": (
                "best-found structural simulated-annealing search with exact functional verification"
                if self.config.search_mode == "structural-sa"
                else (
                    "best-found direct structural pSA search with exact functional verification"
                    if self.config.search_mode == "direct-psa"
                    else "best-found Recursive ICG-GOMFD search with finite structural/encoding beams"
                )
            ),
            "search_mode": self.config.search_mode,
            "selected_engine": chosen_method,
        }
        return SynthesisResult(
            table,
            chosen_roots,
            chosen_nodes,
            output_candidates,
            metrics,
            verification,
            asdict(self.stats),
            self.config,
            self._trace.document(
                tuple(candidate.candidate_id for candidate in output_candidates)
                if chosen_method == "restricted-fallback"
                else ((full.candidate_id,) if full is not None else ())
            ),
        )

    @stage('direct_lut')
    def _direct_vector(self, functions: Sequence[BooleanFunction]) -> VectorCandidate:
        roots: list[Signal] = []
        nodes: dict[str, LUTNode] = {}
        for function in functions:
            root, node = make_lut(
                tuple(Signal.primary(name) for name in function.variables),
                function.values,
                k=self.config.k,
            )
            roots.append(root)
            if node is not None:
                nodes[node.node_id] = node
        nodes = reachable_nodes(nodes, roots)
        return VectorCandidate(tuple(functions), tuple(roots), nodes, "direct", {})

    @stage('recursive_management')
    def _synthesize_vector(
        self, functions: Sequence[BooleanFunction], remaining_depth: int
    ) -> tuple[VectorCandidate, ...]:
        canonical = tuple(
            sorted(
                {f.normalized().canonical_id: f.normalized() for f in functions}.values(),
                key=lambda f: (f.support_size, f.canonical_id),
            )
        )
        key = (tuple(f.canonical_id for f in canonical), remaining_depth)
        if key in self._memo:
            self.stats.memo_hits += 1
            return self._memo[key]
        if key in self._active:
            return ()
        self.stats.recursive_calls += 1
        self._active.add(key)
        try:
            candidates: list[VectorCandidate] = []
            if all(f.support_size <= self.config.k for f in canonical):
                candidates.append(self._direct_vector(canonical))
            if remaining_depth > 1 and (
                any(f.support_size > self.config.k for f in canonical)
                and (
                    self.config.search_mode in {"direct-psa", "structural-sa"}
                    or self.config.structure_beam != 0
                )
            ):
                candidates.extend(self._general_candidates(canonical, remaining_depth))
            retained = self._retain(candidates)
            self._memo[key] = retained
            self.stats.candidates_retained += len(retained)
            return retained
        finally:
            self._active.remove(key)

    @stage('general_search_overhead')
    def _general_candidates(
        self, targets: tuple[BooleanFunction, ...], remaining_depth: int
    ) -> list[VectorCandidate]:
        variables = tuple(sorted(set().union(*(set(f.variables) for f in targets))))
        macro_slots = self.config.macro_slots_for_depth(
            self.config.depth_from_remaining(remaining_depth)
        )
        structures = []
        warm_pool: list = []
        master = None
        coverage_profiles = ()
        external_warm: list = []
        if (
            self.config.warm_start_blif
            and remaining_depth == self.config.max_depth
        ):
            # Reference-network warm start: recover the top-level structure
            # of a known-good BLIF (e.g. the EPFL best-known result) and let
            # every master start the search from it.
            recovered = decision_from_blif(
                Path(self.config.warm_start_blif),
                variables,
                targets,
                self._output_names,
                self.config.k,
            )
            if is_structurally_valid(
                recovered, tuple(f.variables for f in targets), self.config.k
            ):
                external_warm = [recovered]
                self.stats.warm_start_repairs += 1
            else:
                print("[warm-start-blif] recovered structure is not valid; ignored",
                      flush=True)
        if self.config.reuse_constructive:
            reuse_start = reuse_constructive_start(
                variables,
                tuple(f.variables for f in targets),
                self.config.k,
                macro_slots,
                targets=targets,
            )
            if is_structurally_valid(
                reuse_start, tuple(f.variables for f in targets), self.config.k
            ):
                external_warm.append(reuse_start)
        if self.config.coverage_guidance and self.config.search_mode in {
            "direct-psa",
            "structural-sa",
        }:
            coverage_profiles = self._timer.call(
                "coverage_guidance", build_coverage_profiles, targets
            )
            self.stats.coverage_profiles_built += len(coverage_profiles)
        if self.config.search_mode == "structural-sa":
            master = StructuralSAMaster(
                variables=variables,
                essential_supports=tuple(f.variables for f in targets),
                k=self.config.k,
                macro_slots=macro_slots,
                steps_per_epoch=self.config.sa_steps_per_epoch,
                temp_start=self.config.sa_temp_start,
                temp_end=self.config.sa_temp_end,
                seed=self.config.psa_seed,
                monotone_cuts_enabled=self.config.monotone_cuts,
                repair_cuts_enabled=self.config.repair_cuts,
                coverage_profiles=tuple(coverage_profiles),
                coverage_weight=self.config.sa_coverage_weight,
                warm_starts=tuple(external_warm),
                experience=(
                    self._experience if self.config.experience_guidance else None
                ),
                experience_cost_weight=self.config.experience_cost_weight,
                experience_affinity_weight=self.config.experience_affinity_weight,
                conflict_guidance=self.config.sa_conflict_guidance,
                stagnation_limit=self.config.sa_stagnation_limit,
                reuse_weight=self.config.sa_reuse_weight,
            )
            iteration_count = self.config.sa_epochs
        elif self.config.search_mode == "direct-psa":
            master = DirectPsaStructuralMaster(
                variables=variables,
                essential_supports=tuple(f.variables for f in targets),
                k=self.config.k,
                macro_slots=macro_slots,
                mode=self.config.psa_mode,
                ticks=self.config.psa_ticks,
                repeats=self.config.psa_repeats,
                seed=self.config.psa_seed,
                c=self.config.psa_c,
                tau_ns=self.config.psa_tau_ns,
                bits=self.config.psa_bits,
                schedule_power=self.config.psa_schedule_power,
                hard_penalty_scale=self.config.psa_hard_penalty_scale,
                proxy_scale=self.config.psa_proxy_scale,
                monotone_cuts_enabled=self.config.monotone_cuts,
                repair_cuts_enabled=self.config.repair_cuts,
                cut_aware_warm_start=self.config.cut_aware_warm_start,
                diverse_warm_starts=self.config.diverse_warm_starts,
                coverage_guidance_enabled=self.config.coverage_guidance,
                coverage_scores=tuple(
                    profile.variable_scores for profile in coverage_profiles
                ),
                coverage_direct_weight=self.config.coverage_direct_weight,
                coverage_macro_path_weight=self.config.coverage_macro_path_weight,
                i0_min=self.config.psa_i0_min,
                i0_max=self.config.psa_i0_max,
                i0_min_factor=self.config.psa_i0_min_factor,
                i0_max_factor=self.config.psa_i0_max_factor,
            )
            iteration_count = self.config.psa_batch_size
            if self.config.coverage_guidance:
                self.stats.coverage_qubo_terms += sum(
                    len(function.variables) * (1 + macro_slots)
                    for function in targets
                )
        else:
            with self._timer.measure('symmetry_analysis'):
                symmetry_groups = tuple(structural_symmetry_groups(function) for function in targets)
                global_symmetry_groups = common_direct_symmetry_groups(targets, variables)
            symmetry_diagnostics: dict[str, int] = {}
            structures = self._timer.call('structure_generation', enumerate_general_structures,
                variables,
                (f.variables for f in targets),
                k=self.config.k,
                macro_slots=macro_slots,
                max_decisions=self.config.structure_beam,
                max_support_combinations=max(4096, self.config.structure_beam * 64),
                output_symmetry_groups=symmetry_groups,
                global_symmetry_groups=global_symmetry_groups,
                diagnostics=symmetry_diagnostics,
            )
            raw_count = symmetry_diagnostics.get("raw_candidates", len(structures))
            pruned_count = symmetry_diagnostics.get("symmetry_duplicates", 0)
            self.stats.symmetry_raw_structural_candidates += raw_count
            self.stats.symmetry_pruned_structural_candidates += pruned_count
            support_avoided = symmetry_diagnostics.get("support_subsets_avoided", 0)
            self.stats.symmetry_support_subsets_avoided += support_avoided
            print(
                f"[symmetry beam] depth={self.config.depth_from_remaining(remaining_depth)} "
                f"supports={symmetry_diagnostics.get('generated_support_subsets', 0)}/"
                f"{symmetry_diagnostics.get('raw_support_subsets', 0)} "
                f"support_avoided={support_avoided} raw={raw_count} "
                f"pruned={pruned_count} retained={len(structures)}",
                flush=True,
            )
            self.stats.structural_candidates += len(structures)
            if self.config.pool_warm_start:
                # Proxy-ordered enumeration systematically fronts the
                # infeasible region (cheap = information-starved).  Inject the
                # information-preserving constructive family at the head of
                # the pool so pool-based modes always see feasible candidates
                # first regardless of the beam cut.
                injected = [
                    decision
                    for decision in constructive_family(
                        variables,
                        tuple(f.variables for f in targets),
                        self.config.k,
                        macro_slots,
                    )
                    if is_structurally_valid(
                        decision, tuple(f.variables for f in targets), self.config.k
                    )
                ]
                known = {decision.key for decision in structures}
                fresh = [d for d in external_warm + injected if d.key not in known]
                structures = fresh + structures
                warm_pool = fresh
            iteration_count = len(structures)
        if self.config.search_mode == "exact-beam" and structures:
            master = ExactGeneralStructuralMaster(
                structures,
                monotone_cuts_enabled=self.config.monotone_cuts,
                repair_cuts_enabled=self.config.repair_cuts,
            )
        results: list[VectorCandidate] = []
        depth = self.config.depth_from_remaining(remaining_depth)
        targets_key = tuple(sorted(f.canonical_id for f in targets))
        repair_core_memo: dict[tuple[object, ...], bool] = {}
        counts = self.stats.search_by_depth.setdefault(depth, dict(
            proposals=0, invalid_samples=0, oracle_sat=0, oracle_unsat=0,
            oracle_search_limit=0, recursive_failures=0, realized_structures=0,
        ))
        for exact_index in range(iteration_count):
            counts['proposals'] += 1
            if self.config.search_mode in {'direct-psa', 'structural-sa'} and exact_index % 16 == 0:
                print(f'[{self.config.search_mode}] depth={depth} proposal={exact_index + 1}/{iteration_count} counts={counts}', flush=True)
            decision = master.propose() if master is not None else structures[exact_index]
            if decision is None:
                if self.config.search_mode in {"direct-psa", "structural-sa"}:
                    counts['invalid_samples'] += 1
                    continue
                break
            self.stats.structural_iterations += 1
            rescued_from_limit = False
            # Joint-oracle results are deterministic per (targets, structure):
            # cache them across epochs and recursion levels.  Search-limit
            # RuntimeErrors are not cached — they are not infeasibility proofs.
            cache_key = (targets_key, decision.key)
            oracle = self._oracle_cache.get(cache_key)
            if oracle is not None:
                self.stats.oracle_cache_hits += 1
                self.stats.joint_oracle_profile.append({
                    "call": len(self.stats.joint_oracle_profile) + 1,
                    "depth": self.config.depth_from_remaining(remaining_depth),
                    "status": "sat" if oracle.feasible else "unsat",
                    "cache_hit": True,
                })
            else:
                self.stats.oracle_calls += 1
                profile = {"call": len(self.stats.joint_oracle_profile) + 1,
                           "depth": self.config.depth_from_remaining(remaining_depth),
                           "status": "search_limit"}
                try:
                    oracle = self._timer.call('joint_oracle', solve_joint_macros,
                        targets,
                        decision.direct_sets,
                        decision.supports,
                        decision.output_macros,
                        max_encodings=self.config.encoding_beam,
                        max_search_nodes=max(10000, self.config.candidate_beam * 200),
                        diagnostics=profile,
                    )
                    profile["status"] = "sat" if oracle.feasible else "unsat"
                    self._oracle_cache[cache_key] = oracle
                except RuntimeError:
                    counts['oracle_search_limit'] += 1
                    # Bounded-exact timeout is not an infeasibility proof and thus
                    # deliberately creates no ICG cut.  When reuse pinning is on,
                    # rescue the structure first: pinning reuse macros shrinks the
                    # free search bits, often making an undecidable call cheap.
                    rescued = None
                    if self.config.reuse_pinning:
                        ladder = self._reuse_pinned_encodings(targets, decision)
                        if ladder:
                            rescued = ladder
                    if rescued is None:
                        if master is not None:
                            master.add_enumeration_cut(decision)
                        continue
                    oracle = JointOracleResult(True, tuple(rescued))
                    rescued_from_limit = True
                finally:
                    self.stats.joint_oracle_profile.append(profile)
            if not oracle.feasible:
                counts['oracle_unsat'] += 1
                self.stats.oracle_infeasible += 1
                self.stats.rejected_structures += 1
                conflict = oracle.conflict
                reason = conflict.reason if conflict else "exact joint oracle UNSAT"
                if master is not None:
                    master.add_no_good(
                        decision,
                        reason,
                        alpha=conflict.alpha if conflict else None,
                        beta=conflict.beta if conflict else None,
                        differing=conflict.differing_variables if conflict else (),
                        target_index=conflict.target_index if conflict else -1,
                    )
                if self.config.monotone_cuts:
                    self.stats.record_monotone_cut(
                        self.config.depth_from_remaining(remaining_depth)
                    )
                if (
                    self.config.repair_cuts
                    and conflict
                    and conflict.differing_variables
                ):
                    self.stats.record_repair_cut(
                        self.config.depth_from_remaining(remaining_depth)
                    )
                if self.config.repair_cuts and master is not None:
                    for _ in range(
                        self._learn_repair_signatures(
                            targets, decision, master, repair_core_memo
                        )
                    ):
                        self.stats.record_repair_cut(
                            self.config.depth_from_remaining(remaining_depth)
                        )
                self.stats.record_no_good_cut(
                    self.config.depth_from_remaining(remaining_depth),
                    reason,
                    engine="full",
                )
                continue
            self.stats.oracle_feasible += 1
            counts['oracle_sat'] += 1
            result_count_before = len(results)
            self.stats.functional_encodings += len(oracle.encodings)
            encodings = list(oracle.encodings)
            if self.config.reuse_pinning and not rescued_from_limit:
                # Reuse layer: offer existing output functions as pinned macro
                # encodings and re-solve the remaining macros jointly.
                encodings.extend(self._reuse_pinned_encodings(targets, decision))
            for encoding in encodings:
                unique_macros = tuple(
                    sorted(
                        {f.canonical_id: f for f in encoding}.values(),
                        key=lambda f: (f.support_size, f.canonical_id),
                    )
                )
                child_options = self._synthesize_vector(unique_macros, remaining_depth - 1)
                selected_children = (
                    child_options
                    if self.config.search_mode in {"direct-psa", "structural-sa"}
                    else child_options[: self.config.selection_beam]
                )
                for child in selected_children:
                    assembled = self._assemble(targets, decision, encoding, unique_macros, child, oracle)
                    if assembled is not None and self._accepts_candidate_depth(
                        assembled.metrics[1], remaining_depth
                    ):
                        candidate_metrics = assembled.metrics
                        self._trace.record(
                            engine="full",
                            depth=self.config.depth_from_remaining(remaining_depth),
                            method="full-joint-icg",
                            targets=targets,
                            macros=encoding,
                            direct_sets=decision.direct_sets,
                            output_macros=decision.output_macros,
                            candidate_luts=candidate_metrics[0],
                            candidate_depth=candidate_metrics[1],
                            candidate_edges=candidate_metrics[2],
                            candidate_id=assembled.candidate_id,
                            parent_candidate_ids=(child.candidate_id,),
                            details={
                                "oracle": "exact-joint-conflict-pair-DPLL",
                                "conflict_pairs": oracle.conflict_pair_count,
                                "oracle_constraints": oracle.constraint_count,
                            },
                        )
                        results.append(assembled)
                        if self.config.experience_guidance:
                            # Realized recursive cost flows back into the
                            # structural search via the experience archive.
                            self._experience.record(decision, candidate_metrics[0])
                            self.stats.experience_realizations = (
                                self._experience.realizations
                            )
            if len(results) == result_count_before:
                counts['recursive_failures'] += 1
            else:
                counts['realized_structures'] += 1
                if getattr(master, 'last_proposal_novel', False):
                    self.stats.psa_novel_realized_structures += 1
            if master is not None:
                master.add_enumeration_cut(decision)
        if self.config.search_mode in {'direct-psa', 'structural-sa'}:
            print(f'[{self.config.search_mode}] depth={depth} finished counts={counts}', flush=True)
        if master is not None:
            self.stats.record_monotone_pruned(
                self.config.depth_from_remaining(remaining_depth),
                getattr(master, "monotone_pruned", 0),
            )
            self.stats.record_repair_pruned(
                self.config.depth_from_remaining(remaining_depth),
                getattr(master, "repair_pruned", 0),
            )
            if self.config.search_mode in {"direct-psa", "structural-sa"}:
                self.stats.structural_candidates += master.selected_by_psa
            self.stats.qubo_solves += getattr(master, "qubo_solves", 0)
            self.stats.psa_candidates_selected += getattr(master, "selected_by_psa", 0)
            self.stats.psa_cardinality_repairs += getattr(master, "cardinality_repairs", 0)
            self.stats.psa_wall_seconds += getattr(master, "wall_seconds", 0.0)
            self.stats.psa_simulated_time_ns += getattr(
                master, "simulated_time_ns", 0.0
            )
            self.stats.max_qubo_variables = max(
                self.stats.max_qubo_variables,
                getattr(master, "max_variables", 0),
            )
            self.stats.psa_hard_constraint_rejections += getattr(
                master, "hard_constraint_rejections", 0
            )
            for field_name, master_name in (
                ('psa_structural_rejections', 'structural_rejected_reads'),
                ('psa_enumeration_rejections', 'enumeration_rejected_reads'),
                ('psa_initial_state_returns', 'initial_state_returns'),
                ('psa_novel_structures', 'novel_structures'),
                ('psa_improved_structures', 'improved_structures'),
                ('psa_anneal_energy_gain', 'anneal_energy_gain'),
                ('psa_stagnation_restarts', 'stagnation_restarts'),
                ('psa_aux_projection_recoveries', 'aux_projection_recoveries'),
                ('psa_aux_projection_failures', 'aux_projection_failures'),
            ):
                setattr(self.stats, field_name, getattr(self.stats, field_name)
                        + getattr(master, master_name, 0))
            self.stats.monotone_rejected_psa_reads += getattr(
                master, "monotone_rejected_reads", 0
            )
            self.stats.experience_hits += getattr(master, "experience_hits", 0)
            self.stats.warm_start_cut_violations_avoided += getattr(
                master, "warm_start_cut_violations_avoided", 0
            )
            self.stats.warm_start_repairs += getattr(master, "warm_start_repairs", 0)
            for sa_field in (
                'sa_proposals', 'sa_valid_proposals', 'sa_accepted_moves',
                'sa_unique_structures', 'sa_epochs_run',
            ):
                setattr(self.stats, sa_field, getattr(self.stats, sa_field)
                        + getattr(master, sa_field, 0))
            self.stats.sa_hamming_log.extend(getattr(master, 'hamming_log', []))
        return results

    def _check_fully_pinned(
        self,
        targets: tuple[BooleanFunction, ...],
        decision: GeneralStructuralDecision,
        fixed: dict[int, BooleanFunction],
    ) -> dict[int, BooleanFunction] | None:
        """Deterministic feasibility check when every macro is pinned.

        No DPLL: for each output, group all input rows by the observation
        signature (direct input bits + pinned macro values); the structure is
        feasible iff every target is constant on each group.  This is exactly
        the XOR-separation condition with all macro truth bits assigned, and
        runs in O(2^n * outputs) instead of a search over free truth bits.
        """
        if set(fixed) != set(range(len(decision.supports))):
            return None
        variables = tuple(sorted(set().union(*(set(t.variables) for t in targets))))
        n = len(variables)
        rows = 1 << n
        assignments = tuple(
            {name: assignment_bit(v, n, pos) for pos, name in enumerate(variables)}
            for v in range(rows)
        )
        for o, target in enumerate(targets):
            directs = decision.direct_sets[o]
            macros = decision.output_macros[o]
            seen_signatures: dict[tuple[int, ...], int] = {}
            for v in range(rows):
                assignment = assignments[v]
                signature = tuple(
                    assignment[name] for name in directs
                ) + tuple(
                    fixed[r].value_for(assignment) for r in macros
                )
                value = target.value_for(assignment)
                previous = seen_signatures.get(signature)
                if previous is None:
                    seen_signatures[signature] = value
                elif previous != value:
                    return None
        return fixed

    def _reuse_pinned_encodings(
        self,
        targets: tuple[BooleanFunction, ...],
        decision: GeneralStructuralDecision,
    ) -> list[tuple[BooleanFunction, ...]]:
        """Re-solve the joint Oracle with macros pinned to reusable outputs.

        A macro slot r can reuse output o's function for free when their
        supports match exactly: the child realization then coincides with o's
        root and merges away (make_lut's identity rule), giving zero
        incremental LUTs.

        Explicit multi-pin ladder: feasible single pins are enumerated per
        slot, then pairs and larger subsets are tested with distinct outputs
        per slot — single-pin feasibility does not imply joint feasibility, so
        larger subsets are searched explicitly rather than assumed.  Only exact
        support matches are pinned — a proper superset would lift the function
        over dummy variables and break the canonical-id merge.
        """
        # Pin candidates per slot: every output whose essential support equals
        # the macro support exactly.
        options: dict[int, list[BooleanFunction]] = {}
        for r, support in enumerate(decision.supports):
            support_set = set(support)
            matched = [
                function for function in targets
                if 1 < len(function.variables)
                and set(function.variables) == support_set
            ]
            if matched:
                options[r] = [
                    _reorder_function(function, support) for function in matched
                ]
        if not options:
            return []
        slots = sorted(options)
        max_attempts = 64
        attempts = 0

        def resolve(fixed: dict[int, BooleanFunction]):
            nonlocal attempts
            if attempts >= max_attempts:
                return None
            attempts += 1
            self.stats.reuse_pin_attempts += 1
            try:
                pinned = solve_joint_macros(
                    targets,
                    decision.direct_sets,
                    decision.supports,
                    decision.output_macros,
                    max_encodings=self.config.encoding_beam,
                    max_search_nodes=max(10000, self.config.candidate_beam * 200),
                    fixed_macros=fixed,
                )
            except RuntimeError:
                return None  # bounded search limit: not an infeasibility proof
            if pinned.feasible:
                self.stats.reuse_pin_successes += 1
                return pinned
            return None

        found: list[tuple[BooleanFunction, ...]] = []
        seen: set[tuple[str, ...]] = set()

        def record(encoding) -> None:
            key = tuple(f.canonical_id for f in encoding)
            if key not in seen:
                seen.add(key)
                found.append(encoding)

        def collect(oracle_result) -> None:
            for encoding in oracle_result.encodings:
                record(encoding)

        # Fast path — full pin coverage: when every macro slot has an exact
        # support match, a complete pin assignment is a complete macro
        # assignment, so feasibility is decidable deterministically by the
        # consistency check (no DPLL, no free truth bits).  This works even
        # where partially-pinned DPLL would explode; the partial path below is
        # strictly more expensive per test.
        if len(options) == len(decision.supports):
            checks = 0
            for combo in itertools.product(*(options[r] for r in slots)):
                if len({f.canonical_id for f in combo}) != len(combo):
                    continue  # reused outputs must be pairwise distinct
                checks += 1
                self.stats.reuse_pin_attempts += 1
                if checks > 512:
                    break
                fixed = dict(zip(slots, combo))
                if self._check_fully_pinned(targets, decision, fixed) is not None:
                    self.stats.reuse_pin_successes += 1
                    record(tuple(combo))
            if found:
                return found
            # No consistent full pin: fall through to the partial-pin path
            # instead of giving up — a subset may still be jointly feasible.

        # Partial coverage: some slots cannot be reused, so free macro truth
        # bits remain and the joint Oracle must search them.  Try the largest
        # pin subsets first — every pin removes 2^|S_r| free bits, so the
        # biggest subsets are both the most valuable and the cheapest to test.
        partial: list[dict[int, BooleanFunction]] = []
        for size in range(len(slots), 0, -1):
            for slot_subset in itertools.combinations(slots, size):
                for combo in itertools.product(*(options[r] for r in slot_subset)):
                    if len({f.canonical_id for f in combo}) != len(combo):
                        continue
                    fixed = dict(zip(slot_subset, combo))
                    result = resolve(fixed)
                    if result is not None:
                        partial.append(fixed)
                        collect(result)
                    if attempts >= max_attempts:
                        break
                if attempts >= max_attempts:
                    break
            if partial:
                break  # maximal feasible pin count found; do not descend
            if attempts >= max_attempts:
                break
        return found

    def _learn_repair_signatures(
        self, targets, decision, master, memo: dict[tuple[object, ...], bool]
    ) -> int:
        """Extract per-output UNSAT cores of a joint failure as repair cuts.

        The joint proof mixes every output, so it only condemns the exact
        structure.  Re-proving one output on its own direct set and connected
        macro supports yields an incidence-free signature: every coarser
        observation of that output (subsets, slot renaming, arbitrary other
        connections) is infeasible by refinement monotonicity.  Sub-oracle
        results are memoized per recursion level, and a search-node limit is
        not treated as an infeasibility proof.
        """
        if not hasattr(master, "add_repair_signature"):
            return 0
        added = 0
        for output in range(len(targets)):
            used = decision.output_macros[output]
            if not used:
                # With no connected macro the direct set already covers every
                # essential input, so the per-output problem is always feasible.
                continue
            direct = frozenset(decision.direct_sets[output])
            supports = tuple(sorted(frozenset(decision.supports[r]) for r in used))
            key = (output, direct, supports)
            proven = memo.get(key)
            if proven is None:
                started = time.perf_counter()
                target = targets[output]
                # Macro supports live in the joint domain and may name
                # variables the output itself does not declare.  Lift the
                # target onto the union domain; the extra variables are
                # don't-cares and do not change feasibility.
                domain = tuple(
                    sorted(
                        set(target.variables).union(direct, *map(set, supports))
                    )
                )
                positions = {name: index for index, name in enumerate(domain)}
                target_pos = tuple(positions[name] for name in target.variables)
                width = len(domain)
                lifted = BooleanFunction(
                    domain,
                    tuple(
                        target.values[project_index(row, width, target_pos)]
                        for row in range(1 << width)
                    ),
                )
                started = time.perf_counter()
                try:
                    # Sub-proofs are single-output and small: a tight node cap
                    # keeps learning cheap.  A limit hit is not a proof and
                    # simply yields no cut.
                    sub = solve_joint_macros(
                        (lifted,),
                        (decision.direct_sets[output],),
                        tuple(decision.supports[r] for r in used),
                        (tuple(range(len(used))),),
                        max_encodings=1,
                        max_search_nodes=1024,
                    )
                    proven = not sub.feasible
                except RuntimeError:
                    proven = False
                memo[key] = proven
                self.stats.repair_learning_seconds += time.perf_counter() - started
            if proven and master.add_repair_signature(output, direct, supports):
                added += 1
        return added

    @stage('composition_assembly')
    def _assemble(self, targets, decision, encoding, unique_macros, child, oracle):
        child_index = {f.canonical_id: index for index, f in enumerate(unique_macros)}
        roots: list[Signal] = []
        nodes = dict(child.nodes)
        for output_index, target in enumerate(targets):
            signal_functions: dict[Signal, BooleanFunction] = {
                Signal.primary(name): BooleanFunction.input(name)
                for name in decision.direct_sets[output_index]
            }
            for macro_index in decision.output_macros[output_index]:
                macro = encoding[macro_index]
                root = child.roots[child_index[macro.canonical_id]]
                if root.kind != "const":
                    signal_functions[root] = macro
            fanins = tuple(sorted(signal_functions))
            if len(fanins) > self.config.k:
                return None
            samples = []
            domain = tuple(
                sorted(
                    set(target.variables).union(
                        *(set(function.variables) for function in signal_functions.values())
                    )
                )
            )
            for row in range(1 << len(domain)):
                assignment = {
                    name: assignment_bit(row, len(domain), pos)
                    for pos, name in enumerate(domain)
                }
                samples.append(
                    (
                        tuple(signal_functions[s].value_for(assignment) for s in fanins),
                        target.value_for(assignment),
                    )
                )
            selected = None
            code_values: dict[int, int] = {}
            for size in range(len(fanins) + 1):
                for positions in itertools.combinations(range(len(fanins)), size):
                    trial: dict[int, int] = {}
                    for bits, desired in samples:
                        code = 0
                        for position in positions:
                            code = (code << 1) | bits[position]
                        if code in trial and trial[code] != desired:
                            break
                        trial[code] = desired
                    else:
                        selected, code_values = positions, trial
                        break
                if selected is not None:
                    break
            if selected is None:
                return None
            used_fanins = tuple(fanins[pos] for pos in selected)
            values = tuple(code_values.get(index, 0) for index in range(1 << len(used_fanins)))
            root, node = make_lut(used_fanins, values, k=self.config.k)
            roots.append(root)
            if node is not None:
                nodes[node.node_id] = node
        nodes = reachable_nodes(nodes, roots)
        self.stats.candidates_constructed += 1
        return VectorCandidate(
            tuple(targets),
            tuple(roots),
            nodes,
            "full-joint-icg",
            {
                "supports": [list(item) for item in decision.supports],
                "direct_sets": [list(item) for item in decision.direct_sets],
                "output_macros": [list(item) for item in decision.output_macros],
                "oracle": "exact-joint-conflict-pair-DPLL",
                "conflict_pairs": oracle.conflict_pair_count,
                "oracle_constraints": oracle.constraint_count,
            },
        )

    @stage('candidate_retention')
    def _retain(self, candidates: Sequence[VectorCandidate]) -> tuple[VectorCandidate, ...]:
        unique: dict[tuple[tuple[Signal, ...], frozenset[str]], VectorCandidate] = {}
        for candidate in candidates:
            unique.setdefault((candidate.roots, frozenset(candidate.nodes)), candidate)
        ordered = sorted(unique.values(), key=self._vector_key)
        # Pareto pruning on the paper's (area, depth, edge) objectives.
        result: list[VectorCandidate] = []
        for candidate in ordered:
            metrics = candidate.metrics[:3]
            if any(all(a <= b for a, b in zip(old.metrics[:3], metrics)) for old in result):
                continue
            result.append(candidate)
            if (
                self.config.search_mode not in {"direct-psa", "structural-sa"}
                and len(result) >= self.config.candidate_beam
            ):
                break
        retained = tuple(result)
        self._trace.retain_candidates(
            tuple(candidate.candidate_id for candidate in candidates),
            tuple(candidate.candidate_id for candidate in retained),
        )
        return retained
