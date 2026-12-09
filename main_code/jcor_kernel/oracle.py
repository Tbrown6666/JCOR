"""Exact conflict-pair functional oracle from paper equations (39)--(50)."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import time
from typing import Iterable, Mapping, Sequence

from .boolean import BooleanFunction, assignment_bit, project_index


@dataclass(frozen=True)
class OracleConflict:
    alpha: int
    beta: int
    differing_variables: tuple[str, ...]
    reason: str
    # Index of the target (output) whose observation produced the witness.
    # -1 means the conflict is not tied to a distinguishable output pair
    # (e.g. a global DPLL UNSAT without a structural witness).
    target_index: int = -1


@dataclass(frozen=True)
class OracleResult:
    feasible: bool
    macro_functions: tuple[BooleanFunction, ...] = ()
    conflict: OracleConflict | None = None
    conflict_pair_count: int = 0
    reachable_code_count: int = 0


@dataclass(frozen=True)
class JointOracleResult:
    """Result of the exact generalized multi-macro/multi-output oracle.

    ``encodings`` contains complete assignments for all macro truth tables for
    every returned solution.  Infeasibility is a proof for the fixed decoded
    structure, rather than a failure of a heuristic sampler.
    """

    feasible: bool
    encodings: tuple[tuple[BooleanFunction, ...], ...] = ()
    conflict: OracleConflict | None = None
    conflict_pair_count: int = 0
    constraint_count: int = 0
    search_nodes: int = 0
    constraint_build_seconds: float = 0.0
    dpll_seconds: float = 0.0


def _assignment(function: BooleanFunction, index: int) -> dict[str, int]:
    return {
        variable: assignment_bit(index, len(function.variables), position)
        for position, variable in enumerate(function.variables)
    }


def code_characterization(
    target: BooleanFunction,
    direct_variables: Sequence[str],
    macros: Sequence[BooleanFunction],
) -> OracleResult:
    """Check Eq. (40) exactly for already-instantiated macro functions."""
    positions = {name: pos for pos, name in enumerate(target.variables)}
    if any(name not in positions for name in direct_variables):
        raise ValueError("direct input is outside the target domain")
    if any(not set(macro.variables).issubset(positions) for macro in macros):
        raise ValueError("macro support is outside the target domain")

    seen: dict[tuple[int, ...], tuple[int, int]] = {}
    for index, output in enumerate(target.values):
        assignment = _assignment(target, index)
        code = tuple(assignment[name] for name in direct_variables) + tuple(
            macro.value_for(assignment) for macro in macros
        )
        old = seen.get(code)
        if old is not None and old[0] != output:
            alpha = old[1]
            differing = tuple(
                name
                for position, name in enumerate(target.variables)
                if assignment_bit(alpha, len(target.variables), position)
                != assignment_bit(index, len(target.variables), position)
            )
            return OracleResult(
                False,
                conflict=OracleConflict(
                    alpha,
                    index,
                    differing,
                    "equal composition code requires two target values",
                    target_index=0,
                ),
                reachable_code_count=len(seen),
            )
        seen[code] = (output, index)
    return OracleResult(
        True,
        macro_functions=tuple(macros),
        reachable_code_count=len(seen),
    )


def find_direct_sets(
    target: BooleanFunction,
    macros: Sequence[BooleanFunction],
    *,
    max_direct: int,
    max_solutions: int = 2,
    max_checks: int | None = None,
) -> tuple[tuple[tuple[str, ...], ...], int, int]:
    """Find minimum direct sets for fixed macros using Eq. (40)/(52).

    Returns ``(solutions, subsets_checked, conflict_pairs)``.  A conflicting
    pair already separated by a macro needs no direct variable.  Every remaining
    pair contributes a difference mask, and a valid direct set is exactly a
    hitting set of those masks.  This is equivalent to repeated code-oracle calls
    but avoids rebuilding all row dictionaries for every subset.
    """
    if max_direct < 0 or max_solutions <= 0:
        raise ValueError("invalid direct-set search bound")
    n = len(target.variables)
    positions = {name: pos for pos, name in enumerate(target.variables)}
    if any(not set(macro.variables).issubset(positions) for macro in macros):
        raise ValueError("macro support is outside the target domain")

    local_positions_by_macro = [
        tuple(positions[name] for name in macro.variables) for macro in macros
    ]
    macro_codes: list[int] = []
    for row in range(1 << n):
        code = 0
        for macro, local_positions in zip(macros, local_positions_by_macro):
            code = (code << 1) | macro.values[project_index(row, n, local_positions)]
        macro_codes.append(code)
    groups: dict[int, tuple[list[int], list[int]]] = {}
    for row, output in enumerate(target.values):
        groups.setdefault(macro_codes[row], ([], []))[output].append(row)
    masks: set[int] = set()
    pair_count = 0
    for zeros, ones in groups.values():
        for alpha in zeros:
            for beta in ones:
                pair_count += 1
                difference = alpha ^ beta
                if difference == 0:
                    return (), 0, pair_count
                masks.add(difference)

    checks = 0
    solutions: list[tuple[str, ...]] = []
    for size in range(0, min(max_direct, n) + 1):
        for positions_tuple in itertools.combinations(range(n), size):
            if max_checks is not None and checks >= max_checks:
                return tuple(solutions), checks, pair_count
            checks += 1
            direct_mask = sum(1 << (n - position - 1) for position in positions_tuple)
            if all(mask & direct_mask for mask in masks):
                solutions.append(tuple(target.variables[position] for position in positions_tuple))
                if len(solutions) >= max_solutions:
                    return tuple(solutions), checks, pair_count
        if solutions:
            break
    return tuple(solutions), checks, pair_count


def solve_single_macro(
    target: BooleanFunction,
    direct_variables: Sequence[str],
    support_variables: Sequence[str],
    *,
    max_encodings: int,
    preferred_macros: Sequence[BooleanFunction] | None = None,
) -> OracleResult:
    """Solve the exact one-macro XOR separation constraints.

    Every conflicting target pair that agrees on the direct inputs creates an
    inequality edge between two local support patterns.  A one-bit macro exists
    iff this graph is bipartite.  Its two colors are exactly the unknown truth
    bits t[r,gamma] in equations (43)--(49).

    When preferred_macros is supplied (even empty), preserve the legacy Be
    encodings and add at most Be DC-aware encodings. Otherwise retain the
    original max_encodings bound and ordering.
    """
    if max_encodings <= 0:
        raise ValueError("max_encodings must be positive")
    position = {name: index for index, name in enumerate(target.variables)}
    if any(name not in position for name in direct_variables):
        raise ValueError("direct input is outside the target domain")
    if any(name not in position for name in support_variables):
        raise ValueError("macro support is outside the target domain")
    direct_pos = tuple(position[name] for name in direct_variables)
    support_pos = tuple(position[name] for name in support_variables)
    vertex_count = 1 << len(support_variables)
    adjacency: list[set[int]] = [set() for _ in range(vertex_count)]
    groups: dict[int, tuple[set[int], set[int]]] = {}
    n = len(target.variables)
    for index, value in enumerate(target.values):
        direct_code = project_index(index, n, direct_pos)
        support_code = project_index(index, n, support_pos)
        groups.setdefault(direct_code, (set(), set()))[value].add(support_code)

    pair_count = 0
    first_pair: tuple[int, int] | None = None
    # Map (direct code, support code, target value) back to one full assignment
    # only when a diagnostic witness is needed.
    witnesses: dict[tuple[int, int, int], int] = {}
    for index, value in enumerate(target.values):
        witnesses.setdefault(
            (
                project_index(index, n, direct_pos),
                project_index(index, n, support_pos),
                value,
            ),
            index,
        )
    for direct_code, (zeros, ones) in groups.items():
        for left in zeros:
            for right in ones:
                pair_count += 1
                if left == right:
                    alpha = witnesses[(direct_code, left, 0)]
                    beta = witnesses[(direct_code, right, 1)]
                    differing = tuple(
                        name
                        for pos, name in enumerate(target.variables)
                        if assignment_bit(alpha, n, pos) != assignment_bit(beta, n, pos)
                    )
                    return OracleResult(
                        False,
                        conflict=OracleConflict(
                            alpha,
                            beta,
                            differing,
                            "a conflict pair has identical direct and macro-support patterns",
                            target_index=0,
                        ),
                        conflict_pair_count=pair_count,
                    )
                adjacency[left].add(right)
                adjacency[right].add(left)
                if first_pair is None:
                    first_pair = (
                        witnesses[(direct_code, left, 0)],
                        witnesses[(direct_code, right, 1)],
                    )

    colors: list[int | None] = [None] * vertex_count
    components: list[tuple[int, ...]] = []
    for start in range(vertex_count):
        if colors[start] is not None:
            continue
        colors[start] = 0
        queue = [start]
        component: list[int] = []
        while queue:
            vertex = queue.pop()
            component.append(vertex)
            for neighbor in adjacency[vertex]:
                required = 1 - int(colors[vertex])
                if colors[neighbor] is None:
                    colors[neighbor] = required
                    queue.append(neighbor)
                elif colors[neighbor] != required:
                    alpha, beta = first_pair or (0, 0)
                    return OracleResult(
                        False,
                        conflict=OracleConflict(
                            alpha,
                            beta,
                            (),
                            "single-macro separation graph is not bipartite",
                        ),
                        conflict_pair_count=pair_count,
                    )
        components.append(tuple(sorted(component)))

    # Complementing every component at once is globally redundant, but distinct
    # component orientations can change recursive sharing.  Enumerate a bounded
    # deterministic prefix as required by Be in Listing 1.
    encodings: list[BooleanFunction] = []
    orientation_count = min(max_encodings, 1 << len(components))
    for mask in range(orientation_count):
        values = [int(value) for value in colors]
        for component_index, component in enumerate(components):
            if mask >> component_index & 1:
                for vertex in component:
                    values[vertex] ^= 1
        macro = BooleanFunction(tuple(support_variables), tuple(values)).normalized()
        if macro.canonical_id not in {item.canonical_id for item in encodings}:
            encodings.append(macro)
    if preferred_macros is not None and (len(components) > 1 or max_encodings < 2):
        # Preserve the legacy beam and add at most Be DC-aware encodings.
        encodings.extend(_dc_macro_encodings(
            tuple(support_variables), adjacency, preferred_macros, encodings,
            max_encodings,
        ))
    return OracleResult(
        True,
        tuple(encodings),
        conflict_pair_count=pair_count,
        reachable_code_count=len(groups),
    )


def _dc_macro_encodings(
    variables: tuple[str, ...],
    adjacency: Sequence[set[int]],
    preferred: Sequence[BooleanFunction],
    baseline: Sequence[BooleanFunction],
    budget: int,
) -> list[BooleanFunction]:
    """Find bounded completions without relaxing any conflict inequality.

    Projecting vertices imposes equalities on truth bits. Bipartite coloring
    of the quotient graph enforces these together with the original edges,
    preserving correlated component flips. Isolated vertices remain free.
    """
    seen = {f.canonical_id for f in baseline}
    pool: dict[str, BooleanFunction] = {}
    preferred_ids = {f.canonical_id for f in preferred}
    n = len(variables)
    edges = [(a, b) for a, neighbors in enumerate(adjacency)
             for b in sorted(neighbors) if a < b]

    def add(function: BooleanFunction) -> None:
        function = function.normalized()
        if function.canonical_id not in seen:
            pool[function.canonical_id] = function

    for function in preferred:
        if not set(function.variables).issubset(variables):
            continue
        positions = tuple(variables.index(v) for v in function.variables)
        values = [function.values[project_index(i, n, positions)]
                  for i in range(1 << n)]
        if all(values[a] != values[b] for a, b in edges):
            add(function)

    # Do not enumerate the exponential space of free component orientations.
    subsets = itertools.chain.from_iterable(
        itertools.combinations(range(n), size)
        for size in sorted(range(n), key=lambda size: (min(size, n - 1 - size), size))
    )
    differences = {a ^ b for a, b in edges}
    for positions in itertools.islice(subsets, max(32, 8 * budget)):
        kept_mask = sum(1 << (n - p - 1) for p in positions)
        if any(difference & kept_mask == 0 for difference in differences):
            continue  # This projection would merge an inequality's endpoints.
        projection = [project_index(i, n, positions) for i in range(1 << n)]
        graph: list[set[int]] = [set() for _ in range(1 << len(positions))]
        feasible = True
        for a, b in edges:
            left, right = projection[a], projection[b]
            if left == right:
                feasible = False
                break
            graph[left].add(right)
            graph[right].add(left)
        if not feasible:
            continue
        colors: list[int | None] = [None] * len(graph)
        for start in range(len(graph)):
            if colors[start] is not None:
                continue
            colors[start] = 0
            queue = [start]
            while queue and feasible:
                vertex = queue.pop()
                for neighbor in sorted(graph[vertex]):
                    required = 1 - int(colors[vertex])
                    if colors[neighbor] is None:
                        colors[neighbor] = required
                        queue.append(neighbor)
                    elif colors[neighbor] != required:
                        feasible = False
                        break
            if not feasible:
                break
        if feasible:
            reduced = tuple(variables[p] for p in positions)
            values = tuple(int(c) for c in colors)
            add(BooleanFunction(reduced, values))
            add(BooleanFunction(reduced, tuple(1 - c for c in values)))
    return sorted(pool.values(), key=lambda f: (
        f.canonical_id not in preferred_ids, f.support_size, f.canonical_id,
    ))[:budget]


def reconstruct_composition_values(
    target: BooleanFunction,
    direct_variables: Sequence[str],
    macros: Sequence[BooleanFunction],
) -> tuple[int, ...]:
    """Reconstruct G on reachable codes; choose zero for unreachable addresses."""
    result = code_characterization(target, direct_variables, macros)
    if not result.feasible:
        raise ValueError("cannot reconstruct composition for an infeasible structure")
    width = len(direct_variables) + len(macros)
    values = [0] * (1 << width)
    for index, output in enumerate(target.values):
        assignment = _assignment(target, index)
        code = 0
        for variable in direct_variables:
            code = (code << 1) | assignment[variable]
        for macro in macros:
            code = (code << 1) | macro.value_for(assignment)
        values[code] = output
    return tuple(values)


def build_joint_clauses(targets, direct_sets, supports, output_macros, *, complete=False):
    """Construct exact clauses on output-local domains with cached addresses.

    complete=True retains every clause, including empty clauses, for regression
    comparison. Production stops at the first structural contradiction.
    Witness rows always use the original joint variable order.
    """
    variables = tuple(sorted(set().union(*(set(t.variables) for t in targets))))
    offsets, offset = [], 0
    for support in supports:
        offsets.append(offset)
        offset += 1 << len(support)
    clauses, witness = set(), None
    counts = dict(conflict_pair_count=0, constructed_pair_count=0,
                  full_domain_rows=0, local_domain_rows=0, unique_observation_rows=0)
    for target_index, (target, direct, used) in enumerate(
        zip(targets, direct_sets, output_macros)
    ):
        domain = tuple(sorted(set(target.variables).union(direct, *(supports[r] for r in used))))
        positions = {name: i for i, name in enumerate(domain)}
        width = len(domain)
        direct_pos = tuple(positions[name] for name in direct)
        target_pos = tuple(positions[name] for name in target.variables)
        # Each macro address is projected once per local row, not once per pair.
        addresses = {r: tuple(offsets[r] + project_index(row, width,
                     tuple(positions[name] for name in supports[r]))
                     for row in range(1 << width)) for r in set(used)}
        groups = {}
        populations = {}
        for row in range(1 << width):
            code = project_index(row, width, direct_pos)
            value = target.values[project_index(row, width, target_pos)]
            signature = tuple(addresses[r][row] for r in used)
            groups.setdefault(code, ({}, {}))[value].setdefault(signature, row)
            populations.setdefault(code, [0, 0])[value] += 1
        counts['full_domain_rows'] += 1 << len(variables)
        counts['local_domain_rows'] += 1 << width
        counts['unique_observation_rows'] += sum(len(z) + len(o) for z, o in groups.values())
        multiplicity = 1 << (len(variables) - width)
        counts['conflict_pair_count'] += sum(z * o for z, o in populations.values()) * multiplicity ** 2
        for zeros, ones in groups.values():
            for left, alpha in zeros.items():
                for right, beta in ones.items():
                    counts['constructed_pair_count'] += 1
                    clause = tuple(sorted({(min(u, v), max(u, v))
                                          for u, v in zip(left, right) if u != v}))
                    clauses.add(clause)
                    if not clause and witness is None:
                        def lift(row):
                            result = 0
                            for name in variables:
                                result = (result << 1) | (assignment_bit(row, width, positions[name])
                                                         if name in positions else 0)
                            return result
                        witness = (lift(alpha), lift(beta), target_index)
                        if not complete:
                            return clauses, witness, counts
    return clauses, witness, counts


def solve_joint_macros(
    targets: Sequence[BooleanFunction],
    direct_sets: Sequence[Sequence[str]],
    support_sets: Sequence[Sequence[str]],
    output_macros: Sequence[Sequence[int]],
    *,
    max_encodings: int,
    max_search_nodes: int | None = None,
    diagnostics: dict[str, int | float] | None = None,
    fixed_macros: Mapping[int, BooleanFunction] | None = None,
) -> JointOracleResult:
    """Solve paper Eqs. (39)--(50) for arbitrary shared one-bit macros.

    Each unknown ``H_r(gamma)`` is a Boolean search variable.  Every target
    conflict pair yields a clause that is an OR of XOR terms, exactly Eq. (42).
    A deterministic DPLL search enumerates satisfying truth tables.  This is an
    exact bounded truth-table backend of the kind allowed by Sections 6.2/6.3;
    ``max_search_nodes`` makes it bounded-exact and raises instead of claiming
    UNSAT when the limit is reached.

    ``fixed_macros`` pins macro slots to known Boolean functions (e.g. an
    existing output signal offered for reuse): their truth bits are
    pre-assigned and the DPLL only searches the remaining macros.
    """
    if not targets:
        raise ValueError("joint oracle requires at least one target")
    if len(targets) != len(direct_sets) or len(targets) != len(output_macros):
        raise ValueError("one direct/macro connection set is required per output")
    if max_encodings <= 0:
        raise ValueError("max_encodings must be positive")

    build_started = time.perf_counter()
    if diagnostics is None:
        diagnostics = {}
    diagnostics.update(conflict_pair_count=0, constraint_count=0, search_nodes=0,
                       constraint_build_seconds=0.0, dpll_seconds=0.0)
    variables = tuple(sorted(set().union(*(set(t.variables) for t in targets))))
    position = {name: index for index, name in enumerate(variables)}
    n = len(variables)
    supports = tuple(tuple(support) for support in support_sets)
    if any(not set(support).issubset(position) for support in supports):
        raise ValueError("macro support is outside the joint target domain")
    if any(not set(direct).issubset(position) for direct in direct_sets):
        raise ValueError("direct input is outside the joint target domain")
    if any(any(r < 0 or r >= len(supports) for r in used) for used in output_macros):
        raise ValueError("output references an invalid macro slot")

    offsets: list[int] = []
    variable_count = 0
    for support in supports:
        offsets.append(variable_count)
        variable_count += 1 << len(support)
    clauses_set, first_structural_conflict, counts = build_joint_clauses(
        targets, direct_sets, supports, output_macros)
    diagnostics.update(counts)
    conflict_pairs = counts['conflict_pair_count']
    if first_structural_conflict is not None:
        alpha, beta, witness_target = first_structural_conflict
        build_seconds = time.perf_counter() - build_started
        diagnostics.update(constraint_count=len(clauses_set), constraint_build_seconds=build_seconds)
        return JointOracleResult(
            False, conflict=OracleConflict(alpha, beta, tuple(
                name for index, name in enumerate(variables)
                if assignment_bit(alpha, n, index) != assignment_bit(beta, n, index)),
                "conflict pair is indistinguishable by direct inputs and all connected macro supports",
                target_index=witness_target),
            conflict_pair_count=conflict_pairs, constraint_count=len(clauses_set),
            constraint_build_seconds=build_seconds)

    clauses = tuple(sorted(clauses_set, key=lambda c: (len(c), c)))
    build_seconds = time.perf_counter() - build_started
    diagnostics.update(conflict_pair_count=conflict_pairs, constraint_count=len(clauses),
                       constraint_build_seconds=build_seconds)
    dpll_started = time.perf_counter()
    occurrences = [0] * variable_count
    for clause in clauses:
        for left, right in clause:
            occurrences[left] += 1
            occurrences[right] += 1
    values: list[int | None] = [None] * variable_count
    # Complementing one whole macro never changes an XOR separation clause and
    # can be absorbed by every G_o.  Fix address zero to remove that symmetry.
    for offset in offsets:
        values[offset] = 0
    # Truth bits absent from every separation constraint are genuine don't-cares
    # and cannot affect feasibility or composition reconstruction.
    for index, count in enumerate(occurrences):
        if count == 0:
            values[index] = 0
    # Pinned macros (e.g. reuse of an existing output signal) override the
    # symmetry break and the don't-care default.
    if fixed_macros:
        for slot, function in fixed_macros.items():
            support = supports[slot]
            if tuple(function.variables) != tuple(support):
                raise ValueError(
                    f"pinned macro {slot} variables {function.variables} != support {support}"
                )
            base = offsets[slot]
            for pattern in range(1 << len(support)):
                assignment = {
                    name: assignment_bit(pattern, len(support), position)
                    for position, name in enumerate(support)
                }
                values[base + pattern] = function.value_for(assignment)

    solutions: list[tuple[BooleanFunction, ...]] = []
    search_nodes = 0

    def clause_state(clause: tuple[tuple[int, int], ...]) -> tuple[bool, bool]:
        possible = False
        for left, right in clause:
            lv, rv = values[left], values[right]
            if lv is not None and rv is not None:
                if lv != rv:
                    return True, True
            else:
                possible = True
        return False, possible

    def search() -> None:
        nonlocal search_nodes
        if len(solutions) >= max_encodings:
            return
        search_nodes += 1
        if max_search_nodes is not None and search_nodes > max_search_nodes:
            raise RuntimeError("joint functional oracle search-node limit reached")
        for clause in clauses:
            satisfied, possible = clause_state(clause)
            if not satisfied and not possible:
                return
        unassigned = [index for index, value in enumerate(values) if value is None]
        if not unassigned:
            encoding = tuple(
                BooleanFunction(
                    supports[r],
                    tuple(int(values[offsets[r] + pattern]) for pattern in range(1 << len(supports[r]))),
                ).normalized()
                for r in range(len(supports))
            )
            if tuple(item.canonical_id for item in encoding) not in {
                tuple(item.canonical_id for item in old) for old in solutions
            }:
                solutions.append(encoding)
            return
        variable = max(unassigned, key=lambda index: (occurrences[index], -index))
        for bit in (0, 1):
            values[variable] = bit
            search()
            values[variable] = None
            if len(solutions) >= max_encodings:
                return

    try:
        search()
    finally:
        dpll_seconds = time.perf_counter() - dpll_started
        diagnostics.update(search_nodes=search_nodes, dpll_seconds=dpll_seconds)
    return JointOracleResult(
        bool(solutions),
        tuple(solutions),
        conflict=(
            None
            if solutions
            else OracleConflict(
                *(first_structural_conflict[:2] if first_structural_conflict else (0, 0)),
                (),
                "joint XOR-separation constraints are UNSAT",
            )
        ),
        conflict_pair_count=conflict_pairs,
        constraint_count=len(clauses),
        search_nodes=search_nodes,
        constraint_build_seconds=build_seconds,
        dpll_seconds=dpll_seconds,
    )
