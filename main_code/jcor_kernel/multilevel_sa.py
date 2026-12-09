"""Multi-level LUT-network state for SA over free-node DAGs.

Unlike hybrid_sa.HybridV2SA, whose free nodes are pinned to PI-only
supports (a single level), the state here is a topological list of LUT
nodes whose fanins may reference PIs ('pi', i) or earlier nodes
('node', j) with j < the node's own index, so multi-level DAGs (e.g. the
known 31-LUT int2float solution with internal nodes feeding each other)
are representable.  Topological order makes acyclicity structural.

Bit conventions match hybrid_sa.py exactly:

- every signal is a 2^n-bit integer; bit v = value on input row v, and
  PI i occupies row bit n-1-i (assignment_bit / reuse_sa pi_bits);
- node truth tables are LSB-first: bit u of ``truth`` is the node's value
  when fanin p carries (u >> p) & 1 (HybridV2SA._support_masks order);
- per-output conflict is the signature conflict-mass of
  HybridV2SA._conflict_mass: group the rows by the observed signals'
  value combination; a group mixing target 0/1 contributes
  min(zeros, ones).

Outputs carry no truth table: each output lists the signals it observes,
and conflict 0 certifies that some root LUT realizes the target (the
table is derived from the row groups at export, as in
HybridV2SA.export_blif).  Cost counts unique (semantically distinct,
i.e. equal 2^n-bit value vectors) nontrivial nodes plus nontrivial
outputs; a signal is trivial when it is a constant or a PI buffer.
"""

from __future__ import annotations

import signal
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, wraps
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

from .blif_start import parse_blif
from .boolean import BooleanFunction, TruthTable, assignment_bit
from .network import Candidate, Signal, merge_nodes, topological_nodes
from . import ml_divisor_pools as whole_pools
from .ml_external_signals import ExternalSignal, external_nodes
_active_external_move = ContextVar("external_move", default="other")

FaninRef = tuple[str, int]  # ('pi', i) or ('node', j)


@dataclass
class MLNode:
    fanins: tuple[FaninRef, ...]  # ('pi', i) or ('node', k), k < own index
    truth: int  # 2^len(fanins) bits, LSB-first over the fanin order
    external: ExternalSignal | None = None  # immutable existing host source


@dataclass
class MLState:
    n_pis: int
    nodes: list[MLNode]  # topological order
    outputs: list[tuple[FaninRef, ...]]  # observation set per output
    targets: list[int]  # 2^n_pis-bit target per output
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    k: int = 6
    meta: dict = field(default_factory=dict)
    care_mask: int | None = None  # rows outside the mask are don't-care

    def __post_init__(self) -> None:
        if not self.input_names:
            self.input_names = tuple(f"x{i}" for i in range(self.n_pis))
        if not self.output_names:
            self.output_names = tuple(f"y{o}" for o in range(len(self.outputs)))


@dataclass
class _M5ConflictCache:
    """A conflict oracle scoped to one resupport call and one value vector."""

    state: MLState
    values: Sequence[int]
    care: int
    results: dict[tuple[int, tuple[int, ...]], int] = field(default_factory=dict)
    value_ids: dict[int, int] = field(default_factory=dict)
    profile: dict | None = None


_m5_cache: ContextVar[_M5ConflictCache | None] = ContextVar(
    "m5_conflict_cache", default=None
)


# Cone reconstruction has its own cache, invalidated at each evaluated epoch.
_cone_context: ContextVar[object | None] = ContextVar("cone_lns_context", default=None)

# ODC override for the care set.  ``move_odc_resupport`` sets this to
# ``spec_care & C_v`` so that every downstream consumer -- lazy witness search,
# exact mask splitting, and truth derivation -- automatically reads the widened
# don't-care set.  That single substitution is the whole semantic difference
# between M5-FP (function preserving) and M5-ODC (context preserving).
_odc_care: ContextVar[int | None] = ContextVar("odc_care", default=None)


def _effective_care(state: "MLState") -> int:
    """Care set for the move in flight: ODC override if present, else spec care."""
    override = _odc_care.get()
    if override is not None:
        return override
    return _full_mask(state) if state.care_mask is None else state.care_mask


def _profile_cone_greedy(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        context = _cone_context.get()
        if context is None:
            return function(*args, **kwargs)
        context.add("greedy_calls")
        with context.section("greedy"):
            return function(*args, **kwargs)
    return wrapped


class _SearchTimeout(Exception):
    """Cooperative deadline: discard unfinished rewrites, retain valid ones."""


_search_deadline: ContextVar[float | None] = ContextVar("ml_deadline", default=None)
_move_best: ContextVar[list | None] = ContextVar("ml_move_best", default=None)


def _check_deadline() -> None:
    deadline = _search_deadline.get()
    if deadline is not None and perf_counter() >= deadline:
        raise _SearchTimeout


@contextmanager
def _deadline_scope(deadline: float | None):
    parent = _search_deadline.get()
    effective = parent if deadline is None else (
        deadline if parent is None else min(parent, deadline))
    token = _search_deadline.set(effective)
    try:
        _check_deadline()
        yield
    finally:
        _search_deadline.reset(token)


def _retain_candidate(candidate: MLState, metric=None) -> None:
    """Only call after normalization and zero-conflict validation."""
    holder = _move_best.get()
    if holder is not None:
        metric = _m5_metrics(candidate) if metric is None else metric
        if holder[0] is None or metric < holder[1]:
            holder[:] = [candidate, metric]


def _bounded_move(function):
    @wraps(function)
    def bounded(*args, deadline=None, **kwargs):
        holder = [None, None]
        token = _move_best.set(holder)
        external_token = _active_external_move.set(function.__name__)
        try:
            with _deadline_scope(deadline):
                result = function(*args, **kwargs)
                return holder[0] if holder[0] is not None else result
        except _SearchTimeout:
            profile = kwargs.get("profile")
            if profile is not None:
                profile["timed_out"] = True
            return holder[0]
        finally:
            _move_best.reset(token)
            _active_external_move.reset(external_token)
    return bounded


# ---------------------------------------------------------------------------
# Invariants and bit-parallel evaluation.


def _check_ref(ref: FaninRef, limit: int, n_pis: int) -> None:
    if not isinstance(ref, tuple) or len(ref) != 2:
        raise ValueError(f"malformed fanin reference {ref!r}")
    kind, index = ref
    if kind == "pi":
        if not 0 <= index < n_pis:
            raise ValueError(f"PI reference out of range: {ref!r}")
    elif kind == "node":
        if not 0 <= index < limit:
            raise ValueError(
                f"node reference {ref!r} violates topological order (limit {limit})"
            )
    else:
        raise ValueError(f"unknown fanin kind {kind!r}")


def check_invariants(state: MLState, k: int | None = None) -> bool:
    """Raise ValueError on any structural violation; return True otherwise."""
    k = state.k if k is None else k
    if len(state.targets) != len(state.outputs):
        raise ValueError("targets and outputs length mismatch")
    rows = 1 << state.n_pis
    if state.care_mask is not None and not 0 <= state.care_mask < (1 << rows):
        raise ValueError("care mask is outside the input-row domain")
    for o, target in enumerate(state.targets):
        if not 0 <= target < (1 << rows):
            raise ValueError(f"target {o} is not a {rows}-bit value")
    expected = {e.host_id:e for e in state.meta.get("external_signals",())}
    actual = {n.external.host_id:n.external for n in state.nodes if n.external is not None}
    if expected != actual or len(actual) != sum(n.external is not None for n in state.nodes):
        raise ValueError("read-only external signal was changed or deleted")
    for j, node in enumerate(state.nodes):
        if node.external is not None:
            if node.fanins or node.truth != 0 or not 0 <= node.external.value < (1 << rows):
                raise ValueError("invalid external signal source")
        if len(node.fanins) > k:
            raise ValueError(f"node {j} has {len(node.fanins)} fanins > K={k}")
        if len(set(node.fanins)) != len(node.fanins):
            raise ValueError(f"node {j} has duplicate fanins")
        if node.truth >> (1 << len(node.fanins)):
            raise ValueError(
                f"node {j} truth table wider than 2^{len(node.fanins)} bits"
            )
        for ref in node.fanins:
            _check_ref(ref, j, state.n_pis)
    for o, observation in enumerate(state.outputs):
        if len(observation) > k or len(set(observation)) != len(observation):
            raise ValueError("output observation violates LUT fanin bound")
        for ref in observation:
            _check_ref(ref, len(state.nodes), state.n_pis)
    return True


@lru_cache(maxsize=32)
def _pi_values_cached(n: int) -> tuple[int, ...]:
    """bit v of entry i = PI i's value on input row v (row bit n-1-i)."""
    values = []
    for i in range(n):
        bits = 0
        shift = n - 1 - i
        for v in range(1 << n):
            if (v >> shift) & 1:
                bits |= 1 << v
        values.append(bits)
    return tuple(values)


def pi_values(n: int) -> list[int]:
    return list(_pi_values_cached(n))


def conflict_mass(signals: Sequence[int], target: int, full_mask: int,
                  care_mask: int | None = None) -> int:
    """Bit-parallel conflict mass, identical to HybridV2SA._conflict_mass.

    ``care_mask`` restricts the rows considered: groups are intersected with
    it, so don't-care rows never contribute to the mass.
    """
    _check_deadline()
    total = 0
    for sig in range(1 << len(signals)):
        group = full_mask
        for pos, bits in enumerate(signals):
            group &= bits if (sig >> pos) & 1 else (~bits & full_mask)
        if care_mask is not None:
            group &= care_mask
        ones = (target & group).bit_count()
        total += min(group.bit_count() - ones, ones)
    return total


def _node_value(truth: int, fanin_values: Sequence[int], full_mask: int) -> int:
    """OR the fanin-combination masks whose truth bit is set (LSB-first)."""
    value = 0
    t = truth & ((1 << (1 << len(fanin_values))) - 1)
    u = 0
    while t:
        if t & 1:
            mask = full_mask
            for pos, bits in enumerate(fanin_values):
                mask &= bits if (u >> pos) & 1 else (~bits & full_mask)
            value |= mask
        t >>= 1
        u += 1
    return value


def evaluate(state: MLState) -> tuple[list[int], list[int]]:
    """Return (values, conflicts).

    values[i] for i < n_pis is PI i's bitset; values[n_pis + j] is node j's.
    conflicts[o] is the signature conflict-mass of output o's observation
    set against its target.
    """
    _check_deadline()
    n = state.n_pis
    full_mask = (1 << (1 << n)) - 1
    values = pi_values(n)
    for node in state.nodes:
        _check_deadline()
        if node.external is not None:
            values.append(node.external.value)
            continue
        fanin_values = [
            values[ref[1]] if ref[0] == "pi" else values[n + ref[1]]
            for ref in node.fanins
        ]
        values.append(_node_value(node.truth, fanin_values, full_mask))
    conflicts = [
        conflict_mass(
            [
                values[ref[1]] if ref[0] == "pi" else values[n + ref[1]]
                for ref in observation
            ],
            state.targets[o],
            full_mask,
            state.care_mask,
        )
        for o, observation in enumerate(state.outputs)
    ]
    return values, conflicts


def canonicalize_polarity(state: MLState) -> MLState:
    """Absorb LUT-driven NOTs; preserve all consumers and exposed signals."""
    nodes = list(state.nodes)
    protected = {r[1] for obs in state.outputs for r in obs if r[0] == "node"}
    users = [[] for _ in nodes]
    for c,node in enumerate(nodes):
        for p,ref in enumerate(node.fanins):
            if ref[0] == 'node':
                users[ref[1]].append((c,p))
    changed = False
    for j,node in enumerate(nodes):
        if node.truth != 1 or len(node.fanins) != 1 or node.fanins[0][0] != 'node':
            continue
        src = node.fanins[0][1]
        driver = nodes[src]
        if driver.truth == 1 and len(driver.fanins) == 1:
            nodes[j] = MLNode(driver.fanins,2)
            changed = True
            continue
        if src in protected or len(driver.fanins) < 2:
            continue
        nodes[src] = MLNode(driver.fanins, driver.truth ^ ((1 << (1 << len(driver.fanins))) - 1))
        for c,p in users[src]:
            user = nodes[c]
            truth = sum(((user.truth >> (r ^ (1 << p))) & 1) << r for r in range(1 << len(user.fanins)))
            nodes[c] = MLNode(user.fanins, truth)
        changed = True
    if not changed:
        return state
    return MLState(state.n_pis, nodes, list(state.outputs), list(state.targets),
                   input_names=state.input_names, output_names=state.output_names,
                   k=state.k, meta=dict(state.meta), care_mask=state.care_mask)


def cost(state: MLState) -> int:
    """Unique nontrivial node count + nontrivial output count.

    Signals are identified semantically (equal 2^n-bit value vectors).
    A node is trivial when it is a constant or a PI buffer.  An output is
    trivial when it is consistent and its target already exists as a
    signal (wire); every other output needs one root LUT.
    """
    state = canonicalize_polarity(state)
    values, conflicts = evaluate(state)
    n = state.n_pis
    full_mask = (1 << (1 << n)) - 1
    care = full_mask if state.care_mask is None else state.care_mask
    values = [value & care for value in values]
    trivial = {0, care} | set(values[:n]) | {e.value & care for e in external_nodes(state).values()}
    node_cost = len(set(values[n:]) - trivial)
    available = trivial | set(values[n:])
    output_cost = sum(
        0 if conflicts[o] == 0 and (state.targets[o] & care) in available else 1
        for o in range(len(state.outputs))
    )
    return node_cost + output_cost


# ---------------------------------------------------------------------------
# Targets from specifications.


def target_bits(function: BooleanFunction, inputs: Sequence[str]) -> int:
    """2^n-bit target of one BooleanFunction under the given PI order."""
    n = len(inputs)
    bits = 0
    for v in range(1 << n):
        assignment = {
            name: assignment_bit(v, n, i) for i, name in enumerate(inputs)
        }
        if function.value_for(assignment):
            bits |= 1 << v
    return bits


def targets_from_table(table: TruthTable) -> list[int]:
    """One 2^n-bit target per output, in table.outputs order."""
    n = len(table.inputs)
    targets = [0] * len(table.outputs)
    for v, row in enumerate(table.rows):
        for o, value in enumerate(row):
            if value:
                targets[o] |= 1 << v
    return targets


# ---------------------------------------------------------------------------
# Importers.


def _cover_to_truth(fanin_count: int, cover: list[tuple[str, str]]) -> int:
    """Rebuild an LSB-first truth integer from BLIF .names cover rows.

    Cover pattern position p is fanin p (leftmost character = fanin 0);
    truth bit u (LSB-first) has fanin p = (u >> p) & 1.  A cover whose
    rows all carry outbit 0 denotes the OFF set (default 1); an empty
    cover is constant 0.
    """
    m = fanin_count
    default = 1 if cover and all(outbit == "0" for _, outbit in cover) else 0
    truth = ((1 << (1 << m)) - 1) if default else 0
    for pattern, outbit in cover:
        for u in range(1 << m):
            if all(
                char == "-" or ((u >> p) & 1) == int(char)
                for p, char in enumerate(pattern)
            ):
                if int(outbit):
                    truth |= 1 << u
                else:
                    truth &= ~(1 << u)
    return truth


def import_blif(
    blif_path: str | Path,
    targets: Sequence[int] | Mapping[str, int],
    k: int = 6,
) -> MLState:
    """Import a .names BLIF network as an MLState.

    ``targets`` is either one 2^n-bit integer per .outputs entry (same
    order) or a mapping from output name to target.  Every internal
    .names becomes an MLNode in topological order; buffers and constants
    are kept as (trivial, zero-cost) nodes so evaluation stays uniform.
    """
    inputs, outputs, raw_nodes = parse_blif(Path(blif_path))
    n = len(inputs)
    pi_index = {name: i for i, name in enumerate(inputs)}

    # Topological order over the .names DAG.
    index: dict[str, int] = {}
    mark: dict[str, int] = {}

    def visit(name: str) -> None:
        if name in index or name in pi_index:
            return
        if mark.get(name) == 1:
            raise ValueError(f"cycle in BLIF network at {name}")
        if name not in raw_nodes:
            raise ValueError(f"undriven net {name!r} in {blif_path}")
        mark[name] = 1
        fanins, _ = raw_nodes[name]
        for fanin in fanins:
            visit(fanin)
        mark[name] = 2
        index[name] = len(index)

    for name in raw_nodes:
        visit(name)

    nodes: list[MLNode] = [None] * len(index)  # type: ignore[list-item]
    for name, j in index.items():
        fanin_names, cover = raw_nodes[name]
        refs = tuple(
            ("pi", pi_index[f]) if f in pi_index else ("node", index[f])
            for f in fanin_names
        )
        nodes[j] = MLNode(refs, _cover_to_truth(len(refs), cover))

    def ref_of(name: str) -> FaninRef:
        if name in index:
            return ("node", index[name])
        if name in pi_index:
            return ("pi", pi_index[name])
        raise ValueError(f"output {name!r} is undriven in {blif_path}")

    state_outputs = [(ref_of(name),) for name in outputs]
    if isinstance(targets, Mapping):
        state_targets = [int(targets[name]) for name in outputs]
    else:
        if len(targets) != len(outputs):
            raise ValueError("targets length does not match .outputs")
        state_targets = [int(t) for t in targets]
    state = MLState(
        n,
        nodes,
        state_outputs,
        state_targets,
        input_names=tuple(inputs),
        output_names=tuple(outputs),
        k=k,
    )
    check_invariants(state, k)
    return state


def _drop_const_fanin(
    fanins: tuple[Signal, ...], values: tuple[int, ...], pos: int, const: int
) -> tuple[tuple[Signal, ...], tuple[int, ...]]:
    """Project out a constant fanin from an MSB-first LUT value tuple."""
    m = len(fanins)
    reduced = []
    for u in range(1 << (m - 1)):
        hi = u >> (m - 1 - pos)
        lo = u & ((1 << (m - 1 - pos)) - 1)
        old = (hi << (m - pos)) | (const << (m - 1 - pos)) | lo
        reduced.append(values[old])
    kept = tuple(f for q, f in enumerate(fanins) if q != pos)
    return kept, tuple(reduced)


def _truth_from_msb_values(values: Sequence[int], width: int) -> int:
    """MSB-first value tuple (network.py convention) -> LSB-first integer."""
    if width == 0:
        return int(values[0])
    truth = 0
    for v in range(1 << width):
        if values[v]:
            truth |= 1 << int(f"{v:0{width}b}"[::-1], 2)
    return truth


def import_candidates(
    candidates: Sequence[Candidate],
    targets: Sequence[int],
    inputs: Sequence[str],
    k: int = 6,
) -> MLState:
    """Import synthesizer Candidate networks (private multi-level cones).

    Candidate LUTNodes use canonical structural ids, so identical
    structures shared across cones are already deduplicated by
    merge_nodes; run merge_equivalent on the result for semantic
    (value-vector) dedup across structurally different nodes.
    """
    inputs = tuple(inputs)
    pi_index = {name: i for i, name in enumerate(inputs)}
    merged = merge_nodes(candidates)
    ordered = topological_nodes(merged)
    index = {node.node_id: j for j, node in enumerate(ordered)}

    nodes: list[MLNode] = []
    for node in ordered:
        fanins: tuple[Signal, ...] = node.fanins
        values: tuple[int, ...] = node.values
        # make_lut inlines constants, so const fanins should not occur;
        # project them out defensively.
        while any(fanin.kind == "const" for fanin in fanins):
            pos = next(
                p for p, fanin in enumerate(fanins) if fanin.kind == "const"
            )
            fanins, values = _drop_const_fanin(
                fanins, values, pos, int(fanins[pos].name)
            )
        refs = tuple(
            ("pi", pi_index[f.name])
            if f.kind == "input"
            else ("node", index[f.name])
            for f in fanins
        )
        nodes.append(MLNode(refs, _truth_from_msb_values(values, len(refs))))

    def ref_of(signal: Signal) -> FaninRef:
        if signal.kind == "node":
            return ("node", index[signal.name])
        if signal.kind == "input":
            return ("pi", pi_index[signal.name])
        raise ValueError(
            f"constant root {signal!r} cannot be an MLState output reference"
        )

    state = MLState(
        len(inputs),
        nodes,
        # A constant root observes no signal; conflict_mass over the empty
        # observation set is 0 exactly when the target is that constant.
        [
            () if candidate.root.kind == "const" else (ref_of(candidate.root),)
            for candidate in candidates
        ],
        [int(t) for t in targets],
        input_names=tuple(inputs),
        k=k,
    )
    check_invariants(state, k)
    return state


# ---------------------------------------------------------------------------
# Feasible start from the restricted synthesizer.


class _PerOutputTimeout(Exception):
    """Raised by the SIGALRM guard when one output exceeds its budget."""


@contextmanager
def _time_limit(seconds: float | None):
    """Wall-clock limit for one output's synthesis (main thread, POSIX)."""
    if seconds is None or not hasattr(signal, "SIGALRM"):
        yield
        return
    previous = signal.signal(
        signal.SIGALRM,
        lambda signum, frame: (_ for _ in ()).throw(_PerOutputTimeout()),
    )
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 1e-6))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def shannon_candidate(function: BooleanFunction, k: int) -> Candidate:
    """Guaranteed-feasible fallback cone: Shannon decomposition only.

    Runs the restricted engine with the structural beams shut off
    (structure_beam = shared_structure_beam = 0, shannon_beam = 1), so
    every level expands exactly one Shannon variable; cofactors shrink
    the support by at least one variable per level, hence
    max_depth = support + 1 always suffices.  Cost is worse than the
    searched cones, but the result always exists and is fast.
    """
    from .synthesizer import RecursiveICGGOMFD, SynthesisConfig

    function = function.normalized()
    config = SynthesisConfig(
        k=k,
        max_depth=function.support_size + 1,
        structure_beam=0,
        shared_structure_beam=0,
        shannon_beam=1,
    )
    engine = RecursiveICGGOMFD(config)
    options = engine._synthesize_function(function, config.max_depth)
    if not options:
        raise RuntimeError(
            f"Shannon fallback failed for function {function.short_id} "
            f"(support={function.support_size})"
        )
    return min(options, key=lambda c: (c.lut_count, c.depth, c.edge_count))


def feasible_start(
    functions: Sequence[BooleanFunction],
    inputs: Sequence[str],
    k: int = 6,
    max_depth: int = 4,
    config=None,
    per_output_timeout: float | None = None,
) -> MLState:
    """Per-output restricted synthesis merged into one multi-level state.

    Each output gets its private cone from
    RecursiveICGGOMFD._synthesize_function (best retained candidate), the
    cones are merged (canonical structural sharing via make_lut ids, then
    semantic value-vector dedup via merge_equivalent), and the result is
    a zero-conflict MLState.  The synthesizer's configuration defaults
    follow lut_num_para/icg-gomfd.json; pass ``config`` to override.

    With ``per_output_timeout`` (seconds), an output whose restricted
    search exceeds the budget — or that has no candidate at max_depth —
    falls back to a Shannon-only cone (worse cost, always feasible);
    affected output indices are recorded in state.meta["fallback_outputs"].
    """
    from .synthesizer import RecursiveICGGOMFD, SynthesisConfig

    inputs = tuple(inputs)
    if config is None:
        config = SynthesisConfig(k=k, max_depth=max_depth)
    engine = RecursiveICGGOMFD(config)
    normalized = [function.normalized() for function in functions]
    unique = {f.canonical_id: f for f in normalized}
    # Mimic RecursiveICGGOMFD.synthesize: the library enables the
    # shared-library macro family and preferred encodings across outputs.
    engine._library = tuple(
        sorted(unique.values(), key=lambda f: (f.support_size, f.canonical_id))
    )
    # Leaf outputs first, exactly like RecursiveICGGOMFD.synthesize: small
    # cones warm the memo and the restricted-DC LUT table, which makes the
    # large-support outputs dramatically cheaper.
    order = sorted(
        range(len(normalized)),
        key=lambda i: (normalized[i].support_size, normalized[i].canonical_id),
    )
    candidates: list[Candidate | None] = [None] * len(normalized)
    fallback_outputs: list[int] = []
    for i in order:
        function = normalized[i]
        try:
            with _time_limit(per_output_timeout):
                options = engine._synthesize_function(function, config.max_depth)
        except _PerOutputTimeout:
            options = ()
        if options:
            candidates[i] = options[0]
            continue
        if per_output_timeout is None:
            raise RuntimeError(
                f"no bounded decomposition for function {function.short_id} "
                f"(support={function.support_size}, depth={config.max_depth})"
            )
        candidates[i] = shannon_candidate(function, config.k)
        fallback_outputs.append(i)
    targets = [target_bits(function, inputs) for function in functions]
    state = import_candidates(candidates, targets, inputs, k=config.k)
    state, _ = merge_equivalent(state)
    _, conflicts = evaluate(state)
    if sum(conflicts) != 0:
        raise RuntimeError(
            f"feasible start has {sum(conflicts)} residual conflicts"
        )
    state.meta["fallback_outputs"] = fallback_outputs
    return state


# ---------------------------------------------------------------------------
# Equivalence merge move.


def _project_equal(truth: int, width: int, p: int, q: int) -> int:
    """Remove fanin q (LSB-first addressing), forcing bit q = bit p."""
    out = 0
    for u in range(1 << (width - 1)):
        old = 0
        for new_pos in range(width - 1):
            old_pos = new_pos if new_pos < q else new_pos + 1
            old |= ((u >> new_pos) & 1) << old_pos
        old = (old & ~(1 << q)) | (((old >> p) & 1) << q)
        out |= ((truth >> old) & 1) << u
    return out


def _dedupe_fanins(
    fanins: tuple[FaninRef, ...], truth: int
) -> tuple[tuple[FaninRef, ...], int]:
    """Collapse fanins that rewrote to the same reference."""
    fanin_list = list(fanins)
    seen: dict[FaninRef, int] = {}
    pos = 0
    while pos < len(fanin_list):
        ref = fanin_list[pos]
        if ref in seen:
            truth = _project_equal(truth, len(fanin_list), seen[ref], pos)
            fanin_list.pop(pos)
        else:
            seen[ref] = pos
            pos += 1
    return tuple(fanin_list), truth


def merge_equivalent(state: MLState) -> tuple[MLState, int]:
    """Merge semantically equivalent nodes (equal 2^n-bit value vectors).

    Each value group keeps the lowest-index node (or the PI when a node
    is a buffer); all references are rewritten, surviving constant-valued
    nodes are normalized to zero-fanin constants, dead nodes are swept,
    and the remainder is renumbered preserving topological order.
    Returns (new_state, n_merged) where n_merged counts nodes eliminated
    by equivalence (dead-only removals are not counted).
    """
    state = canonicalize_polarity(state)
    values, _ = evaluate(state)
    n = state.n_pis
    full_mask = (1 << (1 << n)) - 1
    care = full_mask if state.care_mask is None else state.care_mask
    keys = [value & care for value in values]
    rep: dict[int, FaninRef] = {}
    for i in range(n):
        rep.setdefault(keys[i], ("pi", i))
    node_rep: list[FaninRef] = []
    keep: list[bool] = []
    for j, node in enumerate(state.nodes):
        value = keys[n + j]
        if node.external is not None:
            rep.setdefault(value,("node",j))
            node_rep.append(("node",j));keep.append(True)
            continue
        existing = rep.get(value)
        if existing is None:
            rep[value] = ("node", j)
            node_rep.append(("node", j))
            keep.append(True)
        else:
            node_rep.append(existing)
            keep.append(False)
    n_merged = sum(1 for kept in keep if not kept)

    def rewrite(ref: FaninRef) -> FaninRef:
        return node_rep[ref[1]] if ref[0] == "node" else ref

    new_nodes: list[MLNode] = []
    for j, node in enumerate(state.nodes):
        if not keep[j]:
            continue
        if node.external is not None:
            new_nodes.append(node)
            continue
        fanins, truth = _dedupe_fanins(
            tuple(rewrite(ref) for ref in node.fanins), node.truth
        )
        value = keys[n + j]
        if value in (0, care):
            fanins, truth = (), (1 if value == care and care else 0)
        new_nodes.append(MLNode(fanins, truth))

    # Refs in new_nodes/new_outputs still use OLD node indices; sweep dead
    # nodes and renumber (old order is topological, so the filtered order
    # is too).  node_rep only maps to kept nodes or PIs, so every surviving
    # ('node', j) ref has keep[j] true.
    kept_old = [j for j in range(len(state.nodes)) if keep[j]]
    old_to_new = {old: new for new, old in enumerate(kept_old)}
    rewritten_fanin = {old: new_nodes[old_to_new[old]].fanins for old in kept_old}

    live_old: set[int] = set()

    def mark_old(j: int) -> None:
        if j in live_old:
            return
        live_old.add(j)
        for ref in rewritten_fanin[j]:
            if ref[0] == "node":
                mark_old(ref[1])

    new_outputs = [
        (rep[target & care],) if target & care in rep else (
            () if target & care in (0, care) else tuple(dict.fromkeys(rewrite(ref) for ref in obs)))
        for target, obs in zip(state.targets, state.outputs)
    ]
    for j,node in enumerate(state.nodes):
        if node.external is not None:mark_old(j)
    for obs in new_outputs:
        for ref in obs:
            if ref[0] == "node":
                mark_old(ref[1])

    final_nodes: list[MLNode] = []
    final_index: dict[int, int] = {}
    for old in kept_old:
        if old in live_old:
            final_index[old] = len(final_nodes)
            final_nodes.append(new_nodes[old_to_new[old]])

    def remap(ref: FaninRef) -> FaninRef:
        return ("node", final_index[ref[1]]) if ref[0] == "node" else ref

    result = MLState(
        state.n_pis,
        [
            MLNode(tuple(remap(ref) for ref in node.fanins), node.truth, node.external)
            for node in final_nodes
        ],
        [tuple(remap(ref) for ref in obs) for obs in new_outputs],
        list(state.targets),
        input_names=state.input_names,
        output_names=state.output_names,
        k=state.k,
        meta=dict(state.meta),
        care_mask=state.care_mask,
    )
    check_invariants(result, state.k)
    return result, n_merged


# ---------------------------------------------------------------------------
# BLIF export (zero-conflict states only), for round-trip checks.


def export_blif(state: MLState, path: str | Path, model_name: str = "multilevel") -> dict:
    """Write a zero-conflict state as a BLIF LUT network.

    Root tables are derived from the observation row groups (consistent
    because conflicts are zero); identity roots collapse to one-row
    aliases and constant targets use the BLIF constant conventions.
    """
    state, _ = merge_equivalent(state)
    values, conflicts = evaluate(state)
    if sum(conflicts) != 0:
        raise ValueError(f"state has {sum(conflicts)} residual conflicts")
    n = state.n_pis
    full_mask = (1 << (1 << n)) - 1
    care = full_mask if state.care_mask is None else state.care_mask
    # Generated node names must not collide with the port names.  This is not
    # hypothetical: a window extracted from a network that export_blif itself
    # produced has leaves named mln<j>, and those leaves become this state's
    # PIs, so "mln{j}" would name both a PI and a live internal node.
    from .ml_external_signals import used as used_external
    extra_inputs = used_external(state)
    _taken = set(state.input_names) | set(state.output_names) | {e.host_id for e in extra_inputs}
    _prefix = "mln"
    while any(f"{_prefix}{j}" in _taken for j in range(len(state.nodes))):
        _prefix += "x"
    node_name = [f"{_prefix}{j}" for j in range(len(state.nodes))]

    def value_of(ref: FaninRef) -> int:
        return values[ref[1]] if ref[0] == "pi" else values[n + ref[1]]

    # An output that is an identity alias of a single node adopts that
    # node: the LUT is emitted under the output's own name (like
    # network.write_blif does), so no artificial buffer .names appears.
    adopted: dict[int, int] = {}  # node index -> adopting output index
    for o, obs in enumerate(state.outputs):
        if (
            len(obs) == 1
            and obs[0][0] == "node"
            and state.nodes[obs[0][1]].external is None
            and (state.targets[o] ^ value_of(obs[0])) & care == 0
        ):
            adopted.setdefault(obs[0][1], o)

    def name_of(ref: FaninRef) -> str:
        if ref[0] == "pi":
            return state.input_names[ref[1]]
        j = ref[1]
        if state.nodes[j].external is not None:return state.nodes[j].external.host_id
        return state.output_names[adopted[j]] if j in adopted else node_name[j]

    lines: list[str] = [
        f".model {model_name}\n",
        ".inputs " + " ".join((*state.input_names,*(e.host_id for e in extra_inputs))) + "\n",
        ".outputs " + " ".join(state.output_names) + "\n",
    ]
    luts = 0

    def emit_rows(names: list[str], truth: int) -> None:
        m = len(names)
        for u in range(1 << m):
            if (truth >> u) & 1:
                pattern = "".join("1" if (u >> p) & 1 else "0" for p in range(m))
                lines.append(f"{pattern} 1\n")

    # Reachable nodes only.
    live: set[int] = set()

    def mark(j: int) -> None:
        if j in live:
            return
        live.add(j)
        for ref in state.nodes[j].fanins:
            if ref[0] == "node":
                mark(ref[1])

    for obs in state.outputs:
        for ref in obs:
            if ref[0] == "node":
                mark(ref[1])
    for j in sorted(live):
        node = state.nodes[j]
        if node.external is not None:continue
        fanin_names = [name_of(ref) for ref in node.fanins]
        lines.append(
            ".names " + " ".join(fanin_names + [name_of(("node", j))]) + "\n"
        )
        if not fanin_names:
            if node.truth & 1:
                lines.append("1\n")
            continue
        emit_rows(fanin_names, node.truth)
        if not (len(fanin_names) == 1 and node.truth == 2):
            luts += 1

    for o, obs in enumerate(state.outputs):
        out = state.output_names[o]
        if (
            len(obs) == 1
            and obs[0][0] == "node"
            and adopted.get(obs[0][1]) == o
        ):
            continue  # the LUT was already emitted under this output's name
        obs_values = [value_of(ref) for ref in obs]
        target = state.targets[o]
        if len(obs) == 1 and (target ^ value_of(obs[0])) & care == 0:
            lines.append(f".names {name_of(obs[0])} {out}\n1 1\n")
            continue
        # Root truth from the row groups (conflict 0 => consistent).
        truth = 0
        for sig in range(1 << len(obs_values)):
            group = full_mask
            for pos, bits in enumerate(obs_values):
                group &= bits if (sig >> pos) & 1 else (~bits & full_mask)
            if target & group & care:
                truth |= 1 << sig
        names = [name_of(ref) for ref in obs]
        if not names:
            lines.append(f".names {out}\n")
            if truth & 1:
                lines.append("1\n")
            continue
        if len(names) == 1 and truth == 2:
            lines.append(f".names {names[0]} {out}\n1 1\n")
            continue
        lines.append(".names " + " ".join(names + [out]) + "\n")
        emit_rows(names, truth)
        luts += 1
    lines.append(".end\n")
    Path(path).write_text("".join(lines))
    return dict(path=str(path), luts=luts, outputs=len(state.outputs))


# ---------------------------------------------------------------------------
# Optimization moves (ruin-and-recreate around feasible states).
#
# Acceptance discipline: a candidate is only ever committed when its total
# conflict is zero (intermediate broken states are explored, never landed
# on) and its cost strictly drops; cost-neutral side moves are taken with a
# small probability to escape plateaus.  Every accepted state goes through
# merge_equivalent (M1).


def _full_mask(state: MLState) -> int:
    return (1 << (1 << state.n_pis)) - 1


def _ref_value(state: MLState, values: Sequence[int], ref: FaninRef) -> int:
    return values[ref[1]] if ref[0] == "pi" else values[state.n_pis + ref[1]]


def _cones(state: MLState) -> list[set[int]]:
    """Per output, the set of node indices in its transitive fanin cone."""
    cones: list[set[int]] = []
    for obs in state.outputs:
        seen: set[int] = set()
        stack = [ref[1] for ref in obs if ref[0] == "node"]
        while stack:
            _check_deadline()
            j = stack.pop()
            if j in seen or state.nodes[j].external is not None:
                continue
            seen.add(j)
            stack.extend(
                ref[1] for ref in state.nodes[j].fanins if ref[0] == "node"
            )
        cones.append(seen)
    return cones


def _fanouts(state: MLState) -> list[int]:
    fanouts = [0] * len(state.nodes)
    for node in state.nodes:
        for ref in node.fanins:
            if ref[0] == "node":
                fanouts[ref[1]] += 1
    for obs in state.outputs:
        for ref in obs:
            if ref[0] == "node":
                fanouts[ref[1]] += 1
    return fanouts


def _pool_refs(
    state: MLState,
    *,
    exclude_nodes: set[int] = frozenset(),
    node_limit: int | None = None,
) -> list[FaninRef]:
    """Candidate signals: all PIs plus nodes (optionally index-bounded)."""
    limit = len(state.nodes) if node_limit is None else node_limit
    if state.meta.get("external_signals"):
        usage=state.meta.setdefault("external_usage",{})
        name=_active_external_move.get();usage[name]=usage.get(name,0)+1
    return [("pi", i) for i in range(state.n_pis)] + [
        ("node", j) for j in range(limit) if j not in exclude_nodes
    ]


def _conflict_of(
    state: MLState, values: Sequence[int], refs: Sequence[FaninRef], target: int
) -> int:
    _check_deadline()
    cache = _m5_cache.get()
    if cache is None or cache.state is not state or cache.values is not values:
        cone_context = _cone_context.get()
        if cone_context is not None:
            return cone_context.conflict(state, values, refs, target)
        return conflict_mass(
            [_ref_value(state, values, ref) for ref in refs], target,
            _full_mask(state), _effective_care(state),
        )
    if cache.profile is not None:
        cache.profile["conflict_calls"] += 1
    ids = []
    for ref in refs:
        value = _ref_value(state, values, ref) & cache.care
        if value not in cache.value_ids:
            cache.value_ids[value] = len(cache.value_ids)
        ids.append(cache.value_ids[value])
    key = (target & cache.care, tuple(sorted(set(ids))))
    cached = cache.results.get(key)
    if cached is not None:
        if cache.profile is not None:
            cache.profile["conflict_hits"] += 1
        return cached
    result = conflict_mass(
        [_ref_value(state, values, ref) for ref in refs], target,
        _full_mask(state), _effective_care(state),
    )
    cache.results[key] = result
    if cache.profile is not None:
        cache.profile["conflict_misses"] += 1
    return result


def _pi_cones(state: MLState) -> list[frozenset]:
    """Transitive PI support of every node."""
    cones: list[frozenset] = []
    for node in state.nodes:
        if node.external is not None:
            cones.append(frozenset(node.external.support));continue
        support: set[int] = set()
        for ref in node.fanins:
            support |= {ref[1]} if ref[0] == "pi" else set(cones[ref[1]])
        cones.append(frozenset(support))
    return cones


@lru_cache(maxsize=8192)
def _essential_support(n: int, target: int) -> frozenset:
    values = _pi_values_cached(n)
    full = (1 << (1 << n)) - 1
    return frozenset(
        i for i, bits in enumerate(values)
        if (target ^ (target >> (1 << (n - 1 - i)))) & (~bits & full)
    )


def _essential_pis(state: MLState, target: int) -> frozenset:
    _check_deadline()
    return _essential_support(state.n_pis, target)


def _derive_truth(
    state: MLState, values: Sequence[int], fanins: Sequence[FaninRef], target: int
) -> int:
    """LSB-first truth table of target over fanins (requires consistency).

    Under an ODC care override a support code that no cared row requires simply
    never sets its bit, so don't-care codes derive to 0 -- the first-version
    completion rule needs no extra code.
    """
    full_mask = _full_mask(state)
    care = _effective_care(state)
    obs = [_ref_value(state, values, ref) for ref in fanins]
    truth = 0
    for sig in range(1 << len(obs)):
        group = full_mask
        for pos, bits in enumerate(obs):
            group &= bits if (sig >> pos) & 1 else (~bits & full_mask)
        if target & group & care:
            truth |= 1 << sig
    return truth


@_profile_cone_greedy
def _greedy_fanins(
    state: MLState,
    values: Sequence[int],
    target: int,
    pool: Sequence[FaninRef],
    rng,
    restarts: int = 3,
    max_fanins: int | None = None,
    cover: frozenset | None = None,
    prefix: Sequence[FaninRef] = (),
    reuse_bonus: float = 0.0,
) -> tuple[int, tuple[FaninRef, ...]]:
    """Forward-selection fanin rebuild minimizing the conflict mass.

    Selection key is (conflict, -new_essential_coverage, -reuse): exactly
    the tie-break HybridV2SA.lns_rewrite uses, plus an optional reuse
    bias.  Conflict dominates; while essential PIs are uncovered,
    coverage gain breaks plateaus; reuse_bonus > 0 makes signals already
    feeding other nodes/outputs win conflict+coverage ties, so rebuilt
    cones gravitate toward shared intermediates.  ``prefix`` fanins seed
    every restart.  Returns (conflict, fanins).
    """
    cone_context = _cone_context.get()
    setup_started = perf_counter() if cone_context is not None else 0.0
    k = state.k if max_fanins is None else min(max_fanins, state.k)
    if cover is None:
        cover = (_essential_pis(state, target) if state.care_mask is None
                 else frozenset())
    cones = _pi_cones(state)
    fanouts = _fanouts(state) if reuse_bonus > 0 else None

    def cone_of(ref: FaninRef) -> frozenset:
        return frozenset({ref[1]}) if ref[0] == "pi" else cones[ref[1]]

    def reuse_of(ref: FaninRef) -> int:
        return 0 if ref[0] == "pi" else fanouts[ref[1]]

    prefix = tuple(prefix)
    if cone_context is not None:
        cone_context.add("greedy_setup_seconds", perf_counter() - setup_started)
        cone_context.add("greedy_pool_refs", len(pool))
    with cone_context.section("greedy_rank") if cone_context is not None else nullcontext():
        ranked = sorted(pool, key=lambda r: _conflict_of(state, values, [r], target))
    seeds: list[list[FaninRef]] = [list(prefix)]
    for ref in ranked[: max(0, restarts - 1)]:
        if ref not in prefix:
            seeds.append(list(prefix) + [ref])
    best = None
    best_key = None
    for seed in seeds:
        if cone_context is not None:
            cone_context.add("greedy_restarts_started")
        fanins = list(seed)
        while len(fanins) < k:
            covered: set[int] = set()
            for ref in fanins:
                covered |= cone_of(ref)
            cur_c = _conflict_of(state, values, fanins, target)
            if cur_c == 0 and cover <= covered:
                break
            uncovered = not (cover <= covered)
            pick = None
            pick_key = None
            for ref in pool:
                if ref in fanins:
                    continue
                c = _conflict_of(state, values, fanins + [ref], target)
                gain = len((cone_of(ref) & cover) - covered)
                if not uncovered and c >= cur_c:
                    continue  # covered: strict conflict improvements only
                key = (c, -gain, -reuse_of(ref) if reuse_bonus > 0 else 0)
                if pick_key is None or key < pick_key:
                    pick_key, pick = key, ref
            if pick is None:
                break
            fanins.append(pick)
        # Prune redundant fanins (never dropping essential coverage).
        improved = True
        while improved:
            improved = False
            for ref in list(fanins):
                trial = [x for x in fanins if x != ref]
                trial_cover: set[int] = set()
                for x in trial:
                    trial_cover |= cone_of(x)
                if cover <= trial_cover and _conflict_of(
                    state, values, trial, target
                ) <= _conflict_of(state, values, fanins, target):
                    fanins = trial
                    improved = True
        c = _conflict_of(state, values, fanins, target)
        key = (
            c,
            len(fanins),
            -sum(reuse_of(ref) for ref in fanins) if reuse_bonus > 0 else 0,
        )
        if best_key is None or key < best_key:
            best_key = key
            best = (c, tuple(fanins))
        if cone_context is not None:
            cone_context.add("greedy_restarts_completed")
    assert best is not None
    return best


def _sweep_observations(state: MLState) -> MLState:
    """Sweep from actual observations before semantic output aliasing.

    A detached output root must not resurrect itself via merge_equivalent's
    target-value lookup. Shared roots and dependencies of new divisors survive.
    """
    live = set().union(*_cones(state)) | set(external_nodes(state)) if state.outputs else set()
    order = sorted(live)
    remap = {old: new for new, old in enumerate(order)}
    def ref(r):
        return ('node', remap[r[1]]) if r[0] == 'node' else r
    return MLState(state.n_pis,
        [MLNode(tuple(ref(r) for r in state.nodes[j].fanins), state.nodes[j].truth, state.nodes[j].external)
         for j in order],
        [tuple(ref(r) for r in obs) for obs in state.outputs], list(state.targets),
        input_names=state.input_names, output_names=state.output_names, k=state.k,
        meta=dict(state.meta), care_mask=state.care_mask)


def _materialize_output_roots(state: MLState, values, *, exclude_output=None,
                              limit=6) -> MLState:
    """Expose up to limit implicit, already-paid output LUTs as real signals.

    This changes representation only, never care or output functions. Existing
    node/PI aliases need no new node. Other roots remain implicit when capped.
    """
    nodes, outputs = list(state.nodes), list(state.outputs)
    care = _effective_care(state)
    count = 0
    for o, obs in enumerate(state.outputs):
        _check_deadline()
        if o == exclude_output or count >= limit:
            continue
        if (not obs or (len(obs) == 1 and
                not ((_ref_value(state, values, obs[0]) ^ state.targets[o]) & care))):
            continue
        if _conflict_of(state, values, obs, state.targets[o]):
            continue
        outputs[o] = (('node', len(nodes)),)
        nodes.append(MLNode(obs, _derive_truth(state, values, obs, state.targets[o])))
        count += 1
    if not count:
        return state
    return MLState(state.n_pis, nodes, outputs, list(state.targets),
        input_names=state.input_names, output_names=state.output_names, k=state.k,
        meta=dict(state.meta), care_mask=state.care_mask)


def _output_reuse_supports(state, values, target, pool, rng, profile=None,
                           *, root_limit=6, pair_limit=6):
    """Bounded single/pair output-root seeds using the existing fanin solver.

    Pair seeds are independent of single-seed success. There is no failure
    cache: budget exhaustion never becomes an infeasibility claim.
    """
    p = profile if profile is not None else {}
    supports = []
    parent = _search_deadline.get()
    until = None if parent is None else perf_counter() + .2 * max(0, parent-perf_counter())
    try:
        with _deadline_scope(until):
            allowed = set(pool)
            care = _effective_care(state)
            roots = {obs[0] for o, obs in enumerate(state.outputs)
                     if len(obs) == 1 and obs[0] in allowed and obs[0][0] == 'node'
                     and not ((_ref_value(state, values, obs[0]) ^ state.targets[o]) & care)}
            fanouts = _fanouts(state)
            ranked = sorted(roots, key=lambda r: (
                _conflict_of(state, values, (r,), target), -fanouts[r[1]], r[1]))
            # Retain a mix of functional rank and structural reuse, even when every
            # individual root has zero marginal conflict reduction (e.g. XOR).
            selected = ranked[:max(1, root_limit - 2)]
            for r in sorted(roots, key=lambda r: (-fanouts[r[1]], r[1])):
                if len(selected) >= root_limit:
                    break
                if r not in selected:
                    selected.append(r)
            pairs = list(combinations(selected, 2))
            pairs.sort(key=lambda pair: _conflict_of(state, values, pair, target))
            seeds = [(r,) for r in selected] + pairs[:pair_limit]
            p['reuse_roots'] = len(roots)
            seen = set()
            for seed in seeds:
                _check_deadline()
                label = 'reuse_pair_attempts' if len(seed) == 2 else 'reuse_single_attempts'
                p[label] = p.get(label, 0) + 1
                c, support = _greedy_fanins(state, values, target, pool, rng,
                    restarts=1, prefix=seed, reuse_bonus=1.0)
                key = frozenset(support)
                if c == 0 and key not in seen:
                    seen.add(key)
                    p['reuse_feasible'] = p.get('reuse_feasible', 0) + 1
                    supports.append(support)
    except _SearchTimeout:
        p['reuse_budget_exhausted'] = True
    return supports


@_bounded_move
def move_rewire_output(state: MLState, o: int, rng, restarts: int = 3,
                       reuse_bonus: float = 0.0, *, repair: bool = True,
                       output_reuse: bool = True, profile: dict | None = None,
                       cones: Sequence[set[int]] | None = None):
    """M3: re-select output o's observation set from the full signal pool.

    Returns a new state (conflict of o is 0), or None when the greedy
    rebuild cannot realize o or does not change anything.
    """
    if repair:
        return _rewire_output_repaired(state, o, rng, restarts, reuse_bonus,
                                       output_reuse, profile, cones)
    values, _ = evaluate(state)
    pool = _pool_refs(state)
    c, fanins = _greedy_fanins(state, values, state.targets[o], pool, rng,
                               restarts, reuse_bonus=reuse_bonus)
    if c > 0 or tuple(fanins) == tuple(state.outputs[o]):
        return None
    new_outputs = list(state.outputs)
    new_outputs[o] = tuple(fanins)
    result = MLState(
        state.n_pis, list(state.nodes), new_outputs, list(state.targets),
        input_names=state.input_names, output_names=state.output_names,
        k=state.k, meta=dict(state.meta), care_mask=state.care_mask,
    )
    check_invariants(result)
    return result


def _rewire_output_repaired(state, o, rng, restarts, reuse_bonus, output_reuse, profile, cones):
    p = profile if profile is not None else {}
    original = state
    values, conflicts = evaluate(state)
    base = _m5_metrics(state)
    cones = _cones(state) if cones is None else cones
    external = set().union(*(c for i, c in enumerate(cones) if i != o))
    private = cones[o] - external
    p['release_potential'] = len(private)
    # A shared single root cannot be released by changing only its port.
    # Implicit roots remain eligible for equal-area depth improvements.
    own = (state.outputs[o][0] if len(state.outputs[o]) == 1
           and not ((_ref_value(state, values, state.outputs[o][0]) ^ state.targets[o])
                    & _effective_care(state)) else None)
    if own is not None and own[0] == 'node' and not private and not conflicts[o]:
        p['outcome'] = 'shared_root_no_release'
        return None
    if output_reuse:
        state = _materialize_output_roots(state, values, exclude_output=o)
        values, _ = evaluate(state)
    pool = [r for r in _pool_refs(state) if r != own]
    best, best_metric = None, None
    seen = set()
    def consider(support):
        nonlocal best, best_metric
        _check_deadline()
        key = frozenset(support)
        if key in seen:
            return
        seen.add(key)
        p['candidates'] = p.get('candidates', 0) + 1
        if key == frozenset(state.outputs[o]):
            p['trivial_reselection'] = p.get('trivial_reselection', 0) + 1
            return
        if _conflict_of(state, values, support, state.targets[o]):
            return
        p['feasible'] = p.get('feasible', 0) + 1
        outputs = list(state.outputs); outputs[o] = tuple(support)
        candidate = MLState(state.n_pis, list(state.nodes), outputs, list(state.targets),
            input_names=state.input_names, output_names=state.output_names, k=state.k,
            meta=dict(state.meta), care_mask=state.care_mask)
        candidate = _sweep_observations(candidate)
        candidate, _ = merge_equivalent(candidate)
        check_invariants(candidate)
        if any(evaluate(candidate)[1]):
            p['validation_failed'] = p.get('validation_failed', 0) + 1
            return
        metric = _m5_metrics(candidate)
        changed = candidate.nodes != original.nodes or candidate.outputs != original.outputs
        if (metric <= base and changed) or any(conflicts):
            if best_metric is None or metric < best_metric:
                best, best_metric = candidate, metric
                _retain_candidate(candidate, metric)
                p['outcome'] = 'improved' if metric < base else 'neutral_rewire'
                p['delta_lut'] = base[0] - metric[0]
        else:
            p['normalized_no_gain'] = p.get('normalized_no_gain', 0) + 1
    if output_reuse:
        for support in _output_reuse_supports(state, values, state.targets[o], pool, rng, p):
            consider(support)
    c, fanins = _greedy_fanins(state, values, state.targets[o], pool, rng,
                             restarts, reuse_bonus=reuse_bonus)
    if c == 0:
        consider(fanins)
    else:
        p['function_not_found'] = True
    if best is None:
        p.setdefault('outcome', 'normalized_no_gain' if p.get('feasible') else 'search_no_solution')
    return best


def _mixed_rows(
    state: MLState, values: Sequence[int], fanins: Sequence[FaninRef], target: int
) -> int:
    """Rows lying in fanin-signature groups that mix target 0 and 1."""
    full_mask = _full_mask(state)
    obs = [_ref_value(state, values, ref) for ref in fanins]
    mixed = 0
    for g in range(1 << len(obs)):
        gmask = full_mask if state.care_mask is None else state.care_mask
        for pos, bits in enumerate(obs):
            gmask &= bits if (g >> pos) & 1 else (~bits & full_mask)
        if (gmask & target) and (gmask & ~target & full_mask):
            mixed |= gmask
    return mixed


def _build_split_node(
    state: MLState,
    values: Sequence[int],
    fanins: Sequence[FaninRef],
    split_support: Sequence[FaninRef],
    target: int,
) -> MLNode | None:
    """Node over split_support carrying the residual target on mixed rows.

    The residual is target restricted to rows where fanins is conflicted;
    realizing it exactly over split_support (conflict 0) guarantees that
    fanins + new node separate every conflict pair, so the joint conflict
    is 0.  Returns None when the residual is not expressible over
    split_support.
    """
    full_mask = _full_mask(state)
    residual = target & _mixed_rows(state, values, fanins, target)
    if _conflict_of(state, values, split_support, residual) != 0:
        return None
    return MLNode(
        tuple(split_support), _derive_truth(state, values, split_support, residual)
    )


@_bounded_move
def move_cone_lns(
    state: MLState,
    o: int,
    rng,
    max_release: int = 5,
    max_new: int = 2,
    restarts: int = 3,
    reuse_bonus: float = 0.0,
    *, profile: dict | None = None, cache_enabled: bool = True,
    cones: Sequence[set[int]] | None = None, exact_h: bool = False,
):
    """M2: random private-cone release and rebuild, with a state-local cache.

    The search neighborhood and restart policy are unchanged. Cached values
    never cross reconstructed state epochs; M5's cache remains independent.
    'cones' may reuse optimize()'s immediately preceding output-selection
    analysis of this very state.
    """
    from .ml_cone import rebuild
    candidate = rebuild(state, o, rng, max_release, max_new, restarts, reuse_bonus,
                        profile=profile, cache_enabled=cache_enabled, cones=cones)
    if exact_h and max_new >= 1:
        if candidate is not None:
            normalized, _ = merge_equivalent(_sweep_observations(candidate))
            if cost(normalized) < cost(state):
                return normalized
        from .ml_single_rebuild import rebuild as single_rebuild
        improved = single_rebuild(state, o, max_release, profile)
        if improved is not None:
            return improved
    return candidate


@_bounded_move
def move_delete_node(state: MLState, j: int, rng):
    """M4: eliminate node j by re-expressing every consumer without it.

    Node consumers keep their exact value vector (re-derived truth over
    replacement fanins, topologically valid: replacements come from PIs
    or earlier nodes); output consumers are re-wired greedily.  Returns
    None when any consumer cannot be re-expressed.
    """
    return _delete_nodes(state, {j}, rng)


@_bounded_move
def move_joint_delete(state: MLState, j: int, k: int, rng):
    """Rebuild all consumers while excluding both released nodes at once."""
    return _delete_nodes(state, {j,k}, rng)


def _delete_nodes(state, removed, rng):
    n = state.n_pis
    values, _ = evaluate(state)
    full_mask = _full_mask(state)
    if any(state.nodes[j].external is not None for j in removed):return None
    removed_refs = {('node',j) for j in removed}
    new_nodes = list(state.nodes)
    # Node consumers (all at indices > j by topological order).
    for c in range(min(removed)+1, len(state.nodes)):
        node = state.nodes[c]
        if c in removed or not removed_refs.intersection(node.fanins):
            continue
        kept = [ref for ref in node.fanins if ref not in removed_refs]
        target_c = values[n + c]
        if _conflict_of(state, values, kept, target_c) != 0:
            pool = [
                ref
                for ref in _pool_refs(state, exclude_nodes=removed, node_limit=c)
                if ref not in kept
            ]
            # Greedy re-fanin preserving the exact value vector.
            c_new, grown = _greedy_fanins(
                state, values, target_c, pool, rng, restarts=2, prefix=kept
            )
            if c_new != 0:
                return None
            kept = list(grown)
        new_nodes[c] = MLNode(
            tuple(kept), _derive_truth(state, values, kept, target_c)
        )
    # Output consumers.
    new_outputs = list(state.outputs)
    for o, obs in enumerate(state.outputs):
        if not removed_refs.intersection(obs):
            continue
        pool = _pool_refs(state, exclude_nodes=removed)
        c, fanins = _greedy_fanins(state, values, state.targets[o], pool, rng)
        if c > 0:
            return None
        new_outputs[o] = tuple(fanins)
    result = MLState(
        n, new_nodes, new_outputs, list(state.targets),
        input_names=state.input_names, output_names=state.output_names,
        k=state.k, meta=dict(state.meta), care_mask=state.care_mask,
    )
    check_invariants(result)
    return result


def _move_resupport_local(state: MLState, j: int, rng):
    """M5: re-select node j's fanins while preserving its exact value vector.

    Candidate edits: drop one fanin, or flatten a node fanin into that
    fanin's own fanins (which can orphan the fanin node entirely).  The
    new truth table is derived from the row groups, so every downstream
    conflict is unchanged by construction.
    """
    n = state.n_pis
    values, _ = evaluate(state)
    target_j = values[n + j]
    node = state.nodes[j]
    options: list[tuple[FaninRef, ...]] = []
    for ref in node.fanins:
        dropped = tuple(x for x in node.fanins if x != ref)
        if dropped and _conflict_of(state, values, dropped, target_j) == 0:
            options.append(dropped)
    for ref in node.fanins:
        if ref[0] != "node":
            continue
        flat = tuple(
            dict.fromkeys(
                tuple(x for x in node.fanins if x != ref)
                + state.nodes[ref[1]].fanins
            )
        )
        if (
            len(flat) <= state.k
            and flat != node.fanins
            and _conflict_of(state, values, flat, target_j) == 0
        ):
            options.append(flat)
    if not options:
        return None
    fanins = options[rng.randrange(len(options))]
    new_nodes = list(state.nodes)
    new_nodes[j] = MLNode(fanins, _derive_truth(state, values, fanins, target_j))
    result = MLState(
        n, new_nodes, list(state.outputs), list(state.targets),
        input_names=state.input_names, output_names=state.output_names,
        k=state.k, meta=dict(state.meta), care_mask=state.care_mask,
    )
    check_invariants(result)
    return result


def _m5_reorder(state: MLState, nodes: list[MLNode]) -> MLState | None:
    """Topologically reorder a rewrite that may use later independent nodes."""
    order: list[int] = []
    mark = [0] * len(nodes)

    def visit(j: int) -> bool:
        if mark[j] == 1:
            return False
        if mark[j] == 2:
            return True
        mark[j] = 1
        for ref in nodes[j].fanins:
            if ref[0] == "node" and not visit(ref[1]):
                return False
        mark[j] = 2
        order.append(j)
        return True

    if not all(visit(j) for j in range(len(nodes))):
        return None
    remap = {old: new for new, old in enumerate(order)}

    def rewrite(ref: FaninRef) -> FaninRef:
        return ("node", remap[ref[1]]) if ref[0] == "node" else ref

    result = MLState(
        state.n_pis,
        [MLNode(tuple(rewrite(ref) for ref in nodes[j].fanins), nodes[j].truth, nodes[j].external)
         for j in order],
        [tuple(rewrite(ref) for ref in obs) for obs in state.outputs],
        list(state.targets), input_names=state.input_names,
        output_names=state.output_names, k=state.k,
        meta=dict(state.meta), care_mask=state.care_mask)
    check_invariants(result)
    return result


def _m5_exact_sets(state: MLState, values: Sequence[int], target: int,
                   pool: Sequence[FaninRef], max_states: int = 50000,
                   max_solutions: int = 256,
                   profile: dict | None = None,
                   beam_width: int | None = None,
                   divisor_prior: Mapping[FaninRef, tuple[int, ...]] | None = None
                   ) -> list[tuple[FaninRef, ...]]:
    """Find K-feasible supports by splitting cared-row masks on lazy witnesses.

    Each group contains rows with the same observations from chosen divisors.
    A mixed-target group supplies a zero/one witness that every completion
    must separate. No zero-row x one-row pair universe is materialized.
    The existing state/solution limits still bound runtime and completeness.
    """
    care = _effective_care(state)
    zero_rows = care & ~target
    one_rows = care & target
    if profile is not None:
        profile.update(exact_rows=care.bit_count(), exact_states=0,
                       exact_witnesses=0, exact_solutions=0,
                       exact_limited=False)
    if not zero_rows or not one_rows:
        if profile is not None:
            profile["exact_solutions"] = 1
        return [()]

    fanouts = _fanouts(state)
    roots = {ref for obs in state.outputs for ref in obs}

    def preference(ref: FaninRef) -> tuple[int, int, int]:
        return (int(ref in roots),
                fanouts[ref[1]] if ref[0] == "node" else 0, -ref[1])

    # Equal functions on cared rows have the same separating power.
    distinct: dict[int, FaninRef] = {}
    for ref in pool:
        value = _ref_value(state, values, ref) & care
        old = distinct.get(value)
        if old is None or preference(ref) > preference(old):
            distinct[value] = ref

    # This count equals the old pair-bitset cover size, but takes only four
    # row-mask intersections rather than building one bit per conflicting pair.
    zero_count = zero_rows.bit_count()
    one_count = one_rows.bit_count()
    entries: list[tuple[FaninRef, int, int]] = []
    for value, ref in distinct.items():
        zero_ones = (value & zero_rows).bit_count()
        one_ones = (value & one_rows).bit_count()
        coverage = (zero_ones * (one_count - one_ones)
                    + (zero_count - zero_ones) * one_ones)
        if coverage:
            entries.append((ref, value, coverage))
    entries.sort(key=lambda item: (preference(item[0]), item[2]),
                 reverse=True)
    refs = [ref for ref, _, _ in entries]
    masks = [value for _, value, _ in entries]
    if not refs:
        return []
    if beam_width is not None:
        return _m5_beam_search(
            state, refs, masks, target, care, max_states, max_solutions,
            beam_width, divisor_prior or {}, profile,
        )
    # For very small row spaces, preserve the old most-constrained-witness
    # choice without building a pair universe. Larger cases use one lazy
    # witness from the first mixed observation group.
    row_codes: list[int] | None = None
    if state.n_pis <= 7:
        row_codes = [0] * (1 << state.n_pis)
        for i, value in enumerate(masks):
            bits = value
            while bits:
                bit = bits & -bits
                row_codes[bit.bit_length() - 1] |= 1 << i
                bits ^= bit

    solutions: list[tuple[FaninRef, ...]] = []
    visited = 0

    def search(groups: tuple[int, ...], available: int,
               chosen: tuple[int, ...]) -> None:
        nonlocal visited
        _check_deadline()
        if visited >= max_states or len(solutions) >= max_solutions:
            if profile is not None:
                profile["exact_limited"] = True
                profile["limit_reason"] = ("states" if visited >= max_states else "solutions")
            return
        visited += 1
        mixed = [(group & zero_rows, group & one_rows)
                 for group in groups
                 if group & zero_rows and group & one_rows]
        if not mixed:
            solutions.append(tuple(refs[i] for i in chosen))
            return
        if len(chosen) >= state.k:
            return

        # Unresolved pair count and each divisor's marginal gain are
        # calculated from row masks, without constructing those pairs.
        unresolved = sum(z.bit_count() * o.bit_count() for z, o in mixed)
        gains = [0] * len(refs)
        best_gain = 0
        remaining = available
        while remaining:
            bit = remaining & -remaining
            i = bit.bit_length() - 1
            value = masks[i]
            gain = 0
            for zeros, ones in mixed:
                z1 = (zeros & value).bit_count()
                o1 = (ones & value).bit_count()
                gain += (z1 * (ones.bit_count() - o1)
                         + (zeros.bit_count() - z1) * o1)
            gains[i] = gain
            best_gain = max(best_gain, gain)
            remaining ^= bit
        slots = state.k - len(chosen)
        if not best_gain or (unresolved + best_gain - 1) // best_gain > slots:
            return

        # One contradictory row pair is a sound branching constraint:
        # every feasible completion must select a divisor that separates it.
        if row_codes is None:
            zeros, ones = mixed[0]
            z = (zeros & -zeros).bit_length() - 1
            o = (ones & -ones).bit_length() - 1
            choices = 0
            remaining = available
            while remaining:
                bit = remaining & -remaining
                i = bit.bit_length() - 1
                if ((masks[i] >> z) ^ (masks[i] >> o)) & 1:
                    choices |= bit
                remaining ^= bit
        else:
            best_key = (len(refs) + 1, 1 << state.n_pis, 1 << state.n_pis)
            choices = 0
            for zeros, ones in mixed:
                z_bits = zeros
                while z_bits:
                    z_bit = z_bits & -z_bits
                    z = z_bit.bit_length() - 1
                    o_bits = ones
                    while o_bits:
                        o_bit = o_bits & -o_bits
                        o = o_bit.bit_length() - 1
                        options = (row_codes[z] ^ row_codes[o]) & available
                        key = (options.bit_count(), z, o)
                        if key < best_key:
                            best_key, choices = key, options
                        o_bits ^= o_bit
                    z_bits ^= z_bit
        if profile is not None:
            profile["exact_witnesses"] += 1
        branch: list[int] = []
        remaining = choices
        while remaining:
            bit = remaining & -remaining
            i = bit.bit_length() - 1
            branch.append(i)
            remaining ^= bit
        branch.sort(key=lambda i: (gains[i], preference(refs[i])),
                    reverse=True)
        tried = 0
        for i in branch:
            bit = 1 << i
            value = masks[i]
            refined: list[int] = []
            for group in groups:
                low = group & ~value
                high = group & value
                if low:
                    refined.append(low)
                if high:
                    refined.append(high)
            search(tuple(refined), available & ~tried & ~bit,
                   chosen + (i,))
            tried |= bit
            if visited >= max_states or len(solutions) >= max_solutions:
                if profile is not None:
                    profile["exact_limited"] = True
                break

    try:
        search((care,), (1 << len(refs)) - 1, ())
    except _SearchTimeout:
        if profile is not None:
            profile["timed_out"] = True
            profile["exact_limited"] = True
    if profile is not None:
        profile["exact_states"] = visited
        profile["exact_solutions"] = len(solutions)
    return solutions


def _m5_beam_search(
    state: MLState, refs: Sequence[FaninRef], masks: Sequence[int],
    target: int, care: int, max_states: int, max_solutions: int,
    beam_width: int, divisor_prior: Mapping[FaninRef, tuple[int, ...]],
    profile: dict | None,
) -> list[tuple[FaninRef, ...]]:
    """Bounded conflict-witness beam over the same row-mask core as exact M5.

    A width limit can discard feasible supports; this is deliberately a
    heuristic mode. Every returned support is still functionally checked.
    """
    if beam_width < 1:
        raise ValueError("M5 beam width must be positive")
    zero_rows = care & ~target
    one_rows = care & target
    frontier = [((care,), (1 << len(refs)) - 1, ())]
    solutions: list[tuple[FaninRef, ...]] = []
    priors = [divisor_prior.get(ref, ()) for ref in refs]
    visited = 0
    truncated = False
    limited = False

    def mixed_of(groups: Sequence[int]) -> list[tuple[int, int]]:
        return [(group & zero_rows, group & one_rows)
                for group in groups
                if group & zero_rows and group & one_rows]

    def mass_of(mixed: Sequence[tuple[int, int]]) -> int:
        return sum(min(zeros.bit_count(), ones.bit_count())
                   for zeros, ones in mixed)

    try:
        for _depth in range(state.k + 1):
            children = []
            for groups, available, chosen in frontier:
                _check_deadline()
                if visited >= max_states or len(solutions) >= max_solutions:
                    limited = True
                    break
                visited += 1
                mixed = mixed_of(groups)
                if not mixed:
                    solutions.append(tuple(refs[i] for i in chosen))
                    continue
                if len(chosen) >= state.k:
                    continue
                zeros, ones = mixed[0]
                z = (zeros & -zeros).bit_length() - 1
                o = (ones & -ones).bit_length() - 1
                if profile is not None:
                    profile["exact_witnesses"] += 1
                old_mass = mass_of(mixed)
                tried = 0
                remaining = available
                while remaining:
                    bit = remaining & -remaining
                    i = bit.bit_length() - 1
                    remaining ^= bit
                    if not (((masks[i] >> z) ^ (masks[i] >> o)) & 1):
                        continue
                    value = masks[i]
                    refined = []
                    for group in groups:
                        low = group & ~value
                        high = group & value
                        if low:
                            refined.append(low)
                        if high:
                            refined.append(high)
                    child_mixed = mixed_of(refined)
                    new_mass = mass_of(child_mixed)
                    new_pairs = sum(a.bit_count() * b.bit_count()
                                    for a, b in child_mixed)
                    score = (-new_mass, old_mass - new_mass, priors[i],
                             -new_pairs)
                    children.append((score, tuple(refined),
                                     available & ~tried & ~bit, chosen + (i,)))
                    tried |= bit
            if limited or not children:
                break
            children.sort(key=lambda item: item[0], reverse=True)
            next_frontier = []
            seen: set[frozenset[int]] = set()
            for _, groups, available, chosen in children:
                key = frozenset(chosen)
                if key in seen:
                    continue
                seen.add(key)
                if len(next_frontier) == beam_width:
                    truncated = True
                    break
                next_frontier.append((groups, available, chosen))
            frontier = next_frontier
    except _SearchTimeout:
        limited = True
        if profile is not None:
            profile["timed_out"] = True
    if profile is not None:
        profile["exact_states"] = visited
        profile["exact_solutions"] = len(solutions)
        profile["exact_limited"] = limited
        profile["beam_truncated"] = truncated
    return solutions


def _m5_metrics(state: MLState) -> tuple[int, int, int, int]:
    """LUTs, maximum depth, summed output depth, and edges after sweep."""
    state = canonicalize_polarity(state)
    values, _ = evaluate(state)
    n = state.n_pis
    arrivals = state.meta.get('input_arrivals', [0] * n)
    care = _full_mask(state) if state.care_mask is None else state.care_mask
    trivial_depth = {0:0, care:0}
    for i,value in enumerate(values[:n]):
        trivial_depth.setdefault(value & care, arrivals[i])
    trivial = {0, care, *(value & care for value in values[:n])}
    for e in external_nodes(state).values():
        trivial.add(e.value & care)
        trivial_depth.setdefault(e.value & care,e.arrival_depth)
    depths: list[int] = []
    edges = 0
    for j, node in enumerate(state.nodes):
        if node.external is not None:
            depths.append(node.external.arrival_depth);continue
        if values[n + j] & care in trivial:
            depths.append(trivial_depth.get(values[n+j] & care, 0))
            continue
        depths.append(1 + max((depths[ref[1]] if ref[0] == "node" else arrivals[ref[1]]
                               for ref in node.fanins), default=0))
        edges += len(node.fanins)
    depth = max((d for j,d in enumerate(depths) if state.nodes[j].external is None), default=0)
    depth_sum = 0
    for o, obs in enumerate(state.outputs):
        if len(obs) == 1 and (_ref_value(state, values, obs[0]) ^ state.targets[o]) & care == 0:
            root_depth = depths[obs[0][1]] if obs[0][0] == "node" else arrivals[obs[0][1]]
        elif state.targets[o] & care in trivial:
            root_depth = trivial_depth.get(state.targets[o] & care, 0)
        else:
            root_depth = 1 + max((depths[ref[1]] if ref[0] == "node" else arrivals[ref[1]]
                                  for ref in obs), default=0)
            edges += len(obs)
        depth = max(depth, root_depth)
        depth_sum += root_depth
    return cost(state), depth, depth_sum, edges


def _m5_reachable_metric(
    state: MLState, values: Sequence[int], j: int,
    fanins: Sequence[FaninRef], root_luts: int,
) -> tuple[int, int, int, int]:
    """Exact metric before materialization for a normalized full-care state.

    An exact resupport preserves every node value. With distinct nontrivial
    node values, reorder/merge/sweep only changes reachability and indices.
    """
    depths: dict[int, int] = {}
    arrivals = state.meta.get('input_arrivals', [0] * state.n_pis)

    def node_depth(index: int) -> int:
        if index not in depths:
            inputs = fanins if index == j else state.nodes[index].fanins
            depths[index] = 1 + max(
                (node_depth(ref[1]) if ref[0] == "node" else arrivals[ref[1]]
                 for ref in inputs), default=0
            )
        return depths[index]

    for obs in state.outputs:
        for ref in obs:
            if ref[0] == "node":
                node_depth(ref[1])
    area = len(depths) + root_luts
    depth = max(depths.values(), default=0)
    depth_sum = 0
    edges = sum(len(fanins if index == j else state.nodes[index].fanins)
                for index in depths)
    n = state.n_pis
    trivial = {0, _full_mask(state), *values[:n]}
    trivial_depth = {0: 0, _full_mask(state): 0}
    for i, value in enumerate(values[:n]):
        trivial_depth.setdefault(value, arrivals[i])
    for o, obs in enumerate(state.outputs):
        if len(obs) == 1 and _ref_value(state, values, obs[0]) == state.targets[o]:
            root_depth = node_depth(obs[0][1]) if obs[0][0] == "node" else arrivals[obs[0][1]]
        elif state.targets[o] in trivial:
            root_depth = trivial_depth[state.targets[o]]
        else:
            root_depth = 1 + max(
                (node_depth(ref[1]) if ref[0] == "node" else arrivals[ref[1]]
                 for ref in obs), default=0
            )
            edges += len(obs)
        depth = max(depth, root_depth)
        depth_sum += root_depth
    return area, depth, depth_sum, edges


def _m5_functional_support(
    state: MLState, values: Sequence[int], bits: int,
) -> int:
    """Exact PI-support bitset of a full input-row truth vector."""
    full = _full_mask(state)
    support = 0
    for i, pi_bits in enumerate(values[:state.n_pis]):
        shift = 1 << (state.n_pis - 1 - i)
        if ((bits ^ (bits >> shift)) & (~pi_bits & full)):
            support |= 1 << i
    return support


def _m5_private_cone(
    state: MLState, j: int, fanouts: Sequence[int],
) -> frozenset[int]:
    """Ancestors that would become dead if j used no old node fanins."""
    private: set[int] = set()
    pending = [ref[1] for ref in state.nodes[j].fanins
               if ref[0] == "node"]
    while pending:
        index = pending.pop()
        if index in private or fanouts[index] != 1 or state.nodes[index].external is not None:
            continue
        private.add(index)
        pending.extend(ref[1] for ref in state.nodes[index].fanins
                       if ref[0] == "node")
    return frozenset(private)


def _m5_node_depths(state: MLState) -> list[int]:
    depths = []
    for node in state.nodes:
        if node.external is not None:
            depths.append(node.external.arrival_depth);continue
        depths.append(1 + max(
            (depths[ref[1]] if ref[0] == "node" else 0
             for ref in node.fanins), default=0,
        ))
    return depths


def _m5_divisor_priors(
    state: MLState, values: Sequence[int], j: int,
    pool: Sequence[FaninRef],
) -> dict[FaninRef, tuple[int, ...]]:
    """Structural and support/reuse priors; never a correctness filter."""
    fanouts = _fanouts(state)
    private = _m5_private_cone(state, j, fanouts)
    depths = _m5_node_depths(state)
    roots = {ref for obs in state.outputs for ref in obs}
    support_cache: dict[int, int] = {}

    def support_of(bits: int) -> int:
        if bits not in support_cache:
            support_cache[bits] = _m5_functional_support(state, values, bits)
        return support_cache[bits]

    target_support = support_of(values[state.n_pis + j])
    priors = {}
    for ref in pool:
        support = support_of(_ref_value(state, values, ref))
        coverage = (support & target_support).bit_count()
        residual = (target_support & ~support).bit_count()
        is_node = ref[0] == "node"
        index = ref[1]
        priors[ref] = (
            int(is_node and index not in private),
            int(ref in roots),
            fanouts[index] if is_node else 0,
            -depths[index] if is_node else 0,
            int((support & ~target_support) == 0),
            coverage,
            -residual,
        )
    return priors


def _m5_rank_pivots(
    state: MLState, eligible: Sequence[int],
) -> list[int]:
    """Order pivots by private-cone kill potential, depth and reuse prior."""
    values, _ = evaluate(state)
    fanouts = _fanouts(state)
    depths = _m5_node_depths(state)
    roots = {ref for obs in state.outputs for ref in obs}
    root_supports = [
        (ref, _m5_functional_support(
            state, values, _ref_value(state, values, ref)
        ))
        for ref in roots
    ]

    def score(j: int) -> tuple[int, int, int, int]:
        support = _m5_functional_support(
            state, values, values[state.n_pis + j]
        )
        overlap = max(
            ((support & root_support).bit_count()
             for ref, root_support in root_supports
             if ref != ("node", j)),
            default=0,
        )
        return (len(_m5_private_cone(state, j, fanouts)),
                depths[j], overlap, -j)

    return sorted(eligible, key=score, reverse=True)


@_bounded_move
def move_resupport(
    state: MLState, j: int, rng, profile: dict | None = None,
    *, mode: str = "heur", beam_width: int = 16,
    heur_max_states: int = 2000, output_reuse: bool = False,
):
    """M5-GER: exact resupport from all topology-legal existing signals.

    Local drop/flatten edits remain candidates. Full divisor search selects
    PI and acyclic-node subsets and ranks the swept networks by area, depth,
    and edges. The node function is preserved exactly on cared rows.
    """
    if state.nodes[j].external is not None:
        return None
    if mode not in {"local", "exact", "heur"}:
        raise ValueError(f"unknown M5 mode {mode!r}")
    if mode == "local":
        if profile is not None:
            profile["mode"] = mode
        return _move_resupport_local(state, j, rng)
    if beam_width < 1 or heur_max_states < 1:
        raise ValueError("M5 beam width and heuristic state limit must be positive")
    values, conflicts = evaluate(state)
    if output_reuse:
        state = _materialize_output_roots(state, values)
        values, conflicts = evaluate(state)
    care = _full_mask(state) if state.care_mask is None else state.care_mask
    cache = _M5ConflictCache(state, values, care, profile=profile)
    if profile is not None:
        profile.update({
            "mode": mode,
            "conflict_calls": 0, "conflict_hits": 0, "conflict_misses": 0,
            "candidates": 0, "feasible": 0, "materialized": 0,
            "metric_pruned": 0, "greedy_seconds": 0.0, "exact_seconds": 0.0,
            "materialize_seconds": 0.0,
        })
    started = perf_counter() if profile is not None else 0.0
    token = _m5_cache.set(cache)
    try:
        return _move_resupport_impl(
            state, j, rng, values, conflicts, profile, mode,
            beam_width, heur_max_states,
            output_reuse=output_reuse,
        )
    finally:
        _m5_cache.reset(token)
        if profile is not None:
            profile["total_seconds"] = perf_counter() - started


@_bounded_move
def move_odc_resupport(
    state: MLState, j: int, rng, profile: dict | None = None,
    *, mode: str = "heur", beam_width: int = 16,
    heur_max_states: int = 2000,
):
    """M5-ODC: context-preserving resupport of node ``j``.

    Runs the *same* search as :func:`move_resupport` -- identical divisor pool,
    witness extraction, mask splitting, greedy/beam/exact machinery and truth
    derivation -- with one substitution: the care set becomes

        spec_care & C_j

    where ``C_j`` is the exact observability mask of node ``j`` (rows on which
    changing ``j`` can reach a primary output).  Inside that narrowed care the
    node's own function is free to change, so this operator can express
    supports that function-preserving M5 must reject.

    Correctness is certified separately from search: a candidate is returned
    only after the *whole network* re-evaluates with zero output conflicts.
    ODC feasibility drives the search; whole-network equivalence certifies it.
    """
    if state.nodes[j].external is not None:
        return None
    if mode not in {"exact", "heur"}:
        raise ValueError("ODC resupport supports modes 'exact' and 'heur'")
    if beam_width < 1 or heur_max_states < 1:
        raise ValueError("M5 beam width and heuristic state limit must be positive")
    from .ml_odc_incr import PivotCareCache

    values, conflicts = evaluate(state)
    care, _ = PivotCareCache(profile=profile).pivot_care(state, values, j)
    if profile is not None:
        profile["odc_care_bits"] = care.bit_count()
    if care == 0:
        # Node cannot be observed on any cared row: no support is constrained.
        if profile is not None:
            profile["odc_unobservable"] = profile.get("odc_unobservable", 0) + 1
        return None
    cache = _M5ConflictCache(state, values, care, profile=profile)
    if profile is not None:
        profile.setdefault("mode", mode)
        for key in ("conflict_calls", "conflict_hits", "conflict_misses",
                    "candidates", "feasible", "materialized", "metric_pruned"):
            profile.setdefault(key, 0)
        profile.setdefault("greedy_seconds", 0.0)
        profile.setdefault("exact_seconds", 0.0)
        profile.setdefault("materialize_seconds", 0.0)
    started = perf_counter() if profile is not None else 0.0
    token_cache = _m5_cache.set(cache)
    token_care = _odc_care.set(care)
    try:
        candidate = _move_resupport_impl(
            state, j, rng, values, conflicts, profile, mode,
            beam_width, heur_max_states,
        )
    finally:
        _odc_care.reset(token_care)
        _m5_cache.reset(token_cache)
        if profile is not None:
            profile["total_seconds"] = perf_counter() - started
    if candidate is None:
        return None
    # --- certification: ODC care guides the search, the whole network decides -
    _, out_conflicts = evaluate(candidate)
    if any(out_conflicts):
        if profile is not None:
            profile["certification_failed"] = profile.get("certification_failed", 0) + 1
        return None
    # --- labelling: is this support reachable for function-preserving M5? ----
    support = profile.get("best_support") if profile is not None else None
    if profile is not None:
        profile["certified"] = profile.get("certified", 0) + 1
        profile.setdefault("support_sizes", []).append(profile.get("best_support_size"))
        if support is not None:
            spec_care = _full_mask(state) if state.care_mask is None else state.care_mask
            fp_conflict = conflict_mass(
                [_ref_value(state, values, ref) for ref in support],
                values[state.n_pis + j], _full_mask(state), spec_care,
            )
            profile.setdefault("fp_residual_conflict", []).append(fp_conflict)
            if fp_conflict > 0:
                # ODC-feasible yet NOT function-preserving: the widened care set
                # is what made this rewrite legal.  This is the ODC-M5 analogue
                # of stage-1's `not_function_preserving`.
                profile["odc_only"] = profile.get("odc_only", 0) + 1
    return candidate


def _move_resupport_impl(
    state: MLState, j: int, rng, values: Sequence[int],
    conflicts: Sequence[int], profile: dict | None, mode: str,
    beam_width: int, heur_max_states: int, *, output_reuse: bool = False,
):
    if state.nodes[j].external is not None:return None
    target = values[state.n_pis + j]
    best = None
    best_metric = None
    seen = {frozenset(state.nodes[j].fanins)}
    n = state.n_pis
    node_values = values[n:]
    trivial = {0, _full_mask(state), *values[:n]}
    cheap_metric = (
        not state.meta.get("external_signals")
        and _odc_care.get() is None
        and (state.care_mask is None or state.care_mask == _full_mask(state))
        and len(set(node_values)) == len(node_values)
        and all(value not in trivial for value in node_values)
    )
    available = trivial | set(node_values)
    root_luts = sum(
        0 if conflicts[o] == 0 and target_o in available else 1
        for o, target_o in enumerate(state.targets)
    ) if cheap_metric else 0

    def consider(fanins):
        nonlocal best, best_metric
        _check_deadline()
        key = frozenset(fanins)
        if key in seen or len(key) != len(fanins) or len(key) > state.k:
            return
        seen.add(key)
        if profile is not None:
            profile["candidates"] += 1
        if _conflict_of(state, values, fanins, target):
            return
        if profile is not None:
            profile["feasible"] += 1
        fast_metric = (_m5_reachable_metric(state, values, j, fanins, root_luts)
                       if cheap_metric else None)
        if best_metric is not None and fast_metric is not None and fast_metric >= best_metric:
            if profile is not None:
                profile["metric_pruned"] += 1
            return
        tick = perf_counter()
        nodes = list(state.nodes)
        nodes[j] = MLNode(tuple(fanins), _derive_truth(state, values, fanins, target))
        candidate = _m5_reorder(state, nodes)
        if candidate is None:
            return
        candidate, _ = merge_equivalent(candidate)
        check_invariants(candidate)
        metric = _m5_metrics(candidate)
        if fast_metric is not None and metric != fast_metric:
            raise AssertionError("M5 fast metric disagrees with materialized metric")
        if best_metric is None or metric < best_metric:
            best, best_metric = candidate, metric
            _retain_candidate(candidate, metric)
            if profile is not None:
                # Support of the winning rewrite, recorded before reordering so
                # the ODC layer can re-check it against the full spec care.
                profile["best_support"] = tuple(fanins)
                profile["best_support_size"] = len(key)
        if profile is not None:
            profile["materialized"] += 1
            profile["materialize_seconds"] += perf_counter() - tick

    # Materialize cheap valid candidates before starting expensive enumeration,
    # so a deadline can return a useful rewrite rather than throwing it away.
    local = _move_resupport_local(state, j, rng)
    if local is not None:
        consider(local.nodes[j].fanins)
        if mode == "heur" and best_metric is not None and best_metric[0] < cost(state):
            if profile is not None:
                profile["local_area_gain"] = True
            return best

    descendants = {j}
    changed = True
    while changed:
        _check_deadline()
        changed = False
        for c, node in enumerate(state.nodes):
            if c not in descendants and any(ref[0] == "node" and ref[1] in descendants
                                            for ref in node.fanins):
                descendants.add(c)
                changed = True
    pool = _pool_refs(state, exclude_nodes=descendants)
    if output_reuse:
        for support in _output_reuse_supports(state, values, target, pool, rng, profile):
            consider(support)
        if best_metric is not None and best_metric[0] < cost(state) and mode == 'heur':
            if profile is not None:
                profile['reuse_area_gain'] = True
            return best
    tick = perf_counter()
    greedy_conflict, greedy = _greedy_fanins(
        state, values, target, pool, rng,
        restarts=3 if mode == "heur" else 8, reuse_bonus=1.0)
    if profile is not None:
        profile["greedy_seconds"] = perf_counter() - tick
    if greedy_conflict == 0:
        consider(greedy)

    tick = perf_counter()
    deadline = _search_deadline.get()
    # Reserve a fraction of the remaining move budget for materializing results.
    search_until = None if deadline is None else tick + 0.75 * max(0, deadline - tick)
    with _deadline_scope(search_until):
        if mode == "heur":
            priors = _m5_divisor_priors(state, values, j, pool)
            candidates = _m5_exact_sets(
                state, values, target, pool,
                max_states=heur_max_states, max_solutions=max(32, beam_width),
                profile=profile, beam_width=beam_width, divisor_prior=priors)
        else:
            candidates = _m5_exact_sets(state, values, target, pool, profile=profile)
    if profile is not None:
        profile["exact_seconds"] = perf_counter() - tick
    for fanins in candidates:
        consider(fanins)
    return best


def _trim_fanins(
    state: MLState, values: Sequence[int], fanins: list[FaninRef], target: int,
    limit: int,
) -> list[FaninRef]:
    """Drop the least-damaging fanins until len(fanins) <= limit.

    Ties drop the most recently added fanin (the greedy's later picks are
    the weakest), keeping the prefix stable for the joint search.
    """
    fanins = list(fanins)
    while len(fanins) > limit:
        loser = min(
            range(len(fanins)),
            key=lambda i: (
                _conflict_of(
                    state, values, fanins[:i] + fanins[i + 1:], target
                ),
                -i,
            ),
        )
        fanins.pop(loser)
    return fanins


def _h_candidates(
    state: MLState, values: Sequence[int], support: tuple[FaninRef, ...],
    residuals: Sequence[int], rng, random_samples: int = 24,
) -> list[int]:
    """Candidate truth tables for a new shared node over ``support``.

    Exact residual projections (one per output residual that is
    expressible over the support) plus, for |support| <= 2, the full 16
    two-input functions; otherwise the common forms (pairwise and
    overall AND/OR/XOR, MAJ, MUX) and a small random sample.  Everything
    is scored by the caller against BOTH outputs — a table that helps
    only one of them scores no better than not existing.
    """
    m = len(support)
    candidates: set[int] = set()
    for residual in residuals:
        if _conflict_of(state, values, support, residual) == 0:
            candidates.add(_derive_truth(state, values, support, residual))
    if m == 2:
        candidates.update(range(16))
    else:
        forms = []
        for p in range(m):
            for q in range(p + 1, m):
                forms += [
                    (lambda x, p=p, q=q: x[p] & x[q]),
                    (lambda x, p=p, q=q: x[p] | x[q]),
                    (lambda x, p=p, q=q: x[p] ^ x[q]),
                ]
        forms.append(lambda x: int(all(x)))
        forms.append(lambda x: int(any(x)))
        forms.append(lambda x: sum(x) & 1)  # parity
        if m >= 3:
            forms.append(lambda x: int(sum(x[:3]) >= 2))  # MAJ on first 3
            forms.append(lambda x: (x[2] & x[1]) | ((1 - x[2]) & x[0]))  # MUX
        for form in forms:
            truth = 0
            for u in range(1 << m):
                if form([(u >> p) & 1 for p in range(m)]):
                    truth |= 1 << u
            candidates.add(truth)
        for _ in range(random_samples):
            candidates.add(rng.getrandbits(1 << m))
    candidates.discard(0)
    candidates.discard((1 << (1 << m)) - 1)
    return sorted(candidates)


@_bounded_move
def move_shared_intermediate(
    state: MLState, o1: int, o2: int, rng, max_new: int = 2,
    restarts: int = 3, reuse_bonus: float = 0.0, *,
    strategy: str = "joint", release_mode: str = "progressive",
    h_mode: str = "exact", beam_width: int = 3, profile: dict | None = None,
    ordered_root: bool = False, overlap: bool = False, root_support: bool = False,
):
    if (ordered_root or overlap or root_support) and (strategy != "joint" or h_mode != "exact"):
        raise ValueError("ordered-root M6 requires joint strategy and exact H")
    if strategy == "legacy":
        return _move_shared_legacy(state, o1, o2, rng, max_new, restarts, reuse_bonus)
    if strategy != "joint":
        raise ValueError("M6 strategy must be joint or legacy")
    from .ml_rebuild import rebuild_pair
    return rebuild_pair(state, o1, o2, rng, max_new=max_new, width=beam_width,
                        release_mode=release_mode, h_mode=h_mode, profile=profile,
                        ordered_root=ordered_root, overlap=overlap, root_support=root_support)


def _move_shared_legacy(
    state: MLState,
    o1: int,
    o2: int,
    rng,
    max_new: int = 2,
    restarts: int = 3,
    reuse_bonus: float = 0.0,
):
    """M6: jointly rebuild two outputs around a new shared intermediate.

    Release the nodes used by the cones of o1/o2 and nowhere else, rebuild
    both outputs from the surviving pool; when the pool alone is not
    enough, create up to max_new nodes whose support is chosen by joint
    (both-target) conflict descent and whose truth tables are scored
    against BOTH targets — a candidate is only viable when each output
    reaches conflict 0 observing it.  Returns None on any failure (the
    partially built state is simply discarded).
    """
    if o1 == o2:
        return None
    cones = _cones(state)
    external: set[int] = set()
    for other, cone in enumerate(cones):
        if other not in (o1, o2):
            external |= cone
    released = (cones[o1] | cones[o2]) - external

    keep = [j for j in range(len(state.nodes)) if j not in released]
    remap = {old: new for new, old in enumerate(keep)}

    def rmap(ref: FaninRef) -> FaninRef:
        return ("node", remap[ref[1]]) if ref[0] == "node" else ref

    new_nodes = [
        MLNode(tuple(rmap(ref) for ref in state.nodes[j].fanins), state.nodes[j].truth, state.nodes[j].external)
        for j in keep
    ]
    new_outputs = [
        tuple(rmap(ref) for ref in obs) if i not in (o1, o2) else ()
        for i, obs in enumerate(state.outputs)
    ]
    candidate = MLState(
        state.n_pis, new_nodes, new_outputs, list(state.targets),
        input_names=state.input_names, output_names=state.output_names,
        k=state.k, meta=dict(state.meta), care_mask=state.care_mask,
    )
    k = candidate.k
    pool = _pool_refs(candidate)
    values2, _ = evaluate(candidate)
    t1, t2 = candidate.targets[o1], candidate.targets[o2]
    c1, f1 = _greedy_fanins(candidate, values2, t1, pool, rng, restarts,
                            reuse_bonus=reuse_bonus)
    c2, f2 = _greedy_fanins(candidate, values2, t2, pool, rng, restarts,
                            reuse_bonus=reuse_bonus)
    f1, f2 = list(f1), list(f2)
    created = 0
    while (c1 > 0 or c2 > 0) and created < max_new:
        if len(f1) >= k:
            f1 = _trim_fanins(candidate, values2, f1, t1, k - 1)
            c1 = _conflict_of(candidate, values2, f1, t1)
        if len(f2) >= k:
            f2 = _trim_fanins(candidate, values2, f2, t2, k - 1)
            c2 = _conflict_of(candidate, values2, f2, t2)
        # Joint support: greedily minimize the sum of both residuals,
        # with the same coverage tie-break as _greedy_fanins (pure
        # conflict descent stalls on plateaus before the support closes).
        ess = _essential_pis(candidate, t1) | _essential_pis(candidate, t2)
        cones_pi = _pi_cones(candidate)

        def cone_of(ref: FaninRef) -> frozenset:
            return frozenset({ref[1]}) if ref[0] == "pi" else cones_pi[ref[1]]

        support: list[FaninRef] = []
        joint = c1 + c2
        while joint > 0 and len(support) < k:
            covered: set[int] = set()
            for ref in f1 + f2 + support:
                covered |= cone_of(ref)
            uncovered = not (ess <= covered)
            pick = None
            pick_key = None
            for ref in pool:
                if ref in f1 or ref in f2 or ref in support:
                    continue
                trial = _conflict_of(
                    candidate, values2, f1 + support + [ref], t1
                ) + _conflict_of(
                    candidate, values2, f2 + support + [ref], t2
                )
                if not uncovered and trial >= joint:
                    continue
                gain = len((cone_of(ref) & ess) - covered)
                key = (trial, -gain)
                if pick_key is None or key < pick_key:
                    pick_key, pick = key, ref
            if pick is None:
                break
            support.append(pick)
            joint = pick_key[0]
        if not support or joint > 0:
            return None
        residuals = [
            t1 & _mixed_rows(candidate, values2, f1, t1),
            t2 & _mixed_rows(candidate, values2, f2, t2),
        ]
        best_h = None
        best_j: int | None = None
        for truth in _h_candidates(
            candidate, values2, tuple(support), residuals, rng
        ):
            h_value = _node_value(
                truth, [_ref_value(candidate, values2, r) for r in support],
                _full_mask(candidate),
            )
            j1 = conflict_mass(
                [_ref_value(candidate, values2, r) for r in f1] + [h_value],
                t1, _full_mask(candidate), candidate.care_mask,
            )
            j2 = conflict_mass(
                [_ref_value(candidate, values2, r) for r in f2] + [h_value],
                t2, _full_mask(candidate), candidate.care_mask,
            )
            if best_j is None or j1 + j2 < best_j:
                best_j, best_h = j1 + j2, truth
            if best_j == 0:
                break
        # The new node is viable only if BOTH outputs reach conflict 0.
        if best_j != 0:
            return None
        new_nodes.append(MLNode(tuple(support), best_h))
        h_ref = ("node", len(new_nodes) - 1)
        values2, _ = evaluate(candidate)
        f1.append(h_ref)
        f2.append(h_ref)
        c1 = _conflict_of(candidate, values2, f1, t1)
        c2 = _conflict_of(candidate, values2, f2, t2)
        created += 1
    if c1 > 0 or c2 > 0:
        return None
    candidate.outputs[o1] = tuple(f1)
    candidate.outputs[o2] = tuple(f2)
    check_invariants(candidate)
    return candidate


def _pick_m6_pair(state: MLState, rng) -> tuple[int, int] | None:
    """Two outputs with the most overlapping essential PI supports."""
    n_out = len(state.outputs)
    if n_out < 2:
        return None
    essentials = [_essential_pis(state, target) for target in state.targets]
    best = None
    best_overlap = 0
    for a in range(n_out):
        _check_deadline()
        for b in range(a + 1, n_out):
            overlap = len(essentials[a] & essentials[b])
            if overlap > best_overlap:
                best, best_overlap = (a, b), overlap
    if best is None:
        return None
    # Randomize among the top overlaps to avoid deterministic fixation.
    top = []
    for a in range(n_out):
        _check_deadline()
        top.extend((a, b) for b in range(a + 1, n_out)
                   if len(essentials[a] & essentials[b]) >= best_overlap - 1)
    return top[rng.randrange(len(top))]


from .ml_support_schedule import search_scope as _support_search_scope, m2_search_scope as _m2_search_scope


@_support_search_scope()
@_m2_search_scope
@whole_pools.search_scope
def optimize(
    state: MLState, time_budget_s: float = 1800, seed: int = 0,
    max_stall: int = 500, side_prob: float = 0.05,
    move_weights: Mapping[str, int] | None = None, reuse_bonus: float = 0.0,
    enable_m6: bool = False, log_every: int = 0, m5_mode: str = "heur",
    m5_beam_width: int = 16, m5_heur_max_states: int = 2000,
    m5_explore_prob: float = 0.15, move_time_budget_s: float = 0.25,
    m5_exact_fraction: float = 0.1, m6_strategy: str = "joint",
    m6_release: str = "progressive", m6_h_mode: str = "exact",
    m6_max_new: int = 2, m6_beam_width: int = 3,
    cone_cache: bool = True,
    m6_pair_retry_cap: int | None = None,
    m6_schedule: str = "lottery", m6_stall_trigger: int = 400,
    m6_budget_fraction: float = 0.05, m6_call_budget_s: float | None = None,
    # Intensification trigger.  ``m6_stall_time_fraction`` is measured as a
    # share of the round budget, so it scales across 30 / 60 / 300 s runs;
    # ``m6_stall_trigger`` (iterations) remains available for ablation.
    m6_stall_time_fraction: float | None = None,
    joint_delete: bool = False, stall_explore: bool = False,
    m3_repair: bool = True, m3_output_reuse: bool = True,
    m5_output_reuse: bool = False,
    m6_ordered_root: bool = False, m6_overlap: bool = False,
    m2_exact_h: bool = False,
    m6_root_support: bool = False,
    *,
    whole_rebuild: bool = False,
    escape_stall_trigger: int | None = None,
    stop_check=None,
    m2_cover: bool = False,
) -> tuple[MLState, list[dict]]:
    """Area-first optimization with round and per-move cooperative deadlines.

    Local resupport runs before beam search. Explicit exact mode is bounded
    per pivot; heur can spend a small total allowance on high-potential pivots.
    Incomplete M6 states stay inside their move; incumbents remain feasible.
    """
    import random
    if time_budget_s < 0 or move_time_budget_s <= 0:
        raise ValueError("invalid optimization/move time budget")
    if m5_mode not in {"local", "exact", "heur"}:
        raise ValueError(f"unknown M5 mode {m5_mode!r}")
    if escape_stall_trigger is not None and (type(escape_stall_trigger) is not int or escape_stall_trigger<1):
        raise ValueError('escape_stall_trigger must be a positive integer or None')
    escape_trigger=max(10,max_stall//2) if escape_stall_trigger is None else escape_stall_trigger
    if m5_beam_width < 1 or m5_heur_max_states < 1:
        raise ValueError("M5 beam width and state limit must be positive")
    if not 0 <= m5_explore_prob <= 1 or not 0 <= m5_exact_fraction <= 1:
        raise ValueError("invalid M5 exploration or exact allowance")
    if m6_strategy not in {"joint", "legacy"} or m6_release not in {"progressive", "full"} or m6_h_mode not in {"exact", "sampled"}:
        raise ValueError("invalid M6 configuration")
    if m6_max_new < 0 or m6_beam_width < 1:
        raise ValueError("invalid M6 node/beam limit")
    if (m6_ordered_root or m6_overlap or m6_root_support) and (m6_strategy != "joint" or m6_h_mode != "exact"):
        raise ValueError("ordered-root M6 requires joint strategy and exact H")
    started = perf_counter()
    round_deadline = started + time_budget_s
    rng = random.Random(seed)
    if m6_schedule not in {"lottery", "intensification"}:
        raise ValueError("m6_schedule must be lottery or intensification")
    if not 0.0 <= m6_budget_fraction <= 1.0:
        raise ValueError("m6_budget_fraction must be within [0, 1]")
    if m6_stall_trigger < 1:
        raise ValueError("m6_stall_trigger must be positive")
    if m6_call_budget_s is not None and m6_call_budget_s <= 0:
        raise ValueError("m6_call_budget_s must be positive")
    if m6_stall_time_fraction is not None and not 0.0 < m6_stall_time_fraction <= 1.0:
        raise ValueError("m6_stall_time_fraction must be within (0, 1]")
    weights = dict(move_weights or {"cone_lns": 3, "rewire": 2, "delete": 2, "resupport": 2})
    if joint_delete and move_weights is None:
        weights['joint_delete'] = 1
    m6_intensify = enable_m6 and m6_schedule == "intensification"
    # In intensification mode M6 is not a lottery move at all: it is a
    # separate, budgeted phase triggered by a stalled global best.
    if enable_m6 and not m6_intensify and "m6" not in weights:
        weights["m6"] = 3
    # Initial normalization/validation is mandatory; it is included in reported
    # wall time, and consumes the round budget before any search begins.
    check_invariants(state)
    current, _ = merge_equivalent(state)
    if any(evaluate(current)[1]):
        raise ValueError("optimize requires a zero-conflict start state")
    current_metric = _m5_metrics(current)
    best, best_metric = current, current_metric
    start_cost = current_metric[0]
    first_area_reduction_s = None
    bound_reached = bool(stop_check(best)) if stop_check is not None else False
    stats = {name: {"tried": 0, "entered": 0, "completed": 0, "feasible": 0,
                    "accepted": 0, "seconds": 0.0, "acceptance_seconds": 0.0,
                    "validation_seconds": 0.0, "normalize_seconds": 0.0,
                    "metric_seconds": 0.0, "total_seconds": 0.0,
                    "timed_out": 0, "area_gain": 0,
                    "best_improving": 0, "best_area_gain": 0} for name in weights}
    if m6_intensify and "m6" not in stats:
        stats["m6"] = {"tried": 0, "entered": 0, "completed": 0, "feasible": 0,
                       "accepted": 0, "seconds": 0.0, "acceptance_seconds": 0.0,
                       "validation_seconds": 0.0, "normalize_seconds": 0.0,
                       "metric_seconds": 0.0, "total_seconds": 0.0,
                       "timed_out": 0, "area_gain": 0,
                       "best_improving": 0, "best_area_gain": 0,
                       "suppressed": 0, "intensification_rounds": 0,
                       "intensification_budget_exhausted": 0}
    history = []
    sweep_attempts = sweep_accepts = guided_pivots = exploratory_pivots = 0
    exact_seconds = 0.0
    exact_attempts = 0
    m6_profile = {}
    cone_profile = {"outcomes": {}, "timeout_phases": {}}
    iteration = stall = 0
    m6_tries: dict[tuple[int, tuple[int, int]], int] = {}
    m6_budget_cap = time_budget_s * m6_budget_fraction
    m6_phase_key = 0
    m6_intensify_used = 0.0
    m6_stall_time_threshold = (None if m6_stall_time_fraction is None
                               else time_budget_s * m6_stall_time_fraction)
    last_best_time = started
    next_m6_time = started

    def resupport(pivot, until):
        nonlocal exact_seconds, exact_attempts
        profile = {}
        candidate = move_resupport(
            current, pivot, rng, mode=m5_mode, beam_width=m5_beam_width,
            heur_max_states=m5_heur_max_states, deadline=until, profile=profile,
            output_reuse=m5_output_reuse)
        # A fixed small allowance prevents exact fallback from dominating a run.
        if (m5_mode == "heur" and iteration % 8 == 0
                and exact_seconds < time_budget_s * m5_exact_fraction
                and perf_counter() + 0.002 < until
                and len(_m5_private_cone(current, pivot, _fanouts(current))) >= 2
                and (candidate is None or cost(candidate) >= current_metric[0])):
            allowance = min(0.05, time_budget_s * m5_exact_fraction - exact_seconds)
            tick = perf_counter()
            exact_attempts += 1
            other = move_resupport(current, pivot, rng, mode="exact",
                                   deadline=min(until, tick + allowance),
                                   output_reuse=m5_output_reuse)
            exact_seconds += perf_counter() - tick
            if other is not None and (candidate is None or _m5_metrics(other) < _m5_metrics(candidate)):
                candidate = other
        return candidate, profile

    def accept(candidate, kind):
        nonlocal current, current_metric, best, best_metric, stall, last_best_time, first_area_reduction_s, bound_reached
        if candidate is None or candidate.care_mask != current.care_mask:
            return False
        acceptance_tick = perf_counter()
        conflicts = evaluate(candidate)[1]
        stats[kind]["validation_seconds"] += perf_counter() - acceptance_tick
        if any(conflicts):
            return False
        stats[kind]["feasible"] += 1
        acceptance_tick = perf_counter()
        candidate, _ = merge_equivalent(candidate)
        stats[kind]["normalize_seconds"] += perf_counter() - acceptance_tick
        acceptance_tick = perf_counter()
        metric = _m5_metrics(candidate)
        stats[kind]["metric_seconds"] += perf_counter() - acceptance_tick
        if metric[0] > best_metric[0]:
            stats[kind]['uphill_feasible_candidates'] = stats[kind].get('uphill_feasible_candidates',0)+1
        accepted = metric < current_metric or (
            metric[0] == current_metric[0] and rng.random() < side_prob)
        if (not accepted and stall_explore and stall >= escape_trigger
                and metric[0] == best_metric[0]+1 and current_metric[0] <= best_metric[0]):
            stats[kind]['escape_opportunities'] = stats[kind].get('escape_opportunities',0)+1
            if rng.random() < 0.1:
                accepted = True  # bounded escape; returned best never grows
                stats[kind]['escape_accepted'] = stats[kind].get('escape_accepted',0)+1
        if accepted:
            stats[kind]["accepted"] += 1
            stats[kind]["area_gain"] += max(0, current_metric[0] - metric[0])
            current, current_metric = candidate, metric
            if metric < best_metric:
                stats[kind]["best_improving"] += 1
                stats[kind]["best_area_gain"] += max(0, best_metric[0] - metric[0])
                best, best_metric = candidate, metric
                stall = 0
                last_best_time = perf_counter()
                if first_area_reduction_s is None and metric[0] < start_cost:
                    first_area_reduction_s = last_best_time - started
                if stop_check is not None:
                    bound_reached = bool(stop_check(best))
        return accepted

    initialization_seconds = perf_counter() - started
    sweep_started = perf_counter()
    if (not bound_reached and weights.get("resupport", 0) > 0 and state.n_pis <= 9
            and len(current.nodes) <= 40 and time_budget_s >= 5):
        sweep_end = min(round_deadline, started + min(2.0, 0.2 * time_budget_s))
        for _ in range(3):
            selected, selected_metric = None, current_metric
            pivots = [j for j, node in enumerate(current.nodes)
                      if len(node.fanins) >= 2 or any(ref[0] == "node" for ref in node.fanins)]
            try:
                with _deadline_scope(sweep_end):
                    if m5_mode == "heur":
                        pivots = _m5_rank_pivots(current, pivots)
                    for j in pivots:
                        _check_deadline()
                        sweep_attempts += 1
                        tick = perf_counter()
                        candidate, _ = resupport(j, min(sweep_end, tick + move_time_budget_s))
                        if candidate is None or any(evaluate(candidate)[1]):
                            continue
                        candidate, _ = merge_equivalent(candidate)
                        metric = _m5_metrics(candidate)
                        if metric < selected_metric:
                            selected, selected_metric = candidate, metric
            except _SearchTimeout:
                pass
            if selected is None:
                break
            current = best = selected
            current_metric = best_metric = selected_metric
            if first_area_reduction_s is None and selected_metric[0] < start_cost:
                first_area_reduction_s = perf_counter() - started
            sweep_accepts += 1
            if stop_check is not None:
                bound_reached = bool(stop_check(best))
            if bound_reached or perf_counter() >= sweep_end:
                break

    sweep_seconds = perf_counter() - sweep_started
    sweep_area_gain = start_cost - best_metric[0]
    kinds, kind_weights = list(weights), list(weights.values())
    while not bound_reached and perf_counter() < round_deadline and stall < max_stall:
        iteration += 1
        stall += 1
        profile = {}
        # --- M6 intensification: a separate, budgeted phase -----------------
        # M6 is deliberately NOT in the lottery in this mode (see `weights`).
        # It fires only once the global best has stalled, and only while it
        # still has wall-clock budget of its own.  Every attempt still goes
        # through the ordinary validation/acceptance path below, so
        # correctness is unchanged; only *when* M6 runs is scheduled.
        # A phase is admitted only once per cooldown window, so a long
        # stall produces ONE M6 phase followed by a return to normal
        # search -- not a phase on every subsequent iteration.
        now = perf_counter()
        if (m6_intensify
                and (stall >= m6_stall_trigger
                     or (m6_stall_time_threshold is not None
                         and now - last_best_time >= m6_stall_time_threshold))
                and now >= next_m6_time
                and m6_intensify_used < m6_budget_cap
                and now < round_deadline):
            kind = "m6"
            m6_phase_key += 1
            stats["m6"]["tried"] += 1
            stats["m6"]["entered"] += 1
            stats["m6"]["intensification_rounds"] += 1
            phase_deadline = min(round_deadline,
                                 perf_counter() + m6_budget_cap - m6_intensify_used)
            candidate = None
            used = 0.0
            # Probe several pairs inside the budget rather than one lottery
            # draw: with a stalled best, breadth over pairs is what pays.
            while perf_counter() < phase_deadline:
                pair = _pick_m6_pair(current, rng)
                if pair is None:
                    break
                key = (m6_phase_key, pair)
                if (m6_pair_retry_cap is not None
                        and m6_tries.get(key, 0) >= m6_pair_retry_cap):
                    stats["m6"]["suppressed"] += 1
                    break
                m6_tries[key] = m6_tries.get(key, 0) + 1
                attempt_t0 = perf_counter()
                until = phase_deadline
                if m6_call_budget_s is not None:
                    until = min(until, attempt_t0 + m6_call_budget_s)
                try:
                    with _deadline_scope(until):
                        candidate = move_shared_intermediate(
                            current, *pair, rng, reuse_bonus=reuse_bonus,
                            deadline=until, strategy=m6_strategy,
                            release_mode=m6_release, h_mode=m6_h_mode,
                            max_new=m6_max_new, beam_width=m6_beam_width,
                            ordered_root=m6_ordered_root, overlap=m6_overlap, root_support=m6_root_support,
                            profile=profile)
                except _SearchTimeout:
                    candidate = None
                    stats["m6"]["timed_out"] += 1
                used += perf_counter() - attempt_t0
                if candidate is not None:
                    break
            m6_intensify_used += used
            stats["m6"]["seconds"] += used
            # This phase continues before the lottery profile aggregation.
            # Preserve its candidate-generation counters for attribution too.
            for key, value in profile.items():
                if isinstance(value, (int, float)):
                    m6_profile[key] = m6_profile.get(key, 0) + value
            # Reset the cooldown: the next phase must wait a full stall
            # window again instead of re-entering on the very next turn.
            cooldown = (m6_stall_time_threshold if m6_stall_time_threshold
                        is not None else time_budget_s * 0.1)
            next_m6_time = perf_counter() + cooldown
            # Consume this proposal once. Do not reset it and run the lottery
            # M6 branch again below (that discarded successful joint rebuilds).
            acceptance_tick = perf_counter()
            accepted = accept(candidate, kind)
            acceptance_seconds = perf_counter() - acceptance_tick
            stats[kind]['acceptance_seconds'] += acceptance_seconds
            stats[kind]['total_seconds'] += used + acceptance_seconds
            stats[kind]['completed'] += int(candidate is not None)
            history.append(dict(iteration=iteration, move=kind, accepted=accepted,
                                best=best_metric[0], cost=current_metric[0],
                                seconds=used, acceptance_seconds=acceptance_seconds,
                                total_seconds=used+acceptance_seconds,
                                move_timed_out=perf_counter() >= phase_deadline,
                                timed_out=stats[kind]['timed_out']))
            continue
        else:
            kind = rng.choices(kinds, weights=kind_weights)[0]
            stats[kind]["tried"] += 1
        candidate = None
        entered = False
        tick = perf_counter()
        until = min(round_deadline, tick + move_time_budget_s)
        try:
            with _deadline_scope(until):
                if kind == "cone_lns":
                    cones = _cones(current)
                    users = [0] * len(current.nodes)
                    for cone in cones:
                        for j in cone:
                            users[j] += 1
                    sizes = [1 + sum(users[j] == 1 for j in cone) for cone in cones]
                    o = rng.choices(range(len(cones)), weights=sizes)[0]
                    entered = True
                    candidate = move_cone_lns(current, o, rng, reuse_bonus=reuse_bonus,
                                              deadline=until, profile=profile,
                                              cache_enabled=cone_cache, cones=cones,
                                              exact_h=m2_exact_h)
                elif kind == "rewire":
                    cones = _cones(current) if m3_repair else None
                    if cones is not None:
                        uses = [0] * len(current.nodes)
                        for cone in cones:
                            for j in cone:
                                uses[j] += 1
                        potential = [1 + sum(uses[j] == 1 for j in cone) for cone in cones]
                        o = rng.choices(range(len(cones)), weights=potential)[0]
                    else:
                        o = rng.randrange(len(current.outputs))
                    entered = True
                    candidate = move_rewire_output(current, o, rng, reuse_bonus=reuse_bonus,
                        deadline=until, repair=m3_repair, output_reuse=m3_output_reuse,
                        profile=profile, cones=cones)
                elif kind == "delete":
                    fanouts = _fanouts(current)
                    live = sorted((j for j, f in enumerate(fanouts) if f and current.nodes[j].external is None), key=fanouts.__getitem__)
                    if live:
                        entered = True
                        candidate = move_delete_node(current, live[rng.randrange(min(4, len(live)))],
                                                     rng, deadline=until)
                elif kind == 'joint_delete':
                    fanouts = _fanouts(current)
                    live = sorted((j for j,f in enumerate(fanouts) if f and current.nodes[j].external is None), key=fanouts.__getitem__)[:8]
                    if len(live) >= 2:
                        entered = True
                        j,k = rng.sample(live,2)
                        candidate = move_joint_delete(current,j,k,rng,deadline=until)
                elif kind == "m6":
                    pair = _pick_m6_pair(current, rng)
                    if pair is not None:
                        # State-local retry cap: bound how often the same pair is
                        # retried on the *unchanged* network.  This is a budget
                        # rule, not a feasibility claim -- a timed-out attempt is
                        # retried up to the cap and never recorded as
                        # infeasible.  Counts die with the state object, so any
                        # accepted move gives every pair a fresh allowance.
                        attempt = m6_tries.get((id(current), pair), 0)
                        if m6_pair_retry_cap is not None and attempt >= m6_pair_retry_cap:
                            stats["m6"]["suppressed"] = stats["m6"].get("suppressed", 0) + 1
                        else:
                            m6_tries[(id(current), pair)] = attempt + 1
                            entered = True
                            candidate = move_shared_intermediate(
                                current, *pair, rng, reuse_bonus=reuse_bonus, deadline=until,
                                strategy=m6_strategy, release_mode=m6_release, h_mode=m6_h_mode,
                                ordered_root=m6_ordered_root, overlap=m6_overlap, root_support=m6_root_support,
                                max_new=m6_max_new, beam_width=m6_beam_width, profile=profile)
                elif kind == "resupport":
                    eligible = [j for j, node in enumerate(current.nodes)
                                if len(node.fanins) >= 2 or any(ref[0] == "node" for ref in node.fanins)]
                    if eligible:
                        if m5_mode == "heur" and rng.random() >= m5_explore_prob:
                            ranked = _m5_rank_pivots(current, eligible)
                            top = ranked[:min(8, len(ranked))]
                            pivot = rng.choices(top, weights=range(len(top), 0, -1))[0]
                            guided_pivots += 1
                        else:
                            pivot = rng.choice(eligible)
                            exploratory_pivots += int(m5_mode == "heur")
                        entered = True
                        candidate, profile = resupport(pivot, until)
        except _SearchTimeout:
            profile["timed_out"] = True
        elapsed = perf_counter() - tick
        # In intensification mode the M6 phase already accounted for its own
        # wall time (it probes several pairs), so do not charge it twice.
        if not (m6_intensify and kind == "m6"):
            stats[kind]["seconds"] += elapsed
        move_timed_out = bool(profile.get("timed_out", False) or perf_counter() >= until)
        stats[kind]["timed_out"] += int(move_timed_out)
        stats[kind]["entered"] += int(entered)
        stats[kind]["completed"] += int(entered and not move_timed_out)
        if kind == "cone_lns":
            for key, value in profile.items():
                if key == "cache_enabled":
                    continue
                if isinstance(value, (int, float)):
                    cone_profile[key] = (max(cone_profile.get(key, 0), value)
                                         if key.endswith("_peak") else cone_profile.get(key, 0) + value)
            outcome = profile.get("outcome", "selection_timeout" if move_timed_out else "not_entered")
            cone_profile["outcomes"][outcome] = cone_profile["outcomes"].get(outcome, 0) + 1
            if profile.get("timeout_phase"):
                phase = profile["timeout_phase"]
                cone_profile["timeout_phases"][phase] = cone_profile["timeout_phases"].get(phase, 0) + 1
        if kind == "m6":
            for key, value in profile.items():
                if isinstance(value, (int, float)):
                    m6_profile[key] = m6_profile.get(key, 0) + value
        if kind in {'rewire', 'resupport'}:
            outcome = profile.get('outcome', 'budget_exhausted' if move_timed_out else 'completed')
            outcomes = stats[kind].setdefault('outcomes', {})
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            for key in ('reuse_single_attempts', 'reuse_pair_attempts', 'reuse_feasible',
                        'reuse_budget_exhausted', 'normalized_no_gain', 'validation_failed'):
                stats[kind][key] = stats[kind].get(key, 0) + profile.get(key, 0)
        # Validate a completed proposal even when its search deadline just
        # expired. This never resumes enumeration or commits a partial state.
        acceptance_tick = perf_counter()
        accepted = accept(candidate, kind)
        acceptance_seconds = perf_counter() - acceptance_tick
        stats[kind]["acceptance_seconds"] += acceptance_seconds
        stats[kind]["total_seconds"] += elapsed + acceptance_seconds
        history.append(dict(iteration=iteration, move=kind, accepted=accepted,
                            best=best_metric[0], cost=current_metric[0],
                            seconds=elapsed, acceptance_seconds=acceptance_seconds,
                            total_seconds=elapsed + acceptance_seconds,
                            move_timed_out=move_timed_out,
                            timed_out=stats[kind]["timed_out"]))
        if kind == 'rewire':
            history[-1]['m3'] = profile
        if log_every and iteration % log_every == 0:
            print(f"[ml-sa] iter={iteration} best={best_metric} stall={stall}", flush=True)

    wall_seconds = perf_counter() - started
    proposal_seconds = sum(item["seconds"] for item in stats.values())
    acceptance_seconds = sum(item["acceptance_seconds"] for item in stats.values())
    timing_breakdown = dict(
        initialization_seconds=initialization_seconds, m5_sweep_seconds=sweep_seconds,
        proposal_seconds=proposal_seconds, acceptance_seconds=acceptance_seconds,
        loop_overhead_seconds=max(0.0, wall_seconds - initialization_seconds - sweep_seconds
                                  - proposal_seconds - acceptance_seconds),
        seconds_scope="moves.seconds = selection + proposal; total_seconds also includes acceptance",
        nested_scope="validation/normalize/metric are inside acceptance; cone stages are inside proposal",
    )
    best.meta["optimize"] = dict(
        start_cost=start_cost, final_cost=best_metric[0], iterations=iteration,
        first_area_reduction_s=first_area_reduction_s,
        wall_seconds=wall_seconds, m5_sweep_attempts=sweep_attempts,
        m5_sweep_accepts=sweep_accepts, m5_mode=m5_mode,
        m5_beam_width=m5_beam_width if m5_mode == "heur" else None,
        m5_guided_pivots=guided_pivots, m5_exploratory_pivots=exploratory_pivots,
        m5_exact_attempts=exact_attempts, m5_exact_seconds=exact_seconds,
        move_time_budget_s=move_time_budget_s, m6_profile=m6_profile,
        m6_ordered_root=m6_ordered_root, m6_overlap=m6_overlap, m6_strategy=m6_strategy,
        m2_exact_h=m2_exact_h, m6_root_support=m6_root_support,
        m6_release=m6_release, m6_h_mode=m6_h_mode,
        m6_max_new=m6_max_new, m6_beam_width=m6_beam_width,
        cone_cache=cone_cache, cone_lns_profile=cone_profile,
        joint_delete=joint_delete, stall_explore=stall_explore,
        m3_repair=m3_repair, m3_output_reuse=m3_output_reuse,
        m5_output_reuse=m5_output_reuse,
        whole_rebuild=whole_rebuild,escape_stall_trigger=escape_trigger,
        m6_pair_retry_cap=m6_pair_retry_cap,
        m6_schedule=m6_schedule,
        m6_stall_trigger=m6_stall_trigger if m6_intensify else None,
        m6_stall_time_fraction=(m6_stall_time_fraction if m6_intensify else None),
        m6_stall_time_seconds=(m6_stall_time_threshold if m6_intensify else None),
        m6_budget_fraction=m6_budget_fraction if m6_intensify else None,
        m6_call_budget_s=m6_call_budget_s if m6_intensify else None,
        m6_intensify_used_seconds=m6_intensify_used if m6_intensify else None,
        m6_suppressed=stats["m6"].get("suppressed", 0) if "m6" in stats else 0,
        timing_breakdown=timing_breakdown, m5_sweep_area_gain=sweep_area_gain,
        stop_reason="area_lower_bound" if bound_reached else "deadline" if perf_counter() >= round_deadline else "stall",
        moves=stats,
    )
    return best, history
