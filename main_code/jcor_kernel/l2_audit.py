"""Exact, read-only L2 compatibility audit for LUT-domain MFFWs.

For a window with leaves L and roots R, the audit enumerates every reachable
leaf code ``l`` and every proposed root vector ``y``.  ``(l, y)`` is compatible
iff no primary-input assignment with ``L=l`` can distinguish the original
network from a copy in which the window roots are overridden by ``y``.

The host CNF is built once per benchmark.  One incremental SAT solver is then
used per window; leaf reachability and all compatibility queries are issued as
assumptions.  The module never synthesizes, splices, or writes a network.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import threading
import time
from typing import Iterable

from .lut_mffw import Network, Window, evaluate, local_network, normalize, read_blif, windows


def _sat_solver(clauses: list[list[int]], requested: str | None):
    try:
        from pysat.solvers import Solver
    except ImportError as exc:  # pragma: no cover - exercised by the system Python
        raise RuntimeError(
            "L2 audit requires python-sat. Install it in the invoking Python "
            "environment (for example: python -m pip install python-sat)."
        ) from exc

    # The audit needs asynchronous interrupt + solve_limited for a hard
    # per-window wall clock. CaDiCaL's PySAT wrapper does not implement that
    # interface, so prefer backends that do.
    if requested and requested.startswith("cadical"):
        raise RuntimeError(
            "CaDiCaL's python-sat wrapper does not support interruptible "
            "solve_limited; use glucose4 or minisat22 for the L2 audit."
        )
    names = [requested] if requested else ["glucose4", "minisat22"]
    errors = []
    for name in names:
        try:
            return Solver(name=name, bootstrap_with=clauses), name
        except Exception as exc:  # pragma: no cover - backend availability varies
            errors.append(f"{name}: {exc}")
    raise RuntimeError("No requested python-sat backend is available: " + "; ".join(errors))


@dataclass
class _HostCNF:
    clauses: list[list[int]]
    signal_vars: dict[str, int]
    next_var: int


def _new_var(state: list[int]) -> int:
    value = state[0]
    state[0] += 1
    return value


def _encode_lut(clauses: list[list[int]], out: int, fanins: list[int], truth: str) -> None:
    """Truth-table Tseitin encoding for one LUT (at most 6 fanins)."""
    if len(truth) != 1 << len(fanins):
        raise ValueError("Malformed LUT truth table")
    for row, bit in enumerate(truth):
        clause = []
        for i, var in enumerate(fanins):
            value = (row >> (len(fanins) - 1 - i)) & 1
            clause.append(-var if value else var)  # an input mismatch
        clause.append(out if bit == "1" else -out)
        clauses.append(clause)


def _encode_xor(clauses: list[list[int]], out: int, left: int, right: int) -> None:
    clauses.extend([
        [left, right, -out],
        [-left, -right, -out],
        [left, -right, out],
        [-left, right, out],
    ])


def encode_host(net: Network) -> _HostCNF:
    """Encode the normalized original host once for all audited windows."""
    state = [1]
    signal_vars = {name: _new_var(state) for name in net.inputs}
    clauses: list[list[int]] = []
    for gate in net.gates:
        out = _new_var(state)
        signal_vars[gate.name] = out
        _encode_lut(clauses, out, [signal_vars[f] for f in gate.fanins], gate.truth)
    return _HostCNF(clauses, signal_vars, state[0])


@dataclass
class _WindowCNF:
    clauses: list[list[int]]
    leaf_vars: list[int]
    override_vars: list[int]
    miter_activation: int
    variables: int
    affected_outputs: int


def encode_window_miter(net: Network, window: Window, host: _HostCNF) -> _WindowCNF:
    """Add only the root transitive-fanout copy needed by this window miter."""
    clauses = list(host.clauses)
    state = [host.next_var]
    override = {root: _new_var(state) for root in window.roots}
    new_vars = {name: host.signal_vars[name] for name in net.inputs}
    new_vars.update(override)
    affected = set(window.roots)

    for gate in net.gates:
        if gate.name in window.members:
            continue
        hidden = set(gate.fanins) & (set(window.members) - set(window.roots))
        if hidden:
            raise ValueError(
                f"MFFW boundary is not closed; outside node {gate.name} reads {sorted(hidden)}"
            )
        if any(f in affected for f in gate.fanins):
            out = _new_var(state)
            new_vars[gate.name] = out
            affected.add(gate.name)
            _encode_lut(clauses, out, [new_vars.get(f, host.signal_vars[f]) for f in gate.fanins], gate.truth)
        else:
            new_vars[gate.name] = host.signal_vars[gate.name]

    diffs = []
    for output in net.outputs:
        new_output = override.get(output, new_vars.get(output, host.signal_vars[output]))
        old_output = host.signal_vars[output]
        if new_output == old_output:
            continue
        diff = _new_var(state)
        _encode_xor(clauses, diff, old_output, new_output)
        diffs.append(diff)
    activation = _new_var(state)
    clauses.append([-activation, *diffs])
    return _WindowCNF(
        clauses=clauses,
        leaf_vars=[host.signal_vars[name] for name in window.leaves],
        override_vars=[override[name] for name in window.roots],
        miter_activation=activation,
        variables=state[0] - 1,
        affected_outputs=len(diffs),
    )


def _bits_assumptions(variables: list[int], code: int) -> list[int]:
    width = len(variables)
    return [var if (code >> (width - 1 - i)) & 1 else -var
            for i, var in enumerate(variables)]


def _original_root_codes(net: Network, window: Window) -> list[int]:
    local = local_network(net, window)
    values = evaluate(local)
    result = []
    for leaf_code in range(1 << len(window.leaves)):
        code = 0
        for root in window.roots:
            code = (code << 1) | ((values[root] >> leaf_code) & 1)
        result.append(code)
    return result


def audit_window(
    net: Network,
    window: Window,
    host_cnf: _HostCNF,
    *,
    timeout: float,
    solver_name: str | None = None,
) -> dict:
    """Enumerate the exact reachable-row L2 relation for one window."""
    started = time.perf_counter()
    encoded = encode_window_miter(net, window, host_cnf)
    solver, backend = _sat_solver(encoded.clauses, solver_name)
    timer = None
    timed_out = False
    calls = sat_calls = unsat_calls = 0
    reachable_rows = legal_pairs = flexible_rows = 0
    flexible_root_bits = joint_only = joint_rows = 0
    per_root_flexible = [0] * len(window.roots)
    legal_histogram: Counter[int] = Counter()
    original_codes = _original_root_codes(net, window)

    def solve(assumptions: list[int]) -> bool | None:
        nonlocal calls, sat_calls, unsat_calls, timed_out
        calls += 1
        answer = solver.solve_limited(assumptions=assumptions, expect_interrupt=True)
        if answer is None:
            timed_out = True
        elif answer:
            sat_calls += 1
        else:
            unsat_calls += 1
        return answer

    if timeout > 0:
        timer = threading.Timer(timeout, solver.interrupt)
        timer.daemon = True
        timer.start()
    try:
        for leaf_code in range(1 << len(window.leaves)):
            leaf = _bits_assumptions(encoded.leaf_vars, leaf_code)
            reachable = solve([-encoded.miter_activation, *leaf])
            if reachable is None:
                break
            if not reachable:
                continue
            reachable_rows += 1
            legal = set()
            for root_code in range(1 << len(window.roots)):
                root = _bits_assumptions(encoded.override_vars, root_code)
                counterexample = solve([encoded.miter_activation, *leaf, *root])
                if counterexample is None:
                    break
                if not counterexample:  # UNSAT means no distinguishing PI assignment.
                    legal.add(root_code)
            if timed_out:
                break
            original = original_codes[leaf_code]
            if original not in legal:
                raise RuntimeError(
                    f"internal L2 miter error: original root vector is incompatible "
                    f"for pivot {window.pivot}, leaf code {leaf_code}"
                )
            count = len(legal)
            legal_pairs += count
            legal_histogram[count] += 1
            if count > 1:
                flexible_rows += 1
            allowed_single = set()
            for bit in range(len(window.roots)):
                candidate = original ^ (1 << (len(window.roots) - 1 - bit))
                if candidate in legal:
                    allowed_single.add(bit)
                    flexible_root_bits += 1
                    per_root_flexible[bit] += 1
            row_has_joint_only = False
            for candidate in legal:
                changed = original ^ candidate
                if changed.bit_count() < 2:
                    continue
                changed_bits = {
                    bit for bit in range(len(window.roots))
                    if changed & (1 << (len(window.roots) - 1 - bit))
                }
                if changed_bits.isdisjoint(allowed_single):
                    joint_only += 1
                    row_has_joint_only = True
            joint_rows += int(row_has_joint_only)
    finally:
        if timer is not None:
            timer.cancel()
        try:
            solver.clear_interrupt()
        except NotImplementedError:  # defensive for explicitly named backends
            pass
        solver.delete()

    full_leaf_rows = 1 << len(window.leaves)
    root_vectors = 1 << len(window.roots)
    complete = not timed_out
    care_denominator = reachable_rows * root_vectors
    specified_legal = legal_pairs + (full_leaf_rows - reachable_rows) * root_vectors
    return {
        "status": "complete" if complete else "timeout",
        "pivot": window.pivot,
        "members": len(window.members),
        "leaves": list(window.leaves),
        "leaf_count": len(window.leaves),
        "roots": list(window.roots),
        "root_count": len(window.roots),
        "old_window_luts": window.old_luts,
        "reachable_leaf_rows": reachable_rows,
        "all_leaf_rows": full_leaf_rows,
        "reachable_row_ratio": reachable_rows / full_leaf_rows,
        "legal_relation_pairs": legal_pairs,
        "care_relation_pairs": care_denominator,
        "relation_density": legal_pairs / care_denominator if care_denominator else None,
        "specification_density_including_sdc": specified_legal / (full_leaf_rows * root_vectors),
        "flexible_rows": flexible_rows,
        "flexible_row_ratio": flexible_rows / reachable_rows if reachable_rows else None,
        "flexible_root_bits": flexible_root_bits,
        "flexible_root_bit_ratio": (
            flexible_root_bits / (reachable_rows * len(window.roots))
            if reachable_rows and window.roots else None
        ),
        "flexible_root_bits_by_root": dict(zip(window.roots, per_root_flexible)),
        "joint_only_vectors": joint_only,
        "joint_only_rows": joint_rows,
        "joint_only_row_ratio": joint_rows / reachable_rows if reachable_rows else None,
        "deterministic": complete and flexible_rows == 0,
        "legal_vectors_per_row_histogram": {
            str(key): legal_histogram[key] for key in sorted(legal_histogram)
        },
        "sat": {
            "backend": backend,
            "variables": encoded.variables,
            "clauses": len(encoded.clauses),
            "affected_primary_outputs": encoded.affected_outputs,
            "calls": calls,
            "sat_calls": sat_calls,
            "unsat_calls": unsat_calls,
            "wall_seconds": time.perf_counter() - started,
            "timeout_seconds": timeout,
        },
    }


def select_windows(net: Network, max_leaves: int, max_roots: int, count: int) -> tuple[list[Window], dict]:
    inventory = list(windows(net))
    eligible = [w for w in inventory if len(w.leaves) <= max_leaves and len(w.roots) <= max_roots]
    eligible.sort(key=lambda w: (-w.old_luts, len(w.leaves), len(w.roots), w.pivot))
    return eligible[:count], {
        "all_windows": len(inventory),
        "eligible_windows": len(eligible),
        "selected_windows": min(count, len(eligible)),
        "skipped_by_bounds": len(inventory) - len(eligible),
    }


def _write_window_csv(path: Path, rows: Iterable[dict]) -> None:
    fields = [
        "pivot", "status", "old_window_luts", "members", "leaf_count", "root_count",
        "reachable_leaf_rows", "all_leaf_rows", "flexible_rows", "flexible_row_ratio",
        "legal_relation_pairs", "care_relation_pairs", "relation_density",
        "flexible_root_bits", "flexible_root_bit_ratio", "joint_only_vectors",
        "joint_only_rows", "joint_only_row_ratio", "deterministic", "sat_calls",
        "sat_seconds", "sat_backend",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **{key: row.get(key) for key in fields},
                "sat_calls": row["sat"]["calls"],
                "sat_seconds": row["sat"]["wall_seconds"],
                "sat_backend": row["sat"]["backend"],
            })


def _allocate(parent: Path, stem: str) -> Path:
    candidate = parent / stem
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stem}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def audit_benchmark(
    source: Path,
    output_parent: Path,
    *,
    max_leaves: int = 9,
    max_roots: int = 3,
    window_count: int = 50,
    window_timeout: float = 300.0,
    benchmark_timeout: float = 3600.0,
    solver_name: str | None = None,
) -> tuple[Path, dict]:
    """Audit one BLIF and write JSON/CSV reports without emitting a new network."""
    if max_leaves < 0 or max_roots < 1 or window_count < 1:
        raise ValueError("max-leaves must be nonnegative; max-roots/window-count must be positive")
    if window_timeout <= 0 or benchmark_timeout < 0:
        raise ValueError("window-timeout must be positive; benchmark-timeout must be nonnegative")
    source = source.resolve()
    started = time.perf_counter()
    raw = read_blif(source)
    net = normalize(raw)
    selected, inventory = select_windows(net, max_leaves, max_roots, window_count)
    host_started = time.perf_counter()
    host_cnf = encode_host(net)
    host_seconds = time.perf_counter() - host_started
    case = _allocate(output_parent.resolve(), source.stem + "_l2_audit")
    rows = []
    stop_reason = "selected_windows_complete"
    for index, window in enumerate(selected):
        elapsed = time.perf_counter() - started
        if benchmark_timeout > 0 and elapsed >= benchmark_timeout:
            stop_reason = "benchmark_timeout"
            break
        timeout = window_timeout
        if benchmark_timeout > 0:
            timeout = min(timeout, max(0.001, benchmark_timeout - elapsed))
        print(
            f"[L2 {source.stem} {index + 1}/{len(selected)}] "
            f"pivot={window.pivot} old={window.old_luts} "
            f"leaves={len(window.leaves)} roots={len(window.roots)}",
            flush=True,
        )
        row = audit_window(net, window, host_cnf, timeout=timeout, solver_name=solver_name)
        rows.append(row)
        print(
            f"  {row['status']}: flexible={row['flexible_rows']}/"
            f"{row['reachable_leaf_rows']} density={row['relation_density']} "
            f"SAT-calls={row['sat']['calls']} time={row['sat']['wall_seconds']:.3f}s",
            flush=True,
        )

    complete = [row for row in rows if row["status"] == "complete"]
    deterministic = sum(bool(row["deterministic"]) for row in complete)
    total_reachable = sum(row["reachable_leaf_rows"] for row in complete)
    total_flexible = sum(row["flexible_rows"] for row in complete)
    total_legal = sum(row["legal_relation_pairs"] for row in complete)
    total_relation = sum(row["care_relation_pairs"] for row in complete)
    report = {
        "schema": "icg-gomfd-l2-audit-v1",
        "source": str(source),
        "read_only": True,
        "network": {"raw": raw.metrics(), "normalized": net.metrics()},
        "configuration": {
            "max_leaves": max_leaves,
            "max_roots": max_roots,
            "window_count": window_count,
            "window_timeout_seconds": window_timeout,
            "benchmark_timeout_seconds": benchmark_timeout,
            "solver": solver_name or "automatic",
            "selection": "descending old_window_luts, then leaves, roots, pivot",
        },
        "inventory": inventory,
        "host_cnf": {
            "variables": host_cnf.next_var - 1,
            "clauses": len(host_cnf.clauses),
            "build_seconds": host_seconds,
        },
        "windows": rows,
        "summary": {
            "attempted_windows": len(rows),
            "complete_windows": len(complete),
            "timeout_windows": len(rows) - len(complete),
            "deterministic_windows": deterministic,
            "deterministic_window_ratio": deterministic / len(complete) if complete else None,
            "flexible_windows": len(complete) - deterministic,
            "reachable_leaf_rows": total_reachable,
            "flexible_rows": total_flexible,
            "flexible_row_ratio": total_flexible / total_reachable if total_reachable else None,
            "legal_relation_pairs": total_legal,
            "care_relation_pairs": total_relation,
            "relation_density": total_legal / total_relation if total_relation else None,
            "flexible_root_bits": sum(row["flexible_root_bits"] for row in complete),
            "joint_only_vectors": sum(row["joint_only_vectors"] for row in complete),
            "joint_only_rows": sum(row["joint_only_rows"] for row in complete),
            "sat_calls": sum(row["sat"]["calls"] for row in rows),
            "sat_wall_seconds": sum(row["sat"]["wall_seconds"] for row in rows),
            "total_wall_seconds": time.perf_counter() - started,
            "stop_reason": stop_reason,
        },
    }
    (case / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_window_csv(case / "windows.csv", rows)
    return case, report
