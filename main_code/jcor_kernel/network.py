"""Canonical LUT DAG, candidate, verification, and BLIF export support."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .boolean import BooleanFunction, TruthTable, assignment_bit, reorder_values


@dataclass(frozen=True, order=True)
class Signal:
    kind: str  # input, node, or const
    name: str

    @classmethod
    def primary(cls, name: str) -> "Signal":
        return cls("input", name)

    @classmethod
    def node(cls, name: str) -> "Signal":
        return cls("node", name)

    @classmethod
    def constant(cls, value: int) -> "Signal":
        return cls("const", str(int(value)))

    def display(self) -> str:
        return self.name if self.kind != "const" else f"const{self.name}"


@dataclass(frozen=True)
class LUTNode:
    node_id: str
    fanins: tuple[Signal, ...]
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.values) != 1 << len(self.fanins):
            raise ValueError("LUT truth-table width mismatch")


@dataclass(frozen=True)
class Candidate:
    function: BooleanFunction
    root: Signal
    nodes: Mapping[str, LUTNode]
    depth: int
    edge_count: int
    method: str
    decomposition: Mapping[str, object] = field(default_factory=dict)

    @property
    def lut_ids(self) -> frozenset[str]:
        return frozenset(self.nodes)

    @property
    def lut_count(self) -> int:
        return len(self.nodes)

    @property
    def candidate_id(self) -> str:
        payload = self.root.kind + ":" + self.root.name + "|" + "|".join(sorted(self.nodes))
        return sha256(payload.encode("utf-8")).hexdigest()[:16]


def _essential_positions(values: Sequence[int], count: int) -> tuple[int, ...]:
    essential: list[int] = []
    for position in range(count):
        mask = 1 << (count - position - 1)
        if any(
            values[index] != values[index | mask]
            for index in range(1 << count)
            if not index & mask
        ):
            essential.append(position)
    return tuple(essential)


def _drop_nonessential(
    fanins: Sequence[Signal], values: Sequence[int]
) -> tuple[tuple[Signal, ...], tuple[int, ...]]:
    keep = _essential_positions(values, len(fanins))
    if len(keep) == len(fanins):
        return tuple(fanins), tuple(int(value) for value in values)
    reduced: list[int] = []
    for small_index in range(1 << len(keep)):
        old_index = 0
        for old_position in range(len(fanins)):
            old_index <<= 1
            if old_position in keep:
                offset = keep.index(old_position)
                old_index |= assignment_bit(small_index, len(keep), offset)
        reduced.append(int(values[old_index]))
    return tuple(fanins[position] for position in keep), tuple(reduced)


def make_lut(
    fanins: Sequence[Signal], values: Sequence[int], *, k: int
) -> tuple[Signal, LUTNode | None]:
    """Canonicalize a local function and return a signal plus optional LUT."""
    if len(set(fanins)) != len(fanins):
        raise ValueError("duplicate fanins must be collapsed before LUT creation")
    fanins, values = _drop_nonessential(fanins, values)
    if not fanins:
        return Signal.constant(values[0]), None
    order = tuple(sorted(range(len(fanins)), key=lambda pos: fanins[pos]))
    sorted_fanins = tuple(fanins[pos] for pos in order)
    if order != tuple(range(len(fanins))):
        old_names = tuple(str(index) for index in range(len(fanins)))
        new_names = tuple(str(index) for index in order)
        values = reorder_values(values, old_names, new_names)
    if len(sorted_fanins) == 1 and values == (0, 1):
        return sorted_fanins[0], None
    if len(sorted_fanins) > k:
        raise ValueError(f"attempted to create a {len(sorted_fanins)}-input LUT with K={k}")
    serial = ";".join(f"{signal.kind}:{signal.name}" for signal in sorted_fanins)
    serial += "|" + "".join(map(str, values))
    node_id = "lut_" + sha256(serial.encode("utf-8")).hexdigest()[:16]
    node = LUTNode(node_id, sorted_fanins, tuple(values))
    return Signal.node(node_id), node


def merge_nodes(candidates: Iterable[Candidate]) -> dict[str, LUTNode]:
    result: dict[str, LUTNode] = {}
    for candidate in candidates:
        for node_id, node in candidate.nodes.items():
            old = result.get(node_id)
            if old is not None and old != node:
                raise ValueError(f"canonical LUT collision: {node_id}")
            result[node_id] = node
    return result


def topological_nodes(nodes: Mapping[str, LUTNode]) -> list[LUTNode]:
    ordered: list[LUTNode] = []
    active: set[str] = set()
    done: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in done:
            return
        if node_id in active:
            raise ValueError(f"cycle in LUT network at {node_id}")
        if node_id not in nodes:
            raise ValueError(f"missing LUT node {node_id}")
        active.add(node_id)
        node = nodes[node_id]
        for fanin in node.fanins:
            if fanin.kind == "node":
                visit(fanin.name)
            elif fanin.kind not in {"input", "const"}:
                raise ValueError(f"unknown signal kind {fanin.kind}")
        active.remove(node_id)
        done.add(node_id)
        ordered.append(node)

    for identifier in sorted(nodes):
        visit(identifier)
    return ordered


def reachable_nodes(
    nodes: Mapping[str, LUTNode], roots: Sequence[Signal]
) -> dict[str, LUTNode]:
    """Return only the transitive LUT fanin cone of ``roots``."""
    needed: set[str] = set()

    def visit(signal: Signal) -> None:
        if signal.kind != "node" or signal.name in needed:
            return
        node = nodes.get(signal.name)
        if node is None:
            raise ValueError(f"missing LUT node {signal.name}")
        needed.add(signal.name)
        for fanin in node.fanins:
            visit(fanin)

    for root in roots:
        visit(root)
    return {node_id: nodes[node_id] for node_id in needed}


def network_metrics(
    nodes: Mapping[str, LUTNode], roots: Sequence[Signal]
) -> tuple[int, int, int, int]:
    nodes = reachable_nodes(nodes, roots)
    depths: dict[str, int] = {}
    for node in topological_nodes(nodes):
        depths[node.node_id] = 1 + max(
            (depths[fanin.name] if fanin.kind == "node" else 0 for fanin in node.fanins),
            default=0,
        )
    output_depth = max(
        (depths[root.name] if root.kind == "node" else 0 for root in roots),
        default=0,
    )
    edges = sum(len(node.fanins) for node in nodes.values())
    fanout: dict[str, int] = {node_id: 0 for node_id in nodes}
    for node in nodes.values():
        for fanin in node.fanins:
            if fanin.kind == "node":
                fanout[fanin.name] += 1
    for root in roots:
        if root.kind == "node":
            fanout[root.name] += 1
    shared = sum(count > 1 for count in fanout.values())
    return len(nodes), output_depth, edges, shared


def evaluate_network(
    inputs: Sequence[str],
    nodes: Mapping[str, LUTNode],
    roots: Sequence[Signal],
    input_index: int,
) -> tuple[int, ...]:
    nodes = reachable_nodes(nodes, roots)
    input_values = {
        name: assignment_bit(input_index, len(inputs), position)
        for position, name in enumerate(inputs)
    }
    node_values: dict[str, int] = {}

    def signal_value(signal: Signal) -> int:
        if signal.kind == "const":
            return int(signal.name)
        if signal.kind == "input":
            return input_values[signal.name]
        if signal.kind == "node":
            return node_values[signal.name]
        raise ValueError(f"unknown signal kind: {signal.kind}")

    for node in topological_nodes(nodes):
        address = 0
        for fanin in node.fanins:
            address = (address << 1) | signal_value(fanin)
        node_values[node.node_id] = node.values[address]
    return tuple(signal_value(root) for root in roots)


def verify_network(
    table: TruthTable, nodes: Mapping[str, LUTNode], roots: Sequence[Signal], k: int
) -> dict[str, object]:
    errors: list[str] = []
    try:
        reachable = reachable_nodes(nodes, roots)
        orphan_count = len(nodes) - len(reachable)
        if orphan_count:
            errors.append(f"network contains {orphan_count} unreachable LUT node(s)")
    except ValueError as error:
        errors.append(str(error))
    for node in nodes.values():
        if len(node.fanins) > k:
            errors.append(f"{node.node_id} has {len(node.fanins)} fanins > K={k}")
        if len(node.values) != 1 << len(node.fanins):
            errors.append(f"{node.node_id} has malformed truth table")
    try:
        topological_nodes(nodes)
    except ValueError as error:
        errors.append(str(error))

    mismatches: list[dict[str, object]] = []
    total_mismatches = 0
    assignments_checked = 0
    if not errors:
        for index, expected in enumerate(table.rows):
            assignments_checked += 1
            actual = evaluate_network(table.inputs, nodes, roots, index)
            if actual != expected:
                total_mismatches += 1
                if len(mismatches) < 20:
                    mismatches.append(
                        {
                            "input": f"{index:0{len(table.inputs)}b}",
                            "expected": "".join(map(str, expected)),
                            "actual": "".join(map(str, actual)),
                        }
                    )
    return {
        "passed": not errors and total_mismatches == 0,
        "assignments_checked": assignments_checked,
        "mismatch_count": total_mismatches,
        "first_mismatches": mismatches,
        "structural_errors": errors,
    }


def write_blif(
    path: Path,
    *,
    model_name: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    nodes: Mapping[str, LUTNode],
    roots: Sequence[Signal],
) -> None:
    nodes = reachable_nodes(nodes, roots)
    # Give every output-producing LUT its actual primary-output name.  Besides
    # making the BLIF readable, this avoids adding one artificial buffer node per
    # output.  A root output may still fan out internally and is legal as a BLIF
    # net, which is essential for cross-output sharing.
    emitted_node_names: dict[str, str] = {}
    reserved_names = set(inputs) | set(outputs)
    for output, root in zip(outputs, roots):
        if root.kind == "node" and root.name not in emitted_node_names:
            emitted_node_names[root.name] = output
    for node_id in nodes:
        if node_id not in emitted_node_names:
            candidate = node_id
            while candidate in reserved_names or candidate in emitted_node_names.values():
                candidate = "ricg_" + candidate
            emitted_node_names[node_id] = candidate

    def name(signal: Signal) -> str:
        if signal.kind == "const":
            raise ValueError("constant signals are inlined, not named")
        return emitted_node_names[signal.name] if signal.kind == "node" else signal.name

    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"# Recursive ICG-GOMFD-inspired exact-verified result\n.model {model_name}\n")
        stream.write(".inputs " + " ".join(inputs) + "\n")
        stream.write(".outputs " + " ".join(outputs) + "\n")
        for node in topological_nodes(nodes):
            if any(fanin.kind == "const" for fanin in node.fanins):
                raise ValueError("constant LUT fanins should have been simplified")
            stream.write(
                ".names "
                + " ".join(name(item) for item in node.fanins)
                + f" {emitted_node_names[node.node_id]}\n"
            )
            for index, value in enumerate(node.values):
                if value:
                    stream.write(f"{index:0{len(node.fanins)}b} 1\n")
        for output, root in zip(outputs, roots):
            if root.kind == "const":
                stream.write(f".names {output}\n")
                if root.name == "1":
                    stream.write("1\n")
            elif root.kind == "node" and emitted_node_names[root.name] == output:
                continue
            else:
                stream.write(f".names {name(root)} {output}\n1 1\n")
        stream.write(".end\n")
