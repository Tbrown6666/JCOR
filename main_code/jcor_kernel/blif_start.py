#!/usr/bin/env python3
"""Recover a top-level decomposition structure from a known-good BLIF network.

The mapping used for warm-starting the joint structural search:

- each PO's root node: PI fanins become direct inputs (d), internal fanins
  become macros (a), and a macro's support (x) is the set of PIs in that
  internal node's transitive cone;
- POs that are directly a PI become single-direct outputs;
- roots with more than K fanins (unmapped nodes in the source network)
  fall back to a single full-essential-support macro for that output, which
  is always information-preserving.

Outputs are matched to the target functions by exhaustively evaluating the
BLIF over all input rows, so PLA/BLIF output ordering does not matter.
"""
from __future__ import annotations

from pathlib import Path

from .feasible_starts import build_decision, is_structurally_valid


def parse_blif(path: Path):
    """Minimal .blif reader: returns (inputs, outputs, nodes, cones).

    nodes: name -> (fanins, cover) where cover rows are (pattern, outbit).
    """
    inputs: list[str] = []
    outputs: list[str] = []
    nodes: dict[str, tuple[list[str], list[tuple[str, str]]]] = {}
    text = path.read_text()
    # Join continuation lines.
    lines: list[str] = []
    for raw in text.splitlines():
        if lines and lines[-1].endswith("\\"):
            lines[-1] = lines[-1][:-1] + " " + raw.strip()
        else:
            lines.append(raw.strip())
    current: str | None = None
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if line.startswith(".inputs"):
            inputs.extend(line.split()[1:])
        elif line.startswith(".outputs"):
            outputs.extend(line.split()[1:])
        elif line.startswith(".names"):
            parts = line.split()
            current = parts[-1]
            nodes[current] = (parts[1:-1], [])
        elif line.startswith("."):
            current = None
        elif current is not None:
            parts = line.split()
            if len(parts) == 1:
                # A single-field cover row is the constant 0 or 1 of this
                # .names, never a fanin pattern: the value itself is the
                # outbit.  Treating every such row as constant 1 turned
                # constant-0 nodes into constant-1 nodes (see the tests in
                # tests/test_blif_start.py).
                nodes[current][1].append(("", parts[0]))
            else:
                nodes[current][1].append((parts[0], parts[1]))
    return inputs, outputs, nodes


def evaluate(nodes, inputs: list[str], signals: list[str], rows: int):
    """Evaluate signals over all 2^len(inputs) rows; returns {name: int bitset}.

    Bit v of the bitset = the signal's value on input row v (row bit i =
    inputs[i], matching the PLA readers MSB-first convention handled by the
    caller).  Internal nodes are resolved recursively in dependency order.
    """
    n = len(inputs)
    values: dict[str, int] = {}
    for i, name in enumerate(inputs):
        bits = 0
        for v in range(rows):
            if (v >> (n - 1 - i)) & 1:
                bits |= 1 << v
        values[name] = bits
    index = {name: i for i, name in enumerate(inputs)}

    def node_value(name: str) -> int:
        if name in values:
            return values[name]
        fanins, cover = nodes[name]
        fanin_values = [node_value(f) for f in fanins]
        # BLIF allows the cover to list the OFF set (outbit 0), in which case
        # the default output is 1 and matching rows produce 0.
        default = 1 if cover and all(outbit == "0" for _, outbit in cover) else 0
        out = 0
        for v in range(rows):
            bit = default
            for pattern, outbit in cover:
                if all(
                    c == "-" or ((fv >> v) & 1) == int(c)
                    for c, fv in zip(pattern, fanin_values)
                ):
                    bit = int(outbit)
                    break
            if bit:
                out |= 1 << v
        values[name] = out
        return out

    for name in nodes:
        node_value(name)
    return {s: node_value(s) if s in nodes else values.get(s, 0) for s in signals}


def decision_from_blif(
    blif_path: Path,
    variables: tuple[str, ...],
    targets,
    output_names: tuple[str, ...],
    k: int,
) -> "object":
    """Build a GeneralStructuralDecision warm start from a mapped network."""
    inputs, outputs, nodes = parse_blif(blif_path)
    if set(inputs) != set(variables):
        raise ValueError(
            f"BLIF inputs {sorted(inputs)} != problem variables {sorted(variables)}"
        )
    n = len(variables)
    rows = 1 << n
    # Evaluate every PO and match to targets by truth table.
    po_values = evaluate(nodes, inputs, outputs, rows)
    target_rows = {po_values[name]: index for index, name in enumerate(outputs)}
    order = []
    for function in targets:
        bits = 0
        for v in range(rows):
            # Row bits follow the BLIF .inputs order — the same convention
            # evaluate() used for the PI bitsets.
            assignment = {
                name: (v >> (n - 1 - i)) & 1 for i, name in enumerate(inputs)
            }
            if function.value_for(assignment):
                bits |= 1 << v
        if bits not in target_rows:
            raise ValueError("no BLIF output matches a target function")
        order.append(outputs[target_rows[bits]])

    # Transitive PI cones for internal nodes (nodes are single-output).
    cones: dict[str, set[str]] = {}

    def cone(name: str) -> set[str]:
        if name in cones:
            return cones[name]
        if name in nodes:
            fanins, _ = nodes[name]
            result: set[str] = set()
            for f in fanins:
                result |= cone(f)
        else:
            result = {name}
        cones[name] = result
        return result

    macro_index: dict[str, int] = {}
    supports: list[set[str]] = []
    direct_sets: list[set[str]] = []
    output_macros: list[set[int]] = []
    for out_name in order:
        direct: set[str] = set()
        macros: set[int] = set()
        if out_name in nodes:
            fanins, _ = nodes[out_name]
            for f in fanins:
                if f in nodes:
                    if f not in macro_index:
                        macro_index[f] = len(supports)
                        supports.append(cone(f))
                    macros.add(macro_index[f])
                else:
                    direct.add(f)
        else:
            direct.add(out_name)
        if len(direct) + len(macros) > k:
            # Unmapped wide root: fall back to a single full-support macro
            # for this output (information-preserving by construction).
            full = cone(out_name)
            key = f"__wide__{out_name}"
            macro_index[key] = len(supports)
            supports.append(set(full))
            direct = set()
            macros = {macro_index[key]}
        direct_sets.append(direct)
        output_macros.append(macros)
    return build_decision(tuple(variables), supports, direct_sets, output_macros, k)


