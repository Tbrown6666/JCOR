"""Phase 2: transactional multi-output replacement and whole-network evaluation.

Rebuild from the ID-stable GIA snapshot, reconnect positive node functions, then
let ABC strash/map the whole network. Only globally verified Pareto improvements
are committed. Original snapshot IDs never refer to a remapped intermediate AIG.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time

from .mffw import abc_quote, run_bounded


@dataclass(frozen=True)
class Gate:
    name: str
    fanins: tuple[str, ...]
    truth: str


def ordered_gates(inputs: list[str], gates: list[Gate]) -> list[Gate]:
    """Iterative DAG validation, including dangling drivers and duplicate nets."""
    drivers = {g.name: g for g in gates}
    if len(drivers) != len(gates) or len(set(inputs)) != len(inputs) or set(inputs) & drivers.keys():
        raise ValueError("Duplicate network driver")
    pending, fanouts = {}, {}
    primary = set(inputs)
    for gate in gates:
        if len(gate.truth) != 1 << len(gate.fanins) or set(gate.truth) - {"0", "1"}:
            raise ValueError("Invalid gate truth table")
        dependencies = set(gate.fanins) - primary
        if any(name not in drivers for name in dependencies):
            raise ValueError("Undriven network input")
        pending[gate.name] = len(dependencies)
        for name in dependencies:
            fanouts.setdefault(name, []).append(gate.name)
    ready = deque(name for name, count in pending.items() if count == 0)
    result = []
    while ready:
        name = ready.popleft()
        result.append(drivers[name])
        for other in fanouts.get(name, []):
            pending[other] -= 1
            if pending[other] == 0:
                ready.append(other)
    if len(result) != len(gates):
        raise ValueError("Cycle in replacement network")
    return result


class SourceGraph:
    def __init__(self, records: list[dict]):
        objects = {r["id"]: r for r in records}
        if len(objects) != len(records) or objects.get(0) != {"kind": "const", "id": 0}:
            raise ValueError("Invalid GIA snapshot IDs/constant")
        if any(r["kind"] not in {"const", "input", "and", "output"} for r in records):
            raise ValueError("Unsupported GIA object")
        self.inputs = [r["id"] for r in records if r["kind"] == "input"]
        self.outputs = [r["fanin"] for r in records if r["kind"] == "output"]
        self.ands = {r["id"]: r["fanins"] for r in sorted(records, key=lambda r: r["id"]) if r["kind"] == "and"}
        self.available = {0, *self.inputs, *self.ands}
        self.fanouts: dict[int, set[int]] = {}
        for node, literals in self.ands.items():
            if len(literals) != 2 or any(type(l) is not int or l < 0 or l//2 >= node or l//2 not in self.available for l in literals):
                raise ValueError("Invalid topological GIA fanins")
            for literal in literals:
                self.fanouts.setdefault(literal//2, set()).add(node)
        if any(type(l) is not int or l < 0 or l//2 not in self.available for l in self.outputs):
            raise ValueError("Invalid GIA CO literal")
        self.co_nodes = {l//2 for l in self.outputs}

    def validate_window(self, window: dict) -> None:
        leaves = window["inputs"]
        if not 2 <= len(leaves) <= 8 or leaves != sorted(set(leaves)) or 0 in leaves or not set(leaves) <= self.available:
            raise ValueError("Invalid window leaves")
        closure = {0, *leaves}
        for node, literals in self.ands.items():
            if all(l//2 in closure for l in literals):
                closure.add(node)
        internals = closure - {0, *leaves}
        outputs = {n for n in internals if n in self.co_nodes or self.fanouts.get(n, set()) - closure}
        if (set(window["internals"]) != internals or len(window["internals"]) != len(internals)
                or set(window["outputs"]) != outputs or len(window["outputs"]) != len(outputs)
                or not outputs or window["seed_root"] not in closure):
            raise ValueError("Window closure or multi-output boundary mismatch")

    def assemble(self, replacements: list[tuple[dict, list[Gate]]]) -> tuple[list[str], list[str], list[Gate]]:
        removed_all: set[int] = set()
        outputs_sel: set[int] = set()
        gates = [Gate("g0", (), "0")]
        for window, local in replacements:
            if removed_all & set(window["internals"]):
                raise ValueError("Overlapping replacement interiors")
            removed_all.update(window["internals"])
            outputs_sel.update(window["outputs"])
            gates.extend(local)
        # An interior node can still escape into kept logic through an AND that
        # is only a cut leaf (leaves are evaluation barriers but keep their
        # original drivers).  Such nodes, and their fanin cones inside the
        # removed region, must keep their original gates; recreated window
        # outputs are already driven by the replacement buffers.
        keep: set[int] = set()
        stack = [n for n in removed_all - outputs_sel
                 if any(f not in removed_all for f in self.fanouts.get(n, ()))]
        while stack:
            node = stack.pop()
            if node in keep or node in outputs_sel:
                continue
            keep.add(node)
            stack.extend(l // 2 for l in self.ands[node] if l // 2 in removed_all)
        removed = removed_all - keep
        for node, (a, b) in self.ands.items():
            if node not in removed:
                truth = "".join(str(((r >> 1) ^ (a & 1)) & ((r & 1) ^ (b & 1))) for r in range(4))
                gates.append(Gate(f"g{node}", (f"g{a//2}", f"g{b//2}"), truth))
        # CO phases are kept at the consumers; replacement outputs are positive GIA nodes.
        outputs = []
        for i, literal in enumerate(self.outputs):
            name = f"po{i}"
            outputs.append(name)
            gates.append(Gate(name, (f"g{literal//2}",), "10" if literal & 1 else "01"))
        inputs = [f"g{n}" for n in self.inputs]
        return inputs, outputs, ordered_gates(inputs, gates)


def local_replacement(graph: SourceGraph, window: dict, document: dict, lut_size: int) -> list[Gate]:
    """Recheck the actual serialized LUT functions against GIA, not a saved PASS flag."""
    graph.validate_window(window)
    inputs = [f"g{n}" for n in window["inputs"]]
    outputs = [f"g{n}" for n in window["outputs"]]
    if document["interface"]["inputs"] != inputs or document["interface"]["outputs"] != outputs:
        raise ValueError("Local network interface differs from window IDs/order")
    names = {node["id"]: f"w{window['window_id']}_n{i}" for i, node in enumerate(document["luts"])}
    if len(names) != len(document["luts"]):
        raise ValueError("Duplicate local LUT IDs")
    const_name = f"w{window['window_id']}_const"

    def signal(item: dict) -> str:
        if item["kind"] == "input" and item["name"] in inputs:
            return item["name"]
        if item["kind"] == "node" and item["name"] in names:
            return names[item["name"]]
        if item["kind"] == "const" and item["name"] in {"0", "1"}:
            return const_name + item["name"]
        raise ValueError("Invalid local signal")

    gates = [Gate(const_name+"0", (), "0"), Gate(const_name+"1", (), "1")]
    for node in document["luts"]:
        if len(node["fanins"]) > lut_size:
            raise ValueError("Local LUT exceeds physical input bound")
        gates.append(Gate(names[node["id"]], tuple(signal(f) for f in node["fanins"]), node["truth_table"]))
    if [o["name"] for o in document["outputs"]] != outputs:
        raise ValueError("Missing, reordered or duplicate local output")
    gates.extend(Gate(o["name"], (signal(o["root"]),), "01") for o in document["outputs"])
    gates = ordered_gates(inputs, gates)
    for row in range(1 << len(inputs)):
        values = {name: (row >> (len(inputs)-1-i)) & 1 for i, name in enumerate(inputs)}
        expected = {0: 0, **{n: values[f"g{n}"] for n in window["inputs"]}}
        for node in sorted(window["internals"]):
            a, b = graph.ands[node]
            expected[node] = (expected[a//2] ^ (a&1)) & (expected[b//2] ^ (b&1))
        for gate in gates:
            index = 0
            for name in gate.fanins:
                index = (index << 1) | values[name]
            values[gate.name] = int(gate.truth[index])
        if any(values[f"g{n}"] != expected[n] for n in window["outputs"]):
            raise ValueError(f"Local LUT truth mismatch at assignment {row}")
    return gates


def conflicts(a: dict, b: dict) -> bool:
    """Shared leaves are fine; modifying another window's leaves/interior is not."""
    ai, bi = set(a["internals"]), set(b["internals"])
    return bool(ai & (bi | set(b["inputs"])) or bi & set(a["inputs"]))


def write_whole_blif(path: Path, inputs: list[str], outputs: list[str], gates: list[Gate]) -> None:
    with path.open("w") as stream:
        stream.write(".model mffw_whole\n.inputs " + " ".join(inputs) + "\n.outputs " + " ".join(outputs) + "\n")
        for gate in gates:
            stream.write(".names " + " ".join((*gate.fanins, gate.name)) + "\n")
            for row, value in enumerate(gate.truth):
                if value == "1":
                    stream.write((f"{row:0{len(gate.fanins)}b} " if gate.fanins else "") + "1\n")
        stream.write(".end\n")


def improves(candidate: dict, current: dict) -> bool:
    return (candidate["lut_count"] <= current["lut_count"] and candidate["depth"] <= current["depth"]
            and (candidate["lut_count"], candidate["depth"]) != (current["lut_count"], current["depth"]))


class AbcRunner:
    def __init__(self, binary: Path, timeout: float, deadline: float):
        self.binary, self.timeout, self.deadline = binary, timeout, deadline

    def command(self, command: str, log: Path) -> str:
        seconds = min(self.timeout, self.deadline - time.monotonic())
        if seconds <= 0:
            raise TimeoutError("Phase 2 total time budget exhausted")
        status, code, _ = run_bounded([str(self.binary), "-c", command], log, seconds)
        if status != "completed":
            raise RuntimeError(f"ABC {status} (exit={code}); see {log}")
        return re.sub(r"\x1b\[[0-9;]*m", "", log.read_text())

    def equivalent(self, source: Path, target: Path, log: Path) -> None:
        # Native GIA snapshot preserves CI/CO order, not original AIGER symbol names.
        text = self.command(f"cec -n {abc_quote(source)} {abc_quote(target)}", log)
        if "Networks are equivalent" not in text or "NOT EQUIVALENT" in text:
            raise ValueError(f"Whole-network CEC did not prove equivalence; see {log}")

    def map(self, blif: Path, directory: Path, k: int) -> dict:
        aig, mapped = directory/"network.aig", directory/"mapped.blif"
        reader = "read_aiger" if blif.suffix in {".aig", ".aiger"} else "read_blif"
        text = self.command(f"{reader} {abc_quote(blif)}; strash; write_aiger {abc_quote(aig)}; "
                            f"if -K {k}; print_stats; write_blif {abc_quote(mapped)}", directory/"mapping.log")
        match = re.search(r"i/o\s*=\s*(\d+)\s*/\s*(\d+).*?nd\s*=\s*(\d+).*?lev\s*=\s*(\d+)", text)
        if not match or not aig.is_file() or not mapped.is_file():
            raise ValueError(f"ABC mapping did not produce a complete result; see {directory}")
        return dict(zip(("inputs", "outputs", "lut_count", "depth"), map(int, match.groups())))


def replace_windows(case: Path, report: dict, binary: Path, *, lut_size: int,
                    timeout: float = 120, total_timeout: float = 1800) -> dict:
    """Build a new verified output; failed candidates never mutate the incumbent."""
    if not 2 <= lut_size <= 8:
        raise ValueError("Phase 2 supports physical LUT sizes 2..8")
    if any(not math.isfinite(t) or t <= 0 for t in (timeout, total_timeout)):
        raise ValueError("Phase 2 timeouts must be finite and positive")
    source = Path(report["source"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_sha256"]:
        raise ValueError("Source AIG changed since extraction")
    out = case/"phase2"
    out.mkdir(exist_ok=False)
    graph = SourceGraph([json.loads(line) for line in (case/"windows/source.gia.jsonl").read_text().splitlines()])
    windows = {w["window_id"]: w for w in map(json.loads, (case/"windows/windows.jsonl").read_text().splitlines())}
    result = {"status": "running", "selection": "export order; conservative conflict exclusion; Pareto improvement",
              "mapping": f"strash; if -K {lut_size}", "depth_model": "whole-network unit LUT delay, primary-input arrival=0",
              "lut_size": lut_size, "attempts": [], "accepted_windows": [], "global_cec": False}
    report["replacement"] = result
    started = time.monotonic()
    runner = AbcRunner(binary.resolve(), timeout, started+total_timeout)

    def save():
        result["wall_seconds"] = time.monotonic()-started
        temporary = out/"replacement.json.tmp"
        temporary.write_text(json.dumps(result, indent=2)+"\n")
        temporary.replace(out/"replacement.json")

    try:
        baseline = out/"baseline"
        baseline.mkdir()
        write_whole_blif(baseline/"network.blif", *graph.assemble([]))
        runner.equivalent(source, baseline/"network.blif", baseline/"snapshot_cec.log")
        metrics = runner.map(source, baseline, lut_size)
        runner.equivalent(source, baseline/"network.aig", baseline/"source_cec.log")
        runner.equivalent(source, baseline/"mapped.blif", baseline/"mapped_cec.log")
        result["baseline"] = metrics
        result["final"] = metrics
        incumbent, selected = baseline, []
        save()
        for row in report["windows"]:
            attempt = {"window_id": row["window_id"]}
            result["attempts"].append(attempt)
            if row["status"] != "completed":
                attempt["status"] = "skipped_local_incomplete"
                save()
                continue
            if time.monotonic() >= runner.deadline:
                attempt["status"] = "skipped_total_budget"
                save()
                continue
            window = windows[row["window_id"]]
            if any(conflicts(window, w) for w, _ in selected):
                attempt["status"] = "skipped_conflict"
                save()
                continue
            directory = out/f"candidate_{row['window_id']:06d}"
            directory.mkdir()
            try:
                document = json.loads(Path(row["result_json"]).read_text())
                local = local_replacement(graph, window, document, lut_size)
                write_whole_blif(directory/"network.blif", *graph.assemble([*selected, (window, local)]))
                candidate = runner.map(directory/"network.blif", directory, lut_size)
                attempt["metrics"] = candidate
                # Prove both the AIG and the mapped deliverable before cost acceptance.
                runner.equivalent(source, directory/"network.aig", directory/"global_cec.log")
                runner.equivalent(source, directory/"mapped.blif", directory/"mapped_cec.log")
                attempt["global_cec"] = True
                if improves(candidate, metrics):
                    selected.append((window, local))
                    result["accepted_windows"].append(window["window_id"])
                    metrics, incumbent = candidate, directory
                    attempt["status"] = "accepted"
                    result["final"] = metrics
                else:
                    attempt["status"] = "rejected_no_global_improvement"
            except (ValueError, RuntimeError, TimeoutError, OSError, KeyError, TypeError) as exc:
                attempt.update(status="rejected_validation", error=str(exc))
            save()
            print(f"[MFFW Phase 2 window {row['window_id']}] {attempt['status']}", flush=True)
        if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_sha256"]:
            raise ValueError("Source AIG changed during Phase 2")
        # Copy only an already verified incumbent; preserve both un-mapped AIG and K-LUT BLIF.
        shutil.copy2(incumbent/"network.aig", out/"optimized.aig")
        shutil.copy2(incumbent/"mapped.blif", out/"optimized.blif")
        result.update(global_cec=True, final=metrics, output_aig=str(out/"optimized.aig"),
                      output_blif=str(out/"optimized.blif"),
                      lut_reduction=result["baseline"]["lut_count"]-metrics["lut_count"],
                      depth_reduction=result["baseline"]["depth"]-metrics["depth"])
        result["status"] = "partial" if any(a["status"] in {"rejected_validation", "skipped_total_budget", "skipped_local_incomplete"}
                                            for a in result["attempts"]) else "completed"
        report.update(global_replacement=bool(selected), global_lut_count=metrics["lut_count"], global_depth=metrics["depth"])
        return result
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        raise
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        save()
