"""LUT-domain MFFW: local PLA synthesis, direct splice, fixed-golden CEC.

Constants and wires cost zero; absorbable polarity is rewritten exactly.
Explicit inverters remaining after normalization cost one LUT.
No technology mapping is performed. Unsupported BLIF constructs fail closed.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

from .mffw import ROOT, LOCAL_OPTIONS, abc_quote, run_bounded
from .mffw_replace import Gate, ordered_gates, write_whole_blif


# Algorithms that read the window's own BLIF plus its SDC care mask instead of
# a PLA.  Anything else gets a PLA and must synthesise from scratch.
PLA_FREE_ALGORITHMS = ("ml-sa", "ml-sa-v2")


def charged(g):
    return g.truth not in ("0", "1", "01")


@dataclass
class Network:
    inputs: list[str]
    outputs: list[str]
    gates: list[Gate]

    def validate(self):
        self.gates = ordered_gates(self.inputs, self.gates)
        available = set(self.inputs) | {g.name for g in self.gates}
        if len(set(self.outputs)) != len(self.outputs) or not set(self.outputs) <= available:
            raise ValueError("Duplicate or undriven output")
        if any(len(g.fanins) > 6 for g in self.gates):
            raise ValueError("Not LUT6: a node has more than six fanins")
        return self

    def write(self, path):
        write_whole_blif(path, self.inputs, self.outputs, self.gates)

    @property
    def cost(self):
        return sum(charged(g) for g in self.gates)

    def metrics(self):
        levels = dict.fromkeys(self.inputs, 0)
        for g in self.gates:
            levels[g.name] = max((levels[f] for f in g.fanins), default=0) + int(charged(g))
        return dict(lut_count=self.cost, depth=max((levels[o] for o in self.outputs), default=0))


def read_blif(path: Path) -> Network:
    inputs, outputs, specs = [], [], []
    pending, active = "", None
    models = ends = 0
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        pending += " " + line
        if pending.endswith("\\"):
            pending = pending[:-1]
            continue
        parts, pending = pending.split(), ""
        if parts[0].startswith("."):
            active = None
            directive = parts[0]
            if directive == ".model":
                models += 1
                if models != 1 or ends:
                    raise ValueError("Only one flat BLIF model is supported")
            elif directive == ".end":
                ends += 1
            elif ends:
                raise ValueError("BLIF content after .end")
            elif directive == ".inputs":
                inputs.extend(parts[1:])
            elif directive == ".outputs":
                outputs.extend(parts[1:])
            elif directive == ".names" and len(parts) >= 2:
                fs = parts[1:-1]
                if len(fs) > 6:
                    raise ValueError(f"{parts[-1]} has {len(fs)} fanins; expected at most six")
                active = (parts[-1], fs, [])
                specs.append(active)
            else:
                raise ValueError(f"Unsupported BLIF directive: {directive}")
        elif active is None:
            raise ValueError("Cover row outside .names")
        else:
            _, fs, cover = active
            if len(parts) == 1:
                pattern, bit = (parts[0], "1") if fs else ("", parts[0])
            elif len(parts) == 2:
                pattern, bit = parts
            else:
                raise ValueError("Invalid cover row")
            if len(pattern) != len(fs) or set(pattern) - set("01-") or bit not in ("0", "1"):
                raise ValueError("Invalid BLIF cube")
            cover.append((pattern, bit))
    if pending or models != 1 or ends != 1:
        raise ValueError("Incomplete BLIF")
    gates = []
    for name, fs, cover in specs:
        polarities = {b for _, b in cover}
        if len(polarities) > 1:
            raise ValueError("Mixed ON/OFF covers unsupported")
        default = "1" if polarities == {"0"} else "0"
        truth = []
        for r in range(1 << len(fs)):
            a = format(r, f"0{len(fs)}b") if fs else ""
            truth.append(next((b for p, b in cover if all(c == "-" or c == v for c, v in zip(p, a))), default))
        gates.append(Gate(name, tuple(fs), "".join(truth)))
    return Network(inputs, outputs, gates).validate()


def absorb_polarity(net: Network) -> Network:
    """Absorb a NOT into its LUT driver, compensating every other consumer.

    A PI or an independently exposed PO cannot be complemented for free.
    This changes truth tables, never treats an unabsorbed inverter as free.
    """
    gates = {g.name: g for g in net.gates}
    users = defaultdict(set)
    for g in net.gates:
        for f in g.fanins:
            users[f].add(g.name)
    for old in net.gates:
        inv = gates[old.name]
        if inv.truth != "10" or len(inv.fanins) != 1:
            continue
        src = inv.fanins[0]
        driver = gates.get(src)
        if driver is not None and driver.truth == '10' and len(driver.fanins) == 1:
            gates[inv.name] = Gate(inv.name,driver.fanins,'01')
            continue
        if driver is None or src in net.outputs or len(driver.fanins) < 2:
            continue
        gates[src] = Gate(src, driver.fanins, ''.join('1' if b == '0' else '0' for b in driver.truth))
        for name in users[src]:
            g = gates[name]
            flip = sum(1 << (len(g.fanins)-1-i) for i,f in enumerate(g.fanins) if f == src)
            gates[name] = Gate(g.name, g.fanins, ''.join(g.truth[r ^ flip] for r in range(len(g.truth))))
    return Network(net.inputs[:], net.outputs[:], [gates[g.name] for g in net.gates]).validate()


def normalize(net: Network, *, polarity: bool = True) -> Network:
    """Propagate constants/wires; remove duplicate/inessential pins and dead gates."""
    net.validate()
    if polarity:
        net = absorb_polarity(net)
    aliases = {n: n for n in net.inputs}
    constants, gates = {}, []
    for g in net.gates:
        fs = tuple(dict.fromkeys(aliases[f] for f in g.fanins if aliases[f] not in constants))
        truth = ""
        for r in range(1 << len(fs)):
            vals = {f: (r >> (len(fs)-1-i)) & 1 for i, f in enumerate(fs)}
            idx = 0
            for f in g.fanins:
                ref = aliases[f]
                idx = 2 * idx + (constants[ref] if ref in constants else vals[ref])
            truth += g.truth[idx]
        for i in range(len(fs)-1, -1, -1):
            mask = 1 << (len(fs)-1-i)
            if all(truth[r] == truth[r | mask] for r in range(len(truth)) if not r & mask):
                truth = "".join(truth[r] for r in range(len(truth)) if not r & mask)
                fs = fs[:i] + fs[i+1:]
        if truth == "01":
            aliases[g.name] = fs[0]
            continue
        aliases[g.name] = g.name
        if not fs:
            constants[g.name] = int(truth)
        gates.append(Gate(g.name, fs, truth))
    for o in net.outputs:
        if aliases[o] != o:
            gates.append(Gate(o, (aliases[o],), "01"))
    by_name = {g.name: g for g in gates}
    live, stack = set(), list(net.outputs)
    while stack:
        n = stack.pop()
        if n in live or n not in by_name:
            continue
        live.add(n)
        stack.extend(by_name[n].fanins)
    result = Network(net.inputs[:], net.outputs[:], [g for g in gates if g.name in live]).validate()
    if polarity:
        phased = absorb_polarity(result)
        if phased != result:
            return normalize(phased, polarity=True)
    return result


@dataclass(frozen=True)
class Window:
    pivot: str
    members: frozenset[str]
    roots: tuple[str, ...]
    leaves: tuple[str, ...]
    old_luts: int


def windows(net: Network, pivots=None, *, deduplicate=True):
    """Complete backward fanout-coverage closure; limits are applied afterwards."""
    nodes = {g.name: g for g in net.gates}
    fanouts = defaultdict(set)
    for g in net.gates:
        for f in g.fanins:
            fanouts[f].add(g.name)
    po, seen = set(net.outputs), set()
    for pivot in net.gates:
        if pivots is not None and pivot.name not in pivots:
            continue
        if not charged(pivot):
            continue
        roots = set(fanouts[pivot.name])
        if not roots:
            continue
        if pivot.name in po:
            roots.add(pivot.name)
        members = set(roots)
        queue, covered = deque(sorted(roots)), defaultdict(set)
        while queue:
            n = queue.popleft()
            for f in set(nodes[n].fanins):
                if f not in nodes or f in members or f in po:
                    continue
                covered[f].add(n)
                if covered[f] == fanouts[f]:
                    members.add(f)
                    queue.append(f)
        leaves = {f for n in members for f in nodes[n].fanins if f not in members}
        signature = (frozenset(members), tuple(sorted(roots)))
        if deduplicate and signature in seen:
            continue
        seen.add(signature)
        assert all(not (fanouts[n] - members) and n not in po for n in members - roots)
        yield Window(pivot.name, frozenset(members), tuple(sorted(roots)), tuple(sorted(leaves)),
                     sum(charged(nodes[n]) for n in members))


def evaluate(net: Network) -> dict[str, int]:
    rows = 1 << len(net.inputs)
    mask = (1 << rows) - 1
    values = {n: sum(1 << r for r in range(rows) if (r >> (len(net.inputs)-1-i)) & 1)
              for i, n in enumerate(net.inputs)}
    for g in net.gates:
        result = 0
        for r, bit in enumerate(g.truth):
            if bit == "0":
                continue
            cube = mask
            for i, f in enumerate(g.fanins):
                v = values[f]
                cube &= v if (r >> (len(g.fanins)-1-i)) & 1 else mask ^ v
            result |= cube
        values[g.name] = result
    return {o: values[o] for o in net.outputs}


def local_network(net, w):
    return Network(list(w.leaves), list(w.roots), [g for g in net.gates if g.name in w.members]).validate()


def emit_pla(net, path):
    values = evaluate(net)
    rows = 1 << len(net.inputs)
    with path.open("w") as f:
        f.write(f".i {len(net.inputs)}\n.o {len(net.outputs)}\n.ilb {' '.join(net.inputs)}\n.ob {' '.join(net.outputs)}\n.type fr\n.p {rows}\n")
        for r in range(rows):
            f.write(format(r, f"0{len(net.inputs)}b") + " " + "".join(str((values[o] >> r) & 1) for o in net.outputs) + "\n")
        f.write(".e\n")


def all_signal_values(net: Network) -> dict[str, int]:
    """Bit-parallel value of EVERY signal over all 2^len(inputs) rows."""
    rows = 1 << len(net.inputs)
    mask = (1 << rows) - 1
    values = {n: sum(1 << r for r in range(rows) if (r >> (len(net.inputs)-1-i)) & 1)
              for i, n in enumerate(net.inputs)}
    for g in net.gates:
        result = 0
        for r, bit in enumerate(g.truth):
            if bit == "0":
                continue
            cube = mask
            for i, f in enumerate(g.fanins):
                v = values[f]
                cube &= v if (r >> (len(g.fanins)-1-i)) & 1 else mask ^ v
            result |= cube
        values[g.name] = result
    return values


def signal_values_on_rows(net: Network, rows: list[int],
                         needed: list[str] | None = None) -> dict[str, int]:
    """Value of selected signals on specific PI assignments.

    Unlike ``all_signal_values`` this never builds a 2^|inputs|-bit integer, so
    it works on networks whose PI count rules out full enumeration.  Bit i of a
    signal's result is its value on ``rows[i]``.  Only the transitive cone of
    ``needed`` is evaluated, which is what makes a sampled window feasible: a
    window asks about its leaves, not about every signal in the host.
    """
    n = len(net.inputs)
    width = len(rows)
    mask = (1 << width) - 1
    wanted = set(net.outputs if needed is None else needed)
    gates = {g.name: g for g in net.gates}
    values: dict[str, int] = {}

    def ensure(name: str) -> int:
        if name in values:
            return values[name]
        if name in gate_index:
            gate = gates[name]
            fanin_vals = [ensure(f) for f in gate.fanins]
            result = 0
            gwidth = len(gate.fanins)
            for r, bit in enumerate(gate.truth):
                if bit == "0":
                    continue
                cube = mask
                for i, v in enumerate(fanin_vals):
                    # truth row r: fanin i sits at bit (gwidth-1-i)
                    cube &= v if (r >> (gwidth - 1 - i)) & 1 else mask ^ v
                result |= cube
            values[name] = result & mask
        else:
            i = pi_index[name]
            v = 0
            for j, row in enumerate(rows):
                if (row >> (n - 1 - i)) & 1:
                    v |= 1 << j
            values[name] = v
        return values[name]

    pi_index = {name: i for i, name in enumerate(net.inputs)}
    gate_index = {g.name: g for g in net.gates}
    for name in wanted:
        ensure(name)
    return values


def reachable_leaf_codes(net: Network, w: "Window") -> tuple[int, bool]:
    """SDC care mask over the window's 2^L leaf rows + exactness flag.

    Exact when the host has <= 16 PIs (full enumeration); otherwise a
    random-simulation under-approximation (safe: only CEC-verified
    replacements are ever accepted).
    """
    import random
    L = len(w.leaves)
    host_rows = 1 << len(net.inputs)
    exact = len(net.inputs) <= 16
    care = 0
    if exact:
        # small enough to enumerate: bit-parallel over every host row
        values = all_signal_values(net)
        vecs = [values[l] for l in w.leaves]
        for hr in range(host_rows):
            code = 0
            for b in vecs:
                code = (code << 1) | ((b >> hr) & 1)
            care |= 1 << code
        return care, True
    # Sampling is the only option here, and it must not go through
    # all_signal_values: that builds a 2^|inputs|-bit integer per signal, so a
    # host with 60 PIs raises MemoryError long before any sample is taken.
    # Evaluate just the leaves' cones on the sampled rows instead.
    sample = min(host_rows, 1 << 17)
    rng = random.Random(20260928)
    # rng.sample(range(host_rows), ...) cannot be used here: with 64 PIs the
    # range exceeds C ssize_t and random.sample raises OverflowError before
    # producing anything.  getrandbits stays in Python integers, and a repeated
    # row is harmless for a care mask (it only costs one wasted evaluation).
    row_iter = [rng.getrandbits(len(net.inputs)) for _ in range(sample)]
    values = signal_values_on_rows(net, row_iter, list(w.leaves))
    vecs = [values[l] for l in w.leaves]
    for j in range(sample):
        code = 0
        for b in vecs:
            code = (code << 1) | ((b >> j) & 1)
        care |= 1 << code
    return care, False


def splice(host, w, candidate, care_mask: int | None = None):
    candidate = normalize(candidate)
    if set(candidate.inputs) != set(w.leaves) or set(candidate.outputs) != set(w.roots):
        raise ValueError("Candidate names differ from window boundary")
    candidate.inputs, candidate.outputs = list(w.leaves), list(w.roots)
    got = evaluate(candidate)
    want = evaluate(local_network(host, w))
    if got != want:
        if care_mask is None:
            raise ValueError("Candidate fails exhaustive local equivalence")
        # SDC mode: only care rows must match (don't-care rows are free).
        for o in want:
            diff = (got[o] ^ want[o]) & care_mask
            if diff:
                raise ValueError("Candidate fails local equivalence on care rows")
    occupied = set(host.inputs) | set(host.outputs) | {g.name for g in host.gates}
    rename = {n: n for n in candidate.inputs}
    for i, g in enumerate(candidate.gates):
        name = f"__mffw_{i}"
        while name in occupied:
            name += "_"
        occupied.add(name)
        rename[g.name] = name
    added = [Gate(rename[g.name], tuple(rename[f] for f in g.fanins), g.truth) for g in candidate.gates]
    added.extend(Gate(o, (rename[o],), "01") for o in w.roots)
    result = Network(host.inputs[:], host.outputs[:], [g for g in host.gates if g.name not in w.members] + added).validate()
    if result.cost != host.cost - w.old_luts + candidate.cost:
        raise ValueError("Local/global LUT cost mismatch")
    return result


def run_pipeline(args, source, output_dir, icg, config_base):
    objective = getattr(args, 'mffw_objective', 'area-depth')
    area_prefilter = getattr(args, 'mffw_area_prefilter', False)
    import lut_num as app
    from .mffw_runtime import WindowIndex, Reachability, window_key, cyclic_boundary
    leaf_limit = 9 if args.window_inputs is None else args.window_inputs
    limit = 0 if args.window_limit is None else args.window_limit
    timeout = 120 if args.window_timeout is None else args.window_timeout
    if leaf_limit < 1 or limit < 0 or args.window_max_nodes < 1:
        raise ValueError("Invalid MFFW leaf/node/attempt limit")
    for value in (timeout, args.replacement_timeout, args.replacement_total_timeout, args.mffw_care_seconds):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("MFFW timeouts must be finite and positive")
    if args.lut_size not in (None, 6):
        raise ValueError("BLIF MFFW targets LUT6; use -K 6")
    binary = str(args.cec_abc.resolve()) if args.cec_abc else shutil.which("yosys-abc") or shutil.which("abc")
    if not binary:
        raise ValueError("ABC is required for fixed-golden CEC")
    golden = (args.golden or source).resolve()
    raw = read_blif(source)
    host = normalize(raw)
    case = app.allocate_case_dir(output_dir, source.stem + "_lut_mffw")
    case.mkdir(parents=True, exist_ok=True)
    frozen = case / "golden.blif"
    shutil.copyfile(golden, frozen)
    host.write(case / "normalized.blif")
    report = dict(algorithm="mapped-lut-pivot-mffw", source=str(source),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), golden=str(golden),
                  golden_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
                  configuration=dict(max_leaves=leaf_limit, max_nodes=args.window_max_nodes, max_attempts=limit,
                                     lut_size=6, global_remapping=False, solver_timeout=timeout,
                                     total_timeout=args.replacement_total_timeout, cec_match=args.cec_match),
                  counting="nonconstant LUTs after exact polarity absorption; remaining explicit inverters cost one LUT",
                  raw_input=raw.metrics(), baseline=host.metrics(), final=host.metrics(),
                  attempts=[], passes=[], status="running", global_cec=False)
    report['all_cli_parameters'] = json.loads(json.dumps(vars(args), default=str))
    report['effective_icg_configuration'] = icg
    start = time.monotonic()
    total_deadline = start + args.replacement_total_timeout
    reserve = min(args.replacement_timeout, 0.1 * args.replacement_total_timeout)
    deadline = total_deadline - reserve
    reachability = Reachability(host, args.mffw_care_mode)
    inventory_index = WindowIndex(host)
    solver_cache = {}
    report['configuration'].update(care_mode=args.mffw_care_mode, care_seconds=args.mffw_care_seconds,
        window_cache=args.mffw_window_cache, incremental_windows=args.mffw_incremental_windows,
        incremental_cec=args.mffw_incremental_cec, final_cec_reserve=reserve,
        objective=['lut_count'] if objective == 'record-size' else ['lut_count','global_depth'],
        objective_mode=objective, area_prefilter=area_prefilter)
    report['runtime'] = dict(solver_cache_hits=0, depth_accepts=0,
                             area_prefilter_checks=0, area_prefilter_skips=0,
                             area_prefilter_seconds=0.0)

    def save():
        report["wall_seconds"] = time.monotonic() - start
        report['runtime']['reachability'] = dict(reachability.stats)
        report['runtime']['window_index'] = dict(inventory_index.stats)
        tmp = case / "mffw_results.json.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(case / "mffw_results.json")

    def remaining(cap, final=False):
        seconds = min(cap, (total_deadline if final else deadline) - time.monotonic())
        if seconds <= 0:
            raise TimeoutError("total budget")
        return seconds

    def cec(path, log, reference=None, final=False):
        flags = "-n " if args.cec_match == "order" else ""
        command = f"cec {flags}{abc_quote(frozen if reference is None else reference)} {abc_quote(path)}"
        status, _, seconds = run_bounded([binary, "-c", command], log, remaining(args.replacement_timeout, final))
        report.setdefault('cec_seconds', 0.0)
        report['cec_seconds'] += seconds
        text = log.read_text()
        return status == "completed" and "Networks are equivalent" in text and "NOT EQUIVALENT" not in text

    def verify_final():
        if not report['global_cec'] or args.extract_only:
            return
        try:
            passed = cec(case/'optimized.blif', case/'final_cec.log', final=True)
        except TimeoutError:
            passed = False
        report['final_fixed_golden_cec'] = passed
        if not passed:
            report.update(status='partial', stop_reason='final_cec_not_proven')

    try:
        if not cec(case / "normalized.blif", case / "baseline_cec.log"):
            raise ValueError("Normalized input failed fixed-golden CEC; see baseline_cec.log")
        report["global_cec"] = True
        host.write(case / "optimized.blif")
        algorithm, _, _ = app.resolve_search_options(args, icg)
        psa = args.psa_config.resolve() if args.psa_config else app.configured_path(icg["psa_config"], config_base)
        while True:
            inventory = inventory_index.inventory() if args.mffw_incremental_windows else sorted(windows(host), key=lambda w: (-w.old_luts, len(w.leaves), w.pivot))
            stats = dict(windows=len(inventory), skipped_leaves=0, skipped_nodes=0, skipped=[], attempted=0)
            report["passes"].append(stats)
            changed = failures = False
            for w in inventory:
                remaining(timeout)
                if len(w.leaves) > leaf_limit:
                    stats["skipped_leaves"] += 1
                    stats['skipped'].append(dict(pivot=w.pivot, reason='leaves', leaves=len(w.leaves), members=len(w.members)))
                    continue
                if len(w.members) > args.window_max_nodes:
                    stats["skipped_nodes"] += 1
                    stats['skipped'].append(dict(pivot=w.pivot, reason='nodes', leaves=len(w.leaves), members=len(w.members)))
                    continue
                if not w.leaves or not w.old_luts:
                    continue
                if cyclic_boundary(host,w):
                    stats['skipped'].append(dict(pivot=w.pivot,reason='cyclic_boundary'))
                    continue
                if limit and len(report["attempts"]) >= limit:
                    report.update(status="partial", stop_reason="attempt_limit")
                    verify_final()
                    return 2
                local = local_network(host, w)
                # L1/SDC: attainable leaf patterns -> care mask for the solver.
                care_started = time.monotonic()
                care, care_exact = reachability.mask(w, remaining(args.mffw_care_seconds))
                care_seconds = time.monotonic() - care_started
                decision = None
                if area_prefilter and not args.extract_only:
                    from .lut_area_bound import strict_area_eligibility
                    tick = time.monotonic()
                    decision = strict_area_eligibility(local, care, objective=objective,
                        model='L1' if algorithm in PLA_FREE_ALGORITHMS else 'OTHER')
                    elapsed = time.monotonic() - tick
                    report['runtime']['area_prefilter_checks'] += 1
                    report['runtime']['area_prefilter_seconds'] += elapsed
                    if not decision['run']:
                        report['runtime']['area_prefilter_skips'] += 1
                        stats['skipped'].append(dict(pivot=w.pivot, members=sorted(w.members),
                            leaves=w.leaves, roots=w.roots, old_luts=w.old_luts,
                            reason=decision['status'], area_prefilter=decision,
                            care_exact=care_exact, care_seconds=care_seconds,
                            prefilter_seconds=elapsed, solver_seconds=0.0))
                        save()
                        continue
                index = len(report["attempts"])
                directory = case / f"window_{index:06d}"
                directory.mkdir()
                local.write(directory / "original.blif")
                care_file = directory / "window.care"
                care_file.write_text(f"# sdc care mask (exact={care_exact})\n{care:#x}\n")
                if algorithm not in PLA_FREE_ALGORITHMS:
                    # PLA is the solver interface for full-table engines; the
                    # ml-sa family goes PLA-free (original.blif + window.care).
                    # That is not just a shortcut: given a PLA with no start
                    # network, run_ml_sa calls feasible_start, which recurses
                    # through the synthesizer without any budget check and does
                    # not terminate on a wide window function.
                    emit_pla(local, directory / "window.pla")
                row = dict(pivot=w.pivot, members=sorted(w.members), inner=sorted(w.members - set(w.roots)),
                           roots=w.roots, leaves=w.leaves, old_window_luts=w.old_luts, status="running",
                           sdc_care_rows=care.bit_count(), sdc_full_rows=1 << len(w.leaves),
                           sdc_exact=care_exact, care_seconds=care_seconds)
                if decision is not None:
                    row['area_prefilter'] = decision
                report["attempts"].append(row)
                stats["attempted"] += 1
                if args.extract_only:
                    row["status"] = "extracted"
                    continue
                if algorithm in PLA_FREE_ALGORITHMS:
                    # PLA-free: the window's own BLIF is source + warm start
                    # + target provider; window.care carries the SDC mask.
                    command = [sys.executable, "-u", str(ROOT / "lut_num.py"),
                               "--config", str(args.config.resolve()),
                               "--output-dir", str(directory / "solver"),
                               "--psa-config", str(psa), "--algorithm", algorithm,
                               "--init-blif", str(directory / "original.blif"),
                               "--care-file", str(care_file),
                               "--max-inputs", str(leaf_limit), "--lut-size", "6", "--no-abc"]
                else:
                    command = [sys.executable, "-u", str(ROOT / "lut_num.py"), str(directory / "window.pla"),
                               "--config", str(args.config.resolve()), "--output-dir", str(directory / "solver"),
                               "--psa-config", str(psa), "--algorithm", algorithm,
                               "--max-inputs", str(leaf_limit), "--lut-size", "6", "--no-abc"]
                for key in sorted(LOCAL_OPTIONS - {"algorithm"}):
                    val = getattr(args, key, None)
                    if val is not None:
                        command.extend(["--" + key.replace("_", "-"), str(val)])
                for key in ("search_mode", "macro_slots", "master_backend", "ml_time_budget", "ml_seed", "reuse_seeds", "reuse_steps",
                            "ml_max_stall", "ml_m5_mode", "ml_m5_beam_width", "ml_m5_heur_states", "ml_m5_explore",
                            "ml_move_time_budget", "ml_m5_exact_fraction", "ml_m6_strategy",
                            "ml_m6_release", "ml_m6_h_mode", "ml_m6_max_new", "ml_m6_beam_width"):
                    val = getattr(args, key, None)
                    if val is not None:
                        command.extend(["--" + key.replace("_", "-"), str(val)])
                for key in ("restricted_fallback", "no_restricted_dc", "no_monotone_cuts", "no_repair_cuts", "no_coverage_guidance", "no_experience_guidance", "ml_no_m6"):
                    if getattr(args, key, False):
                        command.append("--" + key.replace("_", "-"))
                # Forward every v2 scalar and boolean, including explicit false.
                for key in ('ml_reuse_bonus','ml_preset','ml_v2_sa_fraction','ml_v2_m6',
                            'ml_shared_mode','ml_shared_bound','ml_shared_auto_max_bound',
                            'ml_shared_top_windows','ml_shared_top_bounds','ml_shared_solver_seconds'):
                    value = getattr(args,key)
                    if value is not None:
                        command.extend(['--'+key.replace('_','-'),str(value)])
                for key in ('ml_fp_sweep','ml_odc_subst','ml_odc_m5','ml_cluster_rebuild',
                            'ml_m6_ordered_root','ml_m6_overlap','ml_m2_exact_h','ml_m6_root_support',
                            'ml_joint_delete','ml_stall_explore',
                            'ml_m3_repair','ml_m3_output_reuse','ml_m5_output_reuse'):
                    command.append(('--' if getattr(args,key) else '--no-')+key.replace('_','-'))
                for key in ('ml_profile','ml_no_cone_cache'):
                    if getattr(args,key):
                        command.append('--'+key.replace('_','-'))
                levels = dict.fromkeys(host.inputs,0)
                for g in host.gates:
                    levels[g.name] = max((levels[f] for f in g.fanins),default=0)+int(charged(g))
                arrivals = {n:levels[n] for n in w.leaves}
                (directory/'arrivals.json').write_text(json.dumps(arrivals)+'\n')
                if algorithm in PLA_FREE_ALGORITHMS:
                    command.extend(['--arrival-file',str(directory/'arrivals.json')])
                    # Leave time for import/export and local verification so a
                    # cooperative inner timeout can still deliver its best.
                    available = remaining(timeout)
                    if available <= 1.0:
                        raise TimeoutError('insufficient solver startup budget')
                    inner_budget = min(args.ml_time_budget if args.ml_time_budget is not None else 1800.0,
                                       available - 1.0)
                    if '--ml-time-budget' in command:
                        command[command.index('--ml-time-budget')+1] = str(inner_budget)
                    else:
                        command.extend(['--ml-time-budget',str(inner_budget)])
                    row['effective_ml_time_budget'] = inner_budget
                row["command"] = command
                settings = []
                it = iter(command[3:])
                for token in it:
                    if token in ('--init-blif','--care-file','--output-dir','--arrival-file'):
                        next(it)
                    else:
                        settings.append(token)
                key = window_key(local,care,(settings,arrivals))
                hit = args.mffw_window_cache and key in solver_cache
                row['cache_hit'] = hit
                if hit:
                    report['runtime']['solver_cache_hits'] += 1
                    if solver_cache[key] is None:
                        row['status'] = 'cached_no_gain'
                        save()
                        continue
                save()
                if hit:
                    status = 'completed'
                    (directory/'solver.log').write_text('Reused verified local candidate: '+str(solver_cache[key])+'\n')
                else:
                    status, code, elapsed = run_bounded(command, directory / "solver.log", remaining(timeout))
                    row['solver_seconds'] = elapsed
                    if status == 'completed' and code != 0:
                        status = 'failed'
                if status != "completed":
                    row["status"] = "solver_" + status
                    failures = True
                    save()
                    continue
                try:
                    paths = [solver_cache[key]] if hit else list((directory / "solver").glob("*/*.blif"))
                    if len(paths) != 1:
                        raise ValueError("Expected exactly one synthesized BLIF")
                    candidate = normalize(read_blif(paths[0]))
                    row["new_window_luts"] = candidate.cost
                    if candidate.cost > w.old_luts:
                        row["status"] = "no_gain"
                        if args.mffw_window_cache:
                            solver_cache[key] = None
                        continue
                    proposed = splice(host, w, candidate,
                                      care_mask=care if algorithm in PLA_FREE_ALGORITHMS else None)
                    if args.mffw_window_cache:
                        solver_cache[key] = paths[0]
                    before = host.metrics()
                    after = proposed.metrics()
                    improves = (after['lut_count'] < before['lut_count'] if objective == 'record-size'
                                else (after['lut_count'],after['depth']) < (before['lut_count'],before['depth']))
                    if not improves:
                        row['status'] = 'no_gain'
                        continue
                    proposed.write(directory / "candidate.blif")
                    reference = case/'optimized.blif' if args.mffw_incremental_cec else None
                    if not cec(directory / "candidate.blif", directory / "cec.log", reference):
                        row["status"] = "cec_not_proven"
                        failures = True
                        continue
                    if proposed.cost == host.cost:
                        report['runtime']['depth_accepts'] += 1
                    # Commit only the exact CEC-verified file, atomically. Outside gates stay unchanged.
                    tmp = case / "optimized.blif.tmp"
                    shutil.copyfile(directory / "candidate.blif", tmp)
                    tmp.replace(case / "optimized.blif")
                    host = proposed
                    if args.mffw_incremental_windows:
                        inventory_index.update(host)
                    reachability.update(host)
                    row.update(status="accepted", whole_network=host.metrics())
                    report["final"] = host.metrics()
                    changed = True
                except (ValueError, OSError) as exc:
                    row.update(status="invalid_candidate", error=str(exc))
                    failures = True
                finally:
                    save()
                print(f"[LUT MFFW {index}] {row['status']}: {host.cost} LUTs", flush=True)
                if changed:
                    break
            if args.extract_only:
                report.update(status="extracted", stop_reason="extraction_complete")
                break
            if not changed:
                report.update(status="partial" if failures else "completed",
                              stop_reason="incomplete_solver_or_cec" if failures else "full_pass_no_decrease")
                break
        verify_final()
        return 2 if report["status"] == "partial" else 0
    except TimeoutError:
        if report['attempts'] and report['attempts'][-1]['status'] == 'running':
            report['attempts'][-1]['status'] = 'total_timeout'
        report.update(status="partial", stop_reason="total_timeout")
        verify_final()
        return 2
    except KeyboardInterrupt:
        report.update(status="interrupted", stop_reason="keyboard_interrupt")
        return 130
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        reachability.close()
        save()
        print(f"LUT MFFW results: {case}", flush=True)
