"""Versioned window discovery and conservative, cached reachability."""
from collections import defaultdict
import hashlib
import threading
import time

from . import lut_mffw as m


def graph_fingerprints(net):
    values = {n: hashlib.sha256(('pi:' + n).encode()).hexdigest() for n in net.inputs}
    for g in net.gates:
        payload = (g.truth, tuple(values[f] for f in g.fanins))
        values[g.name] = hashlib.sha256(repr(payload).encode()).hexdigest()
    return values


def _closure(net, seeds, forward=False):
    adjacency = defaultdict(set)
    for g in net.gates:
        if forward:
            for f in g.fanins:
                adjacency[f].add(g.name)
        else:
            adjacency[g.name].update(g.fanins)
    seen, todo = set(), list(seeds)
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo.extend(adjacency[name])
    return seen


class WindowIndex:
    def __init__(self, net):
        self.net = net
        self.entries = {w.pivot: w for w in m.windows(net, deduplicate=False)}
        self.dependents = defaultdict(set)
        for w in self.entries.values():
            for name in w.members | set(w.leaves):
                self.dependents[name].add(w.pivot)
        self.stats = dict(full_builds=1, incremental_updates=0, pivots_rebuilt=len(net.gates))

    def inventory(self):
        unique = {}
        for pivot,w in sorted(self.entries.items()):
            unique.setdefault((w.members, w.roots), w)
        return sorted(unique.values(), key=lambda w: (-w.old_luts, len(w.leaves), w.pivot))

    def update(self, net):
        old = {g.name:g for g in self.net.gates}
        new = {g.name:g for g in net.gates}
        changed = {n for n in old.keys() | new.keys() if old.get(n) != new.get(n)}
        fanins = {f for n in changed for g in (old.get(n),new.get(n)) if g for f in g.fanins}
        # Ancestors may acquire different fanout closure. Descendants may
        # acquire a different boundary; unaffected pivot windows stay intact.
        affected = set(changed)
        # Sibling pivots can absorb the edited cone through shared roots,
        # even when they are neither ancestors nor descendants of the edit.
        for name in changed | fanins:
            affected |= self.dependents[name]
        for host in (self.net, net):
            affected |= _closure(host, changed | fanins)
            affected |= _closure(host, changed, forward=True)
        for name in affected:
            old_window = self.entries.pop(name, None)
            if old_window is not None:
                for dep in old_window.members | set(old_window.leaves):
                    self.dependents[dep].discard(name)
        for w in m.windows(net, affected, deduplicate=False):
            self.entries[w.pivot] = w
            for dep in w.members | set(w.leaves):
                self.dependents[dep].add(w.pivot)
        self.net = net
        self.stats['incremental_updates'] += 1
        self.stats['pivots_rebuilt'] += len(affected & new.keys())


class Reachability:
    """Only SAT-proven unreachable rows are released as don't-cares.

    Unknown rows, including solver timeouts, remain care. Cache identities
    include the complete leaf cones, so edits invalidate dependent entries.
    """
    def __init__(self, net, mode='auto'):
        self.mode = mode
        self.cache = {}
        self.solver = None
        self.stats = dict(cache_hits=0, calls=0, sat_queries=0, unknown_rows=0, seconds=0.0)
        self.update(net)

    def close(self):
        if self.solver is not None:
            self.solver.delete()
            self.solver = None

    def update(self, net):
        self.close()
        self.net = net
        self.hashes = graph_fingerprints(net)
        self.encoded = None

    def mask(self, window, seconds):
        start = time.monotonic()
        key = (self.mode, tuple(self.hashes[n] for n in window.leaves))
        if key in self.cache:
            self.stats['cache_hits'] += 1
            return self.cache[key]
        self.stats['calls'] += 1
        full = (1 << (1 << len(window.leaves))) - 1
        if self.mode == 'sampled':
            result = m.reachable_leaf_codes(self.net, window)
        elif self.mode == 'full':
            result = (full, False)
        else:
            from .l2_audit import encode_host, _sat_solver, _bits_assumptions
            try:
                if self.solver is None:
                    self.encoded = encode_host(self.net)
                    self.solver,_ = _sat_solver(self.encoded.clauses, None)
            except RuntimeError:
                if self.mode == 'sat':
                    raise
                result = (full, False)
            else:
                care, exact = full, True
                variables = [self.encoded.signal_vars[n] for n in window.leaves]
                remaining = max(0.0, seconds - (time.monotonic()-start))
                timer = threading.Timer(remaining, self.solver.interrupt)
                timer.daemon = True
                timer.start()
                try:
                    for row in range(1 << len(window.leaves)):
                        if time.monotonic()-start >= seconds:
                            exact = False
                            self.stats['unknown_rows'] += (1 << len(window.leaves)) - row
                            break
                        answer = self.solver.solve_limited(
                            assumptions=_bits_assumptions(variables,row), expect_interrupt=True)
                        self.stats['sat_queries'] += 1
                        if answer is None:
                            exact = False
                            self.stats['unknown_rows'] += (1 << len(window.leaves)) - row
                            break
                        if not answer:
                            care &= ~(1 << row)
                finally:
                    timer.cancel()
                    timer.join()
                    self.solver.clear_interrupt()
                result = (care, exact)
        self.cache[key] = result
        self.stats['seconds'] += time.monotonic()-start
        return result


def window_key(local, care, settings):
    return hashlib.sha256(repr((local.inputs,local.outputs,
        [(g.name,g.fanins,g.truth) for g in local.gates],care,settings)).encode()).hexdigest()


def cyclic_boundary(net, window):
    """Reject nonconvex boundaries before freely resynthesizing their roots."""
    roots = set(window.roots)
    return any(roots & _closure(net, {leaf}) for leaf in window.leaves)
