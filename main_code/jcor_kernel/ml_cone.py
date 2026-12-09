"""State-local conflict caching and inclusive profiling for cone-LNS only.

No search decisions, pool truncation, or restart policies live in the cache.
A new evaluated state (including an appended node) starts a fresh epoch.
Stage times include their children: conflict/greedy breakdowns must NOT be
added to move time. Acceptance/normalization is measured by optimize(), not
charged a second time to this proposal profile.
"""
from contextlib import contextmanager
from time import perf_counter

from . import multilevel_sa as ml


class ConeContext:
    def __init__(self, profile=None, *, cache_enabled=True, capacity=65536):
        self.profile = profile if profile is not None else {}
        self.cache_enabled = cache_enabled
        self.capacity = capacity
        self.state = self.values = None
        self.care = None
        self.node_count = -1
        self.ids = []
        self.results = {}
        self.phase = "entry"
        for key in ("conflict_calls", "conflict_hits", "conflict_misses",
                    "conflict_bypassed", "cache_generations", "cache_invalidations",
                    "cache_capacity_skips", "cache_entries_peak",
                    "greedy_calls", "greedy_restarts_started", "greedy_restarts_completed",
                    "conflict_seconds", "conflict_compute_seconds"):
            self.profile.setdefault(key, 0)
        self.profile["cache_enabled"] = cache_enabled

    def add(self, name, value=1):
        self.profile[name] = self.profile.get(name, 0) + value

    @contextmanager
    def section(self, name):
        before = perf_counter()
        conflicts = self.profile["conflict_seconds"]
        previous, self.phase = self.phase, name
        try:
            yield
        except ml._SearchTimeout:
            self.profile.setdefault("timeout_phase", name)
            raise
        finally:
            self.add(name + "_seconds", perf_counter() - before)
            self.add(name + "_conflict_seconds", self.profile["conflict_seconds"] - conflicts)
            self.phase = previous

    def bind(self, state, values):
        """Values are immutable during an epoch; evaluate() starts a new one.

        Identity guards alone are insufficient: cone-LNS appends to the same
        MLState. Node count and care must be checked as well. Explicit bind()
        after reconstruction drops old keys even if numerical indices recur.
        """
        if (self.state is state and self.values is values
                and self.node_count == len(state.nodes) and self.care == state.care_mask):
            return
        with self.section("cache_setup"):
            if self.state is not None:
                self.add("cache_invalidations")
            self.add("cache_generations")
            self.state, self.values = state, values
            self.node_count, self.care = len(state.nodes), state.care_mask
            self.full_mask = ml._full_mask(state)
            self.results.clear()
            self.ids = []
            if self.cache_enabled:
                value_ids = {}
                for value in values:
                    value = value if self.care is None else value & self.care
                    self.ids.append(value_ids.setdefault(value, len(value_ids)))

    def conflict(self, state, values, refs, target):
        self.bind(state, values)
        before = perf_counter()
        self.add("conflict_calls")
        try:
            key = None
            if self.cache_enabled:
                ids = (self.ids[ref[1] if ref[0] == "pi" else state.n_pis + ref[1]]
                       for ref in refs)
                key = (target if self.care is None else target & self.care,
                       tuple(sorted(set(ids))))
                cached = self.results.get(key)
                if cached is not None:  # zero is a useful cached result
                    self.add("conflict_hits")
                    return cached
                self.add("conflict_misses")
            else:
                self.add("conflict_bypassed")
            compute = perf_counter()
            try:
                result = ml.conflict_mass(
                    [ml._ref_value(state, values, ref) for ref in refs],
                    target, self.full_mask, self.care)
            finally:
                self.add("conflict_compute_seconds", perf_counter() - compute)
            if key is not None:
                if len(self.results) < self.capacity:
                    self.results[key] = result
                    self.profile["cache_entries_peak"] = max(
                        self.profile["cache_entries_peak"], len(self.results))
                else:
                    self.add("cache_capacity_skips")
            return result
        finally:
            self.add("conflict_seconds", perf_counter() - before)


def rebuild(state, o, rng, max_release, max_new, restarts, reuse_bonus,
            *, profile=None, cache_enabled=True, cones=None):
    """Original cone-LNS neighborhood, with an isolated cache/profiler."""
    ctx = ConeContext(profile, cache_enabled=cache_enabled)
    p = ctx.profile
    started = perf_counter()
    token = ml._cone_context.set(ctx)
    p.update(entered=True, completed=False, feasible=False, outcome="running",
             released_nodes=0, created_nodes=0)
    try:
        with ctx.section("private_cone"):
            cones = ml._cones(state) if cones is None else cones
            external = set().union(*(c for i, c in enumerate(cones) if i != o))
            private = sorted(cones[o] - external)
            p["private_nodes"] = len(private)
        if not private:
            p["outcome"] = "no_private_cone"
            return None
        with ctx.section("release"):
            take = min(len(private), rng.randint(2, max_release))
            released = set(rng.sample(private, take))
            changed = True
            while changed:
                ml._check_deadline()
                changed = False
                for j in private:
                    if j not in released and any(
                        ref[0] == "node" and ref[1] in released
                        for ref in state.nodes[j].fanins
                    ):
                        released.add(j)
                        changed = True
            p["released_nodes"] = len(released)
            keep = [j for j in range(len(state.nodes)) if j not in released]
            remap = {old: new for new, old in enumerate(keep)}

            def rmap(ref):
                return ("node", remap[ref[1]]) if ref[0] == "node" else ref

            new_nodes = [ml.MLNode(tuple(rmap(r) for r in state.nodes[j].fanins),
                                   state.nodes[j].truth, state.nodes[j].external) for j in keep]
            candidate = ml.MLState(
                state.n_pis, new_nodes,
                [tuple(rmap(r) for r in obs) if i != o else ()
                 for i, obs in enumerate(state.outputs)],
                list(state.targets), input_names=state.input_names,
                output_names=state.output_names, k=state.k,
                meta=dict(state.meta), care_mask=state.care_mask)
        with ctx.section("pool"):
            pool = ml._pool_refs(candidate)
            p["pool_size"] = len(pool)
        with ctx.section("evaluate"):
            values, _ = ml.evaluate(candidate)
        ctx.bind(candidate, values)
        c, fanins = ml._greedy_fanins(candidate, values, candidate.targets[o], pool,
                                    rng, restarts, reuse_bonus=reuse_bonus)
        fanins = list(fanins)
        created = 0
        while c > 0 and created < max_new and len(fanins) < candidate.k:
            with ctx.section("split_support"):
                residual = candidate.targets[o] & ml._mixed_rows(
                    candidate, values, fanins, candidate.targets[o])
                split_support = []
                rc = ml._conflict_of(candidate, values, split_support, residual)
                while rc > 0 and len(split_support) < candidate.k:
                    pick, pick_c = None, rc
                    for ref in pool:
                        if ref in fanins or ref in split_support:
                            continue
                        trial = ml._conflict_of(candidate, values,
                                                split_support + [ref], residual)
                        if trial < pick_c:
                            pick_c, pick = trial, ref
                    if pick is None:
                        break
                    split_support.append(pick)
                    rc = pick_c
            with ctx.section("split_build"):
                node = (ml._build_split_node(candidate, values, fanins, split_support,
                                             candidate.targets[o]) if rc == 0 else None)
            if node is None:
                p["outcome"] = "split_support_failed"
                break
            new_nodes.append(node)
            new_ref = ("node", len(new_nodes) - 1)
            with ctx.section("evaluate"):
                values, _ = ml.evaluate(candidate)
            ctx.bind(candidate, values)  # same state object, NEW evaluated epoch
            fanins.append(new_ref)
            created += 1
            p["created_nodes"] = created
            with ctx.section("split_check"):
                c = ml._conflict_of(candidate, values, fanins, candidate.targets[o])
        p["final_conflict"] = c
        if c > 0:
            if p["outcome"] == "running":
                p["outcome"] = "fanin_limit" if len(fanins) >= candidate.k else "rebuild_failed"
            return None
        with ctx.section("invariants"):
            candidate.outputs[o] = tuple(fanins)
            ml.check_invariants(candidate)
        p.update(feasible=True, outcome="feasible")
        return candidate
    except ml._SearchTimeout:
        p.update(timed_out=True, outcome="timeout")
        raise
    except Exception:
        p["outcome"] = "error"
        raise
    finally:
        p["completed"] = p["outcome"] not in {"timeout", "error", "running"}
        p["move_wall_seconds"] = perf_counter() - started
        p["conflict_cache_overhead_seconds"] = max(
            0.0, p["conflict_seconds"] - p["conflict_compute_seconds"])
        ml._cone_context.reset(token)
