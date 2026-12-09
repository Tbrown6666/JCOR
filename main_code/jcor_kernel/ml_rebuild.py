"""Bounded multi-output rebuilding: staged release, exact H, partial states.

All internal states may have unresolved roots. Only a normalized, zero-conflict
network with an improved (area, depth, edges) metric can leave this module.
"""

from . import multilevel_sa as ml
from . import ml_root_completion as rc
from . import ml_divisor_pools as wp


def _groups(values, refs, care):
    groups = [care]
    for ref in refs:
        value = values[ref]
        groups = [part for group in groups
                  for part in (group & ~value, group & value) if part]
    return groups


def _indexed_values(state, values):
    return {ref: ml._ref_value(state, values, ref) for ref in ml._pool_refs(state)}


def exact_h(state, values, targets, observations, support, profile=None, *, extra_values=None):
    """All constraints on ONE H bit, for fixed B and each root's direct Z.

    Return a few valid colorings (not an exhaustive list of colorings), or [].
    A self-loop/odd cycle proves this fixed one-bit structure impossible.
    """
    if len(support) > state.k or any(len(obs) >= state.k for obs in observations):
        return []
    ml._check_deadline()
    if profile is not None:
        profile["h_calls"] = profile.get("h_calls", 0) + 1
    care = ml._full_mask(state) if state.care_mask is None else state.care_mask
    indexed = _indexed_values(state, values)
    if extra_values:
        if any(ref in extra_values for ref in support):
            raise ValueError("constraint-only signals cannot be physical H support")
        indexed.update(extra_values)
    buckets = []
    for code in range(1 << len(support)):
        rows = care
        for pos, ref in enumerate(support):
            value = indexed[ref]
            rows &= value if (code >> pos) & 1 else ~value
        buckets.append(rows)
    adjacency = [0] * len(buckets)
    impossible = False
    for target, obs in zip(targets, observations):
        for group in _groups(indexed, obs, care):
            ml._check_deadline()
            zero, one = 0, 0
            for code, rows in enumerate(buckets):
                if rows & group & ~target:
                    zero |= 1 << code
                if rows & group & target:
                    one |= 1 << code
            if zero & one:
                impossible = True
                break
            remaining = zero
            while remaining:
                bit = remaining & -remaining
                adjacency[bit.bit_length() - 1] |= one
                remaining ^= bit
            remaining = one
            while remaining:
                bit = remaining & -remaining
                adjacency[bit.bit_length() - 1] |= zero
                remaining ^= bit
        if impossible:
            break
    colors = {}
    components = []
    if not impossible:
        for v, rows in enumerate(buckets):
            if not rows or v in colors:
                continue
            stack, component = [v], 0
            colors[v] = 0
            while stack:
                ml._check_deadline()
                u = stack.pop()
                component |= 1 << u
                neighbors = adjacency[u]
                while neighbors:
                    bit = neighbors & -neighbors
                    w = bit.bit_length() - 1
                    neighbors ^= bit
                    wanted = 1 - colors[u]
                    if w in colors:
                        if colors[w] != wanted:
                            impossible = True
                            break
                    else:
                        colors[w] = wanted
                        stack.append(w)
                if impossible:
                    break
            components.append(component)
            if impossible:
                break
    if impossible:
        if profile is not None:
            profile["h_unsat"] = profile.get("h_unsat", 0) + 1
        return []
    truth = sum(color << code for code, color in colors.items())
    reachable = sum(1 << code for code, rows in enumerate(buckets) if rows)
    candidates = [truth, truth ^ reachable]
    # Different component phases can expose an existing shared function.
    candidates.extend(truth ^ component for component in components[:2])
    if profile is not None:
        profile["h_sat"] = profile.get("h_sat", 0) + 1
    return list(dict.fromkeys(candidates))


def _release(state, outputs, released):
    keep = [j for j in range(len(state.nodes)) if j not in released]
    mapping = {old: new for new, old in enumerate(keep)}

    def remap(ref):
        return ("node", mapping[ref[1]]) if ref[0] == "node" else ref

    try:
        return ml.MLState(
            state.n_pis,
            [ml.MLNode(tuple(remap(ref) for ref in state.nodes[j].fanins),
                       state.nodes[j].truth, state.nodes[j].external) for j in keep],
            [() if o in outputs else tuple(remap(ref) for ref in obs)
             for o, obs in enumerate(state.outputs)],
            list(state.targets), input_names=state.input_names,
            output_names=state.output_names, k=state.k, meta=dict(state.meta),
            care_mask=state.care_mask,
        )
    except KeyError:
        # A retained consumer requires an extra boundary root: skip this cut.
        return None


def _release_sets(state, outputs, mode):
    cones = ml._cones(state)
    external = set().union(*(cone for o, cone in enumerate(cones) if o not in outputs))
    private = sorted(set().union(*(cones[o] for o in outputs)) - external)
    if mode == "full":
        return [set(private)]
    # A suffix of a topological private cone is downstream closed. Retained
    # ancestors stay available as divisors; no dangling consumer is allowed.
    sizes = sorted({min(size, len(private)) for size in (3, 5, 8)})
    if len(private) <= 12:
        sizes.append(len(private))
    return [set(private[-size:]) if size else set() for size in dict.fromkeys(sizes)]


def _mass(groups, target):
    return sum(min((group & target).bit_count(), (group & ~target).bit_count())
               for group in groups)


def _support_beam(state, values, targets, observations, pool, width, *, extra_values=None):
    """Select shared support jointly; plateau steps and overlapping Z/B allowed."""
    care = ml._full_mask(state) if state.care_mask is None else state.care_mask
    indexed = _indexed_values(state, values)
    if extra_values:
        if any(ref in extra_values for ref in pool):
            raise ValueError("constraint-only signals cannot enter the physical divisor pool")
        indexed.update(extra_values)
    initial = [_groups(indexed, obs, care) for obs in observations]
    frontier = [((), initial)]
    complete, partial = [], []
    seen = {frozenset()}
    for depth in range(1, state.k + 1):
        children = []
        for support, groups in frontier:
            for ref in pool:
                ml._check_deadline()
                if ref in support:
                    continue
                key = frozenset((*support, ref))
                if key in seen:
                    continue
                seen.add(key)
                value = indexed[ref]
                refined = [[part for group in root_groups
                            for part in (group & ~value, group & value) if part]
                           for root_groups in groups]
                residual = sum(_mass(g, t) for g, t in zip(refined, targets))
                # Distinguish information-rich partitions even on conflict
                # plateaus (XOR is a typical case).
                ambiguity = sum(sum(group.bit_count() ** 2 for group in g)
                                for g in refined)
                candidate_support = (*support, ref)
                score = (residual, ambiguity, int(ref[0] == "pi"))
                children.append((score, candidate_support, refined))
        children.sort(key=lambda item: item[0])
        frontier = []
        for score, support, groups in children:
            if score[0] == 0:
                complete.append(support)
                if len(complete) >= width:
                    return complete, partial
            elif len(frontier) < width:
                frontier.append((support, groups))
        if frontier:
            # Prefer large supports when proposing partial H functions.
            partial = [support for support, _ in frontier]
        if not frontier:
            break
    return complete, partial


def _observations(state, values, targets, pool, rng, width):
    per_root = []
    for target in targets:
        options = []
        # Exact feasibility uses care rows; coverage is only a ranking prior.
        for limit in dict.fromkeys((state.k - 1, max(1, state.k - 2))):
            _, refs = ml._greedy_fanins(
                state, values, target, pool, rng, restarts=2, max_fanins=limit)
            options.append(tuple(refs))
            # Exchanges make Z and B a joint search, rather than freezing a
            # single greedy Z forever.
            if refs:
                options.append(tuple(refs[:-1]))
        per_root.append(list(dict.fromkeys(options)))
    result = []
    for index in range(max(len(opts) for opts in per_root)):
        result.append(tuple(opts[min(index, len(opts)-1)] for opts in per_root))
    if len(per_root) == 2:
        result.extend((a, b) for a in per_root[0][:2] for b in per_root[1][:2])
    return list(dict.fromkeys(result))[:max(2, width)]


def _append(state, support, truth):
    return ml.MLState(
        state.n_pis, [*state.nodes, ml.MLNode(tuple(support), truth)],
        list(state.outputs), list(state.targets), input_names=state.input_names,
        output_names=state.output_names, k=state.k, meta=dict(state.meta),
        care_mask=state.care_mask,
    )


def _finish(candidate, outputs, fanins, original_metric, profile, created, *, strict_area=False):
    profile["finish_attempts"] = profile.get("finish_attempts", 0) + 1
    result = ml.MLState(
        candidate.n_pis, list(candidate.nodes), list(candidate.outputs),
        list(candidate.targets), input_names=candidate.input_names,
        output_names=candidate.output_names, k=candidate.k,
        meta=dict(candidate.meta), care_mask=candidate.care_mask)
    for o, refs in zip(outputs, fanins):
        result.outputs[o] = tuple(refs)
    if any(ml.evaluate(result)[1]):
        return None
    result, _ = ml.merge_equivalent(result)
    metric = ml._m5_metrics(result)
    if metric >= original_metric or (strict_area and metric[0] >= original_metric[0]):
        profile["no_gain"] = profile.get("no_gain", 0) + 1
        return None
    ml.check_invariants(result)
    result.meta["m6_rebuild"] = {"created": created, "outputs": list(outputs)}
    ml._retain_candidate(result, metric)
    profile["improving_candidates"] = profile.get("improving_candidates", 0) + 1
    return result


def _reconstruct(base, outputs, original_metric, rng, max_new, width, h_mode, profile, *, stop_on_area=False):
    frontier = [base]
    best, best_metric = None, original_metric
    targets = [base.targets[o] for o in outputs]
    for created in range(max_new + 1):
        children = []
        seen_values = set()
        parent_deadline = ml._search_deadline.get()
        layer_deadline = parent_deadline
        if parent_deadline is not None and created < max_new:
            layer_deadline = ml.perf_counter() + 0.5 * max(0, parent_deadline - ml.perf_counter())
        token = ml._search_deadline.set(layer_deadline)
        try:
            for candidate in frontier:
                ml._check_deadline()
                values, _ = ml.evaluate(candidate)
                pool = wp.selected_pool(candidate)
                greedy = [ml._greedy_fanins(candidate, values, t, pool, rng, restarts=2)
                          for t in targets]
                profile["observation_checks"] = profile.get("observation_checks", 0) + len(targets)
                if all(c == 0 for c, _ in greedy):
                    result = _finish(candidate, outputs, [refs for _, refs in greedy],
                                     original_metric, profile, created)
                    if result is not None:
                        metric = ml._m5_metrics(result)
                        if metric < best_metric:
                            best, best_metric = result, metric
                        if stop_on_area and metric[0] < original_metric[0]:
                            return best
                repaired = rc.repair(candidate, outputs, original_metric, created, profile)
                if repaired is not None:
                    return repaired
                if created == max_new:
                    continue
                care = ml._full_mask(candidate) if candidate.care_mask is None else candidate.care_mask
                available = {value & care for value in values} | {0, care}
                for observations in _observations(candidate, values, targets, pool, rng, width):
                    complete, partial = _support_beam(
                        candidate, values, targets, observations, pool, width)
                    if not complete:
                        profile["support_failures"] = profile.get("support_failures", 0) + 1
                    for support in [*complete, *partial[:width]]:
                        ml._check_deadline()
                        truths = (exact_h(candidate, values, targets, observations, support, profile)
                                  if h_mode == "exact" and support in complete else [])
                        if h_mode == "sampled" or created + 1 < max_new:
                            residuals = [t & ml._mixed_rows(candidate, values, obs, t)
                                         for t, obs in zip(targets, observations)]
                            samples = ml._h_candidates(candidate, values, support, residuals,
                                                       rng, random_samples=0)
                            # Preserve common balanced functions among partial proposals.
                            parity = sum((code.bit_count() & 1) << code
                                         for code in range(1 << len(support)))
                            all_and = 1 << ((1 << len(support)) - 1)
                            all_or = ((1 << (1 << len(support))) - 1) ^ 1
                            truths = list(dict.fromkeys(
                                [*truths, parity, all_and, all_or, *samples]))
                        for truth in truths:
                            h_value = ml._node_value(truth, [ml._ref_value(candidate, values, ref)
                                                            for ref in support],
                                                    ml._full_mask(candidate))
                            key = h_value & care
                            if key in available:
                                continue
                            extended = _append(candidate, support, truth)
                            rc.record(extended, outputs, original_metric, created + 1, "classic_H")
                            h_ref = ("node", len(extended.nodes) - 1)
                            fans = [(*obs, h_ref) for obs in observations]
                            residual = sum(ml.conflict_mass(
                                [ml._ref_value(candidate, values, ref) for ref in obs] + [h_value],
                                t, ml._full_mask(candidate), candidate.care_mask)
                                for t, obs in zip(targets, observations))
                            profile["observation_checks"] = profile.get("observation_checks", 0) + len(targets)
                            if residual == 0:
                                result = _finish(extended, outputs, fans, original_metric,
                                                 profile, created + 1)
                                if result is not None:
                                    metric = ml._m5_metrics(result)
                                    if metric < best_metric:
                                        best, best_metric = result, metric
                                    if stop_on_area and metric[0] < original_metric[0]:
                                        return best
                            repaired = rc.repair(extended, outputs, original_metric, created + 1, profile)
                            if repaired is not None:
                                return repaired
                            if residual and created + 1 < max_new and key not in seen_values:
                                seen_values.add(key)
                                # Unfinished candidates stay private to this move.
                                balance = abs(2 * key.bit_count() - care.bit_count())
                                score = (residual, -len(support), balance)
                                children.append((score, extended))
                                profile["partial_candidates"] = profile.get("partial_candidates", 0) + 1
        except ml._SearchTimeout:
            profile["layer_timeouts"] = profile.get("layer_timeouts", 0) + 1
        finally:
            ml._search_deadline.reset(token)
        # Native layer has finished (or its shorter deadline unwound). Support
        # work uses only the enclosing deadline; never interrupts that layer.
        if best is None or best_metric[0] >= original_metric[0]:
            repaired = rc.drain(profile)
            if repaired is not None:
                return repaired
        children.sort(key=lambda item: item[0])
        frontier = [candidate for _, candidate in children[:width]]
        if not frontier:
            break
    return best


def _rebuild_pair(state, o1, o2, rng, *, max_new=2, width=3,
                 release_mode="progressive", h_mode="exact", profile=None,
                 ordered_root=False, overlap=False):
    if o1 == o2:
        return None
    if max_new < 0 or width < 1 or release_mode not in {"progressive", "full"} or h_mode not in {"exact", "sampled"}:
        raise ValueError("invalid M6 rebuilding configuration")
    profile = {} if profile is None else profile
    reconstruct = _reconstruct
    if ordered_root or overlap:
        if h_mode != "exact":
            raise ValueError("ordered-root M6 requires exact H mode")
        if overlap:
            from .ml_overlap_rebuild import reconstruct
        else:
            from .ml_ordered_rebuild import reconstruct
    original_metric = ml._m5_metrics(state)
    outputs = (o1, o2)
    releases = _release_sets(state, outputs, release_mode)
    best, metric = None, original_metric
    deadline = ml._search_deadline.get()
    for index, released in enumerate(releases):
        ml._check_deadline()
        rc.start_release(index, len(releases))
        base = _release(state, outputs, released)
        if base is None:
            continue
        profile["release_attempts"] = profile.get("release_attempts", 0) + 1
        # Each radius gets a share of the remaining budget; a difficult first
        # cut must not starve all larger cuts.
        until = None if deadline is None else ml.perf_counter() + (
            max(0, deadline - ml.perf_counter()) / (len(releases) - index))
        try:
            with ml._deadline_scope(until):
                if wp.enabled():
                    result=wp.reconstruct(base,outputs,original_metric,rng,max_new,width,h_mode,profile,reconstruct)
                else:
                    result = reconstruct(base, outputs, original_metric, rng,
                                          max_new, width, h_mode, profile)
                if result is not None:
                    value = ml._m5_metrics(result)
                    if value < metric:
                        best, metric = result, value
                    if overlap and value[0] < original_metric[0]:
                        profile['adaptive_pair_area_returns'] = profile.get('adaptive_pair_area_returns', 0) + 1
                        return best
        except ml._SearchTimeout:
            profile["release_timeouts"] = profile.get("release_timeouts", 0) + 1
    return best


def rebuild_pair(state, o1, o2, rng, *, max_new=2, width=3,
                 release_mode="progressive", h_mode="exact", profile=None,
                 ordered_root=False, overlap=False, root_support=False):
    if root_support and h_mode != "exact":
        raise ValueError("root support completion requires exact physical H")
    with rc.move_scope(root_support):
        return _rebuild_pair(state, o1, o2, rng, max_new=max_new, width=width,
                            release_mode=release_mode, h_mode=h_mode, profile=profile,
                            ordered_root=ordered_root, overlap=overlap)
