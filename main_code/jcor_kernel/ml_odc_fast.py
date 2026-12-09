"""Scalable exhaustive contextual substitution (stage-1b, incremental).

Same neighbourhood and same admission rule as ``ml_odc_scan`` -- every pivot,
every topologically legal alias, strict ``dLUT < 0`` -- but the *legality* test
is a bitwise comparison against the exact care set instead of a whole-network
re-evaluation:

    h is importable at pivot v   iff   (value[v] ^ value[h]) & C_v == 0

with ``value[h]`` read from the flipped network (see ``ml_odc_incr``), which is
what makes the test exact rather than an approximation on the original values.

Cost structure changes from

    O(#pivots x #aliases x network)

to

    O(#pivots x |TFO(v)|)        exact observability, once per pivot
  + O(#pivots x #aliases)        bitwise screening
  + O(#legal)                    real rebuild + sweep

The last term is tiny in practice: on cavlc 858,910 screens yield 242 legal
candidates, so only those pay for a rebuild.

Every surviving candidate is still verified end to end (all outputs vs
specification, full truth table) before it is allowed to change the network.
"""

from __future__ import annotations

import time

from . import multilevel_sa as ml
from .ml_odc_incr import PivotCareCache


def _substitute(state, j, ref, truth):
    """Replace node ``j``'s function, restoring topological order afterwards.

    An alias may live *after* ``j`` in the current order (any signal that does
    not depend on ``j`` is legal), so the rewritten network is re-sorted with
    the same routine the M5 rewriter uses.  Without this the new fanin index
    would violate topological order and ``check_invariants`` would reject an
    otherwise valid contextual substitution.
    """
    nodes = list(state.nodes)
    if ref in (0, 1):                     # constant: no fanins at all
        nodes[j] = ml.MLNode((), truth)
    else:                                 # alias: identity over one fanin
        nodes[j] = ml.MLNode((ref,), truth)
    reordered = ml._m5_reorder(state, nodes)
    if reordered is None:
        return None
    try:
        ml.check_invariants(reordered)
    except ValueError:
        return None
    return reordered


def _verify_and_sweep(cand):
    """Exact whole-network check plus the swept cost."""
    _, conflicts = ml.evaluate(cand)
    if any(conflicts):
        return False, None, None
    merged, _ = ml.merge_equivalent(cand)
    return True, ml.cost(merged), merged


def scan(state, *, profile: dict | None = None, time_budget_s: float | None = None,
         max_rounds: int | None = None, trace: list | None = None, stop_check=None):
    """Iterate contextual substitution to a true fixpoint.

    Because every accepted move strictly lowers the LUT count, the iteration
    cannot cycle, so ``max_rounds`` defaults to None (no artificial cap).  A
    ``time_budget_s`` remains as the only safety valve.

    ``trace`` collects one record per round: the cost going in, the gain, and
    the accepted move (pivot, replacement kind, whether the pivot itself left
    the network).
    """
    p = profile if profile is not None else {}
    for key in ("rounds", "pivots", "screens", "screened_out", "legal",
                "not_function_preserving", "accepted", "rebuilds",
                "cycle_skipped", "care_seconds", "rebuild_seconds"):
        p.setdefault(key, 0)
    p.setdefault("round_gains", [])
    deadline = None if time_budget_s is None else time.perf_counter() + time_budget_s
    cur = state
    cache = PivotCareCache(profile=p)

    rnd = 0
    while max_rounds is None or rnd < max_rounds:
        if deadline is not None and time.perf_counter() > deadline:
            p["stopped_on_budget"] = 1
            break
        p["rounds"] += 1
        rnd += 1
        values = ml.evaluate(cur)[0]
        cache.bind(cur, values)
        full = ml._full_mask(cur)
        n = cur.n_pis
        base_cost = ml.cost(cur)
        best = None
        best_cost = base_cost
        best_move = None
        round_started = time.perf_counter()
        pool = list(ml._pool_refs(cur))
        fan = cache._fanout_map(cur)

        for j in range(len(cur.nodes)):
            if cur.nodes[j].external is not None:continue
            if deadline is not None and time.perf_counter() > deadline:
                p["stopped_on_budget"] = 1
                break
            p["pivots"] += 1
            t0 = time.perf_counter()
            care, flipped = cache.pivot_care(cur, values, j)
            p["care_seconds"] += time.perf_counter() - t0
            if care == 0:
                # node is unobservable on every cared row: nothing to import
                continue
            # cycle safety: an alias must not depend on the pivot
            seen = {j}
            stack = [j]
            while stack:
                c = stack.pop()
                for d in fan.get(c, ()):
                    if d not in seen:
                        seen.add(d)
                        stack.append(d)
            tfo = seen
            # The pivot is replaced by h, so the modified network has
            # v == h.  Correctness on the cared rows is therefore exactly
            #     (value[v] ^ value[h]) & C_v == 0
            # where h is read from the FLIPPED network (h is outside TFO(v), so
            # its value is unchanged by the flip -- reading it there is the
            # same as reading it from `values`, and keeps one code path).
            v_val = values[n + j]
            v_flipped = flipped[n + j]
            assert v_val ^ v_flipped == full, "flip must complement every row"
            # ---- screen every legal alias, then the two constants ----------
            for ref in pool:
                if ref == ("node", j):
                    continue
                if ref[0] == "node" and ref[1] in tfo:
                    p["cycle_skipped"] += 1
                    continue
                p["screens"] += 1
                h_val = (values[ref[1]] if ref[0] == "pi"
                         else values[n + ref[1]])
                if (v_val ^ h_val) & care:
                    p["screened_out"] += 1
                    continue
                p["legal"] += 1
                p["not_function_preserving"] += 1     # v <- h always changes f_v here
                t0 = time.perf_counter()
                cand = _substitute(cur, j, ref, 0b10)
                p["rebuilds"] += 1
                ok, cost, swept = _verify_and_sweep(cand) if cand else (False, None, None)
                p["rebuild_seconds"] += time.perf_counter() - t0
                if ok and cost < best_cost:
                    best, best_cost = swept, cost
                    best_move = dict(pivot=j, kind="alias", ref=list(ref),
                                     before=base_cost, after=cost)
                    if stop_check is not None and stop_check(best):
                        p['accepted']+=1;p['round_gains'].append(base_cost-best_cost)
                        p['stop_reason']='area_lower_bound'
                        return best,p
            for const in (0, 1):
                p["screens"] += 1
                const_val = full if const else 0
                if (v_val ^ const_val) & care:
                    p["screened_out"] += 1
                    continue
                p["legal"] += 1
                t0 = time.perf_counter()
                cand = _substitute(cur, j, const, const)
                p["rebuilds"] += 1
                ok, cost, swept = _verify_and_sweep(cand) if cand else (False, None, None)
                p["rebuild_seconds"] += time.perf_counter() - t0
                if ok and cost < best_cost:
                    best, best_cost = swept, cost
                    best_move = dict(pivot=j, kind="const", ref=const,
                                     before=base_cost, after=cost)
                    if stop_check is not None and stop_check(best):
                        p['accepted']+=1;p['round_gains'].append(base_cost-best_cost)
                        p['stop_reason']='area_lower_bound'
                        return best,p
        if best is None:
            break
        p["accepted"] += 1
        p["round_gains"].append(base_cost - best_cost)
        if trace is not None:
            # does the pivot itself leave the network (its LUT reclaimed)?
            trace.append(dict(round=rnd, before=base_cost, after=best_cost,
                              gain=base_cost - best_cost, move=best_move,
                              seconds=time.perf_counter() - round_started))
        cur = best
    else:
        p["hit_round_limit"] = 1
    return cur, p
