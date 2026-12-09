"""Unified fixed-wall-clock optimizer with four cumulative capability levels.

One global deadline is shared by every operator, so a run at ``budget_s = 60``
really is a 60-second method -- there is no "SA for 60 s and then a post-pass for
another 120 s".  Each phase stops cleanly when the remaining time is exhausted,
which makes the whole thing anytime.

Levels (cumulative, so each one adds exactly one capability):

    A  structural exploration only            frozen SA
    B  + periodic FP-M5 intensification       function-preserving resupport sweep
    C  + contextual substitution              v <- 0 / 1 / h   (ODC, |S| = 1)
    D  + general ODC-M5                       v <- G(S), |S| >= 2 (context care)

B answers "how much does simply running M5 properly buy", C adds single-signal
contextual reuse, and D adds multi-signal contextual resupport.  Reporting all
four keeps the gain of a better search schedule from being attributed to ODC.

Schedule per cycle: half of the remaining time to SA, half to the enabled
functional phases, each bounded by the same global deadline.  The split is
identical across levels so the comparison is not confounded by allocation.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

from . import multilevel_sa as ml


def eligible_pivots(state):
    """Nodes M5 is willing to rewrite, in M5's own ranking order."""
    return [j for j, node in enumerate(state.nodes)
            if len(node.fanins) >= 2 or any(ref[0] == "node" for ref in node.fanins)]


def verified(state) -> bool:
    """A state is acceptable only if every output still matches its target.

    ``ml.cost`` rewards networks with few distinct functions, and a corrupted
    state can look *cheaper* by that measure, so cost alone must never gate an
    acceptance.
    """
    _, conflicts = ml.evaluate(state)
    return not any(conflicts)


def _accept_if_better(state, candidate, profile=None, phase=""):
    """Strict improvement AND re-verified; returns (new_state, accepted)."""
    if candidate is None:
        return state, False
    if not verified(candidate):
        if profile is not None:
            profile.setdefault("invalid_states", []).append(phase)
        return state, False
    if ml._m5_metrics(candidate)[:2] < ml._m5_metrics(state)[:2]:
        return candidate, True
    return state, False


def resupport_sweep(state, deadline, rng, *, odc: bool, profile=None,
                    output_reuse: bool = False, stop_check=None):
    """One full pass of resupport over every eligible pivot, to a fixpoint.

    ``odc=False`` is function-preserving M5; ``odc=True`` uses ODC care.  The
    sweep restarts whenever it accepts a move, so it keeps improving until a
    complete pass over all pivots changes nothing or the deadline arrives.
    """
    p = profile if profile is not None else {}
    p.setdefault("sweeps", 0)
    p.setdefault("attempts", 0)
    p.setdefault("accepted", 0)
    p.setdefault("odc_only", 0)
    p.setdefault("sizes", [])
    move = ml.move_odc_resupport if odc else ml.move_resupport
    while time.perf_counter() < deadline:
        p["sweeps"] += 1
        improved = False
        for j in ml._m5_rank_pivots(state, eligible_pivots(state)):
            if time.perf_counter() >= deadline:
                return state, p
            sub = {}
            p["attempts"] += 1
            extra = {} if odc else {'output_reuse': output_reuse}
            cand = move(state, j, rng, profile=sub, mode="heur", deadline=deadline, **extra)
            new_state, ok = _accept_if_better(state, cand, p, "resupport_odc" if odc else "resupport_fp")
            if ok:
                state = new_state
                p["accepted"] += 1
                p["odc_only"] += 1 if sub.get("odc_only") else 0
                if sub.get("best_support_size"):
                    p["sizes"].append(sub["best_support_size"])
                if stop_check is not None and stop_check(state):
                    p['stop_reason']='area_lower_bound'
                    return state,p
                improved = True
                break
        if not improved:
            return state, p
    return state, p


def contextual_sweep(state, deadline, profile=None, max_rounds=None, stop_check=None):
    """Contextual substitution ``v <- 0/1/h``, iterated to a fixpoint or deadline."""
    from .ml_odc_fast import scan
    remaining = max(0.0, deadline - time.perf_counter())
    if remaining <= 0:
        return state
    extra={'stop_check':stop_check} if stop_check is not None else {}
    best, prof = scan(state, time_budget_s=remaining, max_rounds=max_rounds, **extra)
    if not verified(best):
        # The substitution scan runs its own whole-network check per candidate;
        # if anything still slips through, refuse it rather than propagate it.
        if profile is not None:
            profile.setdefault("invalid_states", []).append("contextual_subst")
        return state
    if profile is not None:
        profile.setdefault("subst", []).append(
            dict(rounds=prof["rounds"], accepted=prof["accepted"],
                 gains=prof["round_gains"], seconds=None))
    return best


def optimize_level(state, *, budget_s, level, seed, sa_kwargs=None,
                   sa_fraction=0.5, max_cycles=None, log=None):
    """Run at capability ``level`` under a single global wall-clock deadline.

    ``level`` is one of ``"A"``, ``"B"``, ``"C"``, ``"D"``.  ``sa_fraction``
    is how much of each cycle's remaining time goes to SA (the rest goes to the
    enabled functional phases); ``max_cycles=1`` turns the schedule into
    "SA first, then one intensification pass" instead of strict alternation.
    """
    if level not in ("A", "B", "C", "D"):
        raise ValueError("level must be A, B, C or D")
    kwargs = dict(sa_kwargs or {})
    deadline = time.perf_counter() + budget_s
    rng = random.Random(seed)
    profile = dict(level=level, budget_s=budget_s, sa_seconds=0.0,
                   fp={}, odc_m5={}, subst=[], cycles=0)

    if level == "A":
        # A is the frozen SA given the entire budget, exactly as before.
        best, _ = ml.optimize(state, time_budget_s=budget_s, seed=seed, **kwargs)
        profile["sa_seconds"] = budget_s
        profile["cycles"] = 1
        return best, profile

    cur = state
    while time.perf_counter() < deadline:
        if max_cycles is not None and profile["cycles"] >= max_cycles:
            break
        profile["cycles"] += 1
        remaining = deadline - time.perf_counter()
        if remaining <= 0.05:
            break
        # --- structural exploration (SA) ------------------------------------
        sa_slice = remaining * sa_fraction
        t0 = time.perf_counter()
        sa_out, _ = ml.optimize(cur, time_budget_s=sa_slice,
                                seed=rng.randrange(1 << 30), **kwargs)
        profile["sa_seconds"] += time.perf_counter() - t0
        if verified(sa_out):
            cur = sa_out
        else:
            # Never propagate a corrupted network; record where it came from.
            profile.setdefault("invalid_states", []).append("sa")
        if time.perf_counter() >= deadline:
            break
        # --- functional intensification (half of what is left) --------------
        intens_deadline = time.perf_counter() + (deadline - time.perf_counter()) * 0.5
        if level in ("B", "C", "D"):
            before = cur
            cur, prof_fp = resupport_sweep(cur, intens_deadline, rng, odc=False,
                                          output_reuse=kwargs.get('m5_output_reuse', False))
            if not verified(cur):
                profile.setdefault("invalid_states", []).append("fp_sweep")
                cur = before
            for k, v in prof_fp.items():
                if k == "sizes":
                    profile["fp"].setdefault("sizes", []).extend(v)
                elif isinstance(v, int):
                    profile["fp"][k] = profile["fp"].get(k, 0) + v
        if level in ("C", "D"):
            before = cur
            cur = contextual_sweep(cur, intens_deadline, profile)
            if not verified(cur):
                profile.setdefault("invalid_states", []).append("contextual_sweep")
                cur = before
        if level == "D":
            before = cur
            cur, prof_odc = resupport_sweep(cur, intens_deadline, rng, odc=True)
            if not verified(cur):
                profile.setdefault("invalid_states", []).append("odc_m5_sweep")
                cur = before
            for k, v in prof_odc.items():
                if k == "sizes":
                    profile["odc_m5"].setdefault("sizes", []).extend(v)
                elif isinstance(v, int):
                    profile["odc_m5"][k] = profile["odc_m5"].get(k, 0) + v
        if log:
            log(profile["cycles"], ml.cost(cur), time.perf_counter() - (deadline - budget_s))
    # A bounded schedule hands whatever is left to the functional phases so the
    # whole budget is always spent.
    if max_cycles is not None and time.perf_counter() < deadline:
        if level in ("B", "C", "D"):
            cur, prof_fp = resupport_sweep(cur, deadline, rng, odc=False,
                                          output_reuse=kwargs.get('m5_output_reuse', False))
            profile["fp"]["accepted"] = profile["fp"].get("accepted", 0) + prof_fp.get("accepted", 0)
            profile["fp"].setdefault("sizes", []).extend(prof_fp.get("sizes", []))
        if level in ("C", "D"):
            cur = contextual_sweep(cur, deadline, profile)
        if level == "D":
            cur, prof_odc = resupport_sweep(cur, deadline, rng, odc=True)
            profile["odc_m5"]["accepted"] = profile["odc_m5"].get("accepted", 0) + prof_odc.get("accepted", 0)
            profile["odc_m5"]["odc_only"] = profile["odc_m5"].get("odc_only", 0) + prof_odc.get("odc_only", 0)
            profile["odc_m5"].setdefault("sizes", []).extend(prof_odc.get("sizes", []))
    return cur, profile
