"""Opt-in, budgeted MLSA pipeline.  The legacy ml-sa entry point is unchanged."""

from __future__ import annotations

import itertools
import random
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import multilevel_sa as ml
from . import ml_unified
from .ml_support_schedule import search_scope


# solve_fixed_bound enumerates every nonconstant H(B) modulo complementation, so
# |B| = 4 already means 2^16 candidate functions and the exact search stops being
# practical.  Keep the ceiling in one place and let auto clamp to it.
MAX_SOLVABLE_BOUND = 3

# Discovering the bound is real work, so it is charged to the same budget as the
# phases, capped so that a hard instance cannot spend the whole run probing
# before the first phase starts.
AUTO_PROBE_FRACTION = 0.1
AUTO_PROBE_CAP_S = 20.0


@dataclass(frozen=True)
class PipelineConfig:
    budget_s: float = 1800.0
    seed: int = 0
    sa_fraction: float = 0.6
    fp: bool = True
    subst: bool = True
    odc_m5: bool = True
    cluster_rebuild: bool = False  # joint two-macro shared-cluster rebuild
    shared_mode: str = "off"  # off, global, window, auto
    shared_bound: tuple[int, ...] | None = None
    auto_max_bound: int = MAX_SOLVABLE_BOUND
    m6_mode: str = "off"  # off, stall
    top_windows: int = 5
    top_bounds: int = 12
    solver_seconds: float = 1.0
    m6_ordered_root: bool = False  # appended to preserve positional configuration
    m6_overlap: bool = False  # adaptive overlap; default remains disabled
    m2_exact_h: bool = False  # bounded single-output overlap; explicit opt-in
    m6_root_support: bool = False  # fixed-prefix M5 completion; explicit opt-in


@search_scope()
def optimize(state, config: PipelineConfig, *, sa_kwargs=None, whole_joint_rebuild=False,
             joint_proposal_policy='legacy', whole_retained_rebuild=False, retained_kwargs=None,
             whole_global_rebuild=False,global_kwargs=None,shared_global_only=False,
             stop_check=None):
    if type(shared_global_only) is not bool:
        raise ValueError('shared_global_only must be a boolean')
    if type(whole_global_rebuild) is not bool:
        raise ValueError('whole_global_rebuild must be a boolean')
    if global_kwargs is not None and not whole_global_rebuild:
        raise ValueError('global options require whole_global_rebuild')
    if type(whole_retained_rebuild) is not bool:
        raise ValueError('whole_retained_rebuild must be a boolean')
    if retained_kwargs is not None and not whole_retained_rebuild:
        raise ValueError('retained options require whole_retained_rebuild')
    if type(whole_joint_rebuild) is not bool:
        raise ValueError('whole_joint_rebuild must be a boolean')
    if joint_proposal_policy not in {'legacy','coverage','coupled'}:
        raise ValueError('invalid joint proposal policy')
    if joint_proposal_policy!='legacy' and not whole_joint_rebuild:
        raise ValueError('nonlegacy proposals require whole_joint_rebuild')
    if config.budget_s < 0 or not 0 <= config.sa_fraction <= 1:
        raise ValueError("invalid v2 budget or SA fraction")
    if config.shared_mode not in {"off", "global", "window", "auto"}:
        raise ValueError("shared mode must be off, global, window, or auto")
    if config.m6_mode not in {"off", "stall"}:
        raise ValueError("v2 M6 mode must be off or stall")
    if config.shared_mode == "global" and config.shared_bound is None:
        raise ValueError("global shared-family requires --ml-shared-bound")
    if config.shared_bound is not None and config.shared_mode != "global":
        raise ValueError("--ml-shared-bound requires global shared mode")
    if config.shared_mode == "auto" and config.auto_max_bound < 1:
        raise ValueError("auto bound ceiling must be positive")
    if state.care_mask == ml._full_mask(state):
        state = replace(state, care_mask=None)
    care_fallback = None
    if config.shared_mode != "off" and state.care_mask is not None:
        if config.shared_mode == 'global':
            raise ValueError("global shared-family currently requires full care")
        care_fallback = {'requested_mode': config.shared_mode, 'mode': 'off',
                         'reason': 'shared-family does not support partial care'}
        config = replace(config, shared_mode='off')
    if config.top_windows < 1 or config.top_bounds < 1 or config.solver_seconds <= 0:
        raise ValueError("invalid window search limits")
    if any(ml.evaluate(state)[1]):
        raise ValueError("v2 requires a zero-conflict start state")
    start = time.perf_counter()
    deadline = start + config.budget_s
    config, shared_resolution = resolve_shared(
        state, config,
        deadline=start + min(config.budget_s * AUTO_PROBE_FRACTION,
                             AUTO_PROBE_CAP_S))
    if shared_global_only and config.shared_mode == 'window':
        config = replace(config, shared_mode='off', shared_bound=None)
        shared_resolution = dict(shared_resolution, resolved='off',
                                 reason='enhanced window core forbids nested shared-window fallback')
    if care_fallback is not None:
        shared_resolution = care_fallback
    current = state
    rng = random.Random(config.seed)
    phases = []
    stop_hit = False

    def checked_stop(candidate):
        nonlocal stop_hit
        if stop_check is not None:
            stop_hit = bool(stop_check(candidate)) or stop_hit
        return stop_hit

    def stage(name, run):
        nonlocal current
        before_metric = ml._m5_metrics(current)
        before = before_metric[0]
        tick = time.perf_counter()
        candidate, details = run(current)
        valid = not any(ml.evaluate(candidate)[1])
        better = valid and ml._m5_metrics(candidate)[:2] < before_metric[:2]
        if better:
            current = candidate
        phases.append({"name": name, "seconds": time.perf_counter() - tick,
                       "attempts": details.get("attempts", 0),
                       "accepted": details.get("accepted", 0) if better else 0,
                       "delta_lut": before - ml.cost(current),
                       "delta_depth": before_metric[1] - ml._m5_metrics(current)[1],
                       "valid": valid, "committed": better,
                       "details": details})
        if stop_check is not None:
            checked_stop(current)

    kwargs = dict(sa_kwargs or {})
    if stop_check is not None:
        kwargs['stop_check'] = checked_stop
    kwargs.setdefault('joint_delete', True)
    kwargs.setdefault('stall_explore', True)
    kwargs.update(enable_m6=config.m6_mode == "stall",
                  m6_ordered_root=config.m6_ordered_root,
                  m6_overlap=config.m6_overlap,
                  m2_exact_h=config.m2_exact_h,
                  m6_root_support=config.m6_root_support,
                  m6_schedule="intensification",
                  m6_stall_time_fraction=0.1,
                  m6_budget_fraction=0.05,
                  m6_pair_retry_cap=2)
    sa_budget = min(max(0.0, deadline - time.perf_counter()),
                    config.budget_s * config.sa_fraction)

    def sa_run(s):
        out, history = ml.optimize(s, time_budget_s=sa_budget,
                                   seed=config.seed, **kwargs)
        stats = out.meta.get("optimize", {})
        return out, {"attempts": stats.get("iterations", 0),
                     "accepted": sum(v.get("accepted", 0) for v in
                                     stats.get("moves", {}).values()),
                     "history_length": len(history), "stats": stats}
    stage("sa", sa_run)

    enabled = [name for name, use in (("whole_joint_rebuild", whole_joint_rebuild),
                                      ("fp_m5", config.fp),
                                      ("contextual_subst", config.subst),
                                      ("odc_m5", config.odc_m5),
                                      ("cluster_rebuild", config.cluster_rebuild),
                                      ("shared_family", config.shared_mode != "off")) if use]
    if whole_retained_rebuild:
        enabled.append('whole_retained_rebuild')
    if whole_global_rebuild:
        enabled.append('whole_global_rebuild')
    for index, name in enumerate(enabled):
        if stop_hit or time.perf_counter() >= deadline:
            break
        remaining_phases=len(enabled)-index
        if name not in {'whole_retained_rebuild','whole_global_rebuild'}:
            # Native phases retain their original budget split. The opt-in
            # pass consumes only time they leave unused, avoiding competition.
            remaining_phases-=int(whole_retained_rebuild)+int(whole_global_rebuild)
        phase_deadline = time.perf_counter() + max(
            0.0, (deadline - time.perf_counter()) / remaining_phases)
        stop_kwargs={'stop_check':checked_stop} if stop_check is not None else {}
        if name == 'whole_global_rebuild':
            from .ml_global_rebuild import sweep as global_sweep
            global_rng=random.Random(config.seed+0x474C4F42)
            stage(name,lambda s:global_sweep(s,phase_deadline,global_rng,**(global_kwargs or {}),**stop_kwargs))
        elif name == 'whole_retained_rebuild':
            from .ml_retained_rebuild import sweep as retained_sweep
            retained_rng=random.Random(config.seed+0x52455441)
            stage(name, lambda s: retained_sweep(s,phase_deadline,retained_rng,**(retained_kwargs or {}),**stop_kwargs))
        elif name == 'whole_joint_rebuild':
            from .ml_joint_structure import sweep as joint_sweep
            from .ml_joint_consumers import sweep as consumer_sweep
            # Coverage proposal randomness cannot consume the postprocessing
            # stream. This isolates RNG changes when no candidate is accepted.
            joint_rng=random.Random(config.seed+0x4A4F494E) if joint_proposal_policy!='legacy' else rng
            extra=dict(proposal_policy=joint_proposal_policy) if joint_proposal_policy!='legacy' else {}
            def whole_joint(s):
                first_end=time.perf_counter()+max(0.,phase_deadline-time.perf_counter())*.65
                out,internal=consumer_sweep(s,first_end,joint_rng,**extra)
                if ml.cost(out)<ml.cost(s):
                    return out,dict(internal,internal_consumers=internal)
                if time.perf_counter()>=phase_deadline:
                    return s,dict(attempts=internal['attempts'],accepted=0,
                        internal_consumers=internal,status='UNKNOWN',budget_exhausted=True)
                out,roots=joint_sweep(s,phase_deadline,joint_rng,**extra)
                return out,dict(attempts=internal['attempts']+roots['attempts'],accepted=roots['accepted'],
                    internal_consumers=internal,output_pairs=roots)
            stage(name, whole_joint)
        elif name in {"fp_m5", "odc_m5"}:
            def sweep(s, odc=name == "odc_m5"):
                out, p = ml_unified.resupport_sweep(
                    s, phase_deadline, rng, odc=odc,
                    output_reuse=kwargs.get('m5_output_reuse', False),**stop_kwargs)
                return out, p
            stage(name, sweep)
        elif name == "contextual_subst":
            def subst(s):
                p = {}
                out = ml_unified.contextual_sweep(s, phase_deadline, p, **stop_kwargs)
                rounds = p.get("subst", [])
                return out, {"attempts": sum(x.get("rounds", 0) for x in rounds),
                             "accepted": sum(x.get("accepted", 0) for x in rounds),
                             **p}
            stage(name, subst)
        elif name == "cluster_rebuild":
            def clusters(s):
                from .ml_cluster import cluster_sweep
                prof: dict = {}
                out = cluster_sweep(s, phase_deadline, profile=prof)
                prof.setdefault("accepted", 0)
                return out, prof
            stage(name, clusters)
        elif config.shared_mode == "global":
            stage(name, lambda s: _global_shared(s, config, phase_deadline))
        else:
            stage(name, lambda s: _window_shared(s, config, phase_deadline))
    return current, {"configuration": asdict(config), "phases": phases,
                     "whole_joint_rebuild": whole_joint_rebuild,
                     "joint_proposal_policy": joint_proposal_policy,
                     "shared_global_only": shared_global_only,
                     "shared_resolution": shared_resolution,
                     "wall_seconds": time.perf_counter() - start,
                     "start_cost": ml.cost(state), "final_cost": ml.cost(current)}


def bound_profiles(state, max_size):
    """Screen whole-network PI bounds against the global model's conditions.

    A consumer is representable only if, once B is removed from its essential
    support, it still has room for at least one shared function inside K, and
    the number of cofactor classes it must tell apart fits in the H inputs it
    has left.  This is a necessary-condition screen, not a proof: an accepted
    bound still has to survive solve_fixed_bound.
    """
    from .ml_family_exact import _cofactor_conflicts, _pair_index_map
    profiles = []
    for size in range(1, max_size + 1):
        pairs = _pair_index_map(1 << size)
        for bound in itertools.combinations(range(state.n_pis), size):
            reason = None
            for o in range(len(state.targets)):
                conflicts, capacity, classes = _cofactor_conflicts(
                    state, o, bound, pairs)
                if not conflicts:
                    continue  # this consumer needs no shared function
                if capacity < 1:
                    reason = "no room for a shared function inside K"
                    break
                if classes > (1 << capacity):
                    reason = "cofactor classes exceed shared-function capacity"
                    break
            profiles.append({"bound": list(bound), "feasible": reason is None,
                             "reason": reason})
    return profiles


def resolve_shared(state, config, *, deadline=None):
    """Turn ``auto`` into a concrete mode, with the evidence for the choice.

    Falling back to window is not a degradation of the same algorithm: the
    global model reads H(B) plus the PIs outside B, so it simply cannot
    represent a consumer once too much of its essential support lies outside
    any bound small enough to solve.  Window mode sidesteps that by deriving a
    fresh cut per region.
    """
    if config.shared_mode != "auto":
        return config, {"requested": config.shared_mode,
                        "resolved": config.shared_mode}
    from .ml_family_exact import (ExactSearchLimit, FixedBoundInfeasible,
                                  solve_fixed_bound)
    ceiling = min(config.auto_max_bound, MAX_SOLVABLE_BOUND)
    note = None
    if config.auto_max_bound > ceiling:
        note = (f"|B| capped at {ceiling}: the exact solver enumerates "
                f"2^(2^|B|) candidate functions, which is impractical beyond that")
    profiles = bound_profiles(state, ceiling)
    tried = []
    exhausted = False
    for item in profiles:
        if not item["feasible"]:
            continue
        if deadline is not None and time.perf_counter() >= deadline:
            exhausted = True
            break
        bound = tuple(item["bound"])
        budget = config.solver_seconds
        if deadline is not None:
            budget = min(budget, max(0.001, deadline - time.perf_counter()))
        try:
            with ml._time_limit(budget):
                solved = solve_fixed_bound(state, bound)
        except (FixedBoundInfeasible, ExactSearchLimit,
                ml._PerOutputTimeout) as exc:
            tried.append({"bound": list(bound), "outcome": type(exc).__name__})
            continue
        tried.append({"bound": list(bound), "outcome": "feasible",
                      "minimum_h": solved.minimum_h})
        detail = {"requested": "auto", "resolved": "global",
                  "bound": list(bound), "minimum_h": solved.minimum_h,
                  "screened": len(profiles), "tried": tried}
        detail["probe_exhausted"] = False
        if note:
            detail["ceiling_note"] = note
        return replace(config, shared_mode="global", shared_bound=bound), detail
    detail = {"requested": "auto", "resolved": "window",
              "screened": len(profiles), "tried": tried,
              "probe_exhausted": exhausted,
              "reason": ("probe budget ran out before every candidate was tried"
                         if exhausted else
                         "every screened bound was tried and none admitted the "
                         "global model within the per-bound limit")}
    if note:
        detail["ceiling_note"] = note
    return replace(config, shared_mode="window", shared_bound=None), detail


def _global_shared(state, config, deadline):
    from .ml_family_exact import (ExactSearchLimit, FixedBoundInfeasible,
                                  solve_fixed_bound)
    from .ml_shared_family import reconstruct_with_family
    details = {"attempts": 0, "accepted": 0, "bound": list(config.shared_bound)}
    if time.perf_counter() >= deadline:
        details["status"] = "budget_exhausted"
        return state, details
    details["attempts"] = 1
    try:
        with ml._time_limit(max(0.001, min(config.solver_seconds,
                                          deadline - time.perf_counter()))):
            solved = solve_fixed_bound(state, config.shared_bound)
    except (ExactSearchLimit, ml._PerOutputTimeout) as exc:
        details["status"] = "unknown"
        details["reason"] = str(exc)
        return state, details
    except FixedBoundInfeasible as exc:
        details["status"] = "infeasible"
        details["reason"] = str(exc)
        return state, details
    details["minimum_h"] = solved.minimum_h
    rebuilt = reconstruct_with_family(
        state, solved.family, forbidden_raw_pis=config.shared_bound,
        allow_old_divisors=False, require_gain=True)
    if rebuilt is None:
        details["status"] = "no_area_gain"
        return state, details
    details["status"] = "improved"
    details["accepted"] = 1
    return rebuilt.state, details


def _window_shared(state, config, deadline):
    from . import lut_mffw as mffw
    from .ml_local_shared import fixed_window_candidates, window_profiles
    details = {"attempts": 0, "accepted": 0, "windows_scanned": 0,
               "bounds_ranked": 0}
    with tempfile.TemporaryDirectory(prefix="mlsa_v2_window_") as directory:
        path = Path(directory) / "host.blif"
        ml.export_blif(state, path)
        host = mffw.normalize(mffw.read_blif(path))
        ranked = []
        for window in mffw.windows(host):
            if time.perf_counter() >= deadline:
                break
            if len(window.leaves) > 8 or len(window.roots) < 2:
                continue
            gates = {g.name: g for g in host.gates if g.name in window.members}
            exclusive = window.old_luts - sum(mffw.charged(gates[r])
                                              for r in window.roots)
            if exclusive < 2:
                continue
            details["windows_scanned"] += 1
            feasible = [p for p in window_profiles(host, window)
                        if p["area_feasible"]]
            if feasible:
                score = max(p["potential_gain_upper_bound"] for p in feasible)
                ranked.append(((score, len(window.roots),
                                feasible[0]["support_overlap"], exclusive),
                               window, feasible))
        ranked.sort(key=lambda x: (x[0], x[1].pivot), reverse=True)
        best = state
        for _, window, feasible in ranked[:config.top_windows]:
            if time.perf_counter() >= deadline:
                break
            feasible.sort(key=lambda p: (-p["potential_gain_upper_bound"],
                                         p["family_size_lower_bound"],
                                         len(p["bound"]), p["bound"]))
            bounds = [p["bound"] for p in feasible[:config.top_bounds]]
            details["bounds_ranked"] += len(bounds)
            for item, candidate in fixed_window_candidates(
                    host, window, bounds=bounds, area_filter=True,
                    solver_seconds=min(config.solver_seconds,
                                       max(0.001, deadline - time.perf_counter()))):
                details["attempts"] += 1
                if candidate is None or item.get("roots_rewritten", 0) < 2 or \
                        item.get("shared_h_count", 0) < 1:
                    if time.perf_counter() >= deadline:
                        break
                    continue
                candidate.write(path)
                rebuilt = ml.import_blif(path, dict(zip(state.output_names,
                                                         state.targets)), k=state.k)
                if not any(ml.evaluate(rebuilt)[1]) and ml.cost(rebuilt) < ml.cost(best):
                    best = rebuilt
                    details["accepted"] += 1
                    details["best_pivot"] = window.pivot
                if time.perf_counter() >= deadline:
                    break
    return best, details
