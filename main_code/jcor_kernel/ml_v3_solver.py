"""One frozen-window interface for heuristic, exact and hybrid V3 policies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import resource
import time

from . import lut_mffw as lm, multilevel_sa as ml
from .ml_pipeline import PipelineConfig, optimize
from .mffw_runtime import window_key
from .ml_v3_io import check_relation, codes, dump
from . import ml_external_signals as ext


@dataclass(frozen=True)
class WindowProblem:
    host_hash: str
    epoch: int
    pivot: str
    members: frozenset
    leaves: tuple
    roots: tuple
    gates: tuple
    care: int
    care_complete: bool
    arrivals: tuple
    old_luts: int
    model: str = 'L1'
    external_signals: tuple = ()

    @classmethod
    def capture(cls, host, window, care, complete, arrivals, host_hash, epoch, *, external_signals=()):
        local = lm.local_network(host, window)
        return cls(host_hash, epoch, window.pivot, window.members, window.leaves,
                   window.roots, tuple(local.gates), care, complete,
                   tuple(arrivals[n] for n in window.leaves), local.cost, external_signals=tuple(external_signals))

    def local(self):
        return lm.Network(list(self.leaves), list(self.roots), list(self.gates)).validate()

    def allowed(self):
        if len(self.roots)>4:
            # Scalar L1 fixes the complete output tuple on each cared row.
            # Store one truth vector per output, avoiding a 2^(2^roots)-bit
            # relation mask. No Cartesian/per-root care relaxation is added.
            values=lm.evaluate(self.local())
            return dict(kind='scalar-L1-output-vectors-v1',inputs=list(self.leaves),
                        outputs=list(self.roots),care_hex=hex(self.care),
                        target_hex=[hex(values[o]) for o in self.roots])
        full = (1 << (1 << len(self.roots))) - 1
        return [1 << y if self.care >> i & 1 else full for i, y in enumerate(codes(self.local()))]

    def area_domain(self):
        return window_key(self.local(), self.care, (self.model, 'LUT6-general', self.old_luts-1, tuple((e.host_id,hex(e.value)) for e in self.external_signals)))

    def document(self):
        return dict(host_hash=self.host_hash, epoch=self.epoch, pivot=self.pivot,
                    members=sorted(self.members), leaves=self.leaves, roots=self.roots,
                    old_luts=self.old_luts, care_hex=hex(self.care), care_complete=self.care_complete,
                    arrivals=self.arrivals, model=self.model, candidate_domain='leaves, constants, new LUT6 DAG',
                    area_domain=self.area_domain(),external_signals=[e.document() for e in self.external_signals])


@dataclass
class WindowResult:
    candidate: object
    status: str
    source: str | None
    details: dict
    local_check: dict
    area_status: str = 'NOT_RUN'
    operator: str | None = None

    def document(self):
        return dict(status=self.status, source=self.source, operator=self.operator,
                    area_status=self.area_status, local_check=self.local_check, details=self.details,
                    local_luts=self.candidate.cost, local_metrics=self.candidate.metrics())


def arrival_depth(net, arrivals):
    levels = dict(zip(net.inputs, arrivals))
    for g in net.gates:
        levels[g.name] = max((levels[f] for f in g.fanins), default=0) + int(lm.charged(g))
    return max((levels[o] for o in net.outputs), default=0)


def improves(candidate, old, problem, objective):
    if objective == 'record-size':
        return candidate.cost < old.cost
    arrivals=list(problem.arrivals)+[e.arrival_depth for e in problem.external_signals if e.host_id in candidate.inputs]
    return (candidate.cost, arrival_depth(candidate, arrivals)) < (
        old.cost, arrival_depth(old, problem.arrivals))


def solve_window(problem, config, remaining_budget, directory, *, seed=None, area_irreducible=False):
    """All preparation, H/X, encoding and checking share this single deadline."""
    if problem.model != 'L1':
        raise ValueError('V3.0 supports only scalar L1 window problems')
    if config.solver_policy!='heuristic' and (problem.old_luts>8 or len(problem.leaves)>9 or len(problem.roots)>4):
        raise ValueError('general exact remains bounded to q<=8/leaves<=9/roots<=4')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tick = time.perf_counter()
    deadline = tick + max(0, remaining_budget)
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    seed = config.seed if seed is None else seed
    local = problem.local()
    local.write(directory / 'original.blif')
    allowed = problem.allowed()
    dump(directory / 'problem.json', problem.document())
    dump(directory / 'relation.json', dict(allowed=allowed, care_hex=hex(problem.care)))
    remaining = lambda: max(0, deadline-time.perf_counter())
    candidate, details, source, area_status = local, {}, None, 'UNSAT' if area_irreducible else 'NOT_RUN'
    area_stop = None
    if config.area_bound_stop and not problem.external_signals:
        from .ml_area_stop import AreaBoundStop
        area_stop = AreaBoundStop(local, problem.care, allowed, directory,
            objective=config.objective, model=problem.model, started=tick, deadline=deadline)
    if remaining() > 0 and config.solver_policy in {'heuristic', 'hybrid'}:
        state = ml.import_blif(directory / 'original.blif', lm.evaluate(local))
        state.care_mask = problem.care
        state.meta['input_arrivals'] = list(problem.arrivals)
        if problem.external_signals:
            state=ext.attach(state,problem.external_signals)
        cap = remaining() * (config.heuristic_fraction if config.solver_policy == 'hybrid' else 1)
        shared_mode = config.shared_mode
        if shared_mode == 'global' and problem.care != (1 << (1 << len(problem.leaves)))-1:
            shared_mode = 'off'
            details['shared_care_fallback'] = dict(requested='global', actual='off',
                                                 reason='global shared-family requires full care')
        pipeline = PipelineConfig(budget_s=cap, seed=seed, sa_fraction=config.sa_fraction,
                                  fp=config.fp, subst=config.subst, odc_m5=config.odc_m5,
                                  m6_mode=config.m6_mode, m6_ordered_root=config.m6_ordered_root,
                                  m6_overlap=config.m6_overlap, m2_exact_h=config.m2_exact_h,
                                  m6_root_support=config.m6_root_support,
                                  cluster_rebuild=config.cluster_rebuild, shared_mode=shared_mode,
                                  shared_bound=config.shared_bound if shared_mode == 'global' else None,
                                  auto_max_bound=config.auto_max_bound, top_windows=config.top_windows,
                                  top_bounds=config.top_bounds, solver_seconds=config.solver_seconds)
        sa = dict(reuse_bonus=.1, max_stall=500, joint_delete=True, stall_explore=True,
                  m3_repair=config.m3_repair, m3_output_reuse=config.m3_output_reuse,
                  m5_output_reuse=config.m5_output_reuse)
        if config.m2_cover:
            sa['m2_cover'] = True
        enhanced = {}
        if config.window_core_enhanced:
            sa.update(whole_rebuild=True,max_stall=config.whole_max_stall,
                      escape_stall_trigger=config.whole_escape_stall)
            enhanced=dict(whole_retained_rebuild=True,whole_global_rebuild=True,shared_global_only=True,
                retained_kwargs=dict(quick_s=config.whole_retained_quick_seconds,
                    retry_s=config.whole_retained_retry_seconds,ordered_pairs=config.whole_retained_ordered),
                global_kwargs=dict(scope=config.whole_global_scope,
                    recovery_s=config.whole_global_recovery_seconds,solve_s=config.whole_global_solve_seconds,
                    max_candidates=config.whole_global_candidates,grow_fanins=config.whole_global_grow,
                    row_cegis=config.whole_global_cegis))
        if area_stop is not None and area_stop.enabled:
            enhanced['stop_check'] = area_stop
        if config.retained_care and config.window_core_enhanced:
            enhanced['retained_kwargs']['care_aware'] = True
        best, details['heuristic'] = optimize(state, pipeline, sa_kwargs=sa, **enhanced)
        ml.export_blif(best, directory / 'heuristic.blif')
        candidate = lm.normalize(lm.read_blif(directory / 'heuristic.blif'))
        ext.check_candidate(candidate,problem) if problem.external_signals else check_relation(candidate, allowed)
        if improves(candidate, local, problem, config.objective):
            source = 'heuristic'
    if source is None and config.solver_policy in {'exact', 'hybrid'} and remaining() > 0 and not area_irreducible:
        from .ml_v3_exact import Encoding, solve_encoding
        enc = Encoding(local.inputs, local.outputs, allowed, local.cost)
        if remaining() > 0:
            replay = solve_encoding(enc, directory / 'q_to_q', min(config.replay_seconds, remaining()),
                                    assumptions=enc.replay_assumptions(local))
        else:
            replay = dict(status='UNKNOWN', reason='encoding exhausted shared window budget')
        details['q_recovery'] = replay
        if replay['status'] == 'UNSAT':
            raise ValueError('known-structure q-to-q UNSAT: encoding/import failure')
        if replay['status'] == 'SAT':
            check_relation(lm.read_blif(directory / 'q_to_q/candidate.blif'), allowed)
            enc = Encoding(local.inputs, local.outputs, allowed, local.cost-1)
            if remaining() > 0:
                answer = solve_encoding(enc, directory / 'qminus1', remaining())
            else:
                answer = dict(status='UNKNOWN', reason='encoding exhausted shared window budget')
            details['exact'] = answer
            area_status = answer['status']
            if area_status == 'SAT':
                candidate = lm.normalize(lm.read_blif(directory / 'qminus1/candidate.blif'))
                source = 'exact'
    # Export/reimport is part of the same candidate path for both solvers.
    candidate.write(directory / 'local_candidate.blif')
    candidate = lm.normalize(lm.read_blif(directory / 'local_candidate.blif'))
    if (not problem.external_signals and candidate.inputs != list(problem.leaves)) or candidate.outputs != list(problem.roots):
        raise ValueError('candidate changed ordered boundary')
    check = ext.check_candidate(candidate,problem) if problem.external_signals else check_relation(candidate, allowed)
    if not improves(candidate, local, problem, config.objective):
        source = None
    status = ('SAT' if source == 'exact' else 'HEURISTIC_GAIN' if source else
              'UNSAT' if area_status == 'UNSAT' and config.objective == 'record-size' else
              'UNKNOWN' if config.solver_policy != 'heuristic' else 'HEURISTIC_NO_GAIN')
    u = resource.getrusage(resource.RUSAGE_SELF)
    details.update(wall_s=time.perf_counter()-tick, search_cpu_s=u.ru_utime+u.ru_stime-cpu.ru_utime-cpu.ru_stime,
                   shared_window_budget_s=remaining_budget, deadline_exhausted=remaining() <= 0,
                   sa_fraction=config.sa_fraction, hybrid_heuristic_fraction=config.heuristic_fraction)
    if problem.external_signals:
        details['external_po'] = dict(signals=[e.document() for e in problem.external_signals],
            used_inputs=[n for n in candidate.inputs if n not in problem.leaves],
            pool_usage=best.meta.get('external_usage',{}),independent_variables=len(problem.leaves),
            old_area_bound='disabled because the model includes free external functions')
    if area_stop is not None:
        details['area_bound_stop'] = area_stop.document()
    result = WindowResult(candidate, status, source, details, check, area_status,
                          'general-exact' if source == 'exact' else None)
    dump(directory / 'solver_result.json', result.document())
    return result
