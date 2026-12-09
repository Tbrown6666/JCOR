"""Multi-seed JCOR search for ONE benchmark/start/region/PO problem (Section V-B of the paper).

Copied from the frozen H1800 (2026-11-06) driver ``parallel_search.py``;
started as a script by ``JCOR.py`` (``python search_tool.py --job job.json``).
Every seed is a single-core process with the same absolute deadline. Working
states have complete local scalar-L1/splice checks but remain UNVERIFIED until
the final endpoint-to-start CEC (``cec_tool``) passes.

Changes against the frozen driver, all switchable so that each campaign's
driver behavior is reproduced (see ``paper_configs.json``):
* leaf cap 11/14/16 and root cap 32/300 are parameters (C300/H1800/cumulative runs);
* ``trace_commits`` + ``observe_mffw``: H1800 commit evidence (C300/F90/R: off);
* ``window_solver``: ``subprocess`` (C300/H1800/R) or ``inprocess`` (F90);
* per-seed memory limit (6 GiB; the cumulative runs used 4 GiB);
* the initial inventory cache is keyed by the host digest;
* the ``independent`` and ``whole`` strategies are not included.
"""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
from dataclasses import replace
import hashlib
import json
import multiprocessing
from pathlib import Path
import resource
import signal
import sys
import time
import traceback

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)  # bounded <=16-leaf vectors also occur in cache-key repr
import region_tool as sw
from jcor_kernel import lut_mffw as lm, ml_external_signals as external
from jcor_kernel.ml_v3 import Controller, read_host, is_better
from jcor_kernel.ml_v3_config import V3Config
from jcor_kernel.ml_v3_io import dump, sha, check_relation
from jcor_kernel.ml_v3_solver import solve_window, WindowResult
from jcor_kernel.ml_v3_splice import splice_fast
from solve_tool import isolated, processes
from trace_tool import describe_commit, collect_commit_evidence


def configuration(on, budget, window_seconds=10., seed=0, leaf_cap=11, root_cap=32):
    return V3Config(solver_policy='heuristic', objective='record-size', optimization_budget=budget,
        verification_budget=0., window_seconds=window_seconds, care_seconds=2., cec_seconds=0.,
        max_attempts=100000, max_variants=2, max_q=300, max_leaves=leaf_cap, max_roots=root_cap,
        window_domain='large-heuristic', retry_tiers=2, seed=seed, shared_mode='off',
        window_core_enhanced=False, fp=True, subst=True, odc_m5=True, m2_exact_h=True,
        m2_cover=True, m6_mode='stall', m6_ordered_root=True, m6_overlap=True, m6_root_support=True,
        m3_repair=True, m3_output_reuse=True, m5_output_reuse=False,
        area_prefilter=True, area_bound_stop=True, verify_normalization=False, canonical_seconds=0.,
        external_po_reuse=on, external_po_pool_limit=4, external_po_seconds=.05)


class WindowDeadline(Exception):
    pass


def bounded_solver(problem, config, seconds, directory, **kwargs):
    tick = time.perf_counter()
    def expired(*_):
        raise WindowDeadline()
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, seconds))
    try:
        result = solve_window(problem, config, seconds, directory, **kwargs)
        if time.perf_counter()-tick > seconds:
            raise WindowDeadline()
        return result
    except WindowDeadline:
        return WindowResult(problem.local(), 'UNKNOWN_TIMEOUT', None,
            dict(shared_window_budget_s=seconds, wall_s=time.perf_counter()-tick,
                 reason='hard per-window wall deadline; incomplete candidates discarded'),
            dict(status='NOT_RUN'), 'NOT_RUN')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, previous)


class WorkingController(Controller):
    def __init__(self, *args, absolute_deadline, origin, preparation_debit, algorithm,
                 window_solver='subprocess', trace_commits=True, **kwargs):
        self.origin, self.preparation_debit, self.algorithm = origin, preparation_debit, algorithm
        self.trace_commits = trace_commits
        if window_solver not in ('subprocess', 'inprocess'):
            raise ValueError('window_solver must be subprocess or inprocess')
        solver = (lambda *a, **kw: isolated(algorithm, *a, **kw)) if window_solver == 'subprocess' else bounded_solver
        super().__init__(*args, solver=solver, **kwargs)
        self.absolute_deadline = absolute_deadline
        old_left = self.budget.opt_left
        self.budget.opt_left = lambda: max(0., min(old_left(), absolute_deadline-time.perf_counter()))
        self.last_written_hash = None

    def verify(self, *_args, **_kwargs):
        raise RuntimeError('compute worker must never run or fabricate whole-host CEC')

    def commit(self, problem, result, window, attempt):
        if problem.host_hash != self.host_hash or problem.epoch != self.epoch:
            raise ValueError('stale local problem')
        candidate = lm.normalize(lm.read_blif(attempt / 'local_candidate.blif'))
        check = external.check_candidate(candidate, problem) if problem.external_signals else check_relation(candidate, problem.allowed())
        tick = time.perf_counter()
        trial = external.splice(self.net, window, candidate, problem.care, problem.external_signals) if problem.external_signals else splice_fast(self.net, window, candidate, problem.care)
        excluded_not = 0
        if self.net.inputs and getattr(self, 'benchmark', None)=='mem_ctrl':
            used={f for g in trial.gates for f in g.fanins}
            excluded_not=sum(g.truth=='10' and len(g.fanins)==1 and g.fanins[0] in trial.inputs and g.name in trial.outputs and g.name not in used for g in trial.gates)
        metrics=trial.metrics();metrics['excluded_pi_not']=excluded_not
        row = dict(accepted=False, provisional=True, local_check=check,
                   host_cec=dict(status='PENDING_FINAL_REMOTE_CEC'), whole_metrics=metrics,
                   parent_host_hash=self.host_hash, candidate_hash=sha(attempt/'local_candidate.blif'))
        self.stage_times['splice_normalize_export'] += time.perf_counter()-tick
        if not is_better(trial, self.net, self.config.objective) or self.budget.opt_left() <= 0:
            return row
        if self.trace_commits:
            row.update(describe_commit(self, problem, candidate, window, trial, attempt))
        row.update(local_solver_source=result.source, local_operator=result.operator)
        trial.write(self.directory/'working.pending.blif')
        new_hash = sha(self.directory/'working.pending.blif')
        if self.budget.opt_left() <= 0:
            (self.directory/'working.pending.blif').unlink()
            return row
        immutable = self.directory/'incumbents'/(str(trial.cost)+'__'+new_hash+'.blif')
        immutable.parent.mkdir(exist_ok=True)
        if not immutable.exists(): os.link(self.directory/'working.pending.blif', immutable)
        (self.directory/'working.pending.blif').replace(self.directory/'best.blif')
        self.net, self.host_hash = trial, new_hash
        self.last_written_hash = new_hash
        self.protected_po.update(n for n in candidate.inputs if n not in problem.leaves)
        self.changes, self.epoch = self.changes+1, self.epoch+1
        row.update(accepted=True, whole_sha256=new_hash, checkpoint_file=str(immutable),
                   published_time_s=time.perf_counter()-self.origin+self.preparation_debit,
                   working_time_s=self.budget.wall(),
                   label='LOCAL_CHECKED_WORK_UPDATE_ONLY; not a verified incumbent')
        with (self.directory/'work_chain.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(attempt=str(attempt.name), **row))+'\n')
        self.attempts[-1].update(row)
        self.save('RUNNING')
        return row

    def save(self, stop):
        if self.last_written_hash != self.host_hash:
            self.net.write(self.directory/'best.pending.blif')
            (self.directory/'best.pending.blif').replace(self.directory/'best.blif')
            self.last_written_hash = sha(self.directory/'best.blif')
        current = resource.getrusage(resource.RUSAGE_SELF)
        result = dict(algorithm='mlsa-po-experimental-working', stop_status=stop,
            provisional=True, host_cec='PENDING_FINAL_REMOTE_CEC', canonical_verification='NOT_RUN',
            initial_luts=self.initial, final_luts=self.net.cost, depth=self.net.metrics()['depth'],
            changes=self.changes, source_sha256=self.source_hash, baseline_sha256=self.baseline_hash,
            final_sha256=self.last_written_hash, optimizer_wall_s=self.budget.optimization_used(),
            verification_wall_s=0., wall_s=self.budget.wall(),
            self_cpu_s=current.ru_utime+current.ru_stime-self.cpu0.ru_utime-self.cpu0.ru_stime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            peak_memory_kib=current.ru_maxrss, attempts=self.attempts,
            counters=dict(self.counters), stage_wall_s=dict(self.stage_times),
            index_stats=getattr(getattr(self, 'index', None), 'stats', {}),
            reachability_stats=getattr(getattr(self, 'reach', None), 'stats', {}))
        summary = {k:result[k] for k in ('stop_status','initial_luts','final_luts','depth','changes',
            'final_sha256','optimizer_wall_s','self_cpu_s','peak_memory_kib','host_cec')}
        summary['attempts_count'] = len(self.attempts)
        dump(self.directory/'SUMMARY.json', summary)
        dump(self.directory/'result.json', result)
        return result


def run_branch(start, output, strategy, on, seed, cpu, deadline, shared, window_seconds, origin, debit, algorithm):
    os.setsid()
    os.sched_setaffinity(0, {cpu})
    limit = int(start.get('experiment_memory_gib', 6) * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    leaf_cap=start.get('experiment_max_leaves',11)
    root_cap=start.get('experiment_max_roots',32)
    sw.set_limits(leaf_cap, root_cap, start.get('experiment_observe_mffw', True))
    sw.configure(strategy, seed, deadline, shared)
    sw.install_controller_adapter()
    try:
        import ablation
        ablation.apply()  # per-root M6 for the in-process solver; no-op by default
        remaining = max(0., deadline-time.perf_counter())
        config = configuration(on, remaining, window_seconds, seed, leaf_cap, root_cap)
        if ablation.variant() == 'off':
            config = replace(config, m6_mode='off')
        c = WorkingController(config, output,
                              absolute_deadline=deadline, origin=origin, preparation_debit=debit, algorithm=algorithm,
                              window_solver=start.get('experiment_window_solver', 'subprocess'),
                              trace_commits=start.get('experiment_trace_commits', True))
        c.benchmark=start['benchmark']
        c.run(start['input'], cache=start['cache'], cache_manifest=start['cache_manifest'])
    except BaseException as exc:
        output.mkdir(exist_ok=True)
        dump(output/'ERROR.json', dict(error=repr(exc), traceback=traceback.format_exc()))


def run_problem(start, output, strategy, on, budget, window_seconds, workers, algorithm="MLSA-v3"):
    cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    parent_cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + budget
    leaf_cap=start.get('experiment_max_leaves',11)
    root_cap=start.get('experiment_max_roots',32)
    observe=start.get('experiment_observe_mffw', True)
    trace_commits=start.get('experiment_trace_commits', True)
    memory_kib=int(start.get('experiment_memory_gib', 6)*1024**2)
    if trace_commits and not observe:
        raise ValueError('commit tracing needs the MFFW observation')
    sw.set_limits(leaf_cap, root_cap, observe)
    net, _ = read_host(start['input'], start.get('cache'), start.get('cache_manifest'))
    net = lm.normalize(net)
    net.write(output/'start.blif')
    host_digest = sw.digest(net)
    # OFF/ON pairs of the same start/region/caps share one initial inventory and
    # its measured cold-preparation debit, as in the frozen campaigns.
    cache_dir = Path(start['experiment_inventory_cache']) if start.get('experiment_inventory_cache') else output/'initial_inventory_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir/(start['benchmark']+'__'+host_digest[:16]+'__'+strategy+'__L'+str(leaf_cap)
                            +'__R'+str(root_cap)+('__observe' if observe else '')
                            +'__G'+format(min(18., budget*.2), 'g')+'.json')  # generation cap min(18 s, 20% budget)
    reused_initial_inventory = cache_file.exists()
    if reused_initial_inventory:
        cached = json.loads(cache_file.read_text())
        if cached['net_digest'] != host_digest:
            raise ValueError('frozen paired inventory cache changed host')
        windows = [sw.window_read(w) for w in cached['windows']]
        stats = cached['statistics']
        preparation_charge = cached['recorded_preparation_s']
    else:
        windows, stats = sw.build(net, strategy, min(deadline, started+min(18., budget*.2)))
        preparation_charge = time.perf_counter()-started
        dump(cache_file, dict(net_digest=host_digest, windows=[sw.window_doc(w) for w in windows],
                             statistics=stats, recorded_preparation_s=preparation_charge))
    shared = output/'initial_inventory.json'
    dump(shared, dict(net_digest=host_digest, windows=[sw.window_doc(w) for w in windows], statistics=stats))
    # OFF/ON receive byte-identical initial windows and the same cold-preparation
    # debit. Replaying a cached inventory never grants extra search time.
    preparation_debit = max(0., preparation_charge-(time.perf_counter()-started))
    deadline -= preparation_debit
    cpus = sorted(os.sched_getaffinity(0))[:workers]
    if len(cpus) < workers:
        raise RuntimeError('fewer than requested compute cores available')
    ctx = multiprocessing.get_context('spawn')
    processes = []
    # One problem only. Every child is a different seed of that same problem.
    for seed, cpu in enumerate(cpus):
        branch = output/'branches'/f'seed_{seed:02d}'
        proc = ctx.Process(target=run_branch, args=(start, str(branch), strategy, on,
            seed, cpu, deadline, str(shared), window_seconds, started, preparation_debit, algorithm), name=f'seed-{seed}')
        proc.start()
        processes.append((seed, proc))
    group_peaks = {}; memory_limited = set(); next_memory_check = 0.
    while any(proc.is_alive() for _, proc in processes) and time.perf_counter() < deadline+.5:
        if time.perf_counter() >= next_memory_check:
            from solve_tool import processes as process_rows
            usage = {}
            for pid, group, rss in process_rows(): usage[group] = usage.get(group,0)+rss
            for seed, proc in processes:
                rss = usage.get(proc.pid,0)
                group_peaks[seed] = max(group_peaks.get(seed,0),rss)
                if rss > memory_kib and proc.is_alive():
                    memory_limited.add(seed)
                    try: os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
            next_memory_check = time.perf_counter()+.5
        time.sleep(.1)
    terminated = []
    for seed, proc in processes:
        if proc.is_alive():
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: proc.kill()
            terminated.append(seed)
    for _, proc in processes:
        proc.join(timeout=.5)
        if proc.is_alive():
            proc.kill()
            proc.join()
    candidates = {}
    branch_rows = []
    for seed, proc in processes:
        folder = output/'branches'/f'seed_{seed:02d}'
        result_file, best = folder/'SUMMARY.json', folder/'best.blif'
        if not result_file.exists():
            branch_rows.append(dict(seed=seed, state='ERROR_OR_STARTUP_CUTOFF', exitcode=proc.exitcode))
            continue
        r = json.loads(result_file.read_text())
        row = dict(seed=seed, state='MEMORY_LIMIT' if seed in memory_limited else 'GLOBAL_DEADLINE_CUTOFF' if seed in terminated else r['stop_status'],
            luts=r['final_luts'], depth=r['depth'], cpu_s=r['self_cpu_s'], memory_kib=r['peak_memory_kib'],
            work_updates=r['changes'], attempts=r['attempts_count'], exitcode=proc.exitcode,
            group_peak_memory_kib=group_peaks.get(seed,0))
        if (folder/'ERROR.json').exists():
            row.update(state='ERROR_WITH_CHECKPOINT',error=json.loads((folder/'ERROR.json').read_text()))
        branch_rows.append(row)
        if not best.exists() or sha(best) != r['final_sha256']:
            row['state'] = 'INCOMPLETE_FINAL_EXPORT_REJECTED'
            continue
        if r['final_luts'] < net.cost:
            candidates.setdefault(r['final_sha256'], dict(seed=seed, file=str(best), sha256=r['final_sha256'],
                luts=r['final_luts'], depth=r['depth'], host_cec='PENDING'))
    events = []
    for seed, proc in processes:
        chain = output/'branches'/f'seed_{seed:02d}'/'work_chain.jsonl'
        for line in chain.read_text().splitlines() if chain.exists() else []:
            try: event = json.loads(line)
            except ValueError: continue
            if event.get('published_time_s',budget+1)>budget: continue
            path=Path(event['checkpoint_file'])
            if not path.is_file() or sha(path)!=event['whole_sha256']: raise ValueError('immutable export hash mismatch')
            events.append(dict(seed=seed,file=str(path),sha256=event['whole_sha256'],
                luts=event['whole_metrics']['lut_count'],depth=event['whole_metrics']['depth'],
                seconds=event['published_time_s'],host_cec='PENDING',
                excluded_pi_not=event['whole_metrics'].get('excluded_pi_not',0)))
    # Only exports completed by the shared deadline may enter any result.
    candidates = {}
    for seed in range(workers):
        options = [x for x in events if x['seed']==seed]
        if options:
            best=min(options,key=lambda x:(x['luts'],x['depth'],x['seconds']))
            candidates.setdefault(best['sha256'],best)
    ranked = sorted(candidates.values(), key=lambda r: (r['luts'], r['depth'], r['sha256']))
    used={f for g in net.gates for f in g.fanins}
    initial_not=sum(g.truth=='10' and len(g.fanins)==1 and g.fanins[0] in net.inputs and g.name in net.outputs and g.name not in used for g in net.gates) if start['benchmark']=='mem_ctrl' else 0
    initial=dict(seed=None,file=str(output/'start.blif'),sha256=sha(output/'start.blif'),
                 luts=net.cost,depth=net.metrics()['depth'],seconds=0.,host_cec='IDENTITY',excluded_pi_not=initial_not)
    samples=[]
    for point in range(0,int(budget)+1,5):
        best=min([initial]+[x for x in events if x['seconds']<=point],key=lambda x:(x['luts'],x['depth'],x['seconds']))
        samples.append(dict(best,sample_seconds=point))
    dump(output/'trace_5s.json',samples)
    cpu_after=resource.getrusage(resource.RUSAGE_CHILDREN)

    result = dict(state='SEARCH_COMPLETE', benchmark=start['benchmark'], start=start['start'],
        strategy=strategy, reuse=on, max_leaves=leaf_cap, max_roots=root_cap, algorithm=algorithm, workers=workers, seeds=list(range(workers)),
        samples=samples, total_search_cpu_s=cpu_after.ru_utime+cpu_after.ru_stime-cpu_before.ru_utime-cpu_before.ru_stime+resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime-parent_cpu_before.ru_utime-parent_cpu_before.ru_stime,
        group_peak_memory_kib=group_peaks, memory_limited_seeds=sorted(memory_limited),
        initial_metrics=net.metrics(), initial_file=str(output/'start.blif'),
        initial_sha256=sha(output/'start.blif'), initial_excluded_pi_not=initial_not, candidates=ranked, branches=branch_rows,
        optimization_budget_s=budget, window_budget_s=window_seconds,
        actual_wall_s=time.perf_counter()-started, global_cutoff_seeds=terminated,
        initial_inventory_reused=reused_initial_inventory,
        initial_inventory_cache=str(cache_file),
        preparation_debit_s=preparation_debit,
        charged_optimization_s=time.perf_counter()-started+preparation_debit,
        extraction_statistics=stats, shared_preparation_s=stats['seconds'],
        driver_options=dict(trace_commits=trace_commits, observe_mffw=observe,
            window_solver=start.get('experiment_window_solver', 'subprocess'),
            memory_gib=start.get('experiment_memory_gib', 6)),
        validation='all work is provisional; only an endpoint with a final CEC PASS may be reported')
    if trace_commits:
        result['commit_evidence'] = collect_commit_evidence(output, result)
    dump(output/'search_result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description='JCOR multi-seed search worker (started by JCOR.py)')
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    result = run_problem(job['start'], job['output'], job['strategy'], job['reuse'], job['budget'],
                         job['window_seconds'], job['workers'], 'MLSA-v3')
    print(json.dumps({k:result[k] for k in ('state','benchmark','start','strategy','reuse','actual_wall_s')}), flush=True)


if __name__ == '__main__':
    main()
