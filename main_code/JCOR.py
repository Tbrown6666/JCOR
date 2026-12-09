"""JCOR: area-oriented LUT resynthesis via joint construction of shared functions and output reuse.

Reruns the paper's campaigns with the frozen kernel. Usage (from the repository root)::

    python run.py                                                         # edit the variables at the top of run.py
    python main_code/JCOR.py --benchmark sin --start best2026 --seeds 16   # C300 (default profile)
    python main_code/JCOR.py --benchmark sin --start best2023 --profile h1800 --region mffw --po off --max-leaves 16
    python main_code/JCOR.py my_incumbent.blif --profile r1000 --max-leaves 14 --max-roots 300
    python main_code/JCOR.py --benchmark hyp --start best2026 --inspect   # print the resolved parameters only

Each run gets its own folder ``output/<benchmark>``, ``output/<benchmark>_1``, ...
holding the parameters (``*_jcor_config.json``), the reported netlist
(``*_jcor.blif``), the summary, the CEC result and the raw search directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

MAIN = Path(__file__).resolve().parent
ROOT = MAIN.parent
if str(MAIN) not in sys.path:
    sys.path.insert(0, str(MAIN))
PROFILES = json.loads((ROOT / 'paper_configs.json').read_text())
PROFILE_NAMES = tuple(k for k in PROFILES if not k.startswith('_'))
BENCHMARK_DIR = ROOT / 'benchmarks'
STARTS = ('abc', 'best2023', 'best2025', 'best2026')
SEARCH_ENV = json.loads((MAIN / 'KERNEL_MANIFEST.json').read_text())['environment']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(prog='JCOR.py',
        description='JCOR (joint construction and output reuse): rerun the paper campaigns with the frozen kernel.')
    p.add_argument('source', nargs='?', type=Path, help='starting LUT6 BLIF; or use --benchmark with --start')
    p.add_argument('--profile', choices=PROFILE_NAMES, default='c300',
                   help='paper campaign: c300 (default), h1800, f90, r1000; see paper_configs.json')
    p.add_argument('--benchmark', help='EPFL benchmark name, e.g. sin; with --start selects benchmarks/<start>/<name>.blif')
    p.add_argument('--start', choices=STARTS, help='starting point used in the paper')
    p.add_argument('--region', choices=['flc', 'mffw'], help='FLC (fixed-leaf closure, = mffw_c) or the bounded MFFW inventory')
    p.add_argument('--po', choices=['on', 'off'], help='read-only PO pool (external_po_reuse)')
    p.add_argument('--max-leaves', type=int, choices=[11, 14, 16], help='leaf cap l')
    p.add_argument('--max-roots', type=int, choices=[32, 300], help='root cap r')
    p.add_argument('--budget', type=float, help='search seconds per run (shared absolute deadline of all seeds)')
    p.add_argument('--seeds', type=int, help='number of seeds 0..N-1, one core each')
    p.add_argument('--window-seconds', type=float, help='per-window solver budget (paper: 10)')
    p.add_argument('--memory-gib', type=float, help='address-space and RSS limit per seed')
    p.add_argument('--cec', choices=['partitioned', 'single', 'off'], help='final endpoint CEC backend')
    p.add_argument('--cec-seconds', type=float, help='primary CEC limit per endpoint')
    p.add_argument('--cec-jobs', type=int, help='parallel ABC processes for partitioned CEC (default: all cores, at most 24)')
    p.add_argument('--abc', default='yosys-abc', help='ABC executable for CEC')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'output', help='root of the per-run folders')
    p.add_argument('--case-name', help='folder base name (default: benchmark name)')
    p.add_argument('--keep-trace', action='store_true', help='keep every window attempt and intermediate netlist')
    p.add_argument('--no-inventory-cache', action='store_true',
                   help='do not share the initial region inventory with earlier runs of the same start/region/caps')
    p.add_argument('--m6', choices=['joint', 'per-root', 'per-root-noshare', 'off'], default='joint',
                   help='joint-construction ablation: joint (paper), per-root (M6 helpers from one root\'s '
                        'constraints), per-root-noshare (and no new LUT read by both roots), off (no M6); see main_code/ablation.py')
    p.add_argument('--inspect', action='store_true', help='print the resolved configuration and exit')
    return p


def allocate_case_dir(output_root: Path, benchmark: str) -> Path:
    """benchmark, benchmark_1, benchmark_2, ... (numbers are never reused)."""
    output_root.mkdir(parents=True, exist_ok=True)
    suffix_pattern = re.compile(rf"^{re.escape(benchmark)}_(\d+)$")
    while True:
        base_exists = (output_root / benchmark).exists()
        suffixes = [int(m.group(1)) for e in output_root.iterdir() if (m := suffix_pattern.fullmatch(e.name))]
        candidate = output_root / benchmark if not base_exists and not suffixes else \
            output_root / f"{benchmark}_{max(suffixes, default=0) + 1}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue


def resolve_source(args):
    if args.source is not None:
        source = args.source.resolve()
        if args.start and not args.benchmark:
            raise ValueError('--start labels a source only together with --benchmark')
        name = args.benchmark or (source.parent.parent.name if source.stem == 'start' else source.stem)
        label = args.start or (source.parent.name if source.parent.parent == BENCHMARK_DIR else 'custom')
    else:
        if not (args.benchmark and args.start):
            raise ValueError('give a BLIF file, or --benchmark NAME --start {%s}' % ','.join(STARTS))
        source = BENCHMARK_DIR / args.start / f'{args.benchmark}.blif'
        name, label = args.benchmark, args.start
    if not source.is_file() or source.suffix.lower() != '.blif':
        raise ValueError(f'starting network not found or not a .blif: {source}')
    return source, name, label


def resolve(args):
    profile = PROFILES[args.profile]
    params = {k: profile[k] for k in ('region', 'po', 'max_leaves', 'max_roots', 'budget', 'seeds', 'window_seconds',
                                      'memory_gib', 'window_solver', 'trace_commits', 'observe_mffw')}
    overrides = dict(region=args.region, po=None if args.po is None else args.po == 'on', max_leaves=args.max_leaves,
                     max_roots=args.max_roots, budget=args.budget, seeds=args.seeds,
                     window_seconds=args.window_seconds, memory_gib=args.memory_gib)
    params.update({k: v for k, v in overrides.items() if v is not None})
    if params['budget'] <= 0 or params['window_seconds'] <= 0 or params['seeds'] < 1 or params['memory_gib'] <= 0:
        raise ValueError('budget, window seconds, seeds and memory must be positive')
    cec = dict(profile['cec'])
    if args.cec:
        cec['mode'] = args.cec
    if args.cec_seconds:
        cec['seconds'] = args.cec_seconds
        cec.pop('seconds_by_benchmark', None)
    cores = len(os.sched_getaffinity(0))
    cec['jobs'] = args.cec_jobs or min(24, cores)
    choices = profile.get('choices', {})
    deviations = [k for k, allowed in choices.items() if params[k] not in allowed]
    deviations += [k for k in ('budget', 'seeds', 'window_seconds', 'memory_gib') if params[k] != profile[k]]
    params['m6'] = args.m6
    if args.m6 != 'joint':
        deviations.append('m6')
    return params, cec, deviations


def environment(abc, need_abc):
    if not sys.platform.startswith('linux'):
        raise RuntimeError('JCOR needs Linux (sched_setaffinity, setsid, RLIMIT_AS, /proc, SIGALRM)')
    if sys.version_info < (3, 11):
        raise RuntimeError('JCOR needs Python >= 3.11')
    try:
        import pysat
        from pysat.solvers import Solver
        Solver(name='glucose4', bootstrap_with=[[1]]).delete()
    except Exception as exc:  # without it the reachability SDC silently degrades to all-care rows
        raise RuntimeError('python-sat with the glucose4 backend is required (pip install python-sat); '
                           f'without it the care computation silently degrades: {exc!r}')
    try:
        import numpy
    except ImportError as exc:
        raise RuntimeError('numpy is required (imported by the kernel)') from exc
    info = dict(python=sys.version.split()[0], python_executable=sys.executable, platform=platform.platform(),
                pysat=pysat.__version__, numpy=numpy.__version__, cpus_available=len(os.sched_getaffinity(0)))
    if need_abc:
        from cec_tool import find_abc, abc_version
        path = find_abc(abc)
        if path is None:
            raise RuntimeError(f'ABC executable {abc!r} not found (needed for the final CEC; or use --cec off)')
        info.update(abc=path, abc_version=abc_version(path), abc_sha256=sha256(path))
    return info


def kernel_check():
    manifest = json.loads((MAIN / 'KERNEL_MANIFEST.json').read_text())
    modified = [n for n, h in manifest['files'].items() if sha256(MAIN / 'jcor_kernel' / n) != h]
    extra = sorted(p.name for p in (MAIN / 'jcor_kernel').glob('*.py') if p.name not in manifest['files'])
    return dict(status='MATCH' if not (modified or extra) else 'MODIFIED', files=len(manifest['files']),
                modified=modified, extra=extra)


def display(luts, excluded):
    return luts - (excluded or 0)


def prune(search_dir, keep_files):
    keep = {str(Path(f).resolve()) for f in keep_files}
    removed = 0
    for branch in sorted((search_dir / 'branches').glob('seed_*')):
        for attempt in branch.glob('attempt_*'):
            shutil.rmtree(attempt, ignore_errors=True)
            removed += 1
        for f in (branch / 'incumbents').glob('*.blif') if (branch / 'incumbents').is_dir() else ():
            if str(f.resolve()) not in keep:
                f.unlink()
    return removed


M6_COUNTERS = ('release_attempts', 'h_calls', 'h_sat', 'h_unsat', 'per_root_exact_h_splits', 'overlap_joint_calls',
               'overlap_first_only_calls', 'ordered_accepted', 'overlap_accepted', 'improving_candidates',
               'noshare_rejections', 'm6_results_shared_new_helper', 'm6_results_without_shared_helper')


def run_statistics(search_dir, search):
    """Per-seed spread and per-move statistics, read before the attempts are pruned."""
    import statistics as st
    finals = [b['luts'] for b in search['branches'] if isinstance(b.get('luts'), int)]
    initial = search['initial_metrics']['lut_count']
    seeds = dict(n=len(finals), initial=initial)
    if finals:
        seeds.update(mean=st.mean(finals), std=st.stdev(finals) if len(finals) > 1 else 0., best=min(finals),
                     worst=max(finals), median=st.median(finals), mean_gain=initial - st.mean(finals))
    moves, m6_profile, credit = {}, {}, {}
    windows = 0
    for branch in sorted((search_dir / 'branches').glob('seed_*')):
        committed = set()
        chain = branch / 'work_chain.jsonl'
        for line in chain.read_text().splitlines() if chain.exists() else ():
            try:
                committed.add(json.loads(line)['attempt'])
            except (ValueError, KeyError):
                continue
        for result_file in branch.glob('attempt_*/solver_result.json'):
            try:
                phases = json.loads(result_file.read_text())['details']['heuristic']['phases']
            except (ValueError, KeyError, TypeError):
                continue
            windows += 1
            is_commit = result_file.parent.name in committed
            for ph in phases:
                if ph['name'] != 'sa':
                    if is_commit:
                        credit['post_' + ph['name']] = credit.get('post_' + ph['name'], 0) + ph.get('delta_lut', 0)
                    continue
                stats = ph['details']['stats']
                for name, m in stats.get('moves', {}).items():
                    row = moves.setdefault(name, dict(tried=0, accepted=0))
                    row['tried'] += m.get('tried', 0)
                    row['accepted'] += m.get('accepted', 0)
                    if is_commit:
                        credit[name] = credit.get(name, 0) + m.get('best_area_gain', 0)
                if is_commit:
                    credit['m5_presweep'] = credit.get('m5_presweep', 0) + stats.get('m5_sweep_area_gain', 0)
                for key in M6_COUNTERS:
                    if key in stats.get('m6_profile', {}):
                        m6_profile[key] = m6_profile.get(key, 0) + stats['m6_profile'][key]
    return dict(per_seed_final_luts=seeds, windows_solved=windows, moves=moves, m6_profile=m6_profile,
                committed_credit=credit)


def run_search(case, job, budget, m6='joint'):
    job_path = case / 'search_job.json'
    dump(job_path, job)
    env = dict(os.environ, **SEARCH_ENV, JCOR_M6=m6)
    command = [sys.executable, str(MAIN / 'search_tool.py'), '--job', str(job_path)]
    hard = budget + max(900., .5 * budget)
    tick = time.perf_counter()
    with (case / 'search.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=hard)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            code = 'HARD_TIMEOUT'
    return code, time.perf_counter() - tick, command


def write_text_reports(case, prefix, doc):
    p, r, c = doc['parameters'], doc['result'], doc['verification']
    start, best, rep = r['start'], r['best_search_endpoint'], r['reported']
    mem = doc['benchmark'] == 'mem_ctrl'
    def luts(x):
        return f"{x['luts']}" + (f" (display {display(x['luts'], x.get('excluded_pi_not'))}, excluding "
                                 f"{x.get('excluded_pi_not', 0)} stand-alone PI-NOT)" if mem else '')
    cec_line = 'not run' if c is None else (
        f"{c['chosen']['effective']} on rank {c['chosen']['rank']} (seed {c['chosen']['seed']})" if c['chosen']
        else 'no candidate passed' if c['entries'] else 'no candidate (no LUT reduction)')
    lines = [
        'JCOR result', '=' * 11,
        f"Benchmark / start: {doc['benchmark']} / {doc['start_label']}",
        f"Source: {doc['source']}", f"Source SHA-256: {doc['source_sha256']}",
        f"Profile: {doc['profile']}" + ('' if not doc['deviations'] else f"  (changed from the paper: {', '.join(doc['deviations'])})"),
        f"Region / PO / leaf cap / root cap / q cap: {p['region'].upper()} / {'on' if p['po'] else 'off'} / "
        f"{p['max_leaves']} / {p['max_roots']} / 300",
        f"Search: {p['budget']:g} s shared deadline, seeds 0-{p['seeds']-1} (one core each), window {p['window_seconds']:g} s, "
        f"care 2 s, PO pool <= 4 / 0.05 s, window solver {p['window_solver']}",
        f"Kernel: {doc['kernel']['status']} ({doc['kernel']['files']} frozen files)", '',
        'Result', '------',
        f"Start LUTs / depth: {luts(start)} / {start['depth']}",
        ('Best search endpoint: none below the start' if best is None else
         f"Best search endpoint: {luts(best)} / {best['depth']} (seed {best['seed']}, {best['seconds']:.1f} s)"),
        f"Reported netlist: {luts(rep)} / {rep['depth']}  [{rep['status']}]",
        f"LUT reduction: {r['gain']}" + (f" (display {r['display_gain']})" if mem else ''),
        f"Search wall time: {doc['search']['wall_s']:.1f} s; seeds finished: {doc['search']['branch_states']}",
        f"Per-seed final LUTs: " + (lambda q: f"mean {q['mean']:.2f}, std {q['std']:.2f}, best {q['best']}, worst {q['worst']} over {q['n']} seeds"
                                    if q.get('n') else 'n/a')(doc['statistics']['per_seed_final_luts']),
        f"M6: {doc['parameters']['m6']}; tried {doc['statistics']['moves'].get('m6', {}).get('tried', 0)}, accepted "
        f"{doc['statistics']['moves'].get('m6', {}).get('accepted', 0)}, credited on commits "
        f"{doc['statistics']['committed_credit'].get('m6', 0)} LUT", '',
        'Verification', '------------',
        f"Final CEC: {cec_line}",
    ]
    for e in (c or {}).get('entries', []):
        lines.append(f"  rank {e['rank']} seed {e['seed']} {e['luts']} LUTs: {e['primary']['status']} "
                     f"({e['primary']['mode']}, limit {e['primary']['time_limit_s']:g} s, {e['primary']['seconds']:.1f} s)"
                     + ''.join(f"; retry {s['time_limit_s']:g} s: {s['status']}" for s in e['supplemental']))
    if doc['notes']:
        lines += ['', 'Notes', '-----'] + [f'- {n}' for n in doc['notes']]
    (case / f'{prefix}_summary.txt').write_text('\n'.join(lines) + '\n')
    overall = rep['status']
    test = ['JCOR final verification', '=' * 23, f"Overall: {overall}", f"Reported netlist: {case / (prefix + '.blif')}",
            f"Reported SHA-256: {rep['sha256']}", f"Start SHA-256: {start['sha256']}", f"Final CEC: {cec_line}"]
    (case / f'{prefix}_test_results.txt').write_text('\n'.join(test) + '\n')
    log = []
    for e in (c or {}).get('entries', []):
        for tag, res in [('primary', e['primary'])] + [('retry', s) for s in e['supplemental']]:
            log.append(f"== rank {e['rank']} ({tag}) {json.dumps({k: v for k, v in res.items() if k != 'correspondence'})}")
            wd = Path(res.get('workdir', ''))
            for name in ('partitions.txt', 'cec.log'):
                if (wd / name).is_file():
                    log.append((wd / name).read_text(errors='replace').rstrip())
    (case / f'{prefix}_abc.log').write_text('\n'.join(log or ['ABC CEC not run']) + '\n')


def main(argv=None):
    args = parser().parse_args(argv)
    source, benchmark, start_label = resolve_source(args)
    params, cec_policy, deviations = resolve(args)
    need_abc = cec_policy['mode'] != 'off'
    env_info = environment(args.abc, need_abc)
    kernel = kernel_check()
    strategy = 'mffw_c' if params['region'] == 'flc' else 'mffw'
    from search_tool import configuration
    v3 = configuration(params['po'], params['budget'], params['window_seconds'], 0,
                       params['max_leaves'], params['max_roots']).document()
    config_doc = dict(algorithm='jcor', profile=args.profile, profile_description=PROFILES[args.profile]['description'],
                      paper_configuration=not deviations, deviations=deviations, benchmark=benchmark,
                      start_label=start_label, source=str(source), source_sha256=sha256(source),
                      parameters=dict(params, strategy=strategy, max_q=300, care_seconds=2.,
                                      po_pool_limit=4, po_pool_seconds=.05, seed_list=list(range(params['seeds']))),
                      verification=cec_policy, kernel_v3_config_seed0=v3, search_environment=SEARCH_ENV,
                      environment=env_info, kernel=kernel, invocation=[Path(sys.argv[0]).name] + list(sys.argv[1:] if argv is None else argv))
    if args.inspect:
        print(json.dumps(config_doc, indent=2, default=str))
        return 0
    if params['seeds'] > env_info['cpus_available']:
        raise ValueError(f"{params['seeds']} seeds need {params['seeds']} cores; {env_info['cpus_available']} are "
                         f"available. Set seeds = {env_info['cpus_available']} in run.py or pass --seeds "
                         f"{env_info['cpus_available']} (the result is then not the paper's "
                         f"{PROFILES[args.profile]['seeds']}-seed envelope).")
    notes = []
    if deviations:
        notes.append('Not a paper configuration: ' + ', '.join(f'{k}={params.get(k)}' for k in deviations) + '.')
    if kernel['status'] != 'MATCH':
        notes.append(f"Kernel files differ from the frozen manifest: {kernel}")
        print('Warning: jcor/kernel differs from KERNEL_MANIFEST.json', file=sys.stderr)
    notes.append('Budgets are wall-clock: results depend on machine speed; the multi-seed envelope is one parallel '
                 'configuration, not independent repetitions.')
    root = args.output_dir.resolve()
    case = allocate_case_dir(root, args.case_name or benchmark)
    prefix = f'{benchmark}_jcor'
    dump(case / f'{prefix}_config.json', config_doc)
    print(f'JCOR {args.profile}: {benchmark}/{start_label}, {params["region"].upper()}, PO '
          f'{"on" if params["po"] else "off"}, L{params["max_leaves"]}, R{params["max_roots"]}, '
          f'{params["budget"]:g} s x {params["seeds"]} seeds -> {case}', flush=True)
    cache = None if args.no_inventory_cache else root / '_inventory_cache'
    start = dict(benchmark=benchmark, start=start_label, input=str(source), cache=None, cache_manifest=None,
                 experiment_max_leaves=params['max_leaves'], experiment_max_roots=params['max_roots'],
                 experiment_memory_gib=params['memory_gib'], experiment_trace_commits=params['trace_commits'],
                 experiment_observe_mffw=params['observe_mffw'] or params['trace_commits'],
                 experiment_window_solver=params['window_solver'],
                 experiment_inventory_cache=str(cache) if cache else None)
    search_dir = case / 'search'
    job = dict(start=start, output=str(search_dir), strategy=strategy, reuse=params['po'], budget=params['budget'],
               window_seconds=params['window_seconds'], workers=params['seeds'])
    code, wall, command = run_search(case, job, params['budget'], params['m6'])
    result_file = search_dir / 'search_result.json'
    if code != 0 or not result_file.is_file():
        dump(case / f'{prefix}.json', dict(config_doc, state='SEARCH_ERROR', exit_code=code, wall_s=wall, command=command))
        print(f'Error: search did not finish (exit {code}); see {case / "search.log"}', file=sys.stderr)
        return 1
    search = json.loads(result_file.read_text())
    ranked = search['candidates']
    start_file = search_dir / 'start.blif'
    start_point = dict(file=str(start_file), sha256=search['initial_sha256'], luts=search['initial_metrics']['lut_count'],
                       depth=search['initial_metrics']['depth'], excluded_pi_not=search.get('initial_excluded_pi_not', 0))
    verification = None
    if need_abc and ranked:
        print(f'Search done ({wall:.0f} s, best {ranked[0]["luts"]} LUTs); final CEC ({cec_policy["mode"]}) ...', flush=True)
        from cec_tool import verify
        verification = verify(start_file, ranked, case / 'cec', cec_policy, benchmark=benchmark, abc=env_info['abc'])
    elif need_abc:
        verification = dict(policy=cec_policy, entries=[], chosen=None, primary_seconds_spent=0.)
    chosen = (verification or {}).get('chosen')
    if chosen:
        pick = next(c for c in ranked if c['sha256'] == chosen['sha256'])
        primary_pass = chosen['primary']['status'] == 'PASS'
        reported = dict(pick, status='CEC_PASS' if primary_pass else 'CEC_PASS_SUPPLEMENTAL_LIMIT')
    elif ranked and not need_abc:
        reported = dict(ranked[0], status='UNVERIFIED (CEC off)')
    else:
        reported = dict(start_point, status='UNCHANGED' if not ranked else 'NO_VERIFIED_GAIN')
    shutil.copyfile(reported['file'], case / f'{prefix}.blif')
    reported['sha256'] = sha256(case / f'{prefix}.blif')
    if reported['status'] == 'CEC_PASS_SUPPLEMENTAL_LIMIT':
        notes.append('The endpoint passed CEC only with the longer re-check limit (marked with a double dagger in the paper).')
    if params['seeds'] != PROFILES[args.profile]['seeds']:
        notes.append(f"{params['seeds']} seeds instead of the paper's {PROFILES[args.profile]['seeds']}.")
    branch_states = {}
    for b in search['branches']:
        branch_states[b['state']] = branch_states.get(b['state'], 0) + 1
    doc = dict(config_doc, state='COMPLETE', notes=notes,
               search=dict(wall_s=wall, actual_wall_s=search['actual_wall_s'], branch_states=branch_states,
                           branches=search['branches'], samples_5s=search['samples'],
                           candidates=ranked, extraction_statistics=search['extraction_statistics'],
                           preparation_debit_s=search['preparation_debit_s'],
                           initial_inventory_reused=search['initial_inventory_reused'],
                           total_search_cpu_s=search['total_search_cpu_s'],
                           commit_evidence=search.get('commit_evidence')),
               verification=verification,
               result=dict(start=start_point, best_search_endpoint=ranked[0] if ranked else None, reported=reported,
                           gain=start_point['luts'] - reported['luts'],
                           display_gain=display(start_point['luts'], start_point['excluded_pi_not'])
                                        - display(reported['luts'], reported.get('excluded_pi_not', 0))))
    doc['statistics'] = run_statistics(search_dir, search)
    if not args.keep_trace:
        doc['search']['pruned_attempt_directories'] = prune(search_dir, [c['file'] for c in ranked])
    dump(case / f'{prefix}.json', doc)
    write_text_reports(case, prefix, doc)
    print(f"Result: {start_point['luts']} -> {reported['luts']} LUTs, depth {start_point['depth']} -> {reported['depth']} "
          f"[{reported['status']}] -> {case / (prefix + '.blif')}", flush=True)
    failed = any(e['effective'] == 'FAIL' for e in (verification or {}).get('entries', []))
    return 1 if failed else 0


def cli(argv=None):
    try:
        return main(argv)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(cli())
