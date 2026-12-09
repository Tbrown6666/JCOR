"""Endpoint-versus-start CEC with ABC; charged separately from the search budget.

Two backends:

* ``partitioned`` (default): the procedure of the CEC server used for the
  paper's endpoints (``parallel_cec.py`` behind the SSH queue). Both BLIFs are
  strashed to AIGER; every primary output k is checked by its own ABC process:
  ``cone -a -O k`` on both sides, ``&miter -d`` and ``&cec -m -d -T t -C 1000000``.
  The verdict is PASS only if every output passes, FAIL if any output is
  proven different, otherwise UNKNOWN.
* ``single``: one ``cec -T t -C 10000`` call (the kernel's ``ml_v3_io.cec``).

Ports must match by name and order; JCOR endpoints keep the start's order.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from jcor_kernel.ml_v3_io import cec as single_cec, ports, sha

RE_EQ = re.compile(r'Networks are equivalent')
RE_NEQ = re.compile(r'Networks are NOT EQUIVALENT')
PARTITION_CONFLICTS = 1000000


def find_abc(abc='yosys-abc'):
    path = shutil.which(abc) if abc else None
    if path is None and abc and Path(abc).is_file():
        path = str(Path(abc).resolve())
    return path


def abc_version(abc):
    try:
        out = subprocess.run([abc, '-c', 'version'], capture_output=True, text=True, timeout=30)
        lines = [x.strip() for x in (out.stdout + out.stderr).splitlines() if 'ABC' in x]
        return lines[-1] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def _run(abc, script, timeout, log):
    with open(log, 'w') as stream:
        proc = subprocess.Popen([abc, '-c', script], stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = proc.wait(timeout=max(.001, timeout))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            code = 124
    return code, Path(log).read_text(errors='replace')


def _aig_header(path):
    with open(path, 'rb') as f:
        fields = f.readline().decode().split()
    if fields[0] not in ('aig', 'aag') or len(fields) < 6:
        raise ValueError(f'bad AIGER header in {path}')
    return int(fields[2]), int(fields[3]), int(fields[4])


def partitioned(start, candidate, workdir, seconds, *, jobs, abc, conflicts=PARTITION_CONFLICTS):
    tick = time.monotonic()
    deadline = tick + seconds
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    base = dict(mode='partitioned', from_sha256=sha(start), to_sha256=sha(candidate), time_limit_s=seconds,
                abc=abc, conflicts=conflicts, workdir=str(workdir))
    if ports(start) != ports(candidate):
        return dict(base, status='FAIL', reason='port names/order differ', seconds=0.)
    aig = {}
    for name, src in (('golden', start), ('candidate', candidate)):
        aig[name] = workdir / f'{name}.aig'
        left = deadline - time.monotonic()
        if left <= 0:
            return dict(base, status='UNKNOWN', reason='deadline during AIG conversion', seconds=time.monotonic()-tick)
        code, text = _run(abc, f'read_blif "{Path(src).resolve()}"; strash; write_aiger "{aig[name]}"',
                          min(600., left), workdir / f'{name}.aig.convert.log')
        if code != 0 or not aig[name].is_file():
            return dict(base, status='UNKNOWN', reason=f'AIG conversion failed for {name}', seconds=time.monotonic()-tick)
    gi, gl, go = _aig_header(aig['golden'])
    ci, cl, co = _aig_header(aig['candidate'])
    if gl or cl or gi != ci or go != co:
        return dict(base, status='FAIL', reason='AIG interface mismatch', seconds=time.monotonic()-tick)

    def check(k):
        left = deadline - time.monotonic()
        if left <= 0:
            return k, 'UNKNOWN', 0.
        gp, cp = workdir / f'part_{k}_golden.aig', workdir / f'part_{k}_candidate.aig'
        script = (f'read_aiger "{aig["golden"]}"; cone -a -O {k}; write_aiger "{gp}"; '
                  f'read_aiger "{aig["candidate"]}"; cone -a -O {k}; write_aiger "{cp}"; '
                  f'&r "{gp}"; &miter -d "{cp}"; &cec -m -d -T {max(1, math.ceil(left))} -C {conflicts}')
        t0 = time.monotonic()
        code, text = _run(abc, script, left, workdir / f'part_{k}.log')
        for f in (gp, cp):
            f.unlink(missing_ok=True)
        status = 'FAIL' if RE_NEQ.search(text) else 'PASS' if RE_EQ.search(text) and code == 0 else 'UNKNOWN'
        return k, status, time.monotonic() - t0

    with ThreadPoolExecutor(max_workers=max(1, min(jobs, go))) as pool:
        parts = list(pool.map(check, range(go)))
    for f in aig.values():
        f.unlink(missing_ok=True)
    counts = {s: sum(p[1] == s for p in parts) for s in ('PASS', 'FAIL', 'UNKNOWN')}
    status = 'FAIL' if counts['FAIL'] else 'PASS' if counts['PASS'] == go else 'UNKNOWN'
    lines = [f'output {k}: {s} ({w:.1f}s)' for k, s, w in parts]
    (workdir / 'partitions.txt').write_text('\n'.join(lines) + '\n')
    return dict(base, status=status, outputs=go, jobs=jobs, **{k.lower(): v for k, v in counts.items()},
                seconds=time.monotonic()-tick)


def check(start, candidate, workdir, seconds, *, mode='partitioned', jobs=1, abc='yosys-abc'):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if mode == 'partitioned':
        return partitioned(start, candidate, workdir, seconds, jobs=jobs, abc=abc)
    if mode == 'single':
        result = single_cec(start, candidate, workdir / 'cec.log', seconds, match='names', abc=abc)
        return dict(result, mode='single', workdir=str(workdir))
    raise ValueError('CEC mode must be partitioned or single')


def verify(start, ranked, workdir, policy, *, benchmark, abc):
    """Apply one campaign's final-verification rule to the ranked candidates.

    ``ranked`` are the per-seed best endpoints sorted by (LUTs, depth, hash).
    Primary limit ``seconds``; ``total_seconds`` caps the sum over fallback
    candidates; ``fallback`` tries the next candidate after FAIL/UNKNOWN (C300,
    F90); ``unknown_retry_seconds`` re-checks the SAME endpoint after UNKNOWN
    (H1800, marked with a double dagger in the paper).
    """
    workdir = Path(workdir)
    seconds = policy.get('seconds_by_benchmark', {}).get(benchmark, policy['seconds'])
    retries = policy.get('unknown_retry_seconds_by_benchmark', {}).get(benchmark, policy.get('unknown_retry_seconds', []))
    total = policy.get('total_seconds')
    spent, entries = 0., []
    chosen = None
    for rank, candidate in enumerate(ranked):
        if rank and not policy.get('fallback', False):
            break
        limit = seconds if total is None else min(seconds, total - spent)
        if limit <= 0:
            break
        r = check(start, candidate['file'], workdir / f'rank{rank}', limit,
                  mode=policy['mode'], jobs=policy['jobs'], abc=abc)
        spent += r['seconds']
        entry = dict(rank=rank, seed=candidate['seed'], luts=candidate['luts'], depth=candidate['depth'],
                     sha256=candidate['sha256'], primary=r, supplemental=[])
        effective = r['status']
        if effective == 'UNKNOWN':
            for extra in retries:
                s = check(start, candidate['file'], workdir / f'rank{rank}_retry{extra:g}s', extra,
                          mode=policy['mode'], jobs=policy['jobs'], abc=abc)
                entry['supplemental'].append(s)
                effective = s['status']
                if effective != 'UNKNOWN':
                    break
        entry['effective'] = effective
        entries.append(entry)
        if effective == 'PASS':
            chosen = entry
            break
    return dict(policy=dict(policy, seconds=seconds, unknown_retry_seconds=retries), entries=entries,
                chosen=chosen, primary_seconds_spent=spent)
