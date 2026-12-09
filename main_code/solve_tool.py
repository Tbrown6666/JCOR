"""Isolated per-window solver process (frozen campaign boundary).

Copied from the frozen C300/H1800 payload (``local_solve.py``). Changes: module paths, and the
baseline branch not used by the paper is removed.
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time

if hasattr(sys,'set_int_max_str_digits'):
    # A 16-leaf care vector has 65536 bits. JSON must losslessly round-trip it
    # in this fresh solver interpreter as well as in the branch controller.
    sys.set_int_max_str_digits(0)

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))  # main_code/ holds jcor_kernel
from jcor_kernel import lut_mffw as lm, ml_external_signals as ext
from jcor_kernel.ml_v3_config import V3Config
from jcor_kernel.ml_v3_io import dump, read, check_relation
from jcor_kernel.ml_v3_solver import WindowProblem, WindowResult, solve_window


def processes():
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            rest=(path/'stat').read_text().rsplit(')',1)[1].split()
            yield int(path.name),int(rest[2]),int((path/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
        except (OSError,ValueError,IndexError):continue


def kill_local_children():
    group=os.getpgrp()
    for pid,pg,_ in processes():
        if pg==group and pid!=os.getpid():
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass


def isolated(algorithm,problem,config,seconds,directory,*,seed=None,area_irreducible=False):
    assert os.getsid(0)==os.getpid()==os.getpgrp(), 'local solvers require their own branch process group'
    started=time.perf_counter();directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    payload=asdict(problem);payload['members']=sorted(problem.members)
    job=directory/'window_job.json'
    dump(job,dict(algorithm=algorithm,problem=payload,config=config.document(),seed=seed,
                  directory=str(directory),deadline=started+seconds))
    timed_out=False
    with (directory/'solver_stdout.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,str(HERE/'solve_tool.py'),'--job',str(job)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            proc.wait(timeout=max(.001,seconds-(time.perf_counter()-started)))
        except subprocess.TimeoutExpired:
            timed_out=True;kill_local_children();proc.wait()
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    resources=dict(wall_s=time.perf_counter()-started,returncode=proc.returncode,
                   timed_out=timed_out,window_budget_s=seconds,children_cpu_cumulative_s=usage.ru_utime+usage.ru_stime,
                   children_peak_memory_kib=usage.ru_maxrss)
    dump(directory/'window_resources.json',resources)
    if proc.returncode==0 and not timed_out and time.perf_counter()-started<=seconds and (directory/'solver_result.json').exists():
        r=read(directory/'solver_result.json');candidate=lm.normalize(lm.read_blif(directory/'local_candidate.blif'))
        check=ext.check_candidate(candidate,problem) if problem.external_signals else check_relation(candidate,problem.allowed())
        r['details']['resources']=resources
        return WindowResult(candidate,r['status'],r['source'],r['details'],check,r['area_status'],r['operator'])
    original=problem.local();original.write(directory/'local_candidate.blif')
    log=(directory/'solver_stdout.log').read_text(errors='replace')[-2000:]
    status='UNKNOWN_TIMEOUT' if timed_out else 'UNKNOWN_MEMORY' if any(x in log for x in ['MemoryError','bad_alloc','Cannot allocate']) else 'ERROR'
    r=WindowResult(original,status,None,dict(resources=resources,diagnostic_tail=log),dict(status='UNCHANGED'), 'NOT_RUN')
    dump(directory/'solver_result.json',r.document())
    return r


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    job=read(args.job);p=job['problem'];p['members']=frozenset(p['members'])
    p['gates']=tuple(lm.Gate(g['name'],tuple(g['fanins']),g['truth']) for g in p['gates'])
    for name in ('leaves','roots','arrivals'):p[name]=tuple(p[name])
    p['external_signals']=tuple(ext.ExternalSignal(e['host_id'],e['value'],e['arrival_depth'],tuple(e['support']),tuple(e['cone'])) for e in p.get('external_signals',[]))
    problem=WindowProblem(**p);cfg=V3Config.from_dict(job['config']);out=Path(job['directory'])
    seconds=max(.001,job['deadline']-time.perf_counter()-.02)
    if job['algorithm']!='MLSA-v3':
        raise ValueError('only the MLSA-v3 (JCOR) window solver is included')
    import ablation
    ablation.apply()  # JCOR_M6=per-root only; the paper default changes nothing
    solve_window(problem,cfg,seconds,out,seed=job['seed'])


if __name__=='__main__':main()
