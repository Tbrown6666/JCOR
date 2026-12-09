"""Check the installation and run one short JCOR search with a final CEC.

    python tools/check_install.py            # about one minute, uses 2 cores
    python tools/check_install.py --no-run   # only the environment and file checks

Checks Python/python-sat/numpy/ABC, the kernel hashes (main_code/KERNEL_MANIFEST.json),
the starting networks (benchmarks/SHA256SUMS), then runs priority/abc for 20 s with
2 seeds into a temporary folder and expects a LUT reduction that passes CEC.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'main_code'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--no-run', action='store_true')
    p.add_argument('--abc', default='yosys-abc', help='ABC executable for the CEC')
    a = p.parse_args()
    import JCOR
    ok = True
    try:
        env = JCOR.environment(a.abc, need_abc=True)
        print('environment:', json.dumps({k: env[k] for k in ('python', 'pysat', 'numpy', 'abc', 'cpus_available')}))
    except RuntimeError as exc:
        print('environment: FAIL -', exc)
        return 1
    kernel = JCOR.kernel_check()
    print('kernel:', kernel['status'], f"({kernel['files']} files)")
    ok &= kernel['status'] == 'MATCH'
    sums = [line.split() for line in (ROOT / 'benchmarks/SHA256SUMS').read_text().splitlines() if line.strip()]
    good = sum(hashlib.sha256((ROOT / 'benchmarks' / f).read_bytes()).hexdigest() == h for h, f in sums)
    print(f'benchmarks: {good}/{len(sums)} SHA-256 match')
    ok &= good == len(sums)
    if not a.no_run and ok:
        out = Path(tempfile.mkdtemp(prefix='jcor_check_'))
        try:
            code = JCOR.cli(['--benchmark', 'priority', '--start', 'abc', '--seeds', '2', '--budget', '20',
                             '--cec-jobs', '2', '--output-dir', str(out), '--abc', a.abc])
            doc = json.loads((out / 'priority' / 'priority_jcor.json').read_text())
            rep = doc['result']['reported']
            run_ok = code == 0 and rep['status'] == 'CEC_PASS' and doc['result']['gain'] > 0
            print('short run:', 'PASS' if run_ok else 'FAIL', f"(185 -> {rep['luts']} LUTs, {rep['status']})")
            ok &= run_ok
        finally:
            shutil.rmtree(out, ignore_errors=True)
    print('RESULT:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
