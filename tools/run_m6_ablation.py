"""Joint-construction ablation: the four M6 variants under the same budget
(whole-network runs of Table 9(b) of the paper).

    python tools/run_m6_ablation.py                                  # 6 ABC-start circuits, c300, 24 seeds
    python tools/run_m6_ablation.py --circuits adder voter --seeds 16
    python tools/run_m6_ablation.py --summarize-only output/m6_ablation

Variants (main_code/ablation.py):
  joint             the method (M6 of the paper): helpers are constructed from the
                    distinctions of both roots, except in the ordered branch, which
                    builds one root first and lets the other read it
  per-root          as joint, but every M6 helper is constructed from one root's
                    distinctions; both roots may still read a helper that suits both
  per-root-noshare  as per-root, and no LUT created by M6 may be read by both roots
  off               no M6 (its time goes to the other moves)

For every circuit the four variants run one after another with the same profile,
budget, seeds and start, and share the initial window inventory and its preparation
time. Finished runs are skipped, so the script can be restarted. The summary gives,
per variant, the CEC-verified result, the per-seed spread and the M6 statistics.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'main_code'))
VARIANTS = ('joint', 'per-root', 'per-root-noshare', 'off')
DEFAULT_CIRCUITS = ('adder', 'i2c', 'priority', 'sin', 'square', 'voter')


def result_file(out, circuit, variant):
    return out / f'{circuit}_{variant}' / f'{circuit}_jcor.json'


def summarize(out):
    rows = []
    for f in sorted(out.glob('*/*_jcor.json')):
        d = json.loads(f.read_text())
        if d.get('state') != 'COMPLETE':
            continue
        st, r = d['statistics'], d['result']
        seeds, m6 = st['per_seed_final_luts'], st['moves'].get('m6', {})
        rows.append(dict(circuit=d['benchmark'], start=d['start_label'], variant=d['parameters']['m6'],
                         budget_s=d['parameters']['budget'], seeds=seeds.get('n'),
                         start_luts=r['start']['luts'], reported_luts=r['reported']['luts'],
                         reported_depth=r['reported']['depth'], gain=r['gain'], cec=r['reported']['status'],
                         seed_best=seeds.get('best'), seed_mean=round(seeds.get('mean', 0), 2),
                         seed_std=round(seeds.get('std', 0), 2), seed_worst=seeds.get('worst'),
                         m6_tried=m6.get('tried', 0), m6_accepted=m6.get('accepted', 0),
                         m6_credit=st['committed_credit'].get('m6', 0), windows=st['windows_solved']))
    order = {v: i for i, v in enumerate(VARIANTS)}
    rows.sort(key=lambda x: (x['circuit'], order.get(x['variant'], 9)))
    if not rows:
        print('no finished runs in', out)
        return rows
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['| circuit | variant | start | reported (CEC) | gain | per-seed best / mean ± std / worst | M6 tried / accepted / credited LUT |',
             '|---|---|---|---|---|---|---|']
    for x in rows:
        lines.append(f"| {x['circuit']} | {x['variant']} | {x['start_luts']} | {x['reported_luts']} ({x['cec']}) | {x['gain']} | "
                     f"{x['seed_best']} / {x['seed_mean']:.2f} ± {x['seed_std']:.2f} / {x['seed_worst']} | "
                     f"{x['m6_tried']} / {x['m6_accepted']} / {x['m6_credit']} |")
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--circuits', nargs='+', default=list(DEFAULT_CIRCUITS))
    p.add_argument('--start', default='abc', choices=['abc', 'best2023', 'best2025', 'best2026'])
    p.add_argument('--profile', default='c300')
    p.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=VARIANTS)
    p.add_argument('--seeds', type=int, default=24)
    p.add_argument('--budget', type=float)
    p.add_argument('--cec-jobs', type=int, default=24)
    p.add_argument('--abc', default='yosys-abc', help='ABC executable for the CEC')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'output' / 'm6_ablation')
    p.add_argument('--summarize-only', type=Path)
    a = p.parse_args()
    if a.summarize_only:
        summarize(a.summarize_only.resolve())
        return 0
    import JCOR
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for circuit in a.circuits:
        for variant in a.variants:
            if result_file(out, circuit, variant).exists():
                print(f'skip {circuit}/{variant}: finished', flush=True)
                continue
            argv = ['--benchmark', circuit, '--start', a.start, '--profile', a.profile, '--seeds', str(a.seeds),
                    '--cec-jobs', str(a.cec_jobs), '--m6', variant, '--output-dir', str(out),
                    '--case-name', f'{circuit}_{variant}', '--abc', a.abc]
            if a.budget:
                argv += ['--budget', str(a.budget)]
            if JCOR.cli(argv) != 0:
                failed.append(f'{circuit}/{variant}')
    summarize(out)
    if failed:
        print('failed runs:', ', '.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
