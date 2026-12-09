"""Per-commit structural evidence; no search or acceptance policy changes.

Copied from the H1800 (2026-11-06) payload (``commit_trace.py``); the root cap now follows the run
configuration instead of the literal 32 (identical for every H1800 run).
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def window_signature(window):
    return hashlib.sha256(json.dumps([sorted(window.members), sorted(window.roots)],
                                    separators=(',', ':')).encode()).hexdigest()


def excluded_pi_not(net, benchmark):
    if benchmark != 'mem_ctrl':
        return 0
    used = {f for g in net.gates for f in g.fanins}
    return sum(g.truth == '10' and len(g.fanins) == 1 and g.fanins[0] in net.inputs
               and g.name in net.outputs and g.name not in used for g in net.gates)


def live_inputs(net):
    nodes = {g.name: g for g in net.gates}
    seen, todo = set(), list(net.outputs)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in nodes:
            todo.extend(nodes[name].fanins)
    return set(net.inputs) & seen


def describe_commit(controller, problem, candidate, window, trial, attempt):
    benchmark = getattr(controller, 'benchmark', None)
    census = controller.index.census
    signature = window_signature(window)
    po_reads = sorted(live_inputs(candidate) - set(problem.leaves))
    allowed = {signal.host_id for signal in problem.external_signals}
    assert set(po_reads) <= allowed
    assert not po_reads or controller.config.external_po_reuse
    assert 2 <= window.old_luts <= 300
    assert len(window.leaves) <= controller.config.max_leaves
    assert 0 < len(window.roots) <= controller.config.max_roots
    old_metrics, new_metrics = controller.net.metrics(), trial.metrics()
    old_not, new_not = excluded_pi_not(controller.net, benchmark), excluded_pi_not(trial, benchmark)
    original = problem.local()
    original.write(attempt / 'local_before.blif')
    row = dict(trace_schema=1, epoch_before=controller.epoch,
        window=dict(q=window.old_luts, member_count=len(window.members),
                    leaf_count=len(window.leaves), root_count=len(window.roots),
                    pivot=window.pivot, members=sorted(window.members), leaves=list(window.leaves),
                    roots=list(window.roots), signature_sha256=signature, q_gt_28=window.old_luts > 28),
        po_enabled=controller.config.external_po_reuse,
        po_pool_count=len(problem.external_signals),
        po_pool_ids=sorted(allowed), po_read=bool(po_reads), po_read_ids=po_reads,
        mffw_same_host=dict(generated=signature in controller.index.mffw_signatures,
                           inventory_unique=census['mffw_inventory_unique'], max_q=census['mffw_max_q'],
                           census_complete=census['mffw_census_complete'],
                           host_sha256=controller.host_hash,
                           leaf_cap=controller.config.max_leaves, root_cap=controller.config.max_roots, q_cap=300,
                           definition='Frozen original.inventory, including native/fanout1 variants'),
        local_before_file=str(attempt / 'local_before.blif'), local_before_sha256=sha(attempt / 'local_before.blif'),
        local_after_file=str(attempt / 'local_candidate.blif'),
        local_after_sha256=sha(attempt / 'local_candidate.blif'),
        local_luts_before=original.cost, local_luts_after=candidate.cost,
        local_lut_gain=original.cost-candidate.cost,
        host_luts_before=old_metrics['lut_count'], host_luts_after=new_metrics['lut_count'],
        host_depth_before=old_metrics['depth'], host_depth_after=new_metrics['depth'],
        excluded_pi_not_before=old_not, excluded_pi_not_after=new_not,
        raw_lut_gain=old_metrics['lut_count']-new_metrics['lut_count'],
        displayed_lut_gain=(old_metrics['lut_count']-old_not)-(new_metrics['lut_count']-new_not),
        hypothesis_bin=('q_gt_28' if window.old_luts > 28 else 'q_le_28'),
        final_host_cec_scope='Intermediate transition has local truth/splice checks; endpoint proof is separate')
    (attempt / 'commit_window.json').write_text(json.dumps(row, indent=2) + '\n')
    return row


def validate_chain(events, baseline_sha, endpoint_sha, initial_luts, endpoint_luts):
    """Hash-linked prefix ending at the exact selected immutable endpoint."""
    parent, previous_luts, chain = baseline_sha, initial_luts, []
    if endpoint_sha == baseline_sha:
        return []
    for event in events:
        assert event['accepted'] and event['parent_host_hash'] == parent, 'broken parent hash'
        assert event['host_luts_before'] == previous_luts, 'broken LUT chain'
        assert event['raw_lut_gain'] == event['host_luts_before']-event['host_luts_after'] > 0
        parent, previous_luts = event['whole_sha256'], event['host_luts_after']
        chain.append(event)
        if parent == endpoint_sha:
            assert previous_luts == endpoint_luts
            assert sum(x['raw_lut_gain'] for x in chain) == initial_luts-endpoint_luts
            return chain
    raise ValueError('selected endpoint not found in its commit chain')


def summarize(events):
    return dict(commits=len(events), raw_lut_gain=sum(x['raw_lut_gain'] for x in events),
        displayed_lut_gain=sum(x['displayed_lut_gain'] for x in events),
        q_histogram=dict(Counter(str(x['window']['q']) for x in events)),
        q_gt_28_commits=sum(x['window']['q_gt_28'] for x in events),
        q_gt_28_raw_gain=sum(x['raw_lut_gain'] for x in events if x['window']['q_gt_28']),
        not_generated_by_same_host_mffw_commits=sum(not x['mffw_same_host']['generated'] for x in events),
        not_generated_by_same_host_mffw_raw_gain=sum(x['raw_lut_gain'] for x in events if not x['mffw_same_host']['generated']),
        po_read_commits=sum(x['po_read'] for x in events),
        po_read_raw_gain=sum(x['raw_lut_gain'] for x in events if x['po_read']))


def collect_commit_evidence(output, result):
    output = Path(output)
    all_events, per_seed = [], {}
    for file in sorted(output.glob('branches/seed_*/work_chain.jsonl')):
        seed = int(file.parent.name.split('_')[-1])
        events = []
        for line in file.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # A final partial line from a hard cutoff is not an event.
            if row['published_time_s'] > result['optimization_budget_s']:
                continue
            assert row['trace_schema'] == 1
            assert sha(row['checkpoint_file']) == row['whole_sha256']
            assert sha(row['local_before_file']) == row['local_before_sha256']
            assert sha(row['local_after_file']) == row['local_after_sha256']
            row['seed'] = seed
            events.append(row)
        per_seed[seed] = events
        all_events.extend(events)
    endpoint = result['samples'][-1]
    winning = validate_chain(per_seed.get(endpoint['seed'], []), result['initial_sha256'],
                             endpoint['sha256'], result['initial_metrics']['lut_count'], endpoint['luts'])
    for filename, events in [('all_commits.jsonl', all_events), ('selected_endpoint_chain.jsonl', winning)]:
        with (output / filename).open('w') as stream:
            for row in events:
                stream.write(json.dumps(row) + '\n')
    with (output / 'commit_windows.csv').open('w', newline='') as stream:
        fields = ['seed', 'attempt', 'published_time_s', 'q', 'leaf_count', 'root_count', 'q_gt_28',
                  'po_enabled', 'po_read', 'po_read_ids', 'mffw_generated', 'mffw_max_q',
                  'raw_lut_gain', 'displayed_lut_gain', 'selected_chain', 'parent_host_hash', 'whole_sha256']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        selected = {x['whole_sha256'] for x in winning}
        for event in all_events:
            row = {k: event[k] for k in fields if k in event}
            row.update({k: event['window'][k] for k in ('q', 'leaf_count', 'root_count', 'q_gt_28')})
            row.update(mffw_generated=event['mffw_same_host']['generated'],
                       mffw_max_q=event['mffw_same_host']['max_q'],
                       selected_chain=event['seed'] == endpoint['seed'] and event['whole_sha256'] in selected,
                       po_read_ids=json.dumps(event['po_read_ids']))
            writer.writerow(row)
    evidence = dict(schema=1, selected_seed=endpoint['seed'], selected_endpoint_sha256=endpoint['sha256'],
        selected_chain_sha256=sha(output / 'selected_endpoint_chain.jsonl'),
        all_commits_sha256=sha(output / 'all_commits.jsonl'),
        commit_windows_csv_sha256=sha(output / 'commit_windows.csv'),
        chain_hash_and_gain_check='PASS', selected_chain=summarize(winning), all_seeds=summarize(all_events),
        files={name: str(output / name) for name in ('all_commits.jsonl', 'selected_endpoint_chain.jsonl', 'commit_windows.csv')},
        attribution='Descriptive gain attribution along the selected endpoint path; not a causal ablation or a proof that every intermediate host passed CEC.')
    (output / 'commit_evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    return evidence
