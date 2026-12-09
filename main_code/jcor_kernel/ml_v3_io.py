"""V3 evidence I/O and independent boundary simulation; no experiment imports."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import re
import shlex
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def codes(net):
    """Independent MSB-first evaluator, over every boundary row."""
    rows = 1 << len(net.inputs)
    mask = (1 << rows) - 1
    values = {}
    for i, name in enumerate(net.inputs):
        step = 1 << (len(net.inputs) - 1 - i)
        pattern = (1 << step) - 1
        values[name] = sum(pattern << start for start in range(step, rows, 2 * step))
    for g in net.gates:
        value = 0
        for a, bit in enumerate(g.truth):
            if bit != '1':
                continue
            term = mask
            for i, f in enumerate(g.fanins):
                term &= values[f] if (a >> (len(g.fanins)-1-i)) & 1 else mask ^ values[f]
            value |= term
        values[g.name] = value
    return [sum(((values[o] >> row) & 1) << (len(net.outputs)-1-i)
                for i, o in enumerate(net.outputs)) for row in range(rows)]


def check_relation(net, allowed):
    if isinstance(allowed,dict):
        if allowed.get('kind')!='scalar-L1-output-vectors-v1' or net.inputs!=allowed['inputs'] or net.outputs!=allowed['outputs']:
            raise ValueError('compact scalar L1 boundary mismatch')
        from . import lut_mffw as lm
        rows=1<<len(net.inputs)
        care=int(allowed['care_hex'],16)
        targets=[int(v,16) for v in allowed['target_hex']]
        if len(targets)!=len(net.outputs) or not 0<=care<(1<<rows) or any(not 0<=v<(1<<rows) for v in targets):
            raise ValueError('invalid compact scalar L1 relation')
        actual=lm.evaluate(net)
        if any((actual[o]^target)&care for o,target in zip(net.outputs,targets)):
            raise ValueError('complete boundary relation check failed')
        return dict(status='PASS',rows=rows,outputs=len(net.outputs),
                    simulator='complete bit-vector scalar L1 equality',representation=allowed['kind'])
    actual = codes(net)
    if len(actual) != len(allowed) or any(not (m >> y & 1) for m, y in zip(allowed, actual)):
        raise ValueError('complete boundary relation check failed')
    return dict(status='PASS', rows=len(actual), outputs=len(net.outputs),
                simulator='independent complete MSB-first boundary evaluator')


def ports(path):
    result = {'.inputs': [], '.outputs': []}
    pending = ''
    for raw in Path(path).read_text().splitlines():
        line = raw.split('#', 1)[0].strip()
        pending += ' ' + line
        if pending.endswith('\\'):
            pending = pending[:-1]
            continue
        parts, pending = pending.split(), ''
        if parts and parts[0] in result:
            result[parts[0]].extend(parts[1:])
    return result['.inputs'], result['.outputs']


def cec(before, after, log, seconds, *, match='names', abc='yosys-abc'):
    tick = time.monotonic()
    a, b = ports(before), ports(after)
    base = dict(from_sha256=sha(before), to_sha256=sha(after), match=match)
    if match not in {'names', 'order'}:
        raise ValueError('CEC match must be names or explicitly selected order')
    if any(len(x) != len(y) for x, y in zip(a, b)) or (
            match == 'names' and any(set(x) != set(y) for x, y in zip(a, b))):
        Path(log).write_text('Port correspondence mismatch\n')
        return dict(base, status='FAIL', reason='port correspondence mismatch', seconds=0)
    mapping = [[(x, x) for x in p] for p in a] if match == 'names' else [list(zip(x, y)) for x, y in zip(a, b)]
    if seconds <= 0:
        Path(log).write_text('Verification budget exhausted\n')
        return dict(base, status='UNKNOWN', seconds=0, correspondence=mapping)
    def quote(p):
        s = str(Path(p).resolve())
        if any(c in s for c in ('"', '\n', '\r', ';')):
            raise ValueError('unsupported ABC path characters')
        return '"' + s + '"'
    remaining = seconds-(time.monotonic()-tick)
    if remaining <= 0:
        Path(log).write_text('Verification preparation exhausted shared budget\n')
        return dict(base, status='UNKNOWN', seconds=time.monotonic()-tick, correspondence=mapping)
    command = f'cec {"-n " if match == "order" else ""}-T {max(1, math.ceil(remaining))} -C 10000 {quote(before)} {quote(after)}'
    try:
        proc = subprocess.run([abc, '-c', command], capture_output=True, text=True, timeout=remaining)
        text = proc.stdout + proc.stderr
        status = cec_verdict(text, proc.returncode)
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        def txt(x): return x.decode(errors='replace') if isinstance(x, bytes) else (x or '')
        text, status, code = txt(exc.stdout) + txt(exc.stderr), 'UNKNOWN', None
    Path(log).write_text(text)
    return dict(base, status=status, seconds=time.monotonic()-tick, time_limit_s=seconds,
                correspondence=mapping, command=command, returncode=code,
                log_sha256=sha(log), log=str(Path(log).resolve()))


def cec_verdict(text, returncode):
    verdicts = re.findall(r'^Networks are (equivalent[^\n]*|NOT EQUIVALENT[^\n]*|undecided[^\n]*)', text, re.I | re.M)
    if not verdicts:
        return 'UNKNOWN'
    last = verdicts[-1].lower()
    if last.startswith('not equivalent'):
        return 'FAIL'
    return ('PASS' if returncode == 0 and last.startswith('equivalent')
            and 'Error:' not in text and 'Assertion' not in text else 'UNKNOWN')


def checked_cec_edge(e):
    """Recheck evidence binding and the exact correspondence selected by CEC."""
    if e.get('status') != 'PASS' or e.get('returncode') != 0:
        return None
    try:
        log = Path(e['log'])
        if not log.is_file() or sha(log) != e['log_sha256']:
            return None
        if e.get('backend') != 'ssh' and cec_verdict(log.read_text(), 0) != 'PASS':
            return None
        paths = [Path(e[k+'_file']).resolve() for k in ('from', 'to')]
        hashes = [e[k+'_sha256'] for k in ('from', 'to')]
        if any(not p.is_file() or sha(p) != h for p, h in zip(paths, hashes)):
            return None
        ps = [ports(p) for p in paths]
        if e['match'] == 'names':
            if any(set(a) != set(b) for a,b in zip(*ps)):
                return None
            expected = [{n:n for n in p} for p in ps[0]]
        elif e['match'] == 'order':
            if any(len(a) != len(b) for a,b in zip(*ps)):
                return None
            expected = [dict(zip(a,b)) for a,b in zip(*ps)]
        else:
            return None
        maps = [dict(pairs) for pairs in e['correspondence']]
        if maps != expected or any(len(pairs) != len(m) for pairs,m in zip(e['correspondence'],maps)):
            return None
        if e.get('backend') == 'ssh':
            from .ml_v3_remote_cec import validate_remote_evidence
            summary = read(log)
            if any(summary.get(k) != e.get(k) for k in ('status','backend','job_id','from_sha256',
                    'to_sha256','match','artifacts','remote_result_sha256')):
                return None
            return (hashes, ps, maps) if validate_remote_evidence(e,*paths) else None
        tokens = shlex.split(e['command'])
        options = ['cec'] + (['-n'] if e['match'] == 'order' else [])
        if tokens[:len(options)] != options or len(tokens) != len(options)+6:
            return None
        tail = tokens[len(options):]
        if tail[0] != '-T' or int(tail[1]) < 1 or tail[2:4] != ['-C', '10000'] or tail[4:] != list(map(str, paths)):
            return None
        # The bound command must also be present in the hashed native ABC log.
        if e['command'] not in log.read_text():
            return None
        return hashes, ps, maps
    except (OSError, KeyError, TypeError, ValueError):
        return None


def canonical_chain(golden_hash, baseline_hash, final_hash, edges, expected=None):
    """Compose complete port bijections, as well as endpoint/file/log hashes."""
    if golden_hash is None:
        return 'UNKNOWN'
    if golden_hash == final_hash and (expected is None or all(a == b for pairs in expected for a,b in pairs)):
        return 'DIRECT_PASS'
    graph, node_ports = {}, {}
    for e in edges:
        checked = checked_cec_edge(e)
        if checked is None:
            continue
        hashes, ps, maps = checked
        a, b = hashes
        node_ports[a], node_ports[b] = ps
        graph.setdefault(a, []).append((b, maps))
        graph.setdefault(b, []).append((a, [{v:k for k,v in m.items()} for m in maps]))
    if golden_hash not in node_ports or final_hash not in node_ports:
        return 'UNKNOWN'
    expected = ([{n:n for n in p} for p in node_ports[golden_hash]] if expected is None
                else [dict(p) for p in expected])
    identity = [{n:n for n in p} for p in node_ports[golden_hash]]
    todo, seen = [(golden_hash, identity, 0)], set()
    while todo and len(seen) < 10000:
        node, mapping, steps = todo.pop(0)
        stamp = (node, tuple(tuple(sorted(m.items())) for m in mapping))
        if stamp in seen:
            continue
        seen.add(stamp)
        if node == final_hash and mapping == expected:
            return 'DIRECT_PASS' if steps <= 1 else 'CHAIN_PASS'
        for target, edge in graph.get(node, []):
            try:
                composed = [{k:e[v] for k,v in m.items()} for m,e in zip(mapping, edge)]
            except KeyError:
                continue
            todo.append((target, composed, steps+1))
    return 'UNKNOWN'
