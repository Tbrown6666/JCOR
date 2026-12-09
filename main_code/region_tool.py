"""MFFW and fixed-leaf closure (FLC) regions with the frozen q-bin schedule.

Every function below is copied from the frozen campaign sources; only module
paths and the hard-coded caps were turned into parameters:

* ``Graph``, ``expand``, ``qbin``, ``BINS``  <- experiments/fixed_leaf_forward_census_20261016/census.py
* ``closure`` (diagnostic q cap 300)       <- experiments/window_q_rejection_audit_20261016/audit.py
* ``reference_seeds``                      <- experiments/independent_forward_census_20261016/kernel.py
* ``build``, ``StrategyIndex``, adapter     <- strategy_windows.py (H1800 2026-11-06 payload)

The C300/F90/R campaigns used the same code with caps 11/16 or roots 300 and
without the per-rebuild MFFW observation; ``OBSERVE_MFFW`` selects that.
Strategies: ``mffw`` (bounded MFFW inventory, native + fanout1 variants) and
``mffw_c`` (reference seeds plus fixed-leaf ready-node C expansion = FLC).
"""
from collections import Counter, OrderedDict, defaultdict, deque
import hashlib
import heapq
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

from jcor_kernel import lut_mffw as lm, ml_v3_windows as original

BINS = ('2-8','9-16','17-32','33-49','50-100','101-200','201-300')
MAX_Q, MAX_ROOTS, EDGE_LIMIT = 300, 32, 50000
AUDIT_Q_CAP = 300  # window census set diagnostic.AUDIT_Q_CAP=300 before calling closure
LEAF_CAPS, ROOT_CAPS = (11, 14, 16), (32, 300)
LIMITS = SimpleNamespace(max_q=300, max_leaves=11, max_roots=32, max_variants=2)
# H1800 (2026-11-06) recomputed the MFFW inventory on every rebuild for its
# commit evidence, charged to the search deadline. C300/F90/R did not.
OBSERVE = dict(mffw=True)
CONTEXT = {}


def set_limits(max_leaves, max_roots=32, observe_mffw=True):
    if max_leaves not in LEAF_CAPS:
        raise ValueError(f'leaf cap must be one of {LEAF_CAPS}')
    if max_roots not in ROOT_CAPS:
        raise ValueError(f'root cap must be one of {ROOT_CAPS}')
    LIMITS.max_leaves, LIMITS.max_roots = max_leaves, max_roots
    OBSERVE['mffw'] = bool(observe_mffw)


# ---------------------------------------------------------------------------
# fixed_leaf_forward_census_20261016/census.py (unchanged)

def qbin(q):
    for high, name in zip((8,16,32,49,100,200,300), BINS):
        if q <= high:
            return name
    raise ValueError(q)


class Graph:
    def __init__(self, data):
        self.data = data
        self.names = list(data['inputs']) + [g['name'] for g in data['gates']]
        assert len(set(self.names)) == len(self.names)
        self.ids = {n:i for i,n in enumerate(self.names)}
        self.first_gate = len(data['inputs'])
        self.po = {self.ids[n] for n in data['outputs']}
        n = len(self.names)
        self.fanin = [()] * n
        self.fanout = [[] for _ in range(n)]
        self.charge = [0] * n
        self.level = [0] * n
        self.depth = [0] * n
        self.ancestors = [0] * n
        # Ancestor bitsets include self. They are structural, not truth tables.
        for i in range(self.first_gate):
            self.ancestors[i] = 1 << i
        for g in data['gates']:
            i = self.ids[g['name']]
            fs = tuple(sorted({self.ids[f] for f in g['fanins']}))
            assert all(f < i for f in fs), 'cache must be topologically ordered'
            self.fanin[i] = fs
            self.charge[i] = int(g['truth'] not in ('0','1','01'))
            self.level[i] = 1 + max((self.level[f] for f in fs), default=0)
            self.depth[i] = self.charge[i] + max((self.depth[f] for f in fs), default=0)
            ancestry = 1 << i
            for f in fs:
                self.fanout[f].append(i)
                ancestry |= self.ancestors[f]
            self.ancestors[i] = ancestry
        self.independent_not = {
            self.ids[g['name']] for g in data['gates']
            if g['truth']=='10' and len(g['fanins'])==1
            and self.ids[g['fanins'][0]] < self.first_gate
            and self.ids[g['name']] in self.po
            and not self.fanout[self.ids[g['name']]]}
        self.metrics = dict(lut_count=sum(self.charge),
                            depth=max((self.depth[n] for n in self.po), default=0))

    def named(self, nodes):
        return sorted(self.names[n] for n in nodes)

    def leaves(self, members):
        return {f for n in members for f in self.fanin[n] if f not in members}

    def roots(self, members):
        return {n for n in members if n in self.po
                or any(c not in members for c in self.fanout[n])}

    def forbidden(self, leaves):
        bits = 0
        for n in leaves:
            bits |= self.ancestors[n]
        return bits

    def local_depth(self, members, roots):
        levels = {}
        for n in sorted(members):
            levels[n] = self.charge[n] + max((levels.get(f,0) for f in self.fanin[n]), default=0)
        return max((levels[n] for n in roots), default=0)

    def components(self, members):
        unseen = set(members)
        count = 0
        while unseen:
            count += 1
            todo = [unseen.pop()]
            while todo:
                n = todo.pop()
                for f in (*self.fanin[n], *self.fanout[n]):
                    if f in unseen:
                        unseen.remove(f)
                        todo.append(f)
        return count


def expand(graph, initial, leaves, method, deadline=float('inf'),
           max_q=MAX_Q, max_roots=MAX_ROOTS, edge_limit=EDGE_LIMIT):
    """Deterministic ready-node closure, retaining legal prefixes by actual q bin.

    A root excess is recorded but never stops structural expansion. Ancestors
    of fixed leaves cannot be admitted: that would create a replacement cycle.
    Every final set is a prefix of the recorded sequence. A capped prefix is
    never presented as the complete fixed point.
    """
    assert method in ('B','C')
    members = set(initial)
    available = members | leaves
    forbidden = graph.forbidden(leaves)
    roots = graph.roots(members)
    assert not any((forbidden >> n) & 1 for n in members)
    q = sum(graph.charge[n] for n in members)
    heap, queued, added, history = [], set(), [], []
    selected = {}
    edges = not_ready = 0
    blocked = set()
    status = 'CLOSED'
    root_max = len(roots)
    root_excess_steps = 0
    reclaimed = False
    ever_exceeded = len(roots) > max_roots

    def scan(source):
        nonlocal edges, not_ready, status
        for v in graph.fanout[source]:
            edges += 1
            if edges > edge_limit:
                status = 'EDGE_CAP'
                return False
            if edges % 512 == 0 and time.perf_counter() >= deadline:
                status = 'HOST_DEADLINE'
                return False
            if v in available or v in queued:
                continue
            if (forbidden >> v) & 1:
                blocked.add(v)
                continue
            if not all(f in available for f in graph.fanin[v]):
                not_ready += 1
                continue
            queued.add(v)
            heapq.heappush(heap, (graph.level[v], graph.names[v], v))
        return True

    sources = initial if method=='B' else initial | leaves
    for source in sorted(sources, key=lambda n:(graph.level[n],graph.names[n])):
        if not scan(source):
            break
    while status == 'CLOSED' and heap:
        if time.perf_counter() >= deadline:
            status = 'HOST_DEADLINE'
            break
        _, _, v = heapq.heappop(heap)
        queued.remove(v)
        assert v not in available and all(f in available for f in graph.fanin[v])
        members.add(v)
        available.add(v)
        added.append(v)
        q += graph.charge[v]
        if v in graph.po or any(c not in members for c in graph.fanout[v]):
            roots.add(v)
        for f in graph.fanin[v]:
            if f in roots and f not in graph.po and all(c in members for c in graph.fanout[f]):
                roots.remove(f)
        root_max = max(root_max,len(roots))
        if len(roots) > max_roots:
            root_excess_steps += 1
            ever_exceeded = True
        elif ever_exceeded:
            reclaimed = True
        history.append([q,len(roots)])
        if q > max_q:
            status = 'Q_CAP'
            break
        if 2 <= q and 0 < len(roots) <= max_roots:
            bucket = qbin(q)
            # Maximum q, then fewer roots, then later prefix (zero-cost gates).
            score = (q,-len(roots),len(added))
            if bucket not in selected or score > selected[bucket][0]:
                selected[bucket] = (score,len(added))
        if not scan(v):
            break
    return dict(method=method,status=status,added=added,history=history,
                selected={b:pair[1] for b,pair in selected.items()},
                q_prefix=q,q_exact_closure=q if status=='CLOSED' else None,
                q_lower_bound=q,root_prefix=len(roots),root_max=root_max,
                root_excess_steps=root_excess_steps,root_reclaimed=reclaimed,
                fanout_edges_scanned=edges,not_ready_observations=not_ready,
                boundary_cycle_blocked=sorted(blocked),pending_ready=len(heap))


# ---------------------------------------------------------------------------
# window_q_rejection_audit_20261016/audit.py (unchanged; cap set to 300)

def closure(nodes,fans,po,seeds,*,native):
    """Same closure rules; no boundary filter, diagnostic q cap only."""
    members=set(seeds)
    q=sum(lm.charged(nodes[n]) for n in members)
    if q>AUDIT_Q_CAP:return members,q,False
    todo=deque(sorted(seeds));covered=defaultdict(set)
    while todo:
        n=todo.popleft()
        for f in sorted(set(nodes[n].fanins)):
            if f not in nodes or f in members or f in po:continue
            if native:
                covered[f].add(n)
                include=covered[f]==fans[f]
            else:include=fans[f]<=members
            if include:
                members.add(f);q+=int(lm.charged(nodes[f]));todo.append(f)
                if q>AUDIT_Q_CAP:return members,q,False
    return members,q,True


# ---------------------------------------------------------------------------
# independent_forward_census_20261016/kernel.py: reference_seeds (unchanged
# except that the census module's LIMITS object is created here)

def reference_seeds(data,deadline,*,leaf_cap=11,root_cap=32):
    """Rebuild the exact frozen legacy inventory, without prefilter audit I/O."""
    old_limits=SimpleNamespace(max_q=300,max_leaves=leaf_cap,max_roots=root_cap,max_variants=2)
    windows=original
    net=lm.Network(data['inputs'],data['outputs'],[
        lm.Gate(g['name'],tuple(g['fanins']),g['truth']) for g in data['gates']]).validate()
    nodes,fans=windows.adjacency(net);po=set(net.outputs);positions={g.name:i for i,g in enumerate(net.gates)}
    index=windows.BoundedWindowIndex(net,old_limits)
    production=windows.inventory(net,index)
    seen={};expanded=set();attempts=0
    def add(w):seen.setdefault((w.members,w.roots),w)
    for w,_ in production:add(w)
    for seed,_ in sorted(production,key=lambda p:(p[0].pivot,p[0].old_luts,p[0].roots)):
        if time.perf_counter()>=deadline:return list(seen.values()),dict(status='HOST_DEADLINE',growth_attempts=attempts)
        current=seed
        for _ in range(300):
            signature=(current.members,current.roots)
            if signature in expanded or current.old_luts>=300:break
            expanded.add(signature);choices=[]
            for root in sorted(current.roots):
                attempts+=1
                if root in po or not fans[root]-current.members:continue
                members,q,complete=closure(nodes,fans,po,set(current.members)|fans[root],native=False)
                if not complete or q<=current.old_luts:continue
                roots=tuple(sorted(n for n in members if n in po or fans[n]-members))
                leaves=tuple(sorted({f for n in members for f in nodes[n].fanins if f not in members}))
                if not 0<len(leaves)<=leaf_cap or not 0<len(roots)<=root_cap:continue
                w=lm.Window(current.pivot,frozenset(members),roots,leaves,q)
                if windows.cyclic_fast(nodes,positions,w):continue
                add(w)
                score=(len(leaves),len(roots),-len(set(current.roots)-set(roots)),-q,root)
                choices.append((score,w))
            if not choices:break
            current=min(choices,key=lambda x:x[0])[1]
    return list(seen.values()),dict(status='COMPLETE',growth_attempts=attempts)


# ---------------------------------------------------------------------------
# strategy_windows.py (H1800 payload; caps parameterized)

def data_of(net):
    return dict(inputs=net.inputs, outputs=net.outputs,
                gates=[dict(name=g.name, fanins=list(g.fanins), truth=g.truth) for g in net.gates])


def digest(net):
    return hashlib.sha256(json.dumps(data_of(net), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def window_doc(w):
    return dict(pivot=w.pivot, members=sorted(w.members), roots=list(w.roots),
                leaves=list(w.leaves), old_luts=w.old_luts)


def window_signature(w):
    return hashlib.sha256(json.dumps([sorted(w.members), sorted(w.roots)], separators=(',', ':')).encode()).hexdigest()


def window_read(row):
    return lm.Window(row['pivot'], frozenset(row['members']), tuple(row['roots']),
                     tuple(row['leaves']), row['old_luts'])


def build(net, strategy, deadline):
    """Generate only legal regions; capped scans remain incomplete, not UNSAT."""
    tick = time.perf_counter()
    data = data_of(net)
    graph = Graph(data)
    seen = {}
    stats = Counter()
    statuses = Counter()

    def add(w):
        stats['proposals'] += 1
        signature = w.members, w.roots
        if signature in seen:
            stats['duplicates'] += 1
            return
        members = {graph.ids[n] for n in w.members}
        leaves = {graph.ids[n] for n in w.leaves}
        roots = {graph.ids[n] for n in w.roots}
        q = sum(graph.charge[n] for n in members)
        assert q == w.old_luts and 2 <= q <= 300
        assert 0 < len(leaves) <= LIMITS.max_leaves and 0 < len(roots) <= LIMITS.max_roots
        assert graph.leaves(members) == leaves
        assert graph.roots(members) <= roots <= members
        forbidden = graph.forbidden(leaves)
        assert not any((forbidden >> n) & 1 for n in members), 'member-to-leaf dependency'
        seen[signature] = w

    def add_region(members, pivot):
        roots, leaves = graph.roots(members), graph.leaves(members)
        if 0 < len(leaves) <= LIMITS.max_leaves and 0 < len(roots) <= LIMITS.max_roots:
            add(lm.Window(graph.names[pivot], frozenset(graph.named(members)),
                          tuple(graph.named(roots)), tuple(graph.named(leaves)),
                          sum(graph.charge[n] for n in members)))

    observe = OBSERVE['mffw']
    native = original.inventory(net, original.BoundedWindowIndex(net, LIMITS)) if observe or strategy == 'mffw' else None
    if strategy == 'mffw':
        for w, _ in native:
            add(w)
    elif strategy == 'mffw_c':
        seeds, generation = reference_seeds(data, deadline, leaf_cap=LIMITS.max_leaves, root_cap=LIMITS.max_roots)
        stats['seeds'] = len(seeds)
        for w in seeds:
            add(w)
        statuses['seed_' + generation['status']] += 1
        for w in seeds:
            if time.perf_counter() >= deadline:
                statuses['HOST_DEADLINE'] += 1
                break
            members = {graph.ids[n] for n in w.members}
            leaves = {graph.ids[n] for n in w.leaves}
            result = expand(graph, members, leaves, 'C', deadline, max_roots=LIMITS.max_roots)
            statuses[result['status']] += 1
            for step in result['selected'].values():
                add_region(members | set(result['added'][:step]), graph.ids[w.pivot])
    else:
        raise ValueError(strategy)
    windows = list(seen.values())
    observation = {}
    if observe:
        mffw_signatures = sorted({window_signature(w) for w, _ in native})
        observation = dict(mffw_signatures=mffw_signatures, mffw_inventory_unique=len(mffw_signatures),
                           mffw_max_q=max((w.old_luts for w, _ in native), default=0), mffw_census_complete=True)
    return windows, dict(strategy=strategy, unique=len(windows), counters=dict(stats),
        **observation,
        statuses=dict(statuses), seconds=time.perf_counter()-tick,
        actual_q_histogram=dict(Counter(qbin(w.old_luts) for w in windows)),
        leaf_histogram=dict(Counter(len(w.leaves) for w in windows)),
        root_histogram=dict(Counter(len(w.roots) for w in windows)),
        max_q=max((w.old_luts for w in windows), default=0),
        max_leaves=LIMITS.max_leaves, max_roots=LIMITS.max_roots,
        completeness='TRUNCATED' if time.perf_counter() >= deadline else 'COMPLETE')


def configure(strategy, seed, deadline, initial_file):
    CONTEXT.update(strategy=strategy, seed=seed, deadline=deadline, initial_file=initial_file)


class StrategyIndex:
    def __init__(self, net, config):
        self.net, self.config, self.epoch = net, config, 0
        self.stats = dict(full_builds=0, epochs=[])
        shared = json.loads(Path(CONTEXT['initial_file']).read_text())
        if digest(net) != shared['net_digest']:
            raise ValueError('shared initial inventory does not match current host')
        self.windows = [window_read(w) for w in shared['windows']]
        self.stats['shared_initial'] = shared['statistics']
        self.census = shared['statistics']
        self.mffw_signatures = set(self.census.get('mffw_signatures', []))
        self._order()

    def _order(self):
        buckets = {b: [] for b in BINS}
        for w in self.windows:
            buckets[qbin(w.old_luts)].append((w, CONTEXT['strategy']))
        rng = random.Random(CONTEXT['seed'] + self.epoch * 1000003)
        for b in BINS:
            buckets[b].sort(key=lambda x: (x[0].pivot, sorted(x[0].members), x[0].roots))
            rng.shuffle(buckets[b])
            buckets[b] = deque(buckets[b])
        self.items = []
        while any(buckets.values()):
            for b in BINS:
                if buckets[b]:
                    self.items.append(buckets[b].popleft())

    def update(self, net):
        self.net, self.epoch = net, self.epoch + 1
        now = time.perf_counter()
        left = max(0., CONTEXT['deadline'] - now)
        self.windows, stats = build(net, CONTEXT['strategy'], now + min(18., left * .2)) if left > 0 else ([], dict(completeness='BUDGET'))
        self.census = stats
        self.mffw_signatures = set(stats.get('mffw_signatures', []))
        self.stats['full_builds'] += 1
        self.stats['epochs'].append(stats)
        self._order()


def install_controller_adapter():
    from jcor_kernel import ml_v3
    # Patch the experimental controller's imports only. The frozen extractor
    # still calls the original production index, preventing recursive adapters.
    ml_v3.BoundedWindowIndex = StrategyIndex
    ml_v3.inventory = lambda net, index: list(index.items)
