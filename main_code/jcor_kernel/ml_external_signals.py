"""Read-only existing host signals evaluated on the original leaf row space.

The first provider is PO-only and conservative: its cone must avoid W, and
structural evaluation must close at the original leaves. Failure to close is
NOT a proof that the PO is functionally undetermined by those leaves.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import time
from collections import Counter
from . import lut_mffw as lm


@dataclass(frozen=True)
class ExternalSignal:
    host_id: str
    value: int
    arrival_depth: int
    support: tuple[int,...]
    cone: tuple[str,...] = ()

    def document(self):
        return dict(host_id=self.host_id,value_hex=hex(self.value),arrival_depth=self.arrival_depth,
                    support=list(self.support),cone=list(self.cone),read_only=True,new_lut_cost=0)


def external_nodes(state):
    return {j:n.external for j,n in enumerate(state.nodes) if n.external is not None}


def attach(state,signals):
    from . import multilevel_sa as ml
    if not signals:return state
    if external_nodes(state):raise ValueError('external pool already attached')
    count=len(signals)
    def ref(r):return ('node',r[1]+count) if r[0]=='node' else r
    meta=dict(state.meta);meta['external_signals']=tuple(signals);meta['external_usage']={}
    result=ml.MLState(state.n_pis,
        [ml.MLNode((),0,e) for e in signals]+[
            ml.MLNode(tuple(ref(r) for r in n.fanins),n.truth) for n in state.nodes],
        [tuple(ref(r) for r in obs) for obs in state.outputs],list(state.targets),
        input_names=state.input_names,output_names=state.output_names,k=state.k,meta=meta,care_mask=state.care_mask)
    ml.check_invariants(result)
    return result


def used(state):
    found={};seen=set();todo=[r[1] for obs in state.outputs for r in obs if r[0]=='node']
    while todo:
        j=todo.pop()
        if j in seen:continue
        seen.add(j);node=state.nodes[j]
        if node.external is not None:found[node.external.host_id]=node.external
        else:todo.extend(r[1] for r in node.fanins if r[0]=='node')
    return tuple(e for e in state.meta.get('external_signals',()) if e.host_id in found)


class POIndex:
    def __init__(self,host):
        self.host=host;self.nodes={g.name:g for g in host.gates};self.pos={g.name:i for i,g in enumerate(host.gates)}
        self.outputs=tuple(sorted(set(host.outputs)));self.arrivals=dict.fromkeys(host.inputs,0)
        self.pi_support={n:1<<i for i,n in enumerate(host.inputs)}
        self.po_reach={n:0 for n in [*host.inputs,*self.nodes]}
        for i,n in enumerate(self.outputs):self.po_reach[n]|=1<<i
        for g in host.gates:
            support=0
            for f in g.fanins:support|=self.pi_support[f]
            self.pi_support[g.name]=support
            self.arrivals[g.name]=max((self.arrivals[f] for f in g.fanins),default=0)+int(lm.charged(g))
        for g in reversed(host.gates):
            for f in g.fanins:self.po_reach[f]|=self.po_reach[g.name]

    def pool(self,w,*,limit=4,seconds=.25,requested=None):
        from . import multilevel_sa as ml
        tick=time.perf_counter();deadline=tick+max(0,seconds)
        rows=1<<len(w.leaves);full=(1<<rows)-1
        pis=ml.pi_values(len(w.leaves));values=dict(zip(w.leaves,pis))
        blocked=0;support=0
        for n in w.members:blocked|=self.po_reach[n]
        for n in w.leaves:support|=self.pi_support[n]
        stats=Counter();eligible=[];failed=set()
        def value(n):
            todo=[(n,False)]
            while todo:
                if time.perf_counter()>=deadline:raise TimeoutError
                name,ready=todo.pop()
                if name in values:continue
                if name in failed or name not in self.nodes:failed.add(n);raise KeyError(name)
                if name in w.members:raise ValueError('external cone touches editable members')
                g=self.nodes[name]
                if not ready:
                    todo.append((name,True));todo.extend((f,False) for f in reversed(g.fanins) if f not in values)
                    continue
                result=0
                for code,bit in enumerate(g.truth):
                    if bit!='1':continue
                    group=full
                    for i,f in enumerate(g.fanins):group&=values[f] if (code>>(len(g.fanins)-1-i))&1 else full^values[f]
                    result|=group
                values[name]=result
            return values[n]
        for i,n in enumerate(self.outputs):
            if requested is not None and n not in requested:continue
            stats['po_considered']+=1
            if n in w.members:stats['inside_window']+=1;continue
            if blocked>>i&1:stats['depends_on_window']+=1;continue
            if n in w.leaves:stats['already_leaf']+=1;continue
            if self.pi_support[n]&~support:stats['structural_support_outside_leaf_union']+=1;continue
            try:bits=value(n)
            except KeyError:stats['not_structurally_closed_by_leaves']+=1;continue
            except TimeoutError:stats['budget_unknown']+=len(self.outputs)-i;break
            if bits in {0,full,*pis}:stats['already_free_constant_or_leaf']+=1;continue
            eligible.append(ExternalSignal(n,bits,self.arrivals[n],tuple(sorted(ml._essential_support(len(w.leaves),bits)))))
        unique={}
        for e in sorted(eligible,key=lambda e:(len(e.support),e.arrival_depth,e.host_id)):
            unique.setdefault(e.value,e)
        evidence=tuple(sorted(set(values)-set(w.leaves),key=self.pos.get))
        chosen=tuple(replace(e,cone=evidence) for e in list(unique.values())[:limit])
        stats.update(eligible_po_signals=len(eligible),distinct_eligible_functions=len(unique),selected=len(chosen))
        return chosen,dict(stats,seconds=time.perf_counter()-tick,
            closure_semantics='exact structural H(L); unresolved structural cones skipped, never called UNSAT',
            fingerprint=hashlib.sha256(json.dumps([list(w.leaves),[e.document() for e in chosen]],sort_keys=True).encode()).hexdigest())


def evaluate_candidate(net,leaves,signals):
    """Evaluate physical extra inputs as H(L), never as independent row bits."""
    from . import multilevel_sa as ml
    extra={e.host_id:e.value for e in signals};expected=[*leaves,*[e.host_id for e in signals if e.host_id in net.inputs]]
    if net.inputs!=expected or set(net.inputs)-set(leaves)-extra.keys():raise ValueError('external input interface mismatch')
    values=dict(zip(leaves,ml.pi_values(len(leaves))));values.update(extra);full=(1<<(1<<len(leaves)))-1
    for g in net.gates:
        bits=0
        for code,bit in enumerate(g.truth):
            if bit!='1':continue
            group=full
            for i,f in enumerate(g.fanins):group&=values[f] if (code>>(len(g.fanins)-1-i))&1 else full^values[f]
            bits|=group
        values[g.name]=bits
    return values


def check_candidate(net,problem):
    actual=evaluate_candidate(net,problem.leaves,problem.external_signals)
    wanted=lm.evaluate(problem.local())
    if net.outputs!=list(problem.roots):raise ValueError('external candidate changed outputs')
    if any((actual[o]^wanted[o])&problem.care for o in problem.roots):raise ValueError('external complete local relation failed')
    return dict(status='PASS',rows=1<<len(problem.leaves),outputs=len(problem.roots),
                independent_variables=len(problem.leaves),physical_extra_inputs=len(net.inputs)-len(problem.leaves),
                simulator='full original leaf rows with exact read-only H(L)')


def splice(host,w,candidate,care,signals):
    from .ml_v3_splice import ordered_fast
    candidate=lm.normalize(candidate)
    got=evaluate_candidate(candidate,w.leaves,signals);want=lm.evaluate(lm.local_network(host,w))
    if candidate.outputs!=list(w.roots) or any((got[o]^want[o])&care for o in w.roots):raise ValueError('external splice relation mismatch')
    # Recheck topology and function against the CURRENT host, not stale evidence.
    index=POIndex(host)
    used_names=set(candidate.inputs)-set(w.leaves)
    fresh,_=index.pool(w,limit=len(host.outputs),seconds=2.,requested=used_names)
    by={e.host_id:e for e in fresh}
    if any(n not in by or by[n].value!=next(e.value for e in signals if e.host_id==n) for n in used_names):
        raise ValueError('stale or unsafe external signal')
    occupied=set(host.inputs)|set(host.outputs)|set(index.nodes);rename={n:n for n in candidate.inputs}
    for i,g in enumerate(candidate.gates):
        name=f'__po_reuse_{i}'
        while name in occupied:name+='_' 
        occupied.add(name);rename[g.name]=name
    added=[lm.Gate(rename[g.name],tuple(rename[f] for f in g.fanins),g.truth) for g in candidate.gates]
    added.extend(lm.Gate(o,(rename[o],),'01') for o in w.roots)
    gates=[g for g in host.gates if g.name not in w.members]+added
    raw=lm.Network(host.inputs[:],host.outputs[:],ordered_fast(host.inputs,gates)).validate()
    if raw.cost!=host.cost-w.old_luts+candidate.cost:raise ValueError('external raw LUT accounting mismatch')
    return lm.normalize(raw)
