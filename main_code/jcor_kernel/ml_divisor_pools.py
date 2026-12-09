"""Opt-in whole-DAG search scopes with small rotating physical divisor pools.

Global truth tables and every output constraint are retained. This module
does not extract a window or import any target implementation. A selected
pool is an incomplete proposal domain, never an irreducibility certificate.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import signature
import random

_scope=ContextVar('ml_whole_divisor_scope',default=None)
_pool=ContextVar('ml_selected_divisors',default=None)
MAX_PIS=12

def enabled():return _scope.get() is not None

def event(name,amount=1):
    s=_scope.get()
    if s is not None:s['stats'][name]=s['stats'].get(name,0)+amount

def search_scope(function):
    parameters=list(signature(function).parameters)
    flag_index=parameters.index('whole_rebuild')
    seed_index=parameters.index('seed')
    @wraps(function)
    def call(*args,**kwargs):
        flag=kwargs.get('whole_rebuild',args[flag_index] if len(args)>flag_index else False)
        if not flag:return function(*args,**kwargs)
        state=args[0] if args else kwargs['state']
        if state.n_pis>MAX_PIS:raise ValueError('whole rebuild currently supports at most 12 global PIs')
        seed=kwargs.get('seed',args[seed_index] if len(args)>seed_index else 0)
        token=_scope.set(dict(rng=random.Random(seed),stats={},visits=0))
        try:
            result=function(*args,**kwargs)
            result[0].meta['optimize']['whole_rebuild_funnel']=dict(_scope.get()['stats'])
            return result
        finally:_scope.reset(token)
    return call

@contextmanager
def scope(seed=0):
    """Explicit diagnostic scope; never supplies functions, supports or wiring."""
    token=_scope.set(dict(rng=random.Random(seed),stats={},visits=0))
    try:yield _scope.get()['stats']
    finally:_scope.reset(token)

@contextmanager
def pool_scope(base,pool):
    token=_pool.set((base.n_pis,len(base.nodes),tuple(pool)))
    try:yield
    finally:_pool.reset(token)

def selected_pool(state):
    from . import multilevel_sa as ml
    active=_pool.get()
    if active is None:return ml._pool_refs(state)
    n,old_nodes,refs=active
    if state.n_pis!=n or len(state.nodes)<old_nodes:
        raise ValueError('selected divisor scope used after incompatible reindexing')
    fresh=[('node',j) for j in range(old_nodes,len(state.nodes))]
    # New physical Hs remain available, but are not mandatory root fanins.
    return [*refs[:max(0,12-len(fresh))],*fresh]

def candidate_pools(state,outputs,limit=11,count=3):
    """Rank/rotate several bounded subsets of existing signals only.

    Ranking guides proposals; no omitted signal is declared useless. Keep
    raw-PI, compressed-node and diversified alternatives, including signals
    with zero immediate single-pin improvement.
    """
    from . import multilevel_sa as ml
    ml._check_deadline();all_refs=ml._pool_refs(state)
    if not enabled() or len(all_refs)<=limit:return [tuple(all_refs)]
    event('pool_requests');event('physical_refs_seen',len(all_refs))
    values,_=ml.evaluate(state);targets=[state.targets[o] for o in outputs]
    care=ml._effective_care(state);rows=care.bit_count();s=_scope.get();s['visits']+=1
    ranked=[]
    for ref in all_refs:
        ml._check_deadline();v=ml._ref_value(state,values,ref)&care
        residual=sum(min((v&t).bit_count(),(v&~t).bit_count())+
                     min((care&~v&t).bit_count(),(care&~v&~t).bit_count()) for t in targets)
        ranked.append((residual,-min(v.bit_count(),rows-v.bit_count()),ref))
    ranked.sort();ordered=[r for _,_,r in ranked]
    pis=[r for r in ordered if r[0]=='pi'];nodes=[r for r in ordered if r[0]=='node']
    options=[tuple(ordered[:limit])]
    # Include a pure-PI route when it fits, without requiring every route to
    # carry every global PI. Composite physical signals can encode many PIs.
    if len(pis)<=limit:options.append(tuple(pis))
    if nodes:
        options.append(tuple([*nodes[:min(3,limit)],*pis][:limit]))
    # PI-only reduced states also need rotating alternatives; otherwise
    # every proposal permanently omits the same global inputs.
    candidates=ordered[:max(limit,min(32,len(ordered)))];s['rng'].shuffle(candidates)
    options.append(tuple(candidates[:limit]))
    unique=list(dict.fromkeys(options))
    # Rotate alternative lanes; always preserve the best-ranked lane.
    rest=unique[1:];offset=(s['visits']-1)%max(1,len(rest))
    unique=[unique[0],*rest[offset:],*rest[:offset]]
    answer=unique[:count];event('pools_generated',len(answer))
    return answer

def reconstruct(base,outputs,metric,rng,max_new,width,h_mode,profile,backend):
    from . import multilevel_sa as ml,ml_root_completion as rc
    pools=candidate_pools(base,outputs)
    end=ml._search_deadline.get();best=None
    for index,pool in enumerate(pools):
        ml._check_deadline();event('pools_entered')
        rc.start_release(index,len(pools))
        until=None if end is None else ml.perf_counter()+max(0,end-ml.perf_counter())/(len(pools)-index)
        try:
            with pool_scope(base,pool),ml._deadline_scope(until):
                out=backend(base,outputs,metric,rng,max_new,width,h_mode,profile)
                if out is not None:
                    if best is None or ml._m5_metrics(out)<ml._m5_metrics(best):best=out
                    if ml.cost(out)<metric[0]:event('pool_area_returns');return out
        except ml._SearchTimeout:event('pool_deadline_unknown')
    return best
