"""Search-local, oracle-free coverage of seed and one-pin neighborhoods."""
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import combinations
import hashlib

_visits = ContextVar('m6_support_visits', default=None)
_m2 = ContextVar('m2_support_coverage', default=None)


@contextmanager
def m2_scope(enabled=True):
    if not enabled or _m2.get() is not None:
        yield _m2.get()
        return
    scope=dict(domains={},stats=dict(calls=0,attempted_pairs=0,unique_pairs=0,
                                    repeated_pairs=0,domain_evictions=0))
    token=_m2.set(scope)
    try:
        yield scope
    finally:
        _m2.reset(token)


def m2_search_scope(function):
    from functools import wraps
    @wraps(function)
    def call(*args,**kwargs):
        if not kwargs.get('m2_cover',False):
            return function(*args,**kwargs)
        with m2_scope() as scope:
            result=function(*args,**kwargs)
            result[0].meta['optimize']['m2_coverage']=dict(scope['stats'])
            return result
    return call


def m2_enabled():return _m2.get() is not None


def m2_start(problem):
    scope=_m2.get();key=hashlib.sha256(repr(problem).encode()).hexdigest()
    domains=scope['domains']
    if key not in domains:
        if len(domains)>=1024:
            domains.pop(next(iter(domains)));scope['stats']['domain_evictions']+=1
        domains[key]=dict(cursor=0,seen=0)
    scope['stats']['calls']+=1
    return domains[key]


def m2_visit(domain,index,total):
    # Scheduling only: interrupted visits remain eligible on the next cycle.
    # This is never an UNSAT cache or an area irreducibility certificate.
    scope=_m2.get();bit=1<<index
    scope['stats']['attempted_pairs']+=1
    scope['stats']['repeated_pairs' if domain['seen']&bit else 'unique_pairs']+=1
    domain['seen']|=bit;domain['cursor']=(index+1)%total


@contextmanager
def search_scope():
    if _visits.get() is not None:
        yield
        return
    token = _visits.set({})
    try:
        yield
    finally:
        _visits.reset(token)


def candidates(pool, seeds, k, limit, *, quota=0, problem=None):
    def extensions(seed):
        rest = tuple(r for r in pool if r not in seed)
        for size in range(k-len(seed), -1, -1):
            for added in combinations(rest, size):
                yield (*seed, *added)
    streams = [extensions(seed) for seed in seeds]
    result, seen = [], set()
    def add(refs):
        key = frozenset(refs)
        if len(refs) <= k and key not in seen and len(result) < limit:
            seen.add(key)
            result.append(tuple(refs))
    if quota and seeds:
        key = hashlib.sha256(repr(problem).encode()).hexdigest()
        visits = _visits.get()
        visit = 0 if visits is None else visits.get(key, 0)
        if visits is not None:
            if len(visits) >= 4096 and key not in visits:
                visits.pop(next(iter(visits)))
            visits[key] = visit+1
        selected = seeds[visit % len(seeds)]
        rest = [r for r in reversed(pool) if r not in selected]
        # Oversized neighborhoods rotate their pin slice on later seed visits.
        if rest and len(selected) < k:
            offset = ((visit // len(seeds)) * max(1, quota-1)) % len(rest)
            for ref in rest[offset:]+rest[:offset]:
                if len(result) >= max(0, min(quota, limit)-1):
                    break
                add((*selected, ref))
        # Try extensions before the unchanged seed: native search already
        # favors early pool refs; its first-root-only seed can consume the
        # whole short branch on unsuccessful second-root enumeration.
        add(selected)
    # Remaining quota preserves the exact original stream order and dedup.
    while streams and len(result) < limit:
        active = []
        for stream in streams:
            if len(result) >= limit:
                break
            try:
                refs = next(stream)
            except StopIteration:
                continue
            active.append(stream)
            add(refs)
        streams = active
    return result
