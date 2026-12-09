"""Optional bounded one-output H proposals for M2, with overlapping B/Z.

This fills a candidate-generation gap without changing the move family, root
specification, acceptance, or global LUT slot budget. Existing physical PI/node
signals are the only divisors; no target vector becomes a fanin.
"""
from itertools import combinations
from time import perf_counter
from . import multilevel_sa as ml, ml_rebuild as mr, ml_divisor_pools as wp
from . import ml_support_schedule as coverage

CONFIG = dict(max_pool=9, observation_size=5, h_calls=128,
              internal_slots=1, seconds=0.1, max_release=5)


def rebuild(state, output, max_release=5, profile=None):
    p = profile if profile is not None else {}
    p['single_h_entered'] = p.get('single_h_entered', 0) + 1
    if state.k != 6 or ml.cost(state) < 3:
        p['single_h_domain_skip'] = p.get('single_h_domain_skip', 0) + 1
        return None
    released = mr._release_sets(state, (output,), 'full')[0]
    cap = min(max_release, CONFIG['max_release'])
    if wp.enabled():
        # Keep a full global state, but release only a bounded private suffix.
        # The old full-cone guard can otherwise suppress every proposal.
        release_options = [set(sorted(released)[-size:])
                           for size in (cap, 3) if len(released) >= size]
        if released and len(released) <= cap:
            release_options.insert(0, released)
        release_options = list(dict.fromkeys(frozenset(r) for r in release_options))
        parent = ml._search_deadline.get()
        deadline = min(parent, perf_counter() + CONFIG['seconds']) if parent is not None else perf_counter() + CONFIG['seconds']
        with ml._deadline_scope(deadline):
            shared_calls={'used':0}
            for release_index,release in enumerate(release_options):
                ml._check_deadline()
                base = mr._release(state, (output,), release)
                if base is None:
                    continue
                pools=wp.candidate_pools(base,(output,),limit=9)
                for pool_index,pool in enumerate(pools):
                    ml._check_deadline()
                    wp.event('m2_bounded_pool_entered')
                    jobs_left=(len(release_options)-release_index)*len(pools)-pool_index
                    remaining=CONFIG['h_calls']-shared_calls['used']
                    if remaining<=0:return None
                    out = _solve(state, base, output, pool, p, deadline,
                        shared_calls=shared_calls,call_cap=max(1,remaining//max(1,jobs_left)))
                    if out is not None:
                        wp.event('m2_area_returns')
                        return out
        return None
    if not released or len(released) > cap:
        key='single_h_empty_release_skip' if not released else 'single_h_release_size_skip'
        p[key]=p.get(key,0)+1
        return None
    base = mr._release(state, (output,), released)
    if base is None:
        p['single_h_release_invalid_skip']=p.get('single_h_release_invalid_skip',0)+1
        return None
    pool = ml._pool_refs(base)
    if not 6 < len(pool) <= CONFIG['max_pool']:
        p['single_h_pool_size_skip']=p.get('single_h_pool_size_skip',0)+1
        return None
    parent = ml._search_deadline.get()
    deadline = perf_counter() + CONFIG['seconds']
    if parent is not None:
        deadline = min(deadline, parent)
    return _solve(state, base, output, pool, p, deadline)


def _solve(state, base, output, pool, p, deadline, *, shared_calls=None, call_cap=None):
    if not 6 < len(pool) <= CONFIG['max_pool']:
        return None
    p['single_h_bounded_pools']=p.get('single_h_bounded_pools',0)+1
    values, _ = ml.evaluate(base)
    target = base.targets[output]
    metric = ml._m5_metrics(state)
    calls = 0
    with ml._deadline_scope(deadline):
        ml._check_deadline()
        options = list(combinations(pool, CONFIG['observation_size']))
        options.sort(key=lambda z: (ml._conflict_of(base, values, z, target), z))
        if coverage.m2_enabled():
            pairs=[]
            for Z in options:
                outside=tuple(ref for ref in pool if ref not in Z)
                for extra in combinations(Z,state.k-len(outside)):
                    pairs.append((Z,outside+extra))
            domain=coverage.m2_start((base.n_pis,base.k,tuple(base.targets),
                ml._effective_care(base),output,tuple(pool),
                tuple((tuple(n.fanins),n.truth) for n in base.nodes),tuple(base.outputs)))
            start=domain['cursor']%len(pairs)
            for offset in range(len(pairs)):
                ml._check_deadline()
                if calls >= (CONFIG['h_calls'] if call_cap is None else call_cap):
                    p['single_h_cap_reached']=p.get('single_h_cap_reached',0)+1
                    return None
                index=(start+offset)%len(pairs);Z,B=pairs[index]
                coverage.m2_visit(domain,index,len(pairs));calls+=1
                if shared_calls is not None:shared_calls['used']+=1
                p['single_h_supports']=p.get('single_h_supports',0)+1
                for truth in mr.exact_h(base,values,[target],[Z],B,p):
                    prefix=mr._append(base,B,truth)
                    fanins=tuple(Z)+(('node',len(prefix.nodes)-1),)
                    candidate=mr._finish(prefix,(output,),[fanins],metric,p,created=1)
                    if candidate is not None and ml.cost(candidate)<metric[0]:
                        p['single_h_area_returns']=p.get('single_h_area_returns',0)+1
                        return candidate
            return None
        for Z in options:
            ml._check_deadline()
            outside = tuple(ref for ref in pool if ref not in Z)
            for extra in combinations(Z, state.k - len(outside)):
                if calls >= (CONFIG['h_calls'] if call_cap is None else call_cap):
                    p['single_h_cap_reached'] = p.get('single_h_cap_reached', 0) + 1
                    return None
                B = outside + extra
                calls += 1
                if shared_calls is not None:shared_calls['used']+=1
                p['single_h_supports'] = p.get('single_h_supports', 0) + 1
                for truth in mr.exact_h(base, values, [target], [Z], B, p):
                    prefix = mr._append(base, B, truth)
                    fanins = tuple(Z) + (('node', len(prefix.nodes) - 1),)
                    candidate = mr._finish(prefix, (output,), [fanins], metric, p, created=1)
                    if candidate is not None and ml.cost(candidate) < metric[0]:
                        p['single_h_area_returns'] = p.get('single_h_area_returns', 0) + 1
                        return candidate
    return None
