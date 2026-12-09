"""Bounded experimental M6: overlapping B/Z, ordered physical roots.

Only old state/targets/care are inputs. No benchmark identity or witness enters
candidate selection. The first-root target may constrain H as a virtual value;
it is never an H support or a physical candidate ref. Native finish is unchanged.
"""
import itertools
from . import multilevel_sa as ml, ml_rebuild as mr, ml_root_completion as rc
from . import ml_divisor_pools as wp
from . import ml_ordered_rebuild as native
from .ml_rebuild import exact_h, _support_beam
from functools import lru_cache
from .lut_area_bound import lower_bound_values
from .ml_support_schedule import candidates as support_candidates

CONFIG = dict(branch_fraction=.5, fast_time_fraction=.2, cheap_native_fraction=.1,
    cheap_native_max_new=0,
    max_partition_pool=12, fast_supports_per_order=32,
    max_overlap_cases_per_order=96, max_total_h_calls_per_order=128,
    max_second_observations_per_prefix=512, observation_beam_width=3,
    max_first_observations=6, max_second_observations=6,
    max_supports_per_observation_pair=12,
    max_first_only_fallbacks_per_order=20,
    max_first_only_truths=4,
    root_order='larger old target support first; original order breaks ties',
    joint_h="adaptive", allow_parallel_second=True)

def inc(profile, key, value=1):
    profile[key] = profile.get(key, 0) + value

def observation_options(indexed, target, pool, care, limit, width, mandatory=()):
    """Bounded width-3 information beam; mandatory virtual F1 stays observed."""
    groups=mr._groups(indexed, mandatory, care)
    frontier=[(tuple(mandatory), groups)];options=[];seen={frozenset(mandatory)}
    for depth in range(limit+1):
        if depth>=max(0,limit-1):
            options.extend(refs for refs,_ in frontier)
        if depth==limit:break
        children=[]
        for refs,groups in frontier:
            for ref in pool:
                ml._check_deadline()
                if ref in refs:continue
                key=frozenset((*refs,ref))
                if key in seen:continue
                seen.add(key);value=indexed[ref]
                refined=[part for g in groups for part in (g & ~value,g & value) if part]
                score=(mr._mass(refined,target),sum(g.bit_count()**2 for g in refined))
                children.append((score,(*refs,ref),refined))
        children.sort(key=lambda x:(x[0],x[1]));frontier=[(r,g) for _,r,g in children[:width]]
        if not frontier:break
    # Prefer fully populated observation sets, retaining one-smaller exchanges.
    return list(dict.fromkeys(sorted(options,key=lambda r:(-len(r),r))))

def second_search(prefix, outputs, first, second, h, first_ref, metric, profile, allow_parallel, preferred=()):
    values,_=ml.evaluate(prefix);pool=wp.selected_pool(prefix)
    tried=0
    if preferred:
        refs=tuple(dict.fromkeys((*preferred,h)))
        if len(refs)<=prefix.k:
            ml._check_deadline(); tried+=1
            inc(profile,"observation_checks"); inc(profile,"overlap_preferred_observations")
        if len(refs)<=prefix.k and not ml._conflict_of(prefix,values,refs,prefix.targets[second]):
            fans={first:(first_ref,),second:refs}
            result=mr._finish(prefix,outputs,[fans[o] for o in outputs],metric,profile,created=2)
            if result is not None:
                inc(profile,'overlap_preferred_finish_accepts');inc(profile,'overlap_accepted')
                return result
    lanes=[(h,first_ref)] + ([(h,)] if allow_parallel else [])
    streams=[]
    for mandatory in lanes:
        others=tuple(r for r in pool if r not in mandatory and r!=first_ref)
        def combinations(pins,available):
            for size in range(prefix.k-len(pins),-1,-1):
                for rest in itertools.combinations(available,size):
                    yield tuple((*pins,*rest))
        stream=combinations(mandatory,others)
        streams.append(stream)
    while streams and tried<CONFIG['max_second_observations_per_prefix']:
        active=[]
        for stream in streams:
            if tried>=CONFIG['max_second_observations_per_prefix']:break
            try:refs=next(stream)
            except StopIteration:continue
            active.append(stream);ml._check_deadline();tried+=1
            inc(profile,'overlap_second_observations'); inc(profile,'observation_checks')
            if ml._conflict_of(prefix,values,refs,prefix.targets[second]):continue
            fans={first:(first_ref,),second:refs}
            result=mr._finish(prefix,outputs,[fans[o] for o in outputs],metric,profile,created=2)
            if result is not None:
                inc(profile,'overlap_accepted')
                inc(profile,'overlap_accepted_with_root_reuse' if first_ref in refs else 'overlap_accepted_parallel')
                return result
        streams=active
    return None

def overlap_only(base, outputs, metric, rng, max_new, width, h_mode, profile):
    if len(outputs)!=2 or max_new<2 or h_mode!='exact':return None
    values,_=ml.evaluate(base);pool=wp.selected_pool(base)
    if len(pool)>CONFIG['max_partition_pool']:
        inc(profile,'overlap_pool_skips');return None
    care=ml._full_mask(base) if base.care_mask is None else base.care_mask
    indexed=mr._indexed_values(base,values);best=None
    deadline=ml._search_deadline.get()
    orders=sorted((outputs,outputs[::-1]),
        key=lambda pair:-len(ml._essential_support(base.n_pis,base.targets[pair[0]])))
    for order,(first,second) in enumerate(orders):
        until=None if deadline is None else ml.perf_counter()+max(0,deadline-ml.perf_counter())/(2-order)
        case_count=0;first_only_count=0;seen=set();virtual=('target',first);extra={virtual:base.targets[first]}
        try:
            with ml._deadline_scope(until):
                inc(profile,'overlap_root_orders')
                first_options=observation_options(indexed,base.targets[first],pool,care,
                    base.k-1,min(width,CONFIG['observation_beam_width']))[:CONFIG['max_first_observations']]
                second_options=observation_options({**indexed,**extra},base.targets[second],pool,care,
                    base.k-2,min(width,CONFIG['observation_beam_width']),mandatory=(virtual,))
                if CONFIG['allow_parallel_second']:
                    parallel=observation_options(indexed,base.targets[second],pool,care,
                        base.k-1,min(width,CONFIG['observation_beam_width']))
                    second_options=[r for pair in itertools.zip_longest(second_options,parallel) for r in pair if r is not None]
                second_options=second_options[:CONFIG['max_second_observations']]
                for z1,z2 in itertools.product(first_options,second_options):
                    ml._check_deadline()
                    complete,partial=_support_beam(base,values,[base.targets[first],base.targets[second]],
                        [z1,z2],pool,width,extra_values=extra)
                    seeds=list(dict.fromkeys([*complete,*partial[:width]]))
                    scope=rc._scope.get()
                    balanced=scope is not None and scope['enabled']
                    problem=(base.n_pis,base.k,tuple(base.targets),care,
                        tuple((n.fanins,n.truth) for n in base.nodes),z1,z2,tuple(seeds))
                    supports=support_candidates(pool,seeds,base.k,
                        CONFIG['max_supports_per_observation_pair'],
                        quota=6 if balanced else 0,problem=problem)
                    for support in supports:
                        key=(tuple(support),tuple(z1),tuple(z2))
                        if key in seen:continue
                        seen.add(key)
                        if case_count>=CONFIG['max_overlap_cases_per_order']:break
                        modes=(True,False) if CONFIG['joint_h']=='adaptive' else (bool(CONFIG['joint_h']),)
                        for joint in modes:
                            if case_count>=CONFIG['max_overlap_cases_per_order']:break
                            if not joint and CONFIG['joint_h']=='adaptive':
                                if first_only_count>=CONFIG['max_first_only_fallbacks_per_order']:continue
                                first_only_count+=1
                            inc(profile,'overlap_joint_calls' if joint else 'overlap_first_only_calls')
                            case_count+=1;inc(profile,'overlap_h_cases');inc(profile,f'overlap_order_{order}_h_cases')
                            overlap=set(support)&set(z1)
                            if overlap:inc(profile,'overlap_nonempty_BZ_cases')
                            truths=exact_h(base,values,
                                [base.targets[first],base.targets[second]] if joint else [base.targets[first]],
                                [z1,z2] if joint else [z1],support,profile,extra_values=extra)
                            if not joint:truths=truths[:CONFIG['max_first_only_truths']]
                            for truth in truths:
                                ml._check_deadline();prefix=mr._append(base,support,truth)
                                rc.record(prefix,outputs,metric,1,'overlap_H')
                                physical_h=prefix
                                h=('node',len(prefix.nodes)-1);pv,_=ml.evaluate(prefix);refs=(*z1,h)
                                inc(profile,'observation_checks')
                                if ml._conflict_of(prefix,pv,refs,base.targets[first]):
                                    inc(profile,'overlap_first_conflicts')
                                    repaired=rc.repair(prefix,outputs,metric,1,profile)
                                    if repaired is not None:return repaired
                                    continue
                                rt=ml._derive_truth(prefix,pv,refs,base.targets[first])
                                prefix=mr._append(prefix,refs,rt);first_ref=('node',len(prefix.nodes)-1)
                                rc.record(prefix,outputs,metric,2,'overlap_first_root')
                                inc(profile,'overlap_first_roots_materialized')
                                preferred=tuple(first_ref if r==virtual else r for r in z2)
                                result=second_search(prefix,outputs,first,second,h,first_ref,metric,profile,CONFIG['allow_parallel_second'],preferred)
                                if result is not None:
                                    if best is None or ml._m5_metrics(result)<ml._m5_metrics(best):best=result
                                    if ml._m5_metrics(result)[0]<metric[0]:return best
                                for proposal,created in ((physical_h,1),(prefix,2)):
                                    repaired=rc.repair(proposal,outputs,metric,created,profile)
                                    if repaired is not None:return repaired
                    if case_count>=CONFIG['max_overlap_cases_per_order']:break
        except ml._SearchTimeout:
            inc(profile,f'overlap_order_{order}_timeouts')
    return best


@lru_cache(maxsize=512)
def _target_bound(n_pis, targets, care):
    inputs=tuple(('pi',i) for i in range(n_pis))
    outputs=tuple(('root',i) for i in range(len(targets)))
    values=dict(zip(inputs,ml._pi_values_cached(n_pis)))
    values.update(zip(outputs,targets))
    return lower_bound_values(inputs,outputs,values,care)['lower_bound_luts']


def reconstruct(base, outputs, metric, rng, max_new, width, h_mode, profile):
    """Cheap native first, then bounded ordered/overlap only on failure.

    A sound bound on ALL state outputs can exclude another strict area gain
    after other moves already found one. In that case retain the previous
    native ordered/fallback behavior for depth instead of paying overlap.
    This guard is bounded to LUT6/nine PIs; no benchmark/label enters it.
    """
    deadline=ml._search_deadline.get()
    if deadline is None or max_new<2 or h_mode!='exact' or len(outputs)!=2:
        return mr._reconstruct(base,outputs,metric,rng,max_new,width,h_mode,profile)
    ml._check_deadline()
    if base.k==6 and base.n_pis<=9:
        care=ml._full_mask(base) if base.care_mask is None else base.care_mask
        before=_target_bound.cache_info().hits
        bound=_target_bound(base.n_pis,tuple(base.targets),care)
        inc(profile,'adaptive_area_bound_calls')
        inc(profile,'adaptive_area_bound_cache_hits',_target_bound.cache_info().hits-before)
        if bound>=metric[0]:
            inc(profile,'adaptive_overlap_bound_skips')
            return native.reconstruct(base,outputs,metric,rng,max_new,width,h_mode,profile)
    candidate=None
    cheap_end=ml.perf_counter()+max(0,deadline-ml.perf_counter())*CONFIG['cheap_native_fraction']
    inc(profile,'adaptive_cheap_native_calls')
    try:
        with ml._deadline_scope(cheap_end):
            candidate=mr._reconstruct(base,outputs,metric,rng,CONFIG['cheap_native_max_new'],width,h_mode,profile,stop_on_area=True)
    except ml._SearchTimeout:
        inc(profile,'adaptive_cheap_native_timeouts')
    if candidate is not None and ml._m5_metrics(candidate)[0]<metric[0]:
        inc(profile,'adaptive_cheap_area_returns')
        return candidate
    branch_end=ml.perf_counter()+max(0,deadline-ml.perf_counter())*CONFIG['branch_fraction']
    try:
        with ml._deadline_scope(branch_end):
            fast_end=ml.perf_counter()+max(0,branch_end-ml.perf_counter())*CONFIG['fast_time_fraction']
            try:
                with ml._deadline_scope(fast_end):
                    fast=native.ordered_only(base,outputs,metric,rng,max_new,width,h_mode,profile,
                        max_supports=CONFIG['fast_supports_per_order'])
                    if fast is not None and (candidate is None or ml._m5_metrics(fast)<ml._m5_metrics(candidate)):
                        candidate=fast
            except ml._SearchTimeout:
                inc(profile,'overlap_fast_timeouts')
            if candidate is not None and ml._m5_metrics(candidate)[0]<metric[0]:
                inc(profile,'adaptive_ordered_area_returns')
                return candidate
            inc(profile,'adaptive_overlap_entered')
            overlap=overlap_only(base,outputs,metric,rng,max_new,width,h_mode,profile)
            if overlap is not None and (candidate is None or ml._m5_metrics(overlap)<ml._m5_metrics(candidate)):
                candidate=overlap
    except ml._SearchTimeout:
        inc(profile,'overlap_branch_timeouts')
    if candidate is not None and ml._m5_metrics(candidate)[0]<metric[0]:
        return candidate
    repaired=rc.drain(profile)
    if repaired is not None:return repaired
    fallback=mr._reconstruct(base,outputs,metric,rng,max_new,width,h_mode,profile,stop_on_area=True)
    if fallback is None:return candidate
    if candidate is None:return fallback
    return min((candidate,fallback),key=ml._m5_metrics)
