"""Opt-in M6 candidate branch; no witness, benchmark names, or changed acceptance.

Partition a bounded divisor pool into B and Z for a single first root. Derive
H(B) with the production exact coloring, materialize that first root, then
reuse it as a divisor for the other root. Two new internal slots total; width
of the existing beam is unchanged. All work uses the enclosing move deadline.
"""
import itertools
from . import multilevel_sa as ml, ml_rebuild as mr, ml_root_completion as rc
from . import ml_divisor_pools as wp

CONFIG=dict(branch_fraction=.5,max_partition_pool=12,max_supports_per_order=128,
            max_second_observations_per_prefix=512)

def _inc(p,key,n=1):p[key]=p.get(key,0)+n

def ordered_only(base,outputs,metric,rng,max_new,width,h_mode,profile, *, max_supports=None):
    support_limit = CONFIG['max_supports_per_order'] if max_supports is None else max_supports
    if len(outputs)!=2 or max_new<2 or h_mode!='exact':return None
    values,_=ml.evaluate(base);pool=wp.selected_pool(base)
    if len(pool)>CONFIG['max_partition_pool']:
        _inc(profile,'ordered_pool_skips');return None
    care=ml._full_mask(base) if base.care_mask is None else base.care_mask
    best=None;best_metric=metric
    for first,second in (outputs,outputs[::-1]):
        _inc(profile,'ordered_root_orders');count=0
        # Larger B first: the first root must have room for Z plus one H pin.
        for size in range(min(base.k,len(pool)),0,-1):
            for support in itertools.combinations(pool,size):
                ml._check_deadline()
                obs=tuple(r for r in pool if r not in support)
                if len(obs)+1>base.k:continue
                count+=1
                if count>support_limit:break
                _inc(profile,'ordered_h_supports')
                truths=mr.exact_h(base,values,[base.targets[first]],[obs],support,profile)
                for truth in truths:
                    ml._check_deadline();prefix=mr._append(base,support,truth)
                    rc.record(prefix,outputs,metric,1,'ordered_H')
                    physical_h=prefix
                    h=('node',len(prefix.nodes)-1);pv,_=ml.evaluate(prefix)
                    refs=(*obs,h)
                    _inc(profile,'observation_checks')
                    if ml._conflict_of(prefix,pv,refs,base.targets[first]):continue
                    rt=ml._derive_truth(prefix,pv,refs,base.targets[first])
                    prefix=mr._append(prefix,refs,rt);first_ref=('node',len(prefix.nodes)-1)
                    rc.record(prefix,outputs,metric,2,'ordered_first_root')
                    _inc(profile,'ordered_first_roots_materialized')
                    pv,_=ml.evaluate(prefix)
                    # Fixed prefix pins bound enumeration; irrelevant pins will
                    # be removed by the unchanged production finisher/normalizer.
                    mandatory=(h,first_ref);others=tuple(r for r in ml._pool_refs(prefix) if r not in mandatory)
                    tried=0;found=False
                    for extra in range(prefix.k-len(mandatory)+1):
                        for rest in itertools.combinations(others,extra):
                            ml._check_deadline();tried+=1
                            if tried>CONFIG['max_second_observations_per_prefix']:break
                            _inc(profile,'ordered_second_observations')
                            _inc(profile,'observation_checks')
                            second_refs=(*mandatory,*rest)
                            if ml._conflict_of(prefix,pv,second_refs,base.targets[second]):continue
                            fans={first:(first_ref,),second:second_refs}
                            result=mr._finish(prefix,outputs,[fans[o] for o in outputs],metric,profile,created=2)
                            if result is not None:
                                _inc(profile,'ordered_accepted');new_metric=ml._m5_metrics(result)
                                if new_metric<best_metric:best,best_metric=result,new_metric
                                if new_metric[0]<metric[0]:return best
                            found=True;break
                        if found or tried>CONFIG['max_second_observations_per_prefix']:break
                    for proposal,created in ((physical_h,1),(prefix,2)):
                        repaired=rc.repair(proposal,outputs,metric,created,profile)
                        if repaired is not None:return repaired
            if count>support_limit:break
    return best

def reconstruct(base,outputs,metric,rng,max_new,width,h_mode,profile):
    deadline=ml._search_deadline.get();candidate=None
    if deadline is not None:
        branch_deadline=ml.perf_counter()+max(0,deadline-ml.perf_counter())*CONFIG['branch_fraction']
        try:
            with ml._deadline_scope(branch_deadline):
                candidate=ordered_only(base,outputs,metric,rng,max_new,width,h_mode,profile)
        except ml._SearchTimeout:_inc(profile,'ordered_timeouts')
    # Preserve the original branch if ordered candidates are absent; no new
    # global budget or early-depth acceptance restriction is introduced.
    if candidate is not None and ml._m5_metrics(candidate)[0]<metric[0]:return candidate
    repaired=rc.drain(profile)
    if repaired is not None:return repaired
    old=mr._reconstruct(base,outputs,metric,rng,max_new,width,h_mode,profile)
    if old is None:return candidate
    if candidate is None:return old
    return min((candidate,old),key=ml._m5_metrics)
