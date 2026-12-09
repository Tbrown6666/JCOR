"""Opt-in M6 root support repair on a fixed physical prefix and scalar care.

No H proposals, capacity changes, or output-specific ODC. The M5 witness
cover solver reselects every pin; H is available, never mandatory. A scope
shares one work allowance across all prefixes and release radii in a move.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import product
from . import multilevel_sa as ml
from . import ml_divisor_pools as wp

CONFIG = dict(max_pis=9, max_pool=12, max_states=2000, max_solutions=32,
              max_pairs=128, max_calls=32, per_prefix_s=.01,
              move_fraction=.25, move_cap_s=.1, max_deferred_prefixes=64)
_scope = ContextVar('m6_root_completion_scope', default=None)
_trace = ContextVar('m6_physical_prefix_trace', default=None)
_events = ContextVar('m6_root_completion_events', default=None)
_audit = ContextVar('m6_completion_queue_audit', default=None)


@contextmanager
def capture_queue(callback):
    """Opt-in event audit; no callback or serialization in normal runs."""
    token = _audit.set(callback)
    try:
        yield
    finally:
        _audit.reset(token)


def audit(prefix, event, **details):
    callback = _audit.get()
    if callback is not None:
        callback(prefix, event, details)


@contextmanager
def capture(callback):
    """Research hook: callback(prefix, outputs, metric, created, source).

    Caller owns serialization and its measured overhead. Off by default;
    neither a trace nor an oracle participates in candidate generation.
    """
    token = _trace.set(callback)
    try:
        yield
    finally:
        _trace.reset(token)


@contextmanager
def capture_events(callback):
    token = _events.set(callback)
    try:
        yield
    finally:
        _events.reset(token)


@contextmanager
def move_scope(enabled):
    deadline = ml._search_deadline.get()
    remaining = 0 if deadline is None else max(0, deadline - ml.perf_counter())
    allowance = min(CONFIG['move_cap_s'], CONFIG['move_fraction'] * remaining)
    token = _scope.set(dict(enabled=enabled, calls=0, spent=0., allowance=allowance,
                            release_calls=0, release_spent=0.,
                            release_call_limit=CONFIG['max_calls'],
                            release_allowance=allowance, queue={},
                            draining=False, queue_drops=0, duplicates=0))
    try:
        yield
    finally:
        _scope.reset(token)


def start_release(index, total):
    """Prevent an early radius from consuming every later support attempt.

    Fractions divide the REMAINING shared quota, not fresh per-radius budgets.
    Unused work carries forward; all searches still use the enclosing deadline.
    """
    scope = _scope.get()
    if scope is not None:
        remaining = max(1, total-index)
        scope.update(release_calls=0, release_spent=0.,
                     release_call_limit=(CONFIG['max_calls']-scope['calls'])//remaining,
                     release_allowance=(scope['allowance']-scope['spent'])/remaining)
        scope['queue'].clear()


def record(prefix, outputs, metric, created, source):
    defer(prefix, outputs, metric, created, source)
    callback = _trace.get()
    if callback is not None:
        callback(prefix, outputs, metric, created, source)


def defer(prefix, outputs, metric, created, source=None):
    """Capture only physical states; no simulation or support search here.

    A native branch may time out between H generation and its repair call.
    Recording at generation keeps that H available after the branch deadline
    has unwound. The queue is move-local, bounded and reset per release.
    """
    scope = _scope.get()
    if (scope is None or not scope['enabled'] or scope['draining'] or not created
            or prefix.k != 6 or prefix.n_pis > (wp.MAX_PIS if wp.enabled() else CONFIG['max_pis'])
            or len(wp.selected_pool(prefix)) > CONFIG['max_pool']):
        return
    key = (tuple((tuple(n.fanins), n.truth) for n in prefix.nodes),
           tuple(tuple(o) for o in prefix.outputs), tuple(prefix.targets),
           prefix.care_mask, tuple(outputs), tuple(metric))
    if wp.enabled():
        key = (*key, tuple(wp.selected_pool(prefix)))
    if key in scope['queue']:
        scope['duplicates'] += 1
        audit(prefix, 'duplicate', source=source)
    elif len(scope['queue']) < CONFIG['max_deferred_prefixes']:
        entry = (prefix, tuple(outputs), tuple(metric), created)
        # Deferred solving outlives its proposal-pool context. Freeze that
        # physical divisor domain with the prefix, rather than silently
        # reverting to all signals and hitting the old pool cap again.
        scope['queue'][key] = (*entry, tuple(wp.selected_pool(prefix))) if wp.enabled() else entry
        audit(prefix, 'queued', source=source, position=len(scope['queue']))
    else:
        scope['queue_drops'] += 1
        audit(prefix, 'queue_dropped', source=source, reason='prefix cap')


def drain(profile):
    """Try queued completions only after a native branch failed in area.

    No fresh deadline: the parent scope and the original shared work quotas
    bound this phase. Success is retained by the unchanged area finisher.
    """
    scope = _scope.get()
    if scope is None or not scope['enabled']:
        return None
    pending = list(scope['queue'].values())
    scope['queue'].clear()
    profile['root_completion_queued'] = profile.get('root_completion_queued', 0) + len(pending)
    profile['root_completion_queue_drops'] = scope['queue_drops']
    profile['root_completion_queue_duplicates'] = scope['duplicates']
    scope['draining'] = True
    try:
        for entry in pending:
            prefix, outputs, metric, created = entry[:4]
            ml._check_deadline()
            audit(prefix, 'dispatch')
            if len(entry) == 5:
                with wp.pool_scope(prefix, entry[4]):
                    result = _repair_now(prefix, outputs, metric, created, profile)
            else:
                result = _repair_now(prefix, outputs, metric, created, profile)
            if result is not None:
                return result
    finally:
        scope['draining'] = False
    return None


def solve(prefix, outputs, metric, created, *, max_states=None,
          max_solutions=None, max_pairs=None):
    """Support feasibility is separate from normalized area acceptance.

    UNSAT proves only a root has no <=K support in this complete physical
    pool. Equal-valued divisors are collapsed by M5: exhaustive feasibility
    does NOT establish area irreducibility or enumerate all physical costs.
    """
    from . import ml_rebuild as mr
    details = dict(status='UNKNOWN', gain=False, roots=[], pair_checks=0,
                   physical_pool=[], reason=None)
    if prefix.k != 6 or prefix.n_pis > (wp.MAX_PIS if wp.enabled() else CONFIG['max_pis']):
        details['reason'] = 'unsupported scalar LUT6 domain'
        return None, details
    pool = wp.selected_pool(prefix)
    details['physical_pool'] = pool
    if len(pool) > CONFIG['max_pool']:
        details['reason'] = 'physical pool cap'
        return None, details
    supports = []
    try:
        ml._check_deadline()
        values, _ = ml.evaluate(prefix)
        for root in outputs:
            ml._check_deadline()
            p = {}
            choices = ml._m5_exact_sets(
                prefix, values, prefix.targets[root], pool,
                max_states=CONFIG['max_states'] if max_states is None else max_states,
                max_solutions=CONFIG['max_solutions'] if max_solutions is None else max_solutions,
                profile=p)
            status = ('FEASIBLE' if choices else
                      'UNKNOWN' if p.get('exact_limited') else 'UNSAT')
            details['roots'].append(dict(root=root, status=status,
                                         count=len(choices), profile=p))
            if not choices:
                details.update(status=status, reason='fixed-pool root support ' + status)
                return None, details
            supports.append(choices)
        details['status'] = 'FEASIBLE'
        limit = CONFIG['max_pairs'] if max_pairs is None else max_pairs
        for fans in product(*supports):
            ml._check_deadline()
            if details['pair_checks'] >= limit:
                details['reason'] = 'pair cap; area search incomplete'
                break
            details['pair_checks'] += 1
            # Every returned support must pass the scalar care check again.
            if any(ml._conflict_of(prefix, values, refs, prefix.targets[root])
                   for root, refs in zip(outputs, fans)):
                raise AssertionError('M5 returned a conflicting root support')
            result = mr._finish(prefix, outputs, fans, metric, {}, created,
                                strict_area=True)
            if result is not None and ml._m5_metrics(result)[0] < metric[0]:
                details.update(gain=True, supports=fans, reason='normalized strict area gain')
                return result, details
        else:
            details['reason'] = 'legal support; no strict area gain among returned physical supports'
    except ml._SearchTimeout:
        if len(supports) != len(outputs):
            details['status'] = 'UNKNOWN'
        details['reason'] = 'deadline; area search incomplete'
    return None, details


def repair(prefix, outputs, metric, created, profile):
    """Queue a failed native completion; never interrupt native search."""
    defer(prefix, outputs, metric, created)
    return None


def _repair_now(prefix, outputs, metric, created, profile):
    """Run from drain (or an explicit diagnostic), under the parent deadline."""
    scope = _scope.get()
    if scope is None or not scope['enabled'] or not created:
        return None
    if prefix.k != 6 or prefix.n_pis > (wp.MAX_PIS if wp.enabled() else CONFIG['max_pis']):
        return None
    # Necessary target lower bound; do not expand this to ROOT_ODC.
    from .ml_overlap_rebuild import _target_bound
    care = ml._effective_care(prefix)
    if prefix.n_pis<=9 and _target_bound(prefix.n_pis, tuple(prefix.targets), care) >= metric[0]:
        profile['root_completion_bound_skips'] = profile.get('root_completion_bound_skips', 0) + 1
        return None
    allowance = min(CONFIG['per_prefix_s'], scope['allowance'] - scope['spent'],
                    scope['release_allowance'] - scope['release_spent'])
    if (scope['calls'] >= CONFIG['max_calls']
            or scope['release_calls'] >= scope['release_call_limit'] or allowance <= 0):
        profile['root_completion_budget_skips'] = profile.get('root_completion_budget_skips', 0) + 1
        audit(prefix, 'not_executed', reason='shared quota exhausted')
        return None
    tick = ml.perf_counter()
    scope['calls'] += 1
    scope['release_calls'] += 1
    audit(prefix, 'executing', allowance_s=allowance)
    try:
        with ml._deadline_scope(tick + allowance):
            result, details = solve(prefix, outputs, metric, created)
    except ml._SearchTimeout:
        result, details = None, dict(status='UNKNOWN', gain=False, reason='expired shared deadline')
    elapsed = ml.perf_counter() - tick
    scope['spent'] += elapsed
    scope['release_spent'] += elapsed
    profile['root_completion_seconds'] = profile.get('root_completion_seconds', 0.) + elapsed
    key = 'root_completion_' + details['status'].lower()
    profile[key] = profile.get(key, 0) + 1
    profile['root_completion_calls'] = profile.get('root_completion_calls', 0) + 1
    audit(prefix, 'finished', status=details['status'], gain=details.get('gain', False),
          reason=details.get('reason'), seconds=elapsed)
    callback = _events.get()
    if callback is not None:
        callback(prefix, details, elapsed)
    if result is not None:
        profile['root_completion_area_returns'] = profile.get('root_completion_area_returns', 0) + 1
        result.meta['m6_root_completion'] = details
    return result
