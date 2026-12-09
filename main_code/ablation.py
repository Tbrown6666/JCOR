"""Joint-construction ablation of M6 (pair rebuild), selected by ``JCOR_M6``.

* ``joint``             (default, the paper): helper LUTs built inside M6 resolve the
                        remaining distinctions of BOTH roots: ``exact_h`` colors one
                        conflict graph holding the requirements of both roots
                        (Proposition 1), and ``_support_beam`` ranks supports by the
                        residual conflict of both roots. The ordered branch
                        (``ml_ordered_rebuild``) instead builds one root first and lets
                        the other root read it.
* ``per-root``          joint reconstruction with helpers built from ONE root's
                        constraints: inside M6, ``exact_h`` colors the conflict graph of
                        each root separately and ``_support_beam`` ranks supports by each
                        root's residual separately; the candidates are merged. Pair
                        release, the two-LUT limit, the ordered/overlap branches,
                        observation re-selection, root completion and acceptance are
                        unchanged, so both roots may still read a helper that happens
                        to suit them both.
* ``per-root-noshare``  as ``per-root``, and in addition M6 rejects every candidate in
                        which a LUT created by this M6 move is read by both roots
                        (each root keeps its own helpers). A root reading the other
                        root's output (output reuse inside the window) is still
                        allowed and does not count as sharing; the roots' own output
                        LUTs are not helpers.
* ``off``               no joint reconstruction: M6 disabled (``m6_mode=off``); its time
                        goes to the other moves, so the window budget is the same.

``JCOR_M6_TRACE=1`` also classifies, in any variant, every successful M6 result by
whether it contains a newly created LUT read by both roots, and counts it in the
M6 profile (``m6_results_shared_new_helper`` / ``m6_results_without_shared_helper``).
Without it, ``joint`` installs nothing and runs the frozen kernel unchanged.

The frozen kernel files are not edited. ``apply()`` patches module attributes at run
time; all changes are active only while ``rebuild_pair`` (M6) runs, so M2's
single-root ``exact_h`` calls are unaffected.
"""
import contextvars
import os

VARIANTS = ('joint', 'per-root', 'per-root-noshare', 'off')
_inside_m6 = contextvars.ContextVar('jcor_inside_m6', default=False)
_base_len = contextvars.ContextVar('jcor_m6_base_len', default=None)


def variant():
    value = os.environ.get('JCOR_M6', 'joint')
    if value not in VARIANTS:
        raise ValueError(f'JCOR_M6 must be one of {VARIANTS}, not {value!r}')
    return value


def tracing():
    return os.environ.get('JCOR_M6_TRACE') == '1'


def apply():
    """Install the selected variant; idempotent, and a no-op for plain ``joint``/``off``."""
    v = variant()
    split = v in ('per-root', 'per-root-noshare')
    noshare = v == 'per-root-noshare'
    if not (split or noshare or tracing()):
        return
    from jcor_kernel import ml_rebuild as mr, ml_overlap_rebuild as mo, multilevel_sa as ml
    if getattr(mr, '_jcor_ablation', None) is not None:
        return
    joint_exact_h, joint_support_beam = mr.exact_h, mr._support_beam
    native_rebuild_pair, native_release, native_finish = mr.rebuild_pair, mr._release, mr._finish

    def exact_h(state, values, targets, observations, support, profile=None, *, extra_values=None):
        if not _inside_m6.get() or len(targets) < 2:
            return joint_exact_h(state, values, targets, observations, support, profile, extra_values=extra_values)
        if profile is not None:
            profile['per_root_exact_h_splits'] = profile.get('per_root_exact_h_splits', 0) + 1
        truths = []
        for target, observation in zip(targets, observations):
            truths.extend(joint_exact_h(state, values, [target], [observation], support, profile,
                                        extra_values=extra_values))
        return list(dict.fromkeys(truths))

    def support_beam(state, values, targets, observations, pool, width, *, extra_values=None):
        if not _inside_m6.get() or len(targets) < 2:
            return joint_support_beam(state, values, targets, observations, pool, width, extra_values=extra_values)
        complete, partial = [], []
        for target, observation in zip(targets, observations):
            c, p = joint_support_beam(state, values, [target], [observation], pool, width, extra_values=extra_values)
            complete.extend(c)
            partial.extend(p)
        return list(dict.fromkeys(complete)), list(dict.fromkeys(partial))

    def shared_new_helpers(candidate, outputs, fanins):
        """LUTs created by this M6 move that both roots read (not through the other root)."""
        base_len = _base_len.get()
        if base_len is None or len(outputs) != 2 or len(candidate.nodes) <= base_len:
            return set()
        outs = list(candidate.outputs)
        for o, refs in zip(outputs, fanins):
            outs[o] = tuple(refs)
        trial = ml.MLState(candidate.n_pis, list(candidate.nodes), outs, list(candidate.targets),
                           input_names=candidate.input_names, output_names=candidate.output_names,
                           k=candidate.k, meta=dict(candidate.meta), care_mask=candidate.care_mask)
        values, _ = ml.evaluate(trial)
        care = ml._full_mask(trial) if trial.care_mask is None else trial.care_mask
        n, nodes = trial.n_pis, trial.nodes
        root_values = {o: {trial.targets[o] & care, ~trial.targets[o] & care} for o in outputs}

        def cone(o, other):
            seen, stack = set(), [r[1] for r in trial.outputs[o] if r[0] == 'node']
            while stack:
                j = stack.pop()
                if j in seen or nodes[j].external is not None:
                    continue
                seen.add(j)
                if values[n + j] & care in root_values[other]:
                    continue  # reading the other root's output is output reuse
                stack.extend(f[1] for f in nodes[j].fanins if f[0] == 'node')
            return seen

        o1, o2 = outputs
        both = cone(o1, o2) & cone(o2, o1)
        roots = root_values[o1] | root_values[o2]
        return {j for j in both if j >= base_len and values[n + j] & care not in roots}

    def finish(candidate, outputs, fanins, original_metric, profile, created, *, strict_area=False):
        shared = False
        if _inside_m6.get() and created:
            shared = bool(shared_new_helpers(candidate, outputs, fanins))
            if shared and noshare:
                if profile is not None:
                    profile['noshare_rejections'] = profile.get('noshare_rejections', 0) + 1
                return None
        result = native_finish(candidate, outputs, fanins, original_metric, profile, created, strict_area=strict_area)
        if result is not None and _inside_m6.get():
            result.meta['jcor_shared_new_helper'] = shared
        return result

    def release(state, outputs, released):
        base = native_release(state, outputs, released)
        if base is not None and _inside_m6.get():
            _base_len.set(len(base.nodes))
        return base

    def rebuild_pair(*args, **kwargs):
        token, base_token = _inside_m6.set(True), _base_len.set(None)
        try:
            result = native_rebuild_pair(*args, **kwargs)
        finally:
            _base_len.reset(base_token)
            _inside_m6.reset(token)
        profile = kwargs.get('profile')
        if result is not None and profile is not None:
            key = ('m6_results_shared_new_helper' if result.meta.get('jcor_shared_new_helper')
                   else 'm6_results_without_shared_helper')
            profile[key] = profile.get(key, 0) + 1
        return result

    # ml_rebuild resolves these names at call time; ml_overlap_rebuild imported
    # exact_h/_support_beam by name, so it is patched as well. ml_ordered_rebuild,
    # ml_overlap_rebuild and ml_root_completion reach _finish through mr._finish.
    if split:
        mr.exact_h, mr._support_beam = exact_h, support_beam
        mo.exact_h, mo._support_beam = exact_h, support_beam
    mr._finish, mr._release, mr.rebuild_pair = finish, release, rebuild_pair
    mr._jcor_ablation = v
