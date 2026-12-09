"""Certificate-bound area stopping for one immutable scalar-L1 problem."""
import hashlib
import json
from pathlib import Path
import time
from . import lut_mffw as lm
from .lut_area_bound import lower_bound
from .ml_v3_io import check_relation, dump


class AreaBoundStop:
    def __init__(self, original, care, allowed, directory, *, objective='record-size',
                 model='L1', started=None, deadline=None):
        self.original, self.care, self.allowed = original, care, allowed
        self.directory = Path(directory)
        self.started = time.perf_counter() if started is None else started
        self.deadline = deadline
        self.stopped = False
        self.best = original.cost
        self.first_valid_gain_s = self.best_valid_gain_s = None
        self.checks = 0
        self.check_seconds = 0.
        self.last_signature = None
        self.enabled = model == 'L1' and objective == 'record-size' and len(original.inputs) <= 9
        self.proof = lower_bound(original, care) if self.enabled else None
        self.bound = self.proof['lower_bound_luts'] if self.proof else None
        self.scope = dict(inputs=original.inputs, outputs=original.outputs,
            care_hex=hex(care), target_hex=[hex(v & care) for v in lm.evaluate(original).values()],
            gate_model='acyclic LUT6; boundary/constant/new-DAG divisors only',
            area_model='production normalized physical LUTs; exposed NOT charged',
            model=model, objective=objective)
        self.scope_hash = hashlib.sha256(json.dumps(self.scope, sort_keys=True).encode()).hexdigest()

    def __call__(self, state):
        if self.stopped:
            return True
        if not self.enabled or (self.deadline is not None and time.perf_counter() >= self.deadline):
            return False
        signature = (tuple((tuple(n.fanins), n.truth) for n in state.nodes),
                     tuple(tuple(o) for o in state.outputs), tuple(state.targets), state.care_mask)
        if signature == self.last_signature:
            return False
        self.last_signature = signature
        from . import multilevel_sa as ml
        effective = ml._effective_care(state)
        if effective != self.care:
            raise ValueError('area stop certificate care changed')
        if state.k != 6 or state.n_pis != len(self.original.inputs):
            raise ValueError('area stop gate model or boundary changed')
        tick = time.perf_counter()
        self.directory.mkdir(parents=True, exist_ok=True)
        raw = self.directory/'area_bound_check.raw.blif'
        ml.export_blif(state, raw)
        candidate = lm.normalize(lm.read_blif(raw))
        if candidate.inputs != self.original.inputs or candidate.outputs != self.original.outputs:
            raise ValueError('area stop ordered boundary changed')
        check = check_relation(candidate, self.allowed)
        self.checks += 1
        self.check_seconds += time.perf_counter()-tick
        if candidate.cost < self.bound:
            raise ValueError('physical candidate contradicts area lower bound')
        elapsed = time.perf_counter()-self.started
        if candidate.cost < self.best:
            self.best = candidate.cost
            self.best_valid_gain_s = elapsed
            if self.first_valid_gain_s is None:
                self.first_valid_gain_s = elapsed
        if candidate.cost == self.bound and (self.deadline is None or time.perf_counter() < self.deadline):
            candidate.write(self.directory/'area_bound_candidate.blif')
            self.stopped = True
            dump(self.directory/'area_bound_certificate.json', dict(
                status='LOWER_BOUND_MATCHED', scope=self.scope, scope_sha256=self.scope_hash,
                proof=self.proof, candidate_metrics=candidate.metrics(), local_check=check,
                reached_s=time.perf_counter()-self.started,
                claim='fixed-boundary scalar-L1 area only; no global/depth optimality claim'))
        return self.stopped

    def document(self):
        return dict(enabled=self.enabled, lower_bound=self.bound, scope=self.scope,
            scope_sha256=self.scope_hash, proof=self.proof, reached=self.stopped,
            stop_reason='area_lower_bound' if self.stopped else 'NOT_REACHED' if self.enabled else 'OUTSIDE_AREA_STOP_DOMAIN',
            first_valid_gain_s=self.first_valid_gain_s, best_valid_gain_s=self.best_valid_gain_s,
            time_return_s=time.perf_counter()-self.started, candidate_checks=self.checks,
            candidate_check_s=self.check_seconds)
