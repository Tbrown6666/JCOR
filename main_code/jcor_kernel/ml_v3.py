"""MLSA-v3: a single cumulative window controller and verified commit path."""
from __future__ import annotations

from collections import defaultdict, deque
from contextlib import contextmanager
import itertools
import random
from pathlib import Path
import resource
import shutil
import time

from . import lut_mffw as lm
from .lut_area_bound import strict_area_eligibility
from .mffw_runtime import window_key
from .ml_v3_config import V3Config
from .ml_v3_io import canonical_chain, cec, check_relation, dump, read, sha, ports, checked_cec_edge
from .ml_v3_solver import WindowProblem, solve_window
from .ml_v3_splice import splice_fast
from . import ml_external_signals as ext
from .ml_v3_windows import BoundedWindowIndex, RefiningReachability, inventory, window_queue, size_tier


class Budget:
    """Ownership stays here: local retries/helpers never replenish either pool."""
    def __init__(self, config, clock=time.perf_counter):
        self.config, self.clock = config, clock
        self.tick = clock()
        self.verification_s = 0.0

    def wall(self): return self.clock()-self.tick
    def optimization_used(self): return self.wall()-self.verification_s

    def hard_left(self):
        return float('inf') if self.config.end_to_end_limit is None else max(0, self.config.end_to_end_limit-self.wall())

    def opt_left(self):
        return max(0, min(self.config.optimization_budget-self.optimization_used(), self.hard_left()))

    def verify_left(self):
        return max(0, min(self.config.verification_budget-self.verification_s, self.hard_left()))

    @contextmanager
    def verifying(self):
        tick = self.clock()
        try:
            yield
        finally:
            self.verification_s += self.clock()-tick


def read_host(source, cache=None, cache_manifest=None):
    """Optional lossless production-parser cache, explicitly hash bound."""
    if cache is None and cache_manifest is None:
        return lm.read_blif(Path(source)), dict(loader='production BLIF parser')
    if cache is None or cache_manifest is None:
        raise ValueError('input-cache and cache-manifest must be supplied together')
    meta = read(cache_manifest)
    if meta['source_sha256'] != sha(source) or meta['parser_sha256'] != sha(lm.__file__) or meta['cache_sha256'] != sha(cache):
        raise ValueError('input/parser/cache hash mismatch')
    data = read(cache)
    net = lm.Network(data['inputs'], data['outputs'],
                     [lm.Gate(g['name'], tuple(g['fanins']), g['truth']) for g in data['gates']]).validate()
    if net.metrics() != meta['metrics']:
        raise ValueError('cache metrics mismatch')
    return net, dict(loader='explicit lossless production-parser cache', cache_sha256=sha(cache),
                     cache_manifest_sha256=sha(cache_manifest))


def is_better(trial, incumbent, objective):
    a, b = trial.metrics(), incumbent.metrics()
    return (a['lut_count'] < b['lut_count'] if objective == 'record-size' else
            (a['lut_count'], a['depth']) < (b['lut_count'], b['depth']))


class Controller:
    def __init__(self, config, directory, *, solver=solve_window, verifier=cec):
        self.config = config.validate()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.budget = Budget(config)
        self.solver, self.verifier = solver, verifier
        if solver is solve_window and self.config.window_process_isolation:
            from .ml_v3_isolated import isolated_window
            self.solver = isolated_window
        if verifier is cec and self.config.cec_backend == 'ssh':
            from .ml_v3_remote_cec import RemoteCEC
            self.verifier = RemoteCEC(self.config)
        self.edges, self.attempts = [], []
        self.counters, self.stage_times = defaultdict(int), defaultdict(float)
        self.changes, self.epoch, self.first_gain = 0, 0, None
        self.golden_hash = None
        self.canonical_expected = None
        self.canonical_failed = False
        self.cpu0 = resource.getrusage(resource.RUSAGE_SELF)
        self.child0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.size_rng = random.Random(config.seed+0x53495A45)
        self.size_stats = {}
        self.po_index=None
        self.protected_po=set()

    def verify(self, before, after, log, seconds, *, match='names'):
        cap = min(seconds, self.config.cec_seconds, self.budget.verify_left())
        with self.budget.verifying():
            proof = self.verifier(before, after, log, cap, match=match, abc=self.config.abc)
        proof.update(from_file=str(Path(before).resolve()), to_file=str(Path(after).resolve()))
        if proof['status'] == 'PASS':
            self.edges.append(proof)
        return proof

    def skip(self, window, care, reason, evidence=None):
        with (self.directory / 'skip_events.jsonl').open('a') as stream:
            stream.write(__import__('json').dumps(dict(host_hash=self.host_hash, epoch=self.epoch,
                pivot=window.pivot, members=sorted(window.members), roots=window.roots,
                leaves=window.leaves, care_hex=hex(care), reason=reason, evidence=evidence))+'\n')

    def commit(self, problem, result, window, attempt):
        """Every source uses the same local check/recount/splice/host CEC gate."""
        if problem.host_hash != self.host_hash or problem.epoch != self.epoch:
            raise ValueError('stale window problem cannot commit to a new host')
        row = dict(accepted=False, local_check='NOT_RUN', host_cec=dict(status='NOT_RUN'))
        candidate = lm.normalize(lm.read_blif(attempt / 'local_candidate.blif'))
        if (not problem.external_signals and candidate.inputs != list(problem.leaves)) or candidate.outputs != list(problem.roots):
            raise ValueError('commit candidate changed ordered boundary')
        row['local_check'] = ext.check_candidate(candidate,problem) if problem.external_signals else check_relation(candidate, problem.allowed())
        st = time.perf_counter()
        trial = ext.splice(self.net,window,candidate,problem.care,problem.external_signals) if problem.external_signals else splice_fast(self.net, window, candidate, problem.care)
        trial.write(attempt / 'whole.blif')
        self.net.write(attempt / 'before.blif')
        row.update(whole_metrics=trial.metrics(), whole_sha256=sha(attempt / 'whole.blif'),
                   parent_host_hash=self.host_hash, candidate_hash=sha(attempt / 'local_candidate.blif'))
        self.stage_times['splice_normalize_export'] += time.perf_counter()-st
        if not is_better(trial, self.net, self.config.objective):
            row['skip_host_reason'] = 'normalized whole-network objective does not improve'
            return row
        if self.budget.opt_left() <= 0 or self.budget.verify_left() <= 0:
            row['skip_host_reason'] = 'shared optimization or verification budget exhausted'
            return row
        proof = self.verify(attempt / 'before.blif', attempt / 'whole.blif', attempt / 'host_cec.log', self.config.cec_seconds)
        row['host_cec'] = proof
        if proof['status'] != 'PASS':
            return row
        # Freeze before publishing the incumbent. Never overwrite another gain.
        frozen = self.directory / 'frozen' / f'{trial.cost}__{row["whole_sha256"][:16]}__{self.changes:04d}'
        frozen.parent.mkdir(exist_ok=True)
        shutil.copytree(attempt, frozen)
        row.update(accepted=True, accepted_by=result.source, operator=result.operator,
                   host_verified_time_s=self.budget.wall(), frozen=str(frozen))
        dump(frozen / 'FROZEN.json', dict(never_overwrite=True, **row))
        self.net, self.host_hash = trial, row['whole_sha256']
        self.protected_po.update(n for n in candidate.inputs if n not in problem.leaves)
        self.changes += 1
        self.epoch += 1
        if self.first_gain is None:
            self.first_gain = row['host_verified_time_s']
        self.save('RUNNING')  # publish an already host-verified incumbent immediately
        return row

    def save(self, stop):
        self.net.write(self.directory / 'best.pending.blif')
        (self.directory / 'best.pending.blif').replace(self.directory / 'best.blif')
        final_hash = sha(self.directory / 'best.blif')
        canonical = canonical_chain(self.golden_hash, self.baseline_hash, final_hash, self.edges, self.canonical_expected)
        if self.canonical_failed:
            canonical = 'FAIL'
        u, child = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        r = dict(algorithm='ml-sa-v3', solver_policy=self.config.solver_policy, objective=self.config.objective,
                 stop_status=stop, initial_luts=self.initial, final_luts=self.net.cost,
                 delta=self.net.cost-self.initial, depth=self.net.metrics()['depth'], changes=self.changes,
                 source_sha256=self.source_hash, baseline_sha256=self.baseline_hash, final_sha256=final_hash,
                 lineage=self.lineage, local_check='PASS' if self.changes else 'NOT_RUN',
                 host_cec='PASS' if self.changes else 'UNCHANGED', normalization_check=self.normalization,
                 canonical_verification=canonical, golden_sha256=self.golden_hash,
                 wall_s=self.budget.wall(), optimizer_wall_s=self.budget.optimization_used(),
                 verification_wall_s=self.budget.verification_s,
                 self_cpu_s=u.ru_utime+u.ru_stime-self.cpu0.ru_utime-self.cpu0.ru_stime,
                 child_cpu_s=child.ru_utime+child.ru_stime-self.child0.ru_utime-self.child0.ru_stime,
                 peak_memory_kib=u.ru_maxrss, first_host_verified_gain_s=self.first_gain,
                 attempts=self.attempts, counters=dict(self.counters), stage_wall_s=dict(self.stage_times),
                 window_size_stats=self.size_stats,
                 reachability_stats=getattr(getattr(self, 'reach', None), 'stats', {}),
                 index_stats=getattr(getattr(self, 'index', None), 'stats', {}))
        dump(self.directory / 'proof_chain.json', dict(canonical_sha256=self.golden_hash,
             source_sha256=self.source_hash, baseline_sha256=self.baseline_hash,
             final_sha256=final_hash, canonical_verification=canonical, expected_correspondence=self.canonical_expected, edges=self.edges))
        dump(self.directory / 'result.json', r)
        return r

    def run(self, source, *, golden=None, cache=None, cache_manifest=None, proof_chain=None):
        source = Path(source)
        self.source_hash = sha(source)
        self.lineage = dict(start_file=str(source.resolve()), start_sha256=self.source_hash,
                            prior_chain=None, prior_algorithm='UNKNOWN')
        preparation_tick = time.perf_counter()
        original, loader = read_host(source, cache, cache_manifest)
        self.net = lm.normalize(original)
        self.net.write(self.directory / 'start.blif')
        self.baseline_hash = self.host_hash = sha(self.directory / 'start.blif')
        self.initial = self.net.cost
        self.stage_times['parse_normalize_export'] = time.perf_counter()-preparation_tick
        self.normalization = dict(status='NOT_RUN')
        package = Path(__file__).parent
        from .ml_root_completion import CONFIG as completion
        import inspect
        from . import multilevel_sa, ml_pipeline, ml_single_rebuild, ml_ordered_rebuild, ml_overlap_rebuild
        protocol = dict(config=self.config.document(), loader=loader,
                        source_hashes={p.name:sha(p) for p in package.glob('*.py')},
                        sa_defaults={k:v.default for k,v in inspect.signature(multilevel_sa.optimize).parameters.items()
                                     if k != 'state'}, pipeline_defaults=ml_pipeline.PipelineConfig().__dict__,
                        root_completion=completion, m2_limits=ml_single_rebuild.CONFIG,
                        python=__import__('sys').version,
                        python_executable=__import__('sys').executable,
                        python_executable_sha256=sha(__import__('sys').executable),
                        environment={k:__import__('os').environ.get(k) for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
                        ordered_m6_limits=ml_ordered_rebuild.CONFIG, overlap_m6_limits=ml_overlap_rebuild.CONFIG,
                        windows='bounded native closure, round-robin buckets, full refresh after commit',
                        care='scalar L1; unknown rows remain care', encoding='complete <=q LUT6 DAG',
                        canonical_policy='only hash/port/log-bound complete whole-network CEC edges')
        # The exact dependency is loaded only when that local policy uses it.
        try:
            import pysat, pysolvers
            protocol.update(pysat_version=pysat.__version__, solver_binary_sha256=sha(pysolvers.__file__))
        except ImportError:
            protocol['pysat_version'] = 'UNAVAILABLE'
        abc_path = shutil.which(self.config.abc)
        protocol.update(abc_path=abc_path, abc_sha256=sha(abc_path) if abc_path else None)
        dump(self.directory / 'protocol.json', protocol)
        if self.config.verify_normalization:
            self.normalization = self.verify(source, self.directory / 'start.blif',
                                             self.directory / 'normalization_cec.log', self.config.cec_seconds)
            if self.normalization['status'] == 'FAIL':
                self.net = original
                self.initial = original.cost
                return self.save('NORMALIZATION_FAIL')
        if golden is not None:
            self.golden_hash = sha(golden)
            gp, hp = ports(golden), ports(self.directory / 'start.blif')
            self.canonical_expected = [[(n,n) for n in p] for p in gp] if self.config.golden_match == 'names' else [list(zip(a,b)) for a,b in zip(gp,hp)]
        if proof_chain is not None:
            ledger = read(proof_chain)
            if ledger['canonical_sha256'] not in (None, self.golden_hash) or ledger['final_sha256'] != self.source_hash:
                raise ValueError('resume proof-chain anchor/starting-host hash mismatch')
            if ledger.get('canonical_verification') == 'FAIL':
                raise ValueError('cannot resume a failed canonical chain')
            for edge in ledger['edges']:
                if edge.get('status') != 'PASS':
                    continue
                if checked_cec_edge(edge) is None:
                    raise ValueError('resume proof-chain evidence/endpoint/port correspondence changed')
            prior_canonical = canonical_chain(self.golden_hash, self.source_hash, self.source_hash, ledger['edges'], self.canonical_expected)
            self.edges.extend(ledger['edges'])
            self.lineage.update(prior_chain=str(Path(proof_chain).resolve()), prior_chain_sha256=sha(proof_chain), prior_algorithm='ml-sa-v3', prior_canonical=prior_canonical)
        if golden is not None and self.config.canonical_seconds > 0:
            self.canonical_baseline = self.verify(golden, self.directory / 'start.blif',
                self.directory / 'canonical_baseline_cec.log', self.config.canonical_seconds,
                match=self.config.golden_match)
            if self.canonical_baseline['status'] == 'FAIL':
                self.canonical_failed = True
                self.normalization['canonical_baseline'] = self.canonical_baseline
                return self.save('CANONICAL_FAIL')
        if self.config.search_scope == 'whole':
            from .ml_v3_whole import run_whole
            return run_whole(self)
        self.index = BoundedWindowIndex(self.net, self.config)
        self.reach = RefiningReachability(self.net)
        queue = window_queue(inventory(self.net, self.index),self.config,self.size_rng,self.size_stats)
        initial_windows, stage, cache, irreducible = len(queue), 0, set(), set()
        self.save('RUNNING')
        try:
            while self.budget.opt_left() > 0 and len(self.attempts) < self.config.max_attempts:
                if not queue:
                    stage += 1
                    if stage >= self.config.retry_tiers:
                        break
                    queue = window_queue(inventory(self.net, self.index),self.config,self.size_rng,self.size_stats)
                    if not queue:
                        break
                w, kind = queue.popleft()
                if self.config.window_size_policy != 'legacy':
                    with (self.directory/'window_selections.jsonl').open('a') as stream:
                        stream.write(__import__('json').dumps(dict(epoch=self.epoch,retry_tier=stage,
                            host_hash=self.host_hash,pivot=w.pivot,old_luts=w.old_luts,
                            **queue.last_selection))+'\n')
                self.counters['considered'] += 1
                local = lm.local_network(self.net, w)
                tick = time.perf_counter()
                care, complete = self.reach.mask(w, min(self.config.care_seconds*(stage+1), self.budget.opt_left()))
                self.stage_times['care'] += time.perf_counter()-tick
                if self.budget.opt_left() <= 0:
                    break
                external_signals=()
                if self.config.external_po_reuse:
                    if w.members & self.protected_po:
                        self.counters['protected_po_window_skip']+=1
                        continue
                    tick=time.perf_counter()
                    if self.po_index is None or self.po_index.host is not self.net:
                        self.po_index=ext.POIndex(self.net)
                    external_signals,pool=self.po_index.pool(w,limit=self.config.external_po_pool_limit,
                        seconds=min(self.config.external_po_seconds,self.budget.opt_left()))
                    self.stage_times['external_po_pool']+=time.perf_counter()-tick
                    with (self.directory/'external_pool_events.jsonl').open('a') as stream:
                        stream.write(__import__('json').dumps(dict(epoch=self.epoch,host_hash=self.host_hash,
                            pivot=w.pivot,members=sorted(w.members),leaves=w.leaves,roots=w.roots,
                            **pool,signals=[e.document() for e in external_signals]))+'\n')
                decision = (dict(run=True,status='EXTERNAL_DOMAIN_OLD_BOUND_DISABLED') if external_signals else
                    strict_area_eligibility(local, care, objective=self.config.objective, model='L1') if self.config.area_prefilter else dict(run=True, status='DISABLED'))
                if not decision['run']:
                    self.counters['sound_prefilter_skip'] += 1
                    self.skip(w, care, 'fixed-boundary L1 strict-area lower bound', decision)
                    continue
                levels = dict.fromkeys(self.net.inputs, 0)
                for g in self.net.gates:
                    levels[g.name] = max((levels[f] for f in g.fanins), default=0)+int(lm.charged(g))
                problem = WindowProblem.capture(self.net, w, care, complete, levels, self.host_hash, self.epoch,external_signals=external_signals)
                domain = problem.area_domain()
                key = window_key(local, care, (self.config.document(), stage, problem.arrivals,tuple((e.host_id,hex(e.value)) for e in external_signals)))
                if key in cache or (domain in irreducible and self.config.objective == 'record-size'):
                    self.counters['cache_skip'] += 1
                    self.skip(w, care, 'same-attempt cache' if key in cache else 'fixed-model area UNSAT', dict(key=key, domain=domain))
                    continue
                attempt = self.directory / f'attempt_{len(self.attempts):04d}'
                tick = time.perf_counter()
                retry_factor = 1 if stage==0 else self.config.window_retry_scale
                result = self.solver(problem, self.config, min(self.config.window_seconds*retry_factor, self.budget.opt_left()),
                                     attempt, seed=self.config.seed+stage, area_irreducible=domain in irreducible)
                cache.add(key)
                if result.area_status == 'UNSAT':
                    irreducible.add(domain)  # only this exact boundary/care/area model
                row = dict(**problem.document(), kind=kind, stage=stage, prefilter=decision,
                           search_s=time.perf_counter()-tick, **result.document(), accepted=False)
                if self.config.window_size_policy != 'legacy':
                    row['size_tier']=size_tier(w.old_luts,self.config)
                self.attempts.append(row)
                self.stage_times['local_search'] += row['search_s']
                self.counters[result.status] += 1
                if result.source is not None:
                    row.update(self.commit(problem, result, w, attempt))
                dump(attempt / 'result.json', row)
                if row['accepted']:
                    tick = time.perf_counter()
                    self.index.update(self.net)
                    self.reach.update(self.net)
                    fresh = inventory(self.net, self.index)
                    near = [x for x in fresh if (x[0].members | set(x[0].leaves)) & (w.members | set(w.roots))]
                    far = [x for x in fresh if x not in near]
                    queue = window_queue(fresh,self.config,self.size_rng,self.size_stats)
                    stage = 0
                    self.stage_times['index_refresh'] += time.perf_counter()-tick
                self.save('RUNNING')
            stop = ('BUDGET' if self.budget.opt_left() <= 0 else 'ATTEMPT_LIMIT' if len(self.attempts) >= self.config.max_attempts else
                    'NO_ELIGIBLE_WINDOWS' if initial_windows == 0 else 'NO_MORE_IN_CONFIG')
            return self.save(stop)
        finally:
            self.reach.close()


def run(source, directory, config=None, **kwargs):
    return Controller(config or V3Config(), directory).run(source, **kwargs)
