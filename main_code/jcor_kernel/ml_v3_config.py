"""Explicit V3 configuration; ordinary V2 defaults are untouched."""
from dataclasses import asdict, dataclass, fields
import math


@dataclass(frozen=True)
class V3Config:
    external_po_reuse: bool = False
    external_po_pool_limit: int = 4
    external_po_seconds: float = .05
    solver_policy: str = 'hybrid'
    objective: str = 'record-size'
    optimization_budget: float = 1800.0
    verification_budget: float = 600.0
    window_seconds: float = 10.0
    care_seconds: float = 2.0
    replay_seconds: float = 2.0
    cec_seconds: float = 45.0
    max_attempts: int = 64
    max_variants: int = 2
    max_q: int = 8
    max_leaves: int = 9
    max_roots: int = 4
    retry_tiers: int = 2
    seed: int = 0
    heuristic_fraction: float = 0.6  # hybrid's H/X split
    sa_fraction: float = 0.6         # H's SA/postprocessing split
    m2_exact_h: bool = True
    m2_cover: bool = False
    retained_care: bool = False
    m6_ordered_root: bool = True
    m6_overlap: bool = True
    m6_root_support: bool = True
    m3_repair: bool = True
    m3_output_reuse: bool = True
    m5_output_reuse: bool = False
    fp: bool = True
    subst: bool = True
    odc_m5: bool = True
    m6_mode: str = 'stall'
    cluster_rebuild: bool = False
    shared_mode: str = 'auto'  # enabled: resolve global or bounded local shared-family
    shared_bound: tuple[int, ...] | None = None
    auto_max_bound: int = 3
    top_windows: int = 5
    top_bounds: int = 12
    solver_seconds: float = 1.0
    area_prefilter: bool = True
    area_bound_stop: bool = False
    verify_normalization: bool = True
    canonical_seconds: float = 45.0
    end_to_end_limit: float | None = None
    abc: str = 'yosys-abc'
    golden_match: str = 'names'
    search_scope: str = 'windows'  # existing controller is unchanged
    core_enhanced: bool = False
    whole_stages: str = 'native,restore,one-H,global'
    whole_stage_weights: str = '2,3,2,3'
    whole_max_stall: int = 1000000
    whole_escape_stall: int = 250
    whole_joint_policy: str = 'coupled'
    whole_retained_quick_seconds: float = .3
    whole_retained_retry_seconds: float = 3.
    whole_retained_ordered: bool = False
    whole_global_recovery_seconds: float = 15.
    whole_global_solve_seconds: float = 30.
    whole_global_candidates: int = 24
    whole_global_grow: bool = False
    whole_global_cegis: bool = False
    whole_global_scope: str = 'family'
    window_size_policy: str = 'legacy'
    window_size_weights: str = '0.70,0.25,0.05'
    window_small_max: int = 3
    window_medium_max: int = 5
    window_retry_scale: float = 2.
    window_core_enhanced: bool = False
    window_domain: str = 'small'
    window_process_isolation: bool = False
    cec_backend: str = 'local'
    cec_remote_host: str = 'user@cec-server'
    cec_remote_identity: str = '~/.ssh/id_rsa'
    cec_remote_root: str = '/path/to/cec_queue'
    cec_remote_python: str = 'python3'
    cec_remote_cores: int = 4

    def validate(self):
        if type(self.external_po_reuse) is not bool or type(self.external_po_pool_limit) is not int or not 1<=self.external_po_pool_limit<=8:
            raise ValueError("invalid external PO settings")
        if not isinstance(self.external_po_seconds,(int,float)) or isinstance(self.external_po_seconds,bool) or not math.isfinite(self.external_po_seconds) or self.external_po_seconds<=0:
            raise ValueError("invalid external PO extraction budget")
        if self.external_po_reuse and (self.search_scope!="windows" or self.solver_policy!="heuristic"):
            raise ValueError("PO resources currently require window heuristic mode")
        if self.external_po_reuse and (self.window_core_enhanced or self.cluster_rebuild or self.shared_mode!="off"):
            raise ValueError("first PO experiment isolates native M2/M3/M5/M6 + FP/ODC; advanced whole/shared paths must be off")
        if self.cec_backend not in ('local', 'ssh'):
            raise ValueError('cec_backend must be local or ssh')
        if type(self.cec_remote_cores) is not int or not 1 <= self.cec_remote_cores <= 24:
            raise ValueError('cec_remote_cores must be 1..24')
        for name in ('cec_remote_host','cec_remote_identity','cec_remote_root','cec_remote_python'):
            value = getattr(self,name)
            if not isinstance(value,str) or not value or any(c in value for c in '\n\r\0'):
                raise ValueError(f'invalid {name}')
        if self.cec_remote_host.startswith('-'):
            raise ValueError('invalid remote host')
        if self.cec_backend == 'ssh':
            import re
            for name in ('cec_remote_root','cec_remote_python'):
                if not re.fullmatch(r'/[A-Za-z0-9_./-]+',getattr(self,name)) or '..' in getattr(self,name).split('/'):
                    raise ValueError(f'{name} must be a simple absolute server path')
        self.size_probabilities()
        if self.window_size_policy != 'legacy' and self.search_scope != 'windows':
            raise ValueError('window size policies require search_scope=windows')
        if self.window_core_enhanced and self.search_scope != 'windows':
            raise ValueError('window_core_enhanced requires search_scope=windows')
        if type(self.window_small_max) is not int or type(self.window_medium_max) is not int or not 2 <= self.window_small_max < self.window_medium_max:
            raise ValueError('window thresholds must be integers with 2 <= small < medium')
        if self.window_size_policy != 'legacy' and self.window_medium_max >= self.max_q:
            raise ValueError('three size tiers require medium threshold below max_q')
        if isinstance(self.window_retry_scale, bool) or not isinstance(self.window_retry_scale,(int,float)) or not math.isfinite(self.window_retry_scale) or not 1 <= self.window_retry_scale <= 2:
            raise ValueError('window_retry_scale must be between 1 and 2')
        if self.search_scope not in {'windows', 'whole'}:
            raise ValueError('search_scope must be windows or whole')
        if self.core_enhanced and self.search_scope != 'whole':
            raise ValueError('core_enhanced requires search_scope=whole')
        if self.search_scope == 'whole' and self.solver_policy != 'heuristic':
            raise ValueError('whole-network MLSA requires solver_policy=heuristic')
        if self.search_scope == 'whole' and self.shared_mode == 'window':
            raise ValueError('whole-network mode cannot use window shared-family')
        self.whole_schedule()
        if self.whole_joint_policy not in {'legacy', 'coverage', 'coupled'}:
            raise ValueError('invalid whole_joint_policy')
        if self.whole_global_scope not in {'pivot', 'family', 'whole'}:
            raise ValueError('invalid whole_global_scope')
        for name in ('whole_max_stall', 'whole_escape_stall', 'whole_global_candidates'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('whole_retained_quick_seconds', 'whole_retained_retry_seconds',
                     'whole_global_recovery_seconds', 'whole_global_solve_seconds'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.solver_policy not in {'heuristic', 'exact', 'hybrid'} or self.objective not in {'record-size', 'area-depth'}:
            raise ValueError('invalid V3 policy/objective')
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(f.default, bool) and type(value) is not bool:
                raise ValueError(f'{f.name} must be a JSON boolean')
        for n in ('optimization_budget', 'verification_budget', 'window_seconds', 'care_seconds',
                  'replay_seconds', 'cec_seconds', 'canonical_seconds', 'solver_seconds'):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f'{n} must be finite and nonnegative')
        for n in ('max_attempts', 'max_variants', 'max_q', 'max_leaves', 'max_roots', 'retry_tiers', 'seed',
                  'auto_max_bound', 'top_windows', 'top_bounds'):
            v = getattr(self, n)
            if type(v) is not int or v < 0:
                raise ValueError(f'{n} must be a nonnegative integer')
        if self.window_domain not in ('small','large-heuristic'):
            raise ValueError('window_domain must be small or large-heuristic')
        caps=(8,9,4) if self.window_domain=='small' else (400,16,300)
        if self.window_domain=='large-heuristic' and (self.search_scope!='windows' or self.solver_policy!='heuristic'):
            raise ValueError('large windows require search_scope=windows and solver_policy=heuristic')
        if not 2 <= self.max_q <= caps[0] or not 1 <= self.max_leaves <= caps[1] or not 1 <= self.max_roots <= caps[2] or not 1 <= self.retry_tiers <= 2 or self.max_variants > 2:
            raise ValueError(f'window domain caps q/leaves/roots={caps}; retry_tiers=1..2, variants<=2')
        for name in ('heuristic_fraction', 'sa_fraction'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError('fractions must be finite numbers in [0,1]')
        if self.end_to_end_limit is not None and (isinstance(self.end_to_end_limit, bool) or
                not math.isfinite(self.end_to_end_limit) or self.end_to_end_limit <= 0):
            raise ValueError('end_to_end_limit must be finite and positive')
        if self.golden_match not in {'names', 'order'}:
            raise ValueError('golden_match must be names or explicitly selected order')
        if self.m6_mode not in {'off', 'stall'} or self.shared_mode not in {'off', 'global', 'window', 'auto'}:
            raise ValueError('invalid M6/shared-family mode')
        if self.auto_max_bound < 1 or self.top_windows < 1 or self.top_bounds < 1 or self.solver_seconds <= 0:
            raise ValueError('invalid bounded shared-family limits')
        if self.shared_mode == 'global' and not self.shared_bound:
            raise ValueError('global shared-family requires shared_bound')
        if self.shared_mode != 'global' and self.shared_bound is not None:
            raise ValueError('shared_bound requires global shared-family')
        if self.shared_bound is not None and (len(set(self.shared_bound)) != len(self.shared_bound) or
                any(type(i) is not int or i < 0 for i in self.shared_bound)):
            raise ValueError('shared_bound must contain distinct nonnegative local PI indices')
        return self

    def size_probabilities(self):
        if self.window_size_policy not in {'legacy','small','medium','large','mixed'}:
            raise ValueError('invalid window_size_policy')
        if not isinstance(self.window_size_weights,str):
            raise ValueError('window_size_weights must be a three-number string')
        try:
            values=[float(v) for v in self.window_size_weights.split(',')]
        except ValueError as exc:
            raise ValueError('invalid window_size_weights') from exc
        if len(values)!=3 or any(not math.isfinite(v) or v<0 for v in values) or not 0<sum(values)<float('inf'):
            raise ValueError('window weights need three finite nonnegative numbers with positive sum')
        if self.window_size_policy in {'small','medium','large'}:
            return tuple(float(self.window_size_policy==n) for n in ('small','medium','large'))
        return tuple(v/sum(values) for v in values)

    def whole_schedule(self):
        if not isinstance(self.whole_stages, str) or not isinstance(self.whole_stage_weights, str):
            raise ValueError('whole stage names and weights must be comma-separated strings')
        names = self.whole_stages.split(',')
        try:
            weights = [float(v) for v in self.whole_stage_weights.split(',')]
        except ValueError as exc:
            raise ValueError('invalid whole stage weights') from exc
        if len(names) != len(weights) or len(names) != len(set(names)) or not names or any(
                n not in {'native', 'joint', 'restore', 'one-H', 'global'} for n in names) or any(
                not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError('whole stages need distinct legal names and matching positive weights')
        return list(zip(names, weights))

    @classmethod
    def from_dict(cls, document):
        unknown = set(document) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'unknown V3 configuration fields: {sorted(unknown)}')
        document = dict(document)
        if document.get('shared_mode') == 'on':
            document['shared_mode'] = 'auto'
        if document.get('shared_bound') is not None:
            document['shared_bound'] = tuple(document['shared_bound'])
        return cls(**document).validate()

    def document(self):
        return asdict(self)
