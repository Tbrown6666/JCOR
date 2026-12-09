"""Delay-first variant of the generalized Recursive ICG-GOMFD engine.

This module implements the Phase 1 depth-primary search of the design report
(DOC/depth.tex, sections 9-10): candidate ordering, retention truncation, and
the fallback comparison all use the lexicographic ``(depth, luts, edges)``
objective instead of the area-first ``(luts, depth, edges)`` one.  The
structural spins, the functional oracle, and the QUBO masters are unchanged;
timing feasibility is enforced exclusively through the existing
``max_depth``/``remaining_depth`` budget gate.

Search semantics are unchanged from the parent class: finite beams and pSA
sampling make every result best-found, never proven optimal, and a search
failure (``RuntimeError``) means "target not reached", not infeasibility.
"""

from __future__ import annotations

from .boolean import TruthTable
from .full_synthesizer import FullRecursiveICGGOMFD, VectorCandidate
from .synthesizer import SynthesisConfig, SynthesisResult


class DelayFirstFullRecursiveICGGOMFD(FullRecursiveICGGOMFD):
    """FullRecursiveICGGOMFD with depth-primary candidate economics.

    Only the two ordering hooks are overridden:

    - ``_vector_key`` ranks candidates by ``(depth, luts, edges)``, so
      ``_retain`` truncation keeps the shallowest candidates and the
      restricted-fallback comparison in ``synthesize`` prefers the shallower
      network;
    - ``_accepts_candidate_depth`` keeps the parent's budget gate and
      additionally counts rejections in ``depth_gate_rejections``.

    The Pareto set computed by ``_retain`` is objective-order independent
    (dominance over a coordinate permutation is unchanged), so only retention
    order and truncation priority differ from the area-first engine.
    """

    def __init__(self, config: SynthesisConfig | None = None) -> None:
        super().__init__(config)
        self.depth_gate_rejections = 0

    def synthesize(self, table: TruthTable) -> SynthesisResult:
        self.depth_gate_rejections = 0
        return super().synthesize(table)

    def _vector_key(self, candidate: VectorCandidate) -> tuple[object, ...]:
        luts, depth, edges, _ = candidate.metrics
        return depth, luts, edges, tuple(candidate.roots), tuple(sorted(candidate.nodes))

    def _accepts_candidate_depth(self, candidate_depth: int, remaining_depth: int) -> bool:
        if candidate_depth <= remaining_depth:
            return True
        self.depth_gate_rejections += 1
        return False
