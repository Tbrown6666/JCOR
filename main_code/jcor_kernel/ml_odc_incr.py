"""Incremental TFO (transitive-fanout) resimulation and exact ODC observability.

Why this exists
---------------
Exhaustive contextual substitution needs, for every pivot ``v``, the set of rows
on which changing ``v`` can actually reach a primary output:

    C_v = OR over PO p of ( p(X; v as-is)  XOR  p(X; v flipped) )

Since ``v(X)`` is one bit per row, "v flipped" is just ``v ^ full_mask``, so
``C_v`` costs one bitvector flip plus a resimulation of ``v``'s transitive
fanout -- no per-candidate whole-network evaluation.

The same ``C_v`` is the exact care set for ODC-aware resupport
(``pivot_care = spec_care & C_v``), which is why a single engine backs both the
separable stage-1 substitution scan and the general ODC-M5 search.

The flip argument is exact, not an approximation: for a fixed input row the
original network has ``v(X)`` either 0 or 1, and flipping it yields precisely
the opposite case, so ``original_PO XOR flipped_PO`` equals
``N(v=0) XOR N(v=1)`` on that row.

``self_check`` re-derives the same quantity by building the flipped network and
running a full ``ml.evaluate``; the tests assert equality on every pivot.
"""

from __future__ import annotations

from . import multilevel_sa as ml


def _observation_value(state, values, observation, full, n) -> int:
    """Value bitset of an observation set (consistent sets only)."""
    v = 0
    for sig in range(1 << len(observation)):
        group = full
        for pos, ref in enumerate(observation):
            bits = values[ref[1]] if ref[0] == "pi" else values[n + ref[1]]
            group &= bits if (sig >> pos) & 1 else (~bits & full)
        if group:
            v |= group
    return v


class PivotCareCache:
    """Exact per-(state, pivot) observability, invalidated on any state change.

    Guards mirror ``ml_cone.ConeContext``: node count and care mask are checked
    alongside object identity, because a move may replace the state object while
    a reconstruction appends nodes to the same object.
    """

    def __init__(self, *, profile: dict | None = None):
        self.profile = profile if profile is not None else {}
        for key in ("care_computed", "care_hits", "care_invalidations",
                    "care_nodes_visited", "care_seconds"):
            self.profile.setdefault(key, 0)
        self.state = None
        self.values = None
        self.node_count = -1
        self.care_mask = None
        self._masks: dict[int, tuple[int, list[int]]] = {}
        self._tfo: dict[int, tuple[int, ...]] = {}
        self._fanout: dict[int, list[int]] | None = None

    # -- binding ---------------------------------------------------------
    def bind(self, state, values) -> None:
        if (self.state is state and self.values is values
                and self.node_count == len(state.nodes)
                and self.care_mask == state.care_mask):
            return
        if self.state is not None:
            self.profile["care_invalidations"] += 1
        self.state, self.values = state, values
        self.node_count = len(state.nodes)
        self.care_mask = state.care_mask
        self._masks.clear()
        self._tfo.clear()
        self._fanout = None

    # -- TFO -------------------------------------------------------------
    def _fanout_map(self, state):
        if self._fanout is None:
            fan: dict[int, list[int]] = {}
            for c, node in enumerate(state.nodes):
                for ref in node.fanins:
                    if ref[0] == "node":
                        fan.setdefault(ref[1], []).append(c)
            self._fanout = fan
        return self._fanout

    def tfo_of(self, state, j: int) -> tuple[int, ...]:
        """Nodes whose value can change when ``j`` changes, in index order.

        Index order is a valid evaluation order here: BLIF/MLState keeps nodes
        topologically sorted, and every element of the TFO has an index greater
        than ``j``.
        """
        cached = self._tfo.get(j)
        if cached is not None:
            return cached
        fan = self._fanout_map(state)
        seen = {j}
        stack = [j]
        while stack:
            cur = stack.pop()
            for c in fan.get(cur, ()):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        order = tuple(sorted(seen))
        self._tfo[j] = order
        return order

    # -- engine ----------------------------------------------------------
    def flip_and_observe(self, state, values, j: int):
        """Return ``(C_v, flipped_values)`` for pivot ``j``.

        ``flipped_values`` is the value vector of the network with ``j``'s truth
        table inverted; alias tests read ``value[h]`` from it so the comparison
        is made in the hypothetical state, not the original one.
        """
        n = state.n_pis
        full = ml._full_mask(state)
        flipped = list(values)
        flipped[n + j] ^= full
        for c in self.tfo_of(state, j):
            if c == j:
                continue
            node = state.nodes[c]
            fanin_values = [flipped[r[1]] if r[0] == "pi" else flipped[n + r[1]]
                            for r in node.fanins]
            flipped[n + c] = ml._node_value(node.truth, fanin_values, full)
        self.profile["care_nodes_visited"] += len(self.tfo_of(state, j))
        obs = self._po_difference(state, values, flipped, n)
        return obs, flipped

    def _po_difference(self, state, values, flipped, n) -> int:
        diff = 0
        for observation in state.outputs:
            if len(observation) == 1:
                ref = observation[0]
                old = values[ref[1]] if ref[0] == "pi" else values[n + ref[1]]
                new = flipped[ref[1]] if ref[0] == "pi" else flipped[n + ref[1]]
                diff |= old ^ new
            else:
                full = ml._full_mask(state)
                diff |= (_observation_value(state, values, observation, full, n)
                         ^ _observation_value(state, flipped, observation, full, n))
        return diff

    def pivot_care(self, state, values, j: int):
        """``(C_v, flipped_values)`` for pivot ``j`` -- the exact ODC care data.

        Both objects come from the same resimulation, so the mask and the value
        vector can never refer to different hypothetical networks.
        """
        self.bind(state, values)
        cached = self._masks.get(j)
        if cached is not None:
            self.profile["care_hits"] += 1
            return cached
        obs, flipped = self.flip_and_observe(state, values, j)
        spec = ml._full_mask(state) if state.care_mask is None else state.care_mask
        entry = (obs & spec, flipped)
        self._masks[j] = entry
        self.profile["care_computed"] += 1
        return entry


def self_check(state, values, j: int) -> bool:
    """Re-derive ``C_v`` by full evaluation of the explicitly flipped network."""
    cache = PivotCareCache()
    obs_inc, flipped_inc = cache.flip_and_observe(state, values, j)
    n = state.n_pis
    node = state.nodes[j]
    width = 1 << len(node.fanins)
    nodes = list(state.nodes)
    nodes[j] = ml.MLNode(node.fanins, (~node.truth) & ((1 << width) - 1))
    cand = ml.MLState(state.n_pis, nodes, [tuple(o) for o in state.outputs],
                      list(state.targets), input_names=state.input_names,
                      output_names=state.output_names, k=state.k,
                      care_mask=state.care_mask, meta=dict(state.meta))
    flipped_full = ml.evaluate(cand)[0]
    obs_full = cache._po_difference(state, values, flipped_full, n)
    node_ok = all(flipped_inc[n + c] == flipped_full[n + c]
                  for c in cache.tfo_of(state, j))
    return obs_inc == obs_full and node_ok
