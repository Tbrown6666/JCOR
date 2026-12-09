"""Shared feasible-structure constructors for all structural masters.

Every master that searches the joint decomposition space needs starts that
already satisfy the hard structural rules (nonempty used macros, K-bounded
composition fanins, essential-input reachability).  These helpers were
originally private to ``StructuralSAMaster``; they are extracted here so the
enumerated-pool mode (exact-beam) can inject the same information-preserving
structures into its candidate pool instead of relying on proxy order alone.
"""
from __future__ import annotations

from .boolean import assignment_bit
from .master import GeneralStructuralDecision, support_lower_bound


def build_decision(
    variables: tuple[str, ...],
    supports: list[set[str]],
    direct_sets: list[set[str]],
    output_macros: list[set[int]],
    k: int,
) -> GeneralStructuralDecision:
    """Compact away empty/unused macros and canonically order the survivors.

    A macro whose support was emptied (or which no output references) is
    dissolved here; its incidences drop with it.
    """
    used = {r for macros in output_macros for r in macros if supports[r]}
    order = sorted(used, key=lambda r: (tuple(sorted(supports[r])),))
    remap = {old: new for new, old in enumerate(order)}
    compact_supports = tuple(tuple(sorted(supports[old])) for old in order)
    compact_macros = tuple(
        tuple(sorted(remap[r] for r in macros if r in remap)) for macros in output_macros
    )
    compact_direct = tuple(tuple(sorted(direct)) for direct in direct_sets)
    proxy = sum(
        support_lower_bound(len(support), k) for support in compact_supports
    )
    return GeneralStructuralDecision(
        variables, compact_supports, compact_direct, compact_macros, proxy
    )


def is_structurally_valid(
    decision: GeneralStructuralDecision,
    essential_supports: tuple[tuple[str, ...], ...],
    k: int,
) -> bool:
    """Hard structural rules: used nonempty macros, K-bounded fanins, reachability."""
    used = {r for macros in decision.output_macros for r in macros}
    for r, support in enumerate(decision.supports):
        if not support or r not in used:
            return False
    for o, essential in enumerate(essential_supports):
        if len(decision.direct_sets[o]) + len(decision.output_macros[o]) > k:
            return False
        observed = set(decision.direct_sets[o])
        for r in decision.output_macros[o]:
            observed.update(decision.supports[r])
        if not set(essential).issubset(observed):
            return False
    return True


def constructive_start(
    variables: tuple[str, ...],
    essential_supports: tuple[tuple[str, ...], ...],
    k: int,
    macro_slots: int,
    variant: int = 0,
    force_shared: bool = False,
    trim: bool = True,
) -> GeneralStructuralDecision:
    """Full-support warm start: the information-preserving constructive family.

    Every oversized output (|S_o| > K) receives a macro holding its entire
    essential support — information-preserving, so the Oracle almost always
    accepts it; annealing/search then *removes* inputs, looking for factorable
    groupings.  ``variant`` rotates the direct sets for diversity,
    ``force_shared`` merges all oversized outputs into one union macro, and
    ``trim`` shrinks macros to K inputs where every removed input stays
    reachable.
    """
    large = [o for o, support in enumerate(essential_supports) if len(support) > k]
    separate = bool(large) and len(large) <= macro_slots and not force_shared
    supports: list[set[str]] = []
    output_macros: list[set[int]] = [set() for _ in essential_supports]
    if separate:
        for o in large:
            supports.append(set(essential_supports[o]))
            output_macros[o].add(len(supports) - 1)
    elif large:
        supports.append(set().union(*(set(essential_supports[o]) for o in large)))
        for o in large:
            output_macros[o].add(0)
    direct_sets: list[set[str]] = []
    for o, support in enumerate(essential_supports):
        if o not in large:
            direct_sets.append(set(support))
            continue
        width = min(k - 1, len(support) - 1)
        shift = (variant * (2 * o + 1) + o) % len(support)
        rotated = tuple(support[shift:]) + tuple(support[:shift])
        direct_sets.append(set(rotated[:width]))
        if not separate:
            output_macros[o].add(0)
    if trim:
        for r, macro_support in enumerate(supports):
            if len(macro_support) <= k:
                continue
            used_by = [o for o, macros in enumerate(output_macros) if r in macros]
            removable = [
                name
                for name in sorted(macro_support)
                if all(
                    name not in essential_supports[o]
                    or name in direct_sets[o]
                    or any(
                        s != r and name in supports[s] and s in output_macros[o]
                        for s in range(len(supports))
                    )
                    for o in used_by
                )
            ]
            shift = variant % len(removable) if removable else 0
            removable = removable[shift:] + removable[:shift]
            for name in removable[: len(macro_support) - k]:
                macro_support.discard(name)
    return build_decision(variables, supports, direct_sets, output_macros, k)


def _consistent_under_pins(
    targets,
    direct_sets: list[set[str]],
    supports: list[set[str]],
    output_macros: list[set[int]],
    fixed: dict[int, object],
) -> list[int]:
    """Indices of outputs whose target is not constant on an observation group."""
    variables = tuple(sorted(set().union(*(set(t.variables) for t in targets))))
    n = len(variables)
    bad: list[int] = []
    for o, target in enumerate(targets):
        seenm: dict[tuple[int, ...], int] = {}
        for v in range(1 << n):
            assignment = {
                name: assignment_bit(v, n, pos) for pos, name in enumerate(variables)
            }
            signature = tuple(assignment[name] for name in direct_sets[o]) + tuple(
                fixed[r].value_for(assignment) for r in sorted(output_macros[o])
            )
            value = target.value_for(assignment)
            previous = seenm.get(signature)
            if previous is None:
                seenm[signature] = value
            elif previous != value:
                bad.append(o)
                break
    return bad


def reuse_constructive_start(
    variables: tuple[str, ...],
    essential_supports: tuple[tuple[str, ...], ...],
    k: int,
    macro_slots: int,
    targets=None,
) -> GeneralStructuralDecision:
    """Reuse-aware constructive start.

    The reuse source pool is R = {o : 1 < |E_o| <= K} — outputs that a single
    K-LUT can realize, so a macro slot holding S_r = E_o costs nothing extra
    and other outputs can reuse the pinned function for free.  Sources are
    ranked by reuse value (how many other outputs' essential supports contain
    E_o), tie-broken by smaller support — NOT by smallest support alone, which
    would overfit to tiny corners of the output space.

    Oversized outputs (|E_o| > K) absorb contained reuse macros first and fall
    back to the information-preserving full-support treatment (separate macros
    when slots allow, one union macro otherwise), exactly like
    ``constructive_start``.
    """
    n_out = len(essential_supports)
    essential_sets = [set(s) for s in essential_supports]

    def reuse_value(o: int) -> int:
        return sum(
            1 for o2 in range(n_out) if o2 != o and essential_sets[o] <= essential_sets[o2]
        )

    pool = [o for o in range(n_out) if 1 < len(essential_sets[o]) <= k]
    pool.sort(key=lambda o: (-reuse_value(o), len(essential_sets[o]), o))
    chosen = pool[:macro_slots]
    supports: list[set[str]] = [set(essential_sets[o]) for o in chosen]

    need_full: list[int] = []
    direct_sets: list[set[str]] = []
    output_macros: list[set[int]] = []
    for o in range(n_out):
        remaining = set(essential_sets[o])
        macros: set[int] = set()
        if len(remaining) > k:
            need_full.append(o)
            direct_sets.append(set())
            output_macros.append(set())
            continue
        direct_sets.append(remaining)
        output_macros.append(macros)

    # Oversized outputs keep an information-preserving full/union macro as
    # their coverage backbone; reuse macros they reference are pure extra
    # observation channels (never needed for reachability, always safe for
    # consistency since they only refine the observation partition).
    if need_full:
        separate = len(need_full) + len(chosen) <= macro_slots
        backbone_index: dict[int, int] = {}
        if separate:
            for o in need_full:
                supports.append(set(essential_sets[o]))
                backbone_index[o] = len(supports) - 1
        else:
            union = set().union(*(essential_sets[o] for o in need_full))
            supports.append(union)
            for o in need_full:
                backbone_index[o] = len(supports) - 1
        for o in need_full:
            macros = {backbone_index[o]}
            remaining = set(essential_sets[o])
            # Reference reuse macros whose support is contained in E_o as
            # extra observation channels, budget permitting.
            for r in range(len(chosen)):
                if chosen[r] == o or not supports[r] <= essential_sets[o]:
                    continue
                if len(macros) + 1 > k - 1:  # keep at least one direct slot
                    break
                macros.add(r)
            width = k - len(macros)
            direct_sets[o] = set(tuple(sorted(remaining))[:width])
            output_macros[o] = macros

    # Pin-aware repair: with the intended pins (H_r = the source output's
    # function), an output is inconsistent when its directs + macro values
    # cannot distinguish two input rows the target separates.  Split those
    # observation groups by adding the missing essential variables as
    # directs, then by referencing further reuse macros, while fanin budget
    # remains.  Runs only when the structure is fully pinnable (no free
    # union/separate macros) and target functions are available.
    if targets is not None and chosen and not need_full:
        from .boolean import BooleanFunction  # local: avoid import cycle at module load

        fixed: dict[int, object] = {}
        for r, o_src in enumerate(chosen):
            function = targets[o_src]
            support = tuple(sorted(supports[r]))
            width = len(support)
            fixed[r] = BooleanFunction(
                support,
                tuple(
                    function.value_for(
                        {
                            name: assignment_bit(pattern, width, pos)
                            for pos, name in enumerate(support)
                        }
                    )
                    for pattern in range(1 << width)
                ),
            )
        for _ in range(4 * n_out + 8):
            bad = _consistent_under_pins(
                targets, direct_sets, supports, output_macros, fixed
            )
            if not bad:
                break
            for o in bad:
                while len(direct_sets[o]) + len(output_macros[o]) < k:
                    unobserved = sorted(
                        essential_sets[o]
                        - direct_sets[o]
                        - set().union(*(supports[r] for r in output_macros[o]))
                    )
                    if unobserved:
                        direct_sets[o].add(unobserved[0])
                        continue
                    added = False
                    for r in range(len(chosen)):
                        if r in output_macros[o] or chosen[r] == o:
                            continue
                        if supports[r] <= essential_sets[o]:
                            output_macros[o].add(r)
                            added = True
                            break
                    if not added:
                        break
    return build_decision(variables, supports, direct_sets, output_macros, k)


def constructive_family(
    variables: tuple[str, ...],
    essential_supports: tuple[tuple[str, ...], ...],
    k: int,
    macro_slots: int,
    *,
    variants: int = 4,
) -> list[GeneralStructuralDecision]:
    """A few diverse information-preserving starts, deduplicated by key."""
    seen: dict[tuple[object, ...], GeneralStructuralDecision] = {}
    for variant in range(variants):
        decision = constructive_start(
            variables, essential_supports, k, macro_slots, variant=variant
        )
        seen.setdefault(decision.key, decision)
    shared = constructive_start(
        variables, essential_supports, k, macro_slots, force_shared=True
    )
    seen.setdefault(shared.key, shared)
    reuse = reuse_constructive_start(variables, essential_supports, k, macro_slots)
    seen.setdefault(reuse.key, reuse)
    return list(seen.values())
