"""Sound, bounded LUT6 area precheck for fixed-boundary L1 windows.

This certifies only strict area impossibility on the supplied care rows. It
does not exclude equal-area rewrites, depth improvements, root ODC, or another
boundary. Constants and positive PI wires are free; exposed inversions are
charged under the production normalization/counting convention.
"""


def lower_bound(net, care):
    from .lut_mffw import all_signal_values
    if len(net.inputs) > 9:
        raise ValueError("LUT area precheck supports at most nine leaves")
    rows = 1 << len(net.inputs)
    if type(care) is not int or not 0 <= care < (1 << rows):
        raise ValueError("invalid boundary care mask")
    proof = lower_bound_values(net.inputs, net.outputs, all_signal_values(net), care)
    if proof['lower_bound_luts'] > net.cost:
        raise ValueError("lower bound contradicts the supplied known structure")
    return proof


def lower_bound_values(inputs, outputs, values, care):
    """Same certificate for named PI/root vectors; no synthetic >6-pin LUTs."""
    if len(inputs) > 9:
        raise ValueError("LUT area precheck supports at most nine leaves")
    rows = 1 << len(inputs)
    if type(care) is not int or not 0 <= care < (1 << rows):
        raise ValueError("invalid boundary care mask")
    free = {0, care, *(values[x] & care for x in inputs)}
    groups, evidence = {}, []
    for root in outputs:
        signature = values[root] & care
        mandatory, pairs = [], {}
        for i, leaf in enumerate(inputs):
            step = 1 << (len(inputs) - 1 - i)
            for r in range(rows):
                if r & step or not (care >> r & 1 and care >> (r ^ step) & 1):
                    continue
                if (values[root] >> r & 1) != (values[root] >> (r ^ step) & 1):
                    mandatory.append(leaf)
                    pairs[leaf] = [r, r ^ step]
                    break
        required = signature not in free
        if required:
            groups.setdefault(signature, dict(roots=[], mandatory_count=len(mandatory)))["roots"].append(root)
        evidence.append(dict(root=root, care_signature_hex=hex(signature),
                             requires_charged_signal=required,
                             mandatory_support=mandatory, witness_pairs=pairs))
    forced = len(groups)
    all_big = bool(groups) and all(g["mandatory_count"] > 6 for g in groups.values())
    # A connected t-LUT6 cone has at most 1+5t essential boundary leaves.
    cone_bound = max([0] + [max(1, (g["mandatory_count"] + 3) // 5) for g in groups.values()])
    # When every forced root needs >6 leaves, the earliest charged LUT cannot
    # be any of those roots: at least one additional internal LUT is needed.
    bound = max(forced, cone_bound, forced + 1 if all_big else 0)
    return dict(lower_bound_luts=bound, forced_distinct_root_signatures=forced,
                single_cone_support_lower_bound=cone_bound,
                every_forced_root_requires_gt6_leaves=all_big, evidence=evidence,
                scope="same L1 care, boundary and physical LUT counting only")


def strict_area_eligibility(net, care, *, model="L1", objective="record-size"):
    if model != "L1" or objective != "record-size":
        return dict(run=True, status="BYPASS",
                    reason="preserve ODC/L2, equal-area depth and structural exploration")
    if len(net.inputs) > 9:
        return dict(run=True, status="BYPASS", reason="outside bounded nine-leaf domain")
    proof = lower_bound(net, care)
    run = proof["lower_bound_luts"] < net.cost
    return dict(run=run, status="ELIGIBLE" if run else "no_strict_area_reduction_under_L1_fixed_boundary",
                care_hex=hex(care), proof=proof,
                scope="recompute whenever boundary, functions or care change; no solver result is relabeled")
