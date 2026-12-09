#!/bin/sh
# Proposition 2 (necessity of output reuse): exhaustive facts about ctrl (lower bound, supports,
# inclusion-minimal realizing sets). Run from the repository root; about one minute.
#   inputs/ctrl_size_2023.blif  25-LUT, depth-2 ctrl from the EPFL best results
#   inputs/ctrl.blif            original EPFL ctrl netlist
set -e
PY=${PYTHON:-python3}
D=tools/ctrl
O=output/ctrl_proposition2
mkdir -p $O
$PY $D/ctrl_check.py $D/inputs/ctrl_size_2023.blif $O/ctrl25.json > $O/ctrl25_summary.txt
$PY $D/ctrl_check.py $D/inputs/ctrl.blif $O/ctrl_orig.json > $O/ctrl_orig_summary.txt
$PY $D/dep_enum.py $O/ctrl25.json $O/ctrl_orig.json $O/minimal_sets.json > $O/minimal_sets_summary.txt
cat $O/minimal_sets_summary.txt
