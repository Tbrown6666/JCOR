"""
Minimal launcher: set the run below, then  python run.py
Variables left at None keep the value of the chosen profile in paper_configs.json.
Results are written to output/<benchmark>, output/<benchmark>_1, ...
For the command line, run  python main_code/JCOR.py --help
"""
import sys
from pathlib import Path

PROFILE = "c300"         # paper campaign: "c300", "h1800", "f90" or "r1000"

benchmark = "priority"   # EPFL benchmark, looked up in benchmarks/<start>/<benchmark>.blif
start = "abc"            # "abc", "best2023", "best2025" or "best2026"
source = None            # or the path of your own LUT6 BLIF (benchmark then only names the run)
seeds = None             # one core per seed; paper: 24 (c300, f90), 28 (h1800), 1 (r1000)

region = None            # "flc" (fixed-leaf closure) or "mffw" (bounded MFFW inventory)
po = None                # True: read-only PO pool on; False: off
max_leaves = None        # leaf cap l: 11, 14 or 16
max_roots = None         # root cap r: 32 or 300
budget = None            # search seconds, one deadline shared by all seeds
cec = None               # final check: "partitioned", "single" or "off"
m6 = None                # joint-construction ablation: "joint" (paper), "per-root" or "off"


def arguments():
    argv = ["--profile", PROFILE]
    if source is not None:
        argv.insert(0, str(source))
        if benchmark:
            argv += ["--benchmark", benchmark]
    else:
        argv += ["--benchmark", benchmark, "--start", start]
    options = {"--seeds": seeds, "--region": region, "--max-leaves": max_leaves,
               "--max-roots": max_roots, "--budget": budget, "--cec": cec, "--m6": m6,
               "--po": None if po is None else ("on" if po else "off")}
    for flag, value in options.items():
        if value is not None:
            argv += [flag, str(value)]
    return argv


def main():
    if len(sys.argv) > 1:
        sys.exit("run.py takes no command-line arguments: edit the variables in the file, "
                 "or run python main_code/JCOR.py directly.")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "main_code"))
    import JCOR
    return JCOR.cli(arguments())


if __name__ == "__main__":
    raise SystemExit(main())
