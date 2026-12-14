# JCOR

Code for *Area-Oriented LUT Resynthesis via Joint Construction of Shared Functions and Output Reuse*.

JCOR (joint construction and output reuse) reduces the number of LUTs of a mapped
LUT6 network. It cuts the network into windows, rebuilds each window with a
stochastic multi-level LUT kernel, splices back only results that make the whole
network strictly smaller, and checks the final network against the start with CEC.

## Method

| Component | What it does | Name in the code |
|---|---|---|
| Kernel | Search over multi-level LUT DAGs of a window with moves M1-M6; M6 rebuilds two outputs around a shared new helper function (joint construction) | `jcor_kernel` (`multilevel_sa.py`, `ml_pipeline.py`, `ml_rebuild.py`, ...) |
| PO pool | Up to four functions already computed by host primary outputs, readable at no cost (output reuse) | `external_po_reuse`, `ml_external_signals.py` |
| Region | `flc`: reference seeds plus fixed-leaf ready-node closure; `mffw`: bounded MFFW inventory | `mffw_c` / `mffw` in `region_tool.py` |
| Controller | Actual-q round-robin over windows, splice, strict decrease of the LUT count, refresh after every commit | `jcor_kernel/ml_v3.py`, `search_tool.py` |

The windows have at most 300 LUTs, `l` leaves (11, 14 or 16) and `r` roots (32 or 300).
Several seeds run in parallel, one core each, until one shared deadline; the best
endpoint is then checked by CEC (Section V-B of the paper).

## Setup

Linux and Python 3.11 or newer (the paper used Python 3.12):

```bash
pip install -r requirements.txt
```

`yosys-abc` (shipped with Yosys) must be on the `PATH` for the final CEC, or pass
`--abc /path/to/abc`. Check the installation (about one minute, two cores):

```bash
python tools/check_install.py
```

`python-sat` is required: the kernel uses it for the reachability don't-cares, and
JCOR refuses to start without it.

## Usage

Edit the top of `run.py`:

```python
PROFILE = "c300"         # paper campaign: "c300", "h1800", "f90" or "r1000"

benchmark = "priority"   # EPFL benchmark, looked up in benchmarks/<start>/<benchmark>.blif
start = "abc"            # "abc", "best2023", "best2025" or "best2026"
source = None            # or the path of your own LUT6 BLIF
seeds = None             # one core per seed

region = None            # "flc" or "mffw"
po = None                # True or False
max_leaves = None        # 11, 14 or 16
max_roots = None         # 32 or 300
budget = None            # search seconds
cec = None               # "partitioned", "single" or "off"
```

and run:

```bash
python run.py
```

Variables left at `None` take the value of the profile in `paper_configs.json`.
The same run from the command line:

```bash
python main_code/JCOR.py --benchmark priority --start abc --profile c300
python main_code/JCOR.py --benchmark sin --start best2023 --profile h1800 --region mffw --po off --max-leaves 16
python main_code/JCOR.py my_network.blif --profile r1000 --max-leaves 14 --max-roots 300
python main_code/JCOR.py --benchmark hyp --start best2026 --inspect     # print all parameters, do not run
```

A run needs one core per seed. With fewer cores, set `seeds` (or `--seeds`)
explicitly; the result is then not the paper's multi-seed envelope.

## Parameters

| In `run.py` | Command line | Meaning |
|---|---|---|
| `PROFILE` | `--profile` | Paper campaign whose parameters are used (table below) |
| `benchmark`, `start` | `--benchmark`, `--start` | Starting network `benchmarks/<start>/<benchmark>.blif` |
| `source` | first argument | Your own LUT6 BLIF instead |
| `seeds` | `--seeds` | Number of seeds 0..N-1, each a single-core process |
| `region` | `--region` | `flc` (fixed-leaf closure) or `mffw` (bounded MFFW inventory) |
| `po` | `--po on/off` | Read-only pool of existing PO functions |
| `max_leaves` | `--max-leaves` | Leaf cap `l` of a window |
| `max_roots` | `--max-roots` | Root cap `r` of a window |
| `budget` | `--budget` | Search seconds; one absolute deadline for all seeds, including preparation |
| `cec` | `--cec` | Final check: `partitioned` (one ABC `&cec` per output, as used for the paper), `single` (one ABC `cec`), `off` |
| `m6` | `--m6` | Joint-construction ablation: `joint` (the method), `per-root` (M6 helpers built from one root's constraints at a time), `per-root-noshare` (and no LUT created by M6 read by both roots), `off` (no M6); see `main_code/ablation.py` |
| | `--window-seconds` | Solver budget per window (paper: 10 s) |
| | `--memory-gib` | Memory limit per seed (paper: 6 GiB; 4 GiB for the cumulative runs) |
| | `--cec-seconds`, `--cec-jobs`, `--abc` | CEC time limit, parallel ABC processes, ABC executable |
| | `--output-dir`, `--case-name` | Where the run folder is created and its base name |
| | `--keep-trace` | Keep every window attempt and intermediate netlist |
| | `--no-inventory-cache` | Do not share the initial window inventory with earlier runs |

## Parameters used in the paper

`paper_configs.json` holds one profile per campaign of the paper:

| Profile | Campaign | Starts | Region / PO / `l` / `r` | Budget | Seeds | Final CEC |
|---|---|---|---|---|---|---|
| `c300` | C300 | ABC, 2025, 2026 | FLC / on / 11 / 32 | 300 s | 24 | 600 s, next candidate after a failure, 1200 s in total |
| `h1800` | H1800 | 2023, 2026 | FLC or MFFW / on or off / 11 or 16 / 32 | 1800 s | 24 | 600 s on the best endpoint; UNKNOWN re-checked at 7200 s and reported separately |
| `f90` | F90 | ABC, 2026 | FLC or MFFW / on or off / 16 / 32 | 90 s | 24 | as C300 |
| `r1000` | Cumulative (Table 6) | an incumbent netlist | FLC / on or off / 11, 14 or 16 / 32 or 300 | 1000 s | 1 | 600 s (hyp 3600 s) |

All profiles: at most 300 LUTs per window, 10 s per window, 2 s for the care set,
two retry tiers, a PO pool of at most four functions built in 0.05 s, and
acceptance by the LUT count only. The cumulative results (Table 6) were obtained by
running JCOR repeatedly, each run continuing from the previous verified result, so
they are not reproduced from a start by one command.

## Output

Every run creates a new folder: `output/<benchmark>`, then `output/<benchmark>_1`,
`output/<benchmark>_2`, ...

| File | Content |
|---|---|
| `<benchmark>_jcor_config.json` | All parameters of the run, the kernel configuration of seed 0, the SHA-256 of the start, Python/python-sat/numpy/ABC versions, kernel hash check |
| `<benchmark>_jcor.blif` | Reported network: the best endpoint that passed CEC, otherwise the start |
| `<benchmark>_jcor_summary.txt` | Start, best and reported LUT count and depth, gain, seeds, CEC verdicts |
| `<benchmark>_jcor_test_results.txt` | Final verification verdict |
| `<benchmark>_jcor_abc.log` | ABC CEC details |
| `<benchmark>_jcor.json` | Per-seed states, best-so-far curve every 5 s, ranked candidates |
| `search/` | Raw search: start, initial windows, per-seed commit chains and best networks |
| `search.log`, `search_job.json`, `cec/` | Search log and job, CEC work folders |

For *mem_ctrl* the summary also gives the count used in the paper, which excludes
stand-alone inverters driven by a PI that only drive a PO. Runs with the same start,
region and caps share the initial window inventory and its preparation time through
`output/_inventory_cache/`, as the PO off/on pairs of the paper did.

## Reproducibility

* `main_code/jcor_kernel` is the kernel that produced the paper's results: 44 of
  its files, unchanged except for three unused SSH-server defaults in
  `ml_v3_config.py` and the removed import of an annealing sampler that no paper
  configuration uses (`master.py`, `direct_psa_master.py`); see
  `main_code/KERNEL_MANIFEST.json`, which is checked at every run.
  The region code, the schedule and the multi-seed driver are the campaign scripts
  with the leaf and root caps turned into parameters.
* The search processes run with `PYTHONHASHSEED=0` and one BLAS thread, as in the paper.
* Budgets are wall-clock times, so results depend on the speed and load of the
  machine. The multi-seed result is one parallel configuration, not a set of
  independent repetitions.
* `benchmarks/` holds the 64 starting networks read by the optimizer
  (SHA-256 in `benchmarks/SHA256SUMS`, origin in `benchmarks/PROVENANCE.json`).
  The ABC starts depend on the ABC version that produced them, which is why the
  files themselves are included.

## Results of the paper

`results/` holds the networks behind the reported LUT counts, so that they can be
checked without running the search again:

| File | Content | Paper |
|---|---|---|
| `results/cumulative/<benchmark>_<luts>.blif` | The 9 cumulative results below the 2026 best-known starts | Table 6 |
| `results/h1800_endpoints.tar.xz` | Reported endpoints of the 150 H1800 runs that end below their start, as `h1800/<run>.blif`; the other 106 of the 256 runs keep their start (`benchmarks/`) | Tables 5, 7 and 10 |
| `results/RESULTS.json` | For every H1800 run and cumulative result: start, configuration, seed, LUT count, depth, SHA-256, CEC verdicts and file | |
| `results/SHA256SUMS` | SHA-256 of the files above | |

The LUT counts are those of the paper: for *mem_ctrl*, stand-alone inverters driven
by a PI that only drive a PO are not counted (`excluded_pi_not` in `RESULTS.json`).
An H1800 endpoint is the best export of seeds 0-23; `cec_600s` is the verdict of its
600 s CEC against the start, and `cec_7200s: PASS` marks the endpoints that passed
only the extended 7200 s CEC (‡ in the paper). Each cumulative result comes from
consecutive runs, each starting from the previous verified result; `chain` lists the
SHA-256 of the network before and after every run. A result can be checked against
its start directly with ABC:

```bash
yosys-abc -c "cec benchmarks/best2026/sin.blif results/cumulative/sin_986.blif"
```

For the largest circuits, the per-output partitioned check used for the paper
(`main_code/cec_tool.py`) is faster:

```bash
python -c "import sys; sys.path.insert(0, 'main_code'); import cec_tool; print(cec_tool.check('benchmarks/best2026/hyp.blif', 'results/cumulative/hyp_36319.blif', 'output/cec_hyp', 3600, jobs=8)['status'])"
```

## ctrl (Proposition 2, necessity of output reuse)

```bash
sh tools/ctrl/run.sh
```

evaluates the 25-LUT *ctrl* on all 128 input rows and enumerates the
inclusion-minimal realizing sets used in Proposition 2 of the paper. Results go to
`output/ctrl_proposition2/`.

## M6 ablation (Table 9(b))

```bash
python tools/run_m6_ablation.py
```

runs the `c300` profile (300 s, 24 seeds) from the ABC starts of *adder*, *i2c*,
*priority*, *sin*, *square* and *voter* with each of the four M6 variants of
`main_code/ablation.py` (`joint`, `per-root`, `per-root-noshare`, `off`), one run
after another with the same seeds and initial window inventory. It needs 24 cores
and `yosys-abc`; finished runs are skipped when the script is restarted.
`--circuits` and `--variants` select a subset; `--seeds` and `--budget`
override the profile. Results go to
`output/m6_ablation/`: `summary.md` and `summary.csv` give, per circuit and variant,
the CEC-verified result, the per-seed best / mean / worst and the M6 statistics.
The mean differences of Table 9(b) are differences of these per-seed means; the
per-seed end counts for the paired test are in each run's `<circuit>_jcor.json`.
`python tools/run_m6_ablation.py --summarize-only output/m6_ablation` rebuilds the
summary. As with every budgeted run, the values depend on the machine.

## Files

```
run.py               Set the benchmark, start and campaign here
paper_configs.json   Parameters of the paper's campaigns
main_code/
  JCOR.py            Command line, run folder, search launch, final CEC, reports
  search_tool.py     Multi-seed search with one shared deadline
  region_tool.py     MFFW and FLC regions, actual-q round-robin schedule
  solve_tool.py      Isolated per-window solver process
  trace_tool.py      Per-commit records (h1800 profile)
  cec_tool.py        Endpoint-versus-start CEC with ABC
  ablation.py        The four M6 variants of the ablation (--m6, JCOR_M6)
  jcor_kernel/       Frozen kernel (do not edit); KERNEL_MANIFEST.json lists its hashes
benchmarks/          abc/, best2023/, best2025/, best2026/: 16 EPFL networks each
results/             Networks of the paper's results (Tables 5, 6, 7 and 10), RESULTS.json
tools/               check_install.py; ctrl/ for Proposition 2; run_m6_ablation.py for Table 9(b)
output/              Created by the runs
```

The EPFL networks in `benchmarks/` and `tools/ctrl/inputs/` are from the EPFL
combinational benchmark suite (MIT License, `benchmarks/LICENSE_EPFL`).
