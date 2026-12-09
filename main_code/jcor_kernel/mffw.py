"""ABC MFFW: large AIG -> local PLAs -> ICG, with optional Phase-2 replacement.

Windows overlap and are not a partition. Phase 2 measures whole-network results
after verified replacement. Each child is bounded and independently logged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "lut_num_para/mffw.json"
DEFAULT_ABC = ROOT / "native/mffw/abc-mffw"
LOCAL_OPTIONS = {
    "algorithm", "max_depth", "structure_beam", "shared_structure_beam",
    "shannon_beam", "encoding_beam", "candidate_beam", "selection_beam", "trace_mode",
}


def load_config(path: Path) -> dict:
    document = json.loads(path.read_text())
    required = {"window_inputs", "cut_limit", "min_outputs", "max_outputs",
                "min_internal_nodes", "max_internal_nodes", "max_windows",
                "extraction_timeout_seconds", "window_timeout_seconds",
                "total_synthesis_timeout_seconds", "local_search_defaults"}
    if not isinstance(document, dict) or set(document) != required:
        raise ValueError(f"MFFW config keys must be exactly {sorted(required)}")
    if not isinstance(document["local_search_defaults"], dict) or set(document["local_search_defaults"]) != LOCAL_OPTIONS:
        raise ValueError("Invalid MFFW local_search_defaults keys")
    validate_config(document)
    return document


def validate_config(cfg: dict) -> None:
    integers = ("window_inputs", "cut_limit", "min_outputs", "max_outputs",
                "min_internal_nodes", "max_internal_nodes", "max_windows")
    if any(type(cfg[key]) is not int for key in integers):
        raise ValueError("MFFW count parameters must be integers")
    if not 2 <= cfg["window_inputs"] <= 8 or not 2 <= cfg["cut_limit"] <= 256:
        raise ValueError("MFFW window_inputs must be 2..8; cut_limit must be 2..256")
    if not 1 <= cfg["min_outputs"] <= cfg["max_outputs"]:
        raise ValueError("MFFW output limits must satisfy 1 <= min <= max")
    if not 1 <= cfg["min_internal_nodes"] <= cfg["max_internal_nodes"] or cfg["max_windows"] < 0:
        raise ValueError("Invalid MFFW node/window limits")
    for name in ("extraction_timeout_seconds", "window_timeout_seconds", "total_synthesis_timeout_seconds"):
        if not isinstance(cfg[name], (int, float)) or not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    local = cfg["local_search_defaults"]
    if local["algorithm"] not in {"full", "restricted"} or local["trace_mode"] not in {"none", "final", "beam", "all"}:
        raise ValueError("Invalid MFFW local algorithm/trace mode")
    for name in LOCAL_OPTIONS - {"algorithm", "trace_mode"}:
        minimum = 0 if name in {"structure_beam", "shared_structure_beam"} else 1
        if type(local[name]) is not int or local[name] < minimum:
            raise ValueError(f"Invalid MFFW local {name}")


def abc_quote(path: Path) -> str:
    # ABC's command language has its own separators, independent of shell=False.
    value = str(path.resolve())
    if any(c in value for c in '\n\r;"\\'):
        raise ValueError(f"Unsupported character in ABC path: {path}")
    return '"' + value + '"'


def run_bounded(command: list[str], log: Path, seconds: float) -> tuple[str, int | None, float]:
    started = time.perf_counter()
    with log.open("w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=seconds)
            return ("completed" if code == 0 else "failed", code, time.perf_counter()-started)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return "timeout", process.returncode, time.perf_counter()-started


def extract(source: Path, destination: Path, cfg: dict, abc: Path = DEFAULT_ABC) -> dict:
    validate_config(cfg)
    if not abc.is_file():
        raise ValueError("MFFW ABC is not built. Run: python3 native/mffw/build.py --jobs 4")
    destination.mkdir(parents=True, exist_ok=False)
    command = (
        f"&read {abc_quote(source)}; &mffw_export -K {cfg['window_inputs']} "
        f"-C {cfg['cut_limit']} -omin {cfg['min_outputs']} -omax {cfg['max_outputs']} "
        f"-nmin {cfg['min_internal_nodes']} -nmax {cfg['max_internal_nodes']} "
        f"-limit {cfg['max_windows']} -o {abc_quote(destination)}"
    )
    status, code, elapsed = run_bounded([str(abc.resolve()), "-c", command],
                                      destination / "abc_export.log", cfg["extraction_timeout_seconds"])
    stats_path = destination / "extraction_stats.json"
    if status != "completed" or not stats_path.is_file():
        raise RuntimeError(f"MFFW extraction {status} (exit={code}); see {destination / 'abc_export.log'}")
    stats = json.loads(stats_path.read_text())
    if stats.get("status") != "ok" or not stats.get("exhaustive_local_scalar_check"):
        raise RuntimeError("MFFW exporter failed its local truth-table checks")
    stats["process_wall_seconds"] = elapsed
    return stats


def child_command(args, cfg: dict, source: Path, output: Path, psa: Path) -> list[str]:
    command = [sys.executable, "-u", str(ROOT / "lut_num.py"), str(source),
               "--config", str(args.config.resolve()), "--output-dir", str(output),
               "--psa-config", str(psa)]
    # Explicit CLI values win over the bounded local defaults. Search mode,
    # macro schedule, QUBO coefficients, etc. continue to use the regular config.
    for key in sorted(LOCAL_OPTIONS):
        value = getattr(args, key)
        if value is None:
            value = cfg["local_search_defaults"][key]
        command.extend(["--" + key.replace("_", "-"), str(value)])
    for key in ("search_mode", "master_backend", "lut_size", "macro_slots", "constraint_log_interval"):
        value = getattr(args, key)
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    command.extend(["--max-inputs", str(max(cfg["window_inputs"], args.max_inputs or 0))])
    for key in ("restricted_fallback", "no_restricted_dc", "no_abc", "no_monotone_cuts", "no_repair_cuts",
                "no_coverage_guidance", "no_experience_guidance"):
        if getattr(args, key):
            command.append("--" + key.replace("_", "-"))
    return command


def save_report(directory: Path, report: dict) -> None:
    report["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    temporary = directory / "mffw_results.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(directory / "mffw_results.json")
    lines = [f"MFFW extraction + local ICG-GOMFD (Phase {report.get('phase', 1)})",
             f"Source: {report['source']}", f"Status: {report['status']}",
             "Scope: retained-cut MFFWs, not exhaustive; source AIG is unchanged.",
             "Windows can overlap. Local LUT counts MUST NOT be summed as a whole-network result.",
             "Local depths use zero boundary arrival; they are not whole-network timing.",
             f"Total wall time: {report.get('wall_seconds', 0):.6f} s", "",
             "| Window | Inputs | Outputs | Internal ANDs | Status | Local LUTs | Local depth | Wall (s) |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for row in report["windows"]:
        metrics = row.get("metrics", {})
        lines.append(f"| {row['window_id']} | {row['n_inputs']} | {row['n_outputs']} | "
                     f"{row['n_internal']} | {row['status']} | {metrics.get('physical_luts', 'N/A')} | "
                     f"{metrics.get('depth', 'N/A')} | {row.get('wall_seconds', 0):.6f} |")
    if "replacement" in report:
        replacement = report["replacement"]
        lines.extend(["", "Phase 2 whole-network replacement", f"Status: {replacement['status']}",
                      f"Accepted windows: {replacement['accepted_windows']}",
                      f"Global CEC: {replacement['global_cec']}",
                      f"Baseline: {replacement.get('baseline')}", f"Final: {replacement.get('final')}",
                      "Depth: whole-network unit LUT delay, primary-input arrival=0.",
                      f"AIG: {replacement.get('output_aig', 'N/A')}",
                      f"Mapped BLIF: {replacement.get('output_blif', 'N/A')}"])
    (directory / "mffw_summary.txt").write_text("\n".join(lines) + "\n")


def run_pipeline(args, source: Path, output_dir: Path, icg: dict, config_base: Path) -> int:
    import lut_num as app

    cfg = load_config(args.mffw_config.resolve())
    for option, key in (("window_inputs", "window_inputs"), ("window_limit", "max_windows"),
                        ("window_timeout", "window_timeout_seconds")):
        if getattr(args, option) is not None:
            cfg[key] = getattr(args, option)
    validate_config(cfg)
    if not source.is_file():
        raise ValueError(f"AIG file does not exist: {source}")
    phase = getattr(args, "mffw_phase", 1)
    if phase == 2:
        if args.extract_only:
            raise ValueError("Phase 2 requires local synthesis; cannot use --extract-only")
        if not 2 <= (args.lut_size if args.lut_size is not None else icg["lut_size"]) <= 8:
            raise ValueError("Phase 2 supports physical LUT sizes 2..8")
        if any(not math.isfinite(t) or t <= 0 for t in
               (args.replacement_timeout, args.replacement_total_timeout)):
            raise ValueError("Phase 2 timeouts must be finite and positive")
    psa_path = None
    if not args.extract_only:
        algorithm, search_mode, _ = app.resolve_search_options(
            args, icg, default_algorithm=cfg["local_search_defaults"]["algorithm"]
        )
        psa_path = app.select_psa_config_path(source,
            explicit_path=None if args.psa_config is None else args.psa_config.resolve(),
            default_path=app.configured_path(icg["psa_config"], config_base),
            require_annealing=(algorithm == "full" and search_mode == "direct-psa"))
        app.load_psa_config(psa_path)
    case = app.allocate_case_dir(output_dir, source.stem + "_mffw")
    started = time.perf_counter()
    report = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "phase": phase, "status": "extracting", "configuration": cfg, "windows": [],
              "global_replacement": False, "global_lut_count": None}
    (case / "mffw_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (case / "parent_icg-gomfd.json").write_text(json.dumps(icg, indent=2) + "\n")
    if psa_path is not None:
        (case / (source.stem + "_psa.json")).write_text(psa_path.read_text())
    save_report(case, report)
    print(f"MFFW Phase {phase}: {source}\nArtifacts: {case}", flush=True)
    current = None
    try:
        report["extraction"] = extract(source, case / "windows", cfg, args.mffw_abc.resolve())
        with (case / "windows/manifest.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                for key in ("window_id", "seed_root", "n_inputs", "n_internal", "n_outputs"):
                    row[key] = int(row[key])
                row["status"] = "exported" if args.extract_only else "pending"
                report["windows"].append(row)
        print(f"MFFW: {len(report['windows'])} exported windows; local checks PASS", flush=True)
        if args.extract_only:
            report["status"] = "extracted"
            return 0
        report["status"] = "synthesizing"
        save_report(case, report)
        deadline = time.perf_counter() + cfg["total_synthesis_timeout_seconds"]
        for current in report["windows"]:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                current["status"] = "skipped_total_budget"
                continue
            ident = f"mffw_{current['window_id']:06d}"
            log = case / (ident + ".log")
            command = child_command(args, cfg, case / "windows" / current["pla_path"], case / "local_results", psa_path)
            current.update(status="running", command=command, log=str(log))
            save_report(case, report)
            print(f"[MFFW {current['window_id']+1}/{len(report['windows'])}] "
                  f"inputs={current['n_inputs']} outputs={current['n_outputs']} start", flush=True)
            status, code, elapsed = run_bounded(command, log, min(remaining, cfg["window_timeout_seconds"]))
            current.update(status=status, return_code=code, wall_seconds=elapsed)
            documents = list((case / "local_results" / ident).glob("*_recursive_icg_gomfd.json"))
            if status == "completed":
                if len(documents) != 1:
                    current.update(status="failed", error="Missing local result JSON")
                else:
                    local = json.loads(documents[0].read_text())
                    current.update(metrics=local["metrics"], result_json=str(documents[0]))
            report["wall_seconds"] = time.perf_counter()-started
            save_report(case, report)
            print(f"[MFFW {current['window_id']+1}/{len(report['windows'])}] "
                  f"{current['status']} {elapsed:.2f}s", flush=True)
        replacement = None
        if phase == 2:
            from .mffw_replace import replace_windows
            report["status"] = "replacing"
            save_report(case, report)
            replacement = replace_windows(case, report, args.mffw_abc,
                lut_size=args.lut_size if args.lut_size is not None else icg["lut_size"],
                timeout=args.replacement_timeout, total_timeout=args.replacement_total_timeout)
        report["status"] = "completed" if (all(w["status"] == "completed" for w in report["windows"])
            and (replacement is None or replacement["status"] == "completed")) else "partial"
        return 0 if report["status"] == "completed" else 2
    except KeyboardInterrupt:
        if current is not None and current["status"] == "running":
            current["status"] = "interrupted"
        report["status"] = "interrupted"
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report["wall_seconds"] = time.perf_counter()-started
        save_report(case, report)
        print(f"MFFW summary: {case / 'mffw_summary.txt'}", flush=True)
