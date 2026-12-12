"""Unified FJSP evaluation runner supporting MOEA/D variants and DQCE from config files."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import platform
import re
from statistics import mean, stdev
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from moead_framework.algorithm.fjsp_qinit import INITIALIZER_MODES, parse_q_init_config
from moead_framework.algorithm.fjsp_variants import population_layout, population_solutions
from moead_framework.core.genetic_operator.fjsp import FJSPOperatorConfig
from moead_framework.core.reinforcement_learning.dqn_agent import DQNConfig
from moead_framework.problem.fjsp import parse_instance
from moead_framework.tool.fjsp_experiments import (
    _RecordingProblem,
    digest,
    independent_pareto_front,
    normalized_hypervolume,
    objective_bounds,
    run_validation_case,
)
from moead_framework.tool.result import set_seed
from study_io import read_case


MAIN_INSTANCE_ROOT = "instance/main"
MAIN_FAMILIES = ("Brandimate1993", "DauzerePeresPaulli1994")
DUE_DATE_LEVELS = ("Loose", "Moderate", "Tight")
ALL_MAIN_SENTINEL = "all_main"
DQN_FIELDS = (
    "learning_rate",
    "gamma",
    "epsilon",
    "batch_size",
    "experience_pool_size",
    "epochs",
    "target_update_freq",
)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def discover_main_instances(root=ROOT):
    """List the 28 unique .fjs instances under instance/main (read from Loose/)."""
    root = Path(root).resolve()
    base = (root / MAIN_INSTANCE_ROOT).resolve()
    if not base.is_dir():
        raise ValueError(f"Missing main instance directory: {MAIN_INSTANCE_ROOT}")
    family_rank = {name: index for index, name in enumerate(MAIN_FAMILIES)}
    entries = []
    # Loose/Moderate/Tight dùng chung job/máy/thời gian xử lý, chỉ lấy 1 bản từ Loose/.
    for path in sorted(base.rglob("*.fjs")):
        relative = path.relative_to(root).as_posix()
        parts = path.relative_to(base).parts
        if len(parts) != 4:
            raise ValueError(f"Unexpected instance path layout: {relative}")
        family, due, folder, filename = parts
        if family not in family_rank or due not in DUE_DATE_LEVELS:
            raise ValueError(f"Unsupported family or due-date level in {relative}")
        if folder != path.stem or filename != f"{path.stem}.fjs":
            raise ValueError(f"Instance file must be Name/Name.fjs: {relative}")
        if due != "Loose":
            continue
        entries.append({
            "id": path.stem.lower(),
            "family": family,
            "path": relative,
            "_sort": (family_rank[family], path.stem.lower()),
        })
    entries.sort(key=lambda entry: entry.pop("_sort"))
    if len(entries) != 28:
        raise ValueError(f"Expected 28 main instances, found {len(entries)}")
    return entries


def _parse_dqn_config(raw):
    if raw is None:
        return DQNConfig()
    if not isinstance(raw, dict):
        raise ValueError("algorithm.dqn must be an object")
    unknown = set(raw) - set(DQN_FIELDS)
    if unknown:
        raise ValueError(f"Unknown DQN config fields: {sorted(unknown)}")
    return DQNConfig(**raw)


def load_config(config_path, root=ROOT):
    """Load, expand instances, and validate an evaluation config JSON file."""
    config_bytes = Path(config_path).read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported config schema_version (expected 1)")

    # Chuẩn hóa danh sách instance nếu dùng sentinel 'all_main'.
    resolved = dict(config)
    if resolved.get("instances") == ALL_MAIN_SENTINEL:
        resolved["instances"] = discover_main_instances(root)

    settings = resolved.get("algorithm")
    if not isinstance(settings, dict):
        raise ValueError("Config must contain an algorithm object")
    layout = population_layout(settings)
    population = layout["population_size"]
    if not _is_int(settings.get("evaluations")) or settings["evaluations"] < population:
        raise ValueError("algorithm.evaluations must cover the initial population")
    if not _is_int(settings.get("neighbors")) or not 1 <= settings["neighbors"] <= layout["number_of_subproblems"]:
        raise ValueError("algorithm.neighbors must be in [1, number_of_subproblems]")
    FJSPOperatorConfig(settings["crossover"], settings["mutation"])

    initializer_mode = settings.get("initializer", "baseline")
    if initializer_mode not in INITIALIZER_MODES:
        raise ValueError(f"initializer must be one of {INITIALIZER_MODES}")
    if "q_init" in settings:
        parse_q_init_config(settings["q_init"])

    use_dqce = settings.get("dqce", False)
    if not isinstance(use_dqce, bool):
        raise ValueError("algorithm.dqce must be a boolean")
    if use_dqce:
        _parse_dqn_config(settings.get("dqn"))
        if "use_compaction" in settings and not isinstance(settings["use_compaction"], bool):
            raise ValueError("algorithm.use_compaction must be a boolean")

    seeds = resolved.get("seeds")
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(not _is_int(s) or not 0 <= s < 2 ** 32 for s in seeds)):
        raise ValueError("seeds must be distinct integers in [0, 2**32)")
    if resolved.get("repeat_seed") is not None and resolved["repeat_seed"] not in seeds:
        raise ValueError("repeat_seed must be one of the primary seeds")

    checkpoints = resolved.get("checkpoints")
    if (not isinstance(checkpoints, list) or not checkpoints
            or any(not _is_int(n) or not population <= n <= settings["evaluations"] for n in checkpoints)
            or sorted(set(checkpoints)) != checkpoints
            or checkpoints[0] != population or checkpoints[-1] != settings["evaluations"]):
        raise ValueError("checkpoints must be ordered, distinct, start at initial_evaluations and end at evaluations")

    reference = resolved.get("hv_reference")
    if (not isinstance(reference, list) or len(reference) != 2
            or any(not isinstance(v, (int, float)) or not isfinite(v) or v <= 1 for v in reference)):
        raise ValueError("hv_reference must contain two finite values > 1")

    instances = resolved.get("instances")
    if not isinstance(instances, list) or not instances:
        raise ValueError("instances must be a non-empty list or 'all_main'")
    required = {"id", "family", "path"}
    if any(not isinstance(entry, dict) or not required.issubset(entry) for entry in instances):
        raise ValueError("Each instance entry must define id, family, and path")
    identifiers = [entry["id"] for entry in instances]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Instance IDs must be distinct")
    if any(re.fullmatch(r"[A-Za-z0-9_-]+", identifier) is None for identifier in identifiers):
        raise ValueError("Instance IDs may contain only letters, numbers, underscores and hyphens")

    return resolved, config_bytes


def runtime_fingerprint(root=ROOT):
    """Hash framework sources and the evaluator's runtime dependencies."""
    root = Path(root).resolve()
    paths = [p for p in (root / "vendor/moead_framework").rglob("*.py")
             if "test" not in p.relative_to(root).parts]
    paths += [root / "scripts/evaluate_fjsp.py", root / "scripts/study_io.py",
              root / "requirements-lock.txt"]
    files = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
             for p in sorted(paths) if p.is_file()}
    return {"digest": digest(files), "files": files}


def _verify_snapshots_and_trace(trace, snapshots, checkpoints, bounds, hv_reference):
    """Verify every checkpoint matches the full evaluation trace and HV never decreases."""
    if set(snapshots) != set(checkpoints):
        missing = sorted(set(checkpoints) - set(snapshots))
        raise AssertionError(f"Missing checkpoints: {missing}")
    curve = []
    for nfe, points in sorted(snapshots.items()):
        expected = independent_pareto_front(trace[:nfe])
        if {tuple(p) for p in points} != expected or len(points) != len(expected):
            raise AssertionError(f"Archive at NFE {nfe} differs from the complete evaluation history")
        curve.append({
            "nfe": nfe,
            "front": sorted(points),
            "hv": normalized_hypervolume(points, bounds, hv_reference),
        })
    if any(a["hv"] > b["hv"] + 1e-12 for a, b in zip(curve, curve[1:])):
        raise AssertionError("Archive hypervolume decreased between checkpoints")
    return curve


def _run_dqce_case(instance, settings, seed, checkpoints, reference, known_front=None):
    """Run a single DQCE case with full NFE trace recording, schedule checks, and snapshots."""
    import torch
    from moead_framework.algorithm.fjsp_dqce import create_fjsp_dqce

    layout = population_layout(settings)
    budget = settings["evaluations"]
    op_config = FJSPOperatorConfig(settings["crossover"], settings["mutation"])
    dqn_config = _parse_dqn_config(settings.get("dqn"))
    use_compaction = settings.get("use_compaction", True)
    initializer_mode = settings.get("initializer", "baseline")
    q_config = parse_q_init_config(settings.get("q_init")) if initializer_mode != "baseline" else None

    problem = _RecordingProblem(instance)
    bounds = objective_bounds(instance)
    snapshots = {}
    wanted = set(checkpoints)

    def observe(algo):
        nfe = algo.current_eval
        if nfe in wanted and nfe not in snapshots:
            snapshots[nfe] = [list(sol.F) for sol in algo.ep]

    set_seed(seed)
    torch.manual_seed(seed)
    started = perf_counter()
    algorithm = create_fjsp_dqce(
        problem,
        max_evaluation=budget,
        number_of_weight_neighborhood=settings["neighbors"],
        partitions=settings["partitions"],
        operator_config=op_config,
        dqn_config=dqn_config,
        use_compaction=use_compaction,
        variant=layout["variant"],
        micro_population_size=layout["micro_population_size"],
        initializer=initializer_mode,
        q_config=q_config,
    )
    observe(algorithm)
    archive = sorted(algorithm.run(checkpoint=observe), key=lambda sol: tuple(sol.F))
    observe(algorithm)
    elapsed = perf_counter() - started

    if algorithm.current_eval != budget or problem.evaluation_count != budget or len(problem.trace) != budget:
        raise AssertionError("NFE counters and actual evaluation trace do not match the budget")
    for sol in archive + population_solutions(algorithm) + algorithm.population + algorithm.parasite_population:
        problem.validate_solution(sol)

    curve = _verify_snapshots_and_trace(problem.trace, snapshots, checkpoints, bounds, reference)
    front = [list(sol.F) for sol in archive]
    solutions = [{
        "objectives": sol.F,
        "decision_vector": sol.decision_vector.tolist(),
        "machine_loads": list(sol.schedule.machine_loads),
        "schedule": [asdict(op) for op in sol.schedule.operations],
    } for sol in archive]

    result = {
        "seed": seed,
        "evaluations": budget,
        "actual_evaluations": problem.evaluation_count,
        **layout,
        "algorithm": type(algorithm).__name__,
        "dqce": True,
        "dqn": asdict(dqn_config),
        "use_compaction": use_compaction,
        "initializer": initializer_mode,
        "elapsed_seconds": elapsed,
        "archive_size": len(archive),
        "parasite_size": len(algorithm.parasite_population),
        "objective_vectors": front,
        "snapshots": curve,
        "initial_hv": curve[0]["hv"],
        "final_hv": curve[-1]["hv"],
        "hv_gain": curve[-1]["hv"] - curve[0]["hv"],
        "min_objectives": [min(row[i] for row in front) for i in range(2)],
        "all_schedules_valid": True,
        "archive_matches_history": True,
        "hv_monotonic": True,
        "evaluation_trace": problem.trace,
        "operator_selection_history": algorithm.operator_history,
        "solutions": solutions,
        "known_front_covered": None if known_front is None else {tuple(p) for p in front} == {tuple(p) for p in known_front},
    }
    signature_data = {
        "trace": problem.trace,
        "solutions": solutions,
        "snapshots": curve,
        "operator_selection_history": algorithm.operator_history,
    }
    if layout["variant"] != "baseline":
        result["micro_populations"] = [
            [{"objectives": res.F, "decision_vector": res.decision_vector.tolist()} for res in group]
            for group in algorithm.micro_populations
        ]
        result["parent_selection_counts"] = dict(algorithm.parent_selector.selection_counts)
        signature_data.update(
            micro_populations=result["micro_populations"],
            parent_selection_counts=result["parent_selection_counts"],
        )
    result["reproducibility_signature"] = digest(signature_data)
    return result


def run_case(instance, settings, seed, checkpoints, reference, known_front=None):
    """Dispatch one (instance, seed) run to DQCE or standard MOEA/D validation runner."""
    if settings.get("dqce", False):
        return _run_dqce_case(instance, settings, seed, checkpoints, reference, known_front)
    case = run_validation_case(instance, settings, seed, checkpoints, reference, known_front)
    case["dqce"] = False
    return case


def validate_case_record(case, settings, checkpoints, bounds, hv_reference):
    """Independently re-verify a loaded or computed case record against all protocol checks."""
    issues = []
    budget = settings["evaluations"]
    if case.get("actual_evaluations") != budget or len(case.get("evaluation_trace", [])) != budget:
        issues.append("nfe_mismatch")
    if not case.get("all_schedules_valid", False):
        issues.append("invalid_schedule")

    snapshots = case.get("snapshots", [])
    if [pt["nfe"] for pt in snapshots] != list(checkpoints):
        issues.append("checkpoint_mismatch")
    else:
        trace = case.get("evaluation_trace", [])
        for pt in snapshots:
            expected = independent_pareto_front(trace[:pt["nfe"]])
            if {tuple(p) for p in pt["front"]} != expected or len(pt["front"]) != len(expected):
                issues.append(f"pareto_history_mismatch_at_{pt['nfe']}")
                break
            expected_hv = normalized_hypervolume(pt["front"], bounds, hv_reference)
            if abs(pt["hv"] - expected_hv) > 1e-12:
                issues.append(f"hv_mismatch_at_{pt['nfe']}")
                break
        if any(a["hv"] > b["hv"] + 1e-12 for a, b in zip(snapshots, snapshots[1:])):
            issues.append("hv_decreased")

    if not case.get("archive_matches_history", False):
        issues.append("archive_matches_history_false")
    if not case.get("hv_monotonic", False):
        issues.append("hv_monotonic_false")

    return {
        "instance_id": case.get("instance_id"),
        "seed": case.get("seed"),
        "valid": not issues,
        "issues": issues,
        "actual_evaluations": case.get("actual_evaluations"),
        "all_schedules_valid": bool(case.get("all_schedules_valid", False)),
        "archive_matches_history": bool(case.get("archive_matches_history", False)),
        "hv_monotonic": bool(case.get("hv_monotonic", False)),
    }


def _summarize_instance(identifier, family, cases, bounds):
    """Aggregate per-seed metrics for one instance using final_hv_mean column naming."""
    def stats(key):
        values = [c[key] for c in cases]
        return mean(values), stdev(values) if len(values) > 1 else 0.0

    final_hv_mean, final_hv_std = stats("final_hv")
    final_hvs = [c["final_hv"] for c in cases]
    time_mean, time_std = stats("elapsed_seconds")
    cmax_vals = [c["min_objectives"][0] for c in cases]
    workload_vals = [c["min_objectives"][1] for c in cases]
    valid_runs = sum(
        1 for c in cases
        if c["all_schedules_valid"] and c["archive_matches_history"] and c["hv_monotonic"]
    )
    monotonic_runs = sum(1 for c in cases if c["hv_monotonic"])

    return {
        "instance": identifier,
        "family": family,
        "runs": len(cases),
        "variant": cases[0]["variant"],
        "number_of_subproblems": cases[0]["number_of_subproblems"],
        "micro_population_size": cases[0]["micro_population_size"],
        "population_size": cases[0]["population_size"],
        "initial_evaluations": cases[0]["initial_evaluations"],
        "initial_hv_mean": mean(c["initial_hv"] for c in cases),
        "final_hv_mean": final_hv_mean,
        "final_hv_std": final_hv_std,
        "final_hv_min": min(final_hvs),
        "final_hv_max": max(final_hvs),
        "hv_gain_mean": mean(c["hv_gain"] for c in cases),
        "hv_improved_runs": sum(c["hv_gain"] > 1e-12 for c in cases),
        "makespan_best": min(cmax_vals),
        "makespan_mean": mean(cmax_vals),
        "makespan_std": stdev(cmax_vals) if len(cmax_vals) > 1 else 0.0,
        "total_workload_best": min(workload_vals),
        "total_workload_mean": mean(workload_vals),
        "total_workload_std": stdev(workload_vals) if len(workload_vals) > 1 else 0.0,
        "archive_size_mean": mean(c["archive_size"] for c in cases),
        "seconds_mean": time_mean,
        "seconds_std": time_std,
        "valid_runs": valid_runs,
        "hv_monotonic_rate": monotonic_runs / len(cases),
        "constant_objectives": bounds["constant_objectives"],
        "known_front_covered_runs": (
            None if cases[0].get("known_front_covered") is None
            else sum(bool(c["known_front_covered"]) for c in cases)
        ),
    }


def write_json(path, value, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def save_case(path, value):
    write_json(path, {**value, "integrity_sha256": digest(value)}, exclusive=True)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence_per_instance(output_dir, all_cases, num_seeds):
    """Save one mean +/- SD HV convergence PNG per instance into convergence/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conv_dir = Path(output_dir) / "convergence"
    conv_dir.mkdir(parents=True, exist_ok=True)
    for identifier, cases in all_cases.items():
        if not cases or not cases[0].get("snapshots"):
            continue
        nfe = [point["nfe"] for point in cases[0]["snapshots"]]
        values = np.array([[point["hv"] for point in case["snapshots"]] for case in cases], dtype=float)
        average = values.mean(axis=0)
        deviation = values.std(axis=0, ddof=1) if len(cases) > 1 else np.zeros(len(nfe))
        figure, axis = plt.subplots(figsize=(5.5, 3.8))
        axis.plot(nfe, average, marker="o", color="#236b8e")
        axis.fill_between(
            nfe,
            np.maximum(0, average - deviation),
            np.minimum(1, average + deviation),
            color="#236b8e",
            alpha=0.18,
        )
        axis.set(title=f"{identifier} ({num_seeds} seeds)", xlabel="NFE", ylabel="Normalized HV")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.grid(alpha=0.22)
        figure.tight_layout()
        figure.savefig(conv_dir / f"{identifier}.png", dpi=150)
        plt.close(figure)


def run_study(config_path, output_dir, resume=False, make_plot=True, root=ROOT):
    """Execute or resume a complete FJSP study from a config file and verify all outputs."""
    root = Path(root).resolve()
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()

    protocol, config_bytes = load_config(config_path, root=root)
    settings = protocol["algorithm"]

    models, inputs, bounds = {}, {}, {}
    for entry in protocol["instances"]:
        source = (root / entry["path"]).resolve()
        if not source.is_relative_to((root / "instance").resolve()):
            raise ValueError("Config instances must stay inside the project's instance directory")
        content = source.read_bytes()
        identifier = entry["id"]
        models[identifier] = parse_instance(content.decode("utf-8-sig"), source.stem)
        inputs[identifier] = {"path": entry["path"], "sha256": sha256(content).hexdigest()}
        bounds[identifier] = objective_bounds(models[identifier])

    code = runtime_fingerprint(root)
    identity = {
        "protocol_sha256": sha256(config_bytes).hexdigest(),
        "code_sha256": code["digest"],
        "inputs": inputs,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    manifest_path = output_dir / "manifest.json"
    if output_dir.exists():
        if not resume or not manifest_path.is_file():
            raise ValueError("Output directory already exists; choose a new directory or use --resume")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity:
            raise ValueError("Resume refused: config, runtime code, inputs or environment changed")
    else:
        output_dir.mkdir(parents=True)
        manifest = {
            "identity": identity,
            "protocol": protocol,
            "bounds": bounds,
            "runtime_source": code,
            "environment": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
            },
        }
        write_json(manifest_path, manifest, exclusive=True)

    for folder in ("runs", "replays"):
        (output_dir / folder).mkdir(exist_ok=True)

    all_cases = {}
    summaries = []
    rows = []
    replay_checks = []
    validation_records = []
    total = len(protocol["instances"]) * len(protocol["seeds"])
    done = 0

    for entry in protocol["instances"]:
        identifier = entry["id"]
        cases = []
        for seed in protocol["seeds"]:
            run_path = output_dir / "runs" / f"{identifier}_seed{seed}.json"
            reused = run_path.exists()
            if reused:
                case = read_case(run_path, identifier, seed)
            else:
                case = run_case(
                    models[identifier], settings, seed,
                    protocol["checkpoints"], protocol["hv_reference"], entry.get("known_front"),
                )
                case.update(instance_id=identifier, family=entry["family"])
                save_case(run_path, case)

            check = validate_case_record(
                case, settings, protocol["checkpoints"], bounds[identifier], protocol["hv_reference"],
            )
            validation_records.append(check)
            if not check["valid"]:
                raise AssertionError(f"Validation failed for {identifier} seed={seed}: {check['issues']}")

            cases.append(case)
            done += 1
            print(
                f"[{done}/{total}] {identifier} seed={seed}: HV {case['initial_hv']:.6f} -> "
                f"{case['final_hv']:.6f}, NFE={case['actual_evaluations']}, "
                f"{case['elapsed_seconds']:.2f}s" + (" (reused)" if reused else ""),
                flush=True,
            )
            rows.append({
                "instance": identifier,
                "family": entry["family"],
                "seed": seed,
                "variant": case["variant"],
                "dqce": case.get("dqce", False),
                "population_size": case["population_size"],
                "number_of_subproblems": case["number_of_subproblems"],
                "micro_population_size": case["micro_population_size"],
                "nfe": case["actual_evaluations"],
                "initial_hv": case["initial_hv"],
                "final_hv": case["final_hv"],
                "hv_gain": case["hv_gain"],
                "makespan": case["min_objectives"][0],
                "total_workload": case["min_objectives"][1],
                "archive_size": case["archive_size"],
                "elapsed_seconds": case["elapsed_seconds"],
                "valid": check["valid"],
            })

        all_cases[identifier] = cases
        summaries.append(_summarize_instance(identifier, entry["family"], cases, bounds[identifier]))

        repeat_seed = protocol.get("repeat_seed")
        if repeat_seed is not None:
            replay_path = output_dir / "replays" / f"{identifier}_seed{repeat_seed}.json"
            if replay_path.exists():
                repeated = read_case(replay_path, identifier, repeat_seed)
            else:
                repeated = run_case(
                    models[identifier], settings, repeat_seed,
                    protocol["checkpoints"], protocol["hv_reference"], entry.get("known_front"),
                )
                repeated.update(instance_id=identifier, family=entry["family"])
                save_case(replay_path, repeated)
            original = next(c for c in cases if c["seed"] == repeat_seed)
            identical = repeated["reproducibility_signature"] == original["reproducibility_signature"]
            replay_checks.append({"instance": identifier, "seed": repeat_seed, "identical": identical})
            if not identical:
                raise AssertionError(f"Replay differs from primary run for {identifier} seed={repeat_seed}")
            print(f"  replay {identifier} seed={repeat_seed}: identical trace, archive and schedules", flush=True)

    if runtime_fingerprint(root)["digest"] != identity["code_sha256"]:
        raise RuntimeError("Runtime sources changed while the study was running")
    for identifier, source in inputs.items():
        if sha256((root / source["path"]).read_bytes()).hexdigest() != source["sha256"]:
            raise RuntimeError(f"Input changed during the study: {identifier}")

    write_csv(output_dir / "runs.csv", rows)
    write_csv(output_dir / "summary.csv", summaries)

    valid_runs = sum(1 for rec in validation_records if rec["valid"])
    validation_report = {
        "schema_version": 1,
        "total_runs": total,
        "valid_runs": valid_runs,
        "all_valid": valid_runs == total and all(c["identical"] for c in replay_checks),
        "checks": validation_records,
        "replay_checks": replay_checks,
    }
    write_json(output_dir / "validation.json", validation_report)

    report = {
        "study": protocol.get("study"),
        "algorithm": settings,
        "primary_runs": total,
        "replay_runs": len(replay_checks),
        "valid_runs": valid_runs,
        "primary_nfe": sum(row["nfe"] for row in rows),
        "summaries": summaries,
        "replay_checks": replay_checks,
        "bounds": bounds,
        "hv_reference": protocol["hv_reference"],
    }
    write_json(output_dir / "summary.json", report)

    mode_label = "DQCE" if settings.get("dqce", False) else "MOEA/D"
    variant = settings.get("variant", "baseline")
    initializer = settings.get("initializer", "baseline")
    markdown = [
        f"# Đánh giá {mode_label}-FJSP (variant={variant}, initializer={initializer})",
        "",
        f"{total} lượt chạy chính; {len(replay_checks)} lượt replay.",
        "",
        "| Instance | Final HV mean +/- SD | Mean HV gain | Best Cmax | Best Workload | Mean seconds | Valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown += [
        f"| {s['instance']} | {s['final_hv_mean']:.6f} +/- {s['final_hv_std']:.6f} | "
        f"{s['hv_gain_mean']:.6f} | {s['makespan_best']} | {s['total_workload_best']} | "
        f"{s['seconds_mean']:.3f} | {s['valid_runs']}/{s['runs']} |"
        for s in summaries
    ]
    (output_dir / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    if make_plot:
        plot_convergence_per_instance(output_dir, all_cases, len(protocol["seeds"]))

    completion_path = output_dir / "completion.json"
    if not completion_path.exists():
        write_json(
            completion_path,
            {
                "identity": identity,
                "primary_runs": total,
                "replay_runs": len(replay_checks),
                "valid_runs": valid_runs,
                "all_valid": validation_report["all_valid"],
            },
            exclusive=True,
        )

    print(
        f"Completed: {valid_runs}/{total} valid primary runs; {len(replay_checks)} deterministic replays",
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to evaluation JSON config")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume into an existing output directory")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating convergence PNGs")
    args = parser.parse_args()
    run_study(args.config, args.output_dir, resume=args.resume, make_plot=not args.no_plot)


if __name__ == "__main__":
    main()
