"""Regression tests for shared FJSP study I/O and comparison helpers."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from comparison_metrics import pooled_pareto_front, reference_pareto_front, sample_std
from moead_framework.tool.fjsp_experiments import digest
from study_io import load_study, read_case


def _write_case(path, identifier="mk01_loose", seed=0, points=None):
    value = {
        "instance_id": identifier,
        "seed": seed,
        "objective_vectors": points or [[1, 3], [2, 2], [3, 1], [2, 4]],
    }
    path.write_text(json.dumps({**value, "integrity_sha256": digest(value)}), encoding="utf-8")
    return value


def test_read_case_checks_checksum_and_identity(tmp_path):
    path = tmp_path / "run.json"
    expected = _write_case(path)
    assert read_case(path, "mk01_loose", 0) == expected

    with pytest.raises(ValueError, match="integrity/identity"):
        read_case(path, "other_instance", 0)
    with pytest.raises(ValueError, match="integrity/identity"):
        read_case(path, "mk01_loose", 1)

    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["objective_vectors"][0][0] = 99
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity/identity"):
        read_case(path, "mk01_loose", 0)


def test_load_study_groups_runs_and_sorts_seeds(tmp_path):
    study = tmp_path / "study"
    runs = study / "runs"
    runs.mkdir(parents=True)
    (study / "manifest.json").write_text(
        json.dumps({"bounds": {"mk01_loose": [10, 20]}, "protocol": {}}), encoding="utf-8"
    )
    _write_case(runs / "mk01_loose_seed2.json", seed=2)
    _write_case(runs / "mk01_loose_seed0.json", seed=0)

    cases, bounds, manifest = load_study(study)
    assert [case["seed"] for case in cases["mk01_loose"]] == [0, 2]
    assert bounds == manifest["bounds"]


def test_shared_comparison_metrics_preserve_front_and_std_behavior():
    first = [{"objective_vectors": [[1, 3], [2, 2]]}]
    second = [{"objective_vectors": [[3, 1], [2, 4]]}]
    expected = {(1, 3), (2, 2), (3, 1)}
    assert {tuple(point) for point in pooled_pareto_front(first + second)} == expected
    assert {tuple(point) for point in reference_pareto_front(first, second)} == expected
    assert sample_std([1, 3]) == pytest.approx(2 ** 0.5)
    assert sample_std([5]) == 0.0


def test_runtime_fingerprint_includes_shared_study_io_and_tracks_its_changes(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluate_fjsp_fingerprint_test", ROOT / "scripts/evaluate_fjsp.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    (tmp_path / "scripts").mkdir()
    (tmp_path / "vendor/moead_framework").mkdir(parents=True)
    (tmp_path / "scripts/evaluate_fjsp.py").write_text("version = 1\n", encoding="utf-8")
    helper = tmp_path / "scripts/study_io.py"
    helper.write_text("version = 1\n", encoding="utf-8")
    (tmp_path / "requirements-lock.txt").write_text("", encoding="utf-8")

    before = evaluator.runtime_fingerprint(tmp_path)
    assert "scripts/study_io.py" in before["files"]
    helper.write_text("version = 2\n", encoding="utf-8")
    after = evaluator.runtime_fingerprint(tmp_path)
    assert before["digest"] != after["digest"]
