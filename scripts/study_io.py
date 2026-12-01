"""Read and verify persisted FJSP study results."""

from collections import defaultdict
import json
from pathlib import Path
import re

from moead_framework.tool.fjsp_experiments import digest


RUN_NAME = re.compile(r"(.+)_seed(\d+)\.json")


def read_case(path, identifier, seed):
    """Read a run result after verifying its checksum and identity."""
    path = Path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    checksum = value.pop("integrity_sha256")
    if digest(value) != checksum or value["instance_id"] != identifier or value["seed"] != seed:
        raise ValueError(f"Result integrity/identity check failed: {path}")
    return value


def load_study(study_dir):
    """Load a study's checked run records, bounds, and manifest."""
    study_dir = Path(study_dir).resolve()
    manifest_path = study_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {study_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bounds = manifest["bounds"]
    runs_dir = study_dir / "runs"
    if not runs_dir.is_dir():
        raise ValueError(f"Missing runs/ directory in {study_dir}")

    cases_by_instance = defaultdict(list)
    for path in sorted(runs_dir.glob("*.json")):
        match = RUN_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected run filename: {path.name}")
        identifier, seed = match.group(1), int(match.group(2))
        cases_by_instance[identifier].append(read_case(path, identifier, seed))
    for cases in cases_by_instance.values():
        cases.sort(key=lambda case: case["seed"])
    return dict(cases_by_instance), bounds, manifest
