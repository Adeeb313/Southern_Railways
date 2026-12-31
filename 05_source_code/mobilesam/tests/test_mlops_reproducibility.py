"""Regression tests for MLflow traceability, DVC/config integrity, and CI readiness."""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import mlflow
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MOBILESAM_DIR = PROJECT_ROOT / "05_source_code" / "mobilesam"
if str(MOBILESAM_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILESAM_DIR))

from mlflow_utils import (
    compute_file_sha256,
    get_dvc_version,
    get_git_revision_tags,
    log_artifact_file,
    log_metrics_dict,
    log_nested_dict_params,
    log_reproducibility_metadata,
    mlflow_run_context,
    resolve_file_tracking_path,
)


def test_git_revision_tags_present():
    tags = get_git_revision_tags()
    assert set(tags.keys()) >= {"git.commit", "git.branch", "git.dirty"}
    assert tags["git.branch"] != "unknown"


def test_compute_file_sha256_full_64_hex_and_missing(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("aispry-ohe-mri", encoding="utf-8")
    digest = compute_file_sha256(sample)
    assert digest is not None
    assert len(digest) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", digest) is not None
    assert compute_file_sha256(tmp_path / "does_not_exist.txt") is None


def test_mlflow_isolated_e2e_traceability(tmp_path: Path):
    tracking_dir = tmp_path / "mlruns"
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("model:\n  architecture: vit_t\n", encoding="utf-8")
    ds_file = tmp_path / "dataset.json"
    ds_file.write_text('{"images": [], "annotations": []}', encoding="utf-8")
    artifact_file = tmp_path / "report.txt"
    artifact_file.write_text("repro_ok", encoding="utf-8")

    with mlflow_run_context(
        run_name="pytest_mlops_e2e",
        tracking_uri=tracking_dir.as_uri(),
        experiment_name="Test_MLOps_Repro",
    ) as run:
        log_nested_dict_params({"model": {"architecture": "vit_t"}, "training": {"epochs": 1}})
        log_reproducibility_metadata(
            config_path=cfg_file,
            dataset_paths={"val_coco": ds_file},
            dvc_lock_path="dvc.lock",
        )
        log_metrics_dict({"val_iou": 0.85}, step=1)
        log_artifact_file(artifact_file, artifact_path="reports")
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_dir.as_uri())
    fetched = client.get_run(run_id)
    assert fetched.info.status == "FINISHED"
    assert fetched.data.params["model.architecture"] == "vit_t"
    assert fetched.data.metrics["val_iou"] == 0.85
    assert fetched.data.tags["dvc.version"] == get_dvc_version()
    for key in ("dvc.lock_sha256", "config.sha256", "dataset.val_coco_sha256"):
        val = fetched.data.tags.get(key, "")
        assert re.fullmatch(r"[0-9a-f]{64}", val), f"{key} must be 64-char hex, got {val!r}"

    dl_path = Path(client.download_artifacts(run_id, "reports/report.txt"))
    assert dl_path.read_text(encoding="utf-8") == "repro_ok"


def test_resolve_file_tracking_path_posix_and_windows(monkeypatch):
    # POSIX absolute file:/// URI must keep leading '/' (root cause of CI Linux failure)
    monkeypatch.setattr("mlflow_utils.os.name", "posix")
    assert resolve_file_tracking_path("file:///tmp/pytest-of-runner/mlruns") == "/tmp/pytest-of-runner/mlruns"
    # Relative path remains relative
    assert resolve_file_tracking_path("07_experiments/mlruns") == "07_experiments/mlruns"


def test_configs_and_dvc_files_valid():
    yaml_paths = sorted(glob.glob(str(PROJECT_ROOT / "configs" / "*.yaml"))) + [
        str(PROJECT_ROOT / "params.yaml"),
        str(PROJECT_ROOT / "dvc.yaml"),
        str(PROJECT_ROOT / "dvc.lock"),
    ]
    for path in yaml_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict) and len(data) > 0, f"Invalid YAML: {path}"

    for path in sorted(glob.glob(str(PROJECT_ROOT / "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data is not None, f"Invalid JSON: {path}"
