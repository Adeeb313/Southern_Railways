"""
mlflow_utils.py
---------------
MLflow tracking helpers for MobileSAM experiment logging.
Ensures reproducible run management, parameter capture, and clean closure.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Generator, Optional, Union
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import mlflow

logger = logging.getLogger("mobilesam_mlflow")

# Resolve project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_file_tracking_path(tracking_uri: str) -> str:
    """Converts a local path or file:// URI (POSIX or Windows) into a resolved local filesystem path string."""
    if tracking_uri.startswith("file:"):
        parsed = urlparse(tracking_uri)
        # On POSIX, urlparse('file:///tmp/foo').path == '/tmp/foo'; on Windows, url2pathname('/C:/foo') == 'C:\\foo'
        raw_path = unquote(parsed.path or "")
        if os.name == "nt":
            return url2pathname(raw_path)
        # Preserve leading slash for POSIX absolute URIs even when tested on Windows
        if tracking_uri.startswith("file:///") and not raw_path.startswith("/"):
            return "/" + raw_path
        return raw_path
    return tracking_uri


def setup_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """Configures MLflow tracking URI and active experiment."""
    if tracking_uri.startswith(("http://", "https://", "databricks://")):
        uri = tracking_uri
    else:
        clean_path = resolve_file_tracking_path(tracking_uri)
        tracking_path = Path(clean_path)
        if not tracking_path.is_absolute():
            tracking_path = (PROJECT_ROOT / tracking_path).resolve()
        else:
            tracking_path = tracking_path.resolve()

        tracking_path.mkdir(parents=True, exist_ok=True)
        uri = tracking_path.as_uri()

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow tracking URI: {uri} | Experiment: {experiment_name}")


def find_latest_experiment_run(
    experiment_name: str,
    run_name_prefix: str = "mobilesam_finetune",
    tracking_uri: str = "07_experiments/mlruns",
) -> Optional[str]:
    """Finds the most recent MLflow run ID matching the experiment and prefix."""
    try:
        setup_mlflow(tracking_uri, experiment_name)
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            return None
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
            max_results=10,
        )
        if runs.empty:
            return None
        for _, row in runs.iterrows():
            rname = row.get("tags.mlflow.runName", "")
            if run_name_prefix in str(rname):
                return str(row["run_id"])
    except Exception as e:
        logger.warning(f"Could not query MLflow for existing run: {e}")
    return None


def get_git_revision_tags() -> Dict[str, str]:
    """Safely captures current Git branch, commit hash, and dirty status for MLflow traceability."""
    tags: Dict[str, str] = {"git.commit": "uncommitted", "git.branch": "unknown", "git.dirty": "unknown"}
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        tags["git.branch"] = branch
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        tags["git.commit"] = commit
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        tags["git.dirty"] = "true" if dirty else "false"
    except Exception:
        pass
    return tags


def compute_file_sha256(file_path: Union[str, Path]) -> Optional[str]:
    """Computes SHA-256 hex digest of a file, returning None if missing."""
    p = Path(file_path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_dvc_version() -> str:
    """Returns installed DVC package version, or 'unavailable' if not installed."""
    try:
        from importlib.metadata import version

        return version("dvc")
    except Exception:
        return "unavailable"


def log_reproducibility_metadata(
    config_path: Optional[Union[str, Path]] = None,
    dataset_paths: Optional[Dict[str, Union[str, Path]]] = None,
    dvc_lock_path: Optional[Union[str, Path]] = "dvc.lock",
) -> Dict[str, str]:
    """Logs Git, DVC version/lockfile, config, and dataset full SHA-256 hashes as MLflow tags."""
    tags: Dict[str, str] = get_git_revision_tags()
    tags["dvc.version"] = get_dvc_version()
    if dvc_lock_path:
        lock_hash = compute_file_sha256(dvc_lock_path)
        if lock_hash:
            tags["dvc.lock_sha256"] = lock_hash
    if config_path:
        cfg_hash = compute_file_sha256(config_path)
        if cfg_hash:
            tags["config.sha256"] = cfg_hash
            tags["config.path"] = str(config_path)
    if dataset_paths:
        for name, dpath in dataset_paths.items():
            dhash = compute_file_sha256(dpath)
            if dhash:
                tags[f"dataset.{name}_sha256"] = dhash
    try:
        if mlflow.active_run() is not None:
            mlflow.set_tags(tags)
    except Exception as e:
        logger.warning(f"Could not log reproducibility metadata tags: {e}")
    return tags


@contextlib.contextmanager
def mlflow_run_context(
    run_name: str,
    tracking_uri: str = "07_experiments/mlruns",
    experiment_name: str = "OHE_MobileSAM_FineTuning",
    tags: Optional[Dict[str, str]] = None,
    run_id: Optional[str] = None,
) -> Generator[mlflow.ActiveRun, None, None]:
    """
    Context manager that safely initializes, sets up, resumes, or concludes an MLflow run.
    Ensures that any failure during training logs the exception before ending the run.
    """
    setup_mlflow(tracking_uri, experiment_name)
    active_tags = {"framework": "PyTorch", "model": "MobileSAM", "architecture": "vit_t"}
    active_tags.update(get_git_revision_tags())
    if tags:
        active_tags.update(tags)

    target_run = None
    if run_id:
        try:
            target_run = mlflow.start_run(run_id=run_id, tags=active_tags)
            logger.info(f"Resumed existing MLflow run: '{target_run.info.run_name}' (ID: {target_run.info.run_id})")
        except Exception as e:
            logger.warning(f"Could not resume original MLflow run {run_id} ({e}). Creating linked continuation run.")
            active_tags["resumed_from_run_id"] = str(run_id)
            target_run = mlflow.start_run(run_name=f"{run_name}_resumed", tags=active_tags)
            logger.info(f"Started linked MLflow continuation run: '{target_run.info.run_name}' (ID: {target_run.info.run_id})")
    else:
        target_run = mlflow.start_run(run_name=run_name, tags=active_tags)
        logger.info(f"Started MLflow run: '{run_name}' (ID: {target_run.info.run_id})")

    with target_run as run:
        try:
            yield run
        except Exception as e:
            mlflow.set_tag("run_status", "FAILED")
            mlflow.log_param("fatal_error", str(e))
            logger.error(f"Run '{run.info.run_name}' encountered exception: {e}")
            raise
        else:
            mlflow.set_tag("run_status", "COMPLETED")
            logger.info(f"Concluded MLflow run: '{run.info.run_name}' successfully.")


def log_nested_dict_params(params: Dict[str, Any], prefix: str = "") -> None:
    """Recursively flattens and logs nested configuration dicts to MLflow."""
    flat_params = {}
    for k, v in params.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            log_nested_dict_params(v, prefix=key)
        else:
            flat_params[key] = str(v) if isinstance(v, (list, tuple)) else v
    if flat_params:
        mlflow.log_params(flat_params)


def log_metrics_dict(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    """Logs numeric metrics dictionary to active MLflow run."""
    flat_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            flat_metrics[k] = float(v)
    if flat_metrics:
        mlflow.log_metrics(flat_metrics, step=step)


def log_artifact_file(file_path: Union[str, Path], artifact_path: Optional[str] = None) -> None:
    """Safely logs an artifact file to MLflow if it exists."""
    p = Path(file_path)
    if p.exists() and p.is_file():
        mlflow.log_artifact(str(p), artifact_path=artifact_path)
        logger.info(f"Logged artifact to MLflow: {p.name}")
    else:
        logger.warning(f"Artifact not found for logging: {file_path}")
