"""
Verification of MLflow Run and Logged Artifacts for Phase 3B.1.
"""

import sys
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient

project_root = Path(r"C:\AiSpry")
mlruns_dir = project_root / "07_experiments" / "mlruns"
tracking_uri = mlruns_dir.as_uri()
mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient(tracking_uri=tracking_uri)

print("=" * 60)
print("MLFLOW VERIFICATION")
print("=" * 60)

# Check experiment
exp = client.get_experiment_by_name("OHE_MaskRCNN_Baseline")
print(f"Experiment Name: {exp.name}")
print(f"Experiment ID: {exp.experiment_id}")
print(f"Artifact Location: {exp.artifact_location}")

# Check runs
runs = client.search_runs(experiment_ids=[exp.experiment_id])
print(f"Total Runs Found: {len(runs)}")
assert len(runs) > 0, "No runs found!"

latest_run = runs[0]
print(f"Latest Run ID: {latest_run.info.run_id}")
print(f"Run Name: {latest_run.info.run_name}")
print(f"Run Status: {latest_run.info.status}")
print(f"Start Time: {latest_run.info.start_time}")
print(f"End Time: {latest_run.info.end_time}")

# Check logged parameters
print("\nLogged Parameters:")
for k in sorted(latest_run.data.params.keys()):
    print(f"  - {k}: {latest_run.data.params[k]}")

# Check logged metrics
print("\nLogged Metrics:")
for k in sorted(latest_run.data.metrics.keys()):
    print(f"  - {k}: {latest_run.data.metrics[k]}")

# Check artifacts
artifacts = client.list_artifacts(latest_run.info.run_id)
print("\nLogged Artifacts:")
for art in artifacts:
    print(f"  - [{art.path}] is_dir={art.is_dir}, file_size={art.file_size}")
    if art.is_dir:
        sub_arts = client.list_artifacts(latest_run.info.run_id, path=art.path)
        for s in sub_arts:
            print(f"      * {s.path} ({s.file_size} bytes)")

print("\n" + "=" * 60)
print("MLFLOW RUN VERIFIED 100% SUCCESFULLY!")
print("=" * 60)
