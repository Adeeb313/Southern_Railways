"""
Visualization and Reporting Script for Southern Railway OHE-MRI Dataset Splits (Phase 2 Final).
Generates publication-quality charts and a comprehensive summary report in 08_outputs/phase2_final/:
1. split_distribution.png: Train/Val/Test image count and percentage.
2. class_distribution_by_split.png: Instance counts per active class across splits.
3. scenario_distribution_by_split.png: Scenario counts (Normal, Bridge, Mast) per split.
4. temporal_sequence_timeline.png: Sequence group timeline showing purge gaps and split allocations.
5. phase2_split_report.json: Complete statistical summary and audit metrics.
"""

import json
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "04_datasets" / "splits"
OUTPUT_DIR_FINAL = PROJECT_ROOT / "08_outputs" / "phase2_final"
OUTPUT_DIR_LEGACY = PROJECT_ROOT / "08_outputs" / "phase2_splits"


def visualize_splits():
    OUTPUT_DIR_FINAL.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR_LEGACY.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Load Split Data
    with open(SPLITS_DIR / "split_summary.json", "r", encoding="utf-8") as f:
        summary_data = json.load(f)["metadata"]

    with open(PROJECT_ROOT / "canonical_class_mapping.json", "r", encoding="utf-8") as f:
        canonical_classes = {c["canonical_id"]: c["category_name"] for c in json.load(f)["classes"] if c["active_for_training"]}

    split_coco = {}
    for sp in ["train", "val", "test"]:
        with open(SPLITS_DIR / f"{sp if sp != 'val' else 'val'}_coco.json", "r", encoding="utf-8") as f:
            split_coco[sp] = json.load(f)

    # 1. Split Distribution Chart
    counts = [summary_data["actual_counts"]["train"], summary_data["actual_counts"]["val"], summary_data["actual_counts"]["test"]]
    pcts = [summary_data["actual_percentages"]["train"], summary_data["actual_percentages"]["val"], summary_data["actual_percentages"]["test"]]
    labels = ["Train", "Validation", "Test"]
    colors = ["#2b5c8f", "#d97724", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="black", linewidth=1.2)
    for bar, count, pct in zip(bars, counts, pcts):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 8, f"{count} images\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts) + 60)
    ax.set_title("OHE Dataset - Final Train / Validation / Test Image Split (Alternative A)", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    dist_paths = [OUTPUT_DIR_FINAL / "split_distribution.png", OUTPUT_DIR_LEGACY / "split_distribution.png"]
    for p in dist_paths:
        plt.savefig(p)
    plt.close()
    print(f"Saved: {dist_paths[0]}")

    # 2. Class Distribution by Split
    class_ids = sorted(canonical_classes.keys())
    class_names = [canonical_classes[cid] for cid in class_ids]

    train_class_counts = []
    val_class_counts = []
    test_class_counts = []

    for cid in class_ids:
        train_class_counts.append(sum(1 for a in split_coco["train"]["annotations"] if a["category_id"] == cid))
        val_class_counts.append(sum(1 for a in split_coco["val"]["annotations"] if a["category_id"] == cid))
        test_class_counts.append(sum(1 for a in split_coco["test"]["annotations"] if a["category_id"] == cid))

    x = np.arange(len(class_names))
    width = 0.28

    fig, ax = plt.subplots(figsize=(15, 8), dpi=150)
    b1 = ax.bar(x - width, train_class_counts, width, label=f"Train ({sum(train_class_counts)})", color="#2b5c8f", edgecolor="black", linewidth=0.8)
    b2 = ax.bar(x, val_class_counts, width, label=f"Validation ({sum(val_class_counts)})", color="#d97724", edgecolor="black", linewidth=0.8)
    b3 = ax.bar(x + width, test_class_counts, width, label=f"Test ({sum(test_class_counts)})", color="#2ca02c", edgecolor="black", linewidth=0.8)

    ax.set_ylabel("Annotation Instances", fontsize=12)
    ax.set_title("OHE Dataset - Class Instance Distribution by Split (All 15 Active Classes)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    class_paths = [OUTPUT_DIR_FINAL / "class_distribution_by_split.png", OUTPUT_DIR_LEGACY / "class_distribution_by_split.png"]
    for p in class_paths:
        plt.savefig(p)
    plt.close()
    print(f"Saved: {class_paths[0]}")

    # 3. Scenario Distribution by Split
    scenarios = ["normal", "bridge", "mast"]
    train_scen = [sum(1 for img in split_coco["train"]["images"] if img["original_subset"] == s) for s in scenarios]
    val_scen = [sum(1 for img in split_coco["val"]["images"] if img["original_subset"] == s) for s in scenarios]
    test_scen = [sum(1 for img in split_coco["test"]["images"] if img["original_subset"] == s) for s in scenarios]

    x_s = np.arange(len(scenarios))
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    b1 = ax.bar(x_s - width, train_scen, width, label="Train", color="#2b5c8f", edgecolor="black", linewidth=0.8)
    b2 = ax.bar(x_s, val_scen, width, label="Validation", color="#d97724", edgecolor="black", linewidth=0.8)
    b3 = ax.bar(x_s + width, test_scen, width, label="Test", color="#2ca02c", edgecolor="black", linewidth=0.8)

    for bar, val in zip(b1, train_scen):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    for bar, val in zip(b2, val_scen):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    for bar, val in zip(b3, test_scen):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Image Count", fontsize=12)
    ax.set_title("OHE Dataset - Scenario Distribution across Splits (Alternative A)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x_s)
    ax.set_xticklabels([f"{s.capitalize()} ({train_scen[i] + val_scen[i] + test_scen[i]})" for i, s in enumerate(scenarios)], fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    scen_paths = [OUTPUT_DIR_FINAL / "scenario_distribution_by_split.png", OUTPUT_DIR_LEGACY / "scenario_distribution_by_split.png"]
    for p in scen_paths:
        plt.savefig(p)
    plt.close()
    print(f"Saved: {scen_paths[0]}")

    # 4. Temporal Sequence Timeline
    manifest_path = SPLITS_DIR / "manifest_splits.csv"
    group_info = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = row["sequence_group"]
            if row["video_id"] != "video__01__24":
                continue
            t = int(row["video_offset_ms"]) / 1000.0
            sp = row["split"]
            if gid not in group_info:
                group_info[gid] = {"min_t": t, "max_t": t, "split": sp, "count": 0}
            else:
                group_info[gid]["min_t"] = min(group_info[gid]["min_t"], t)
                group_info[gid]["max_t"] = max(group_info[gid]["max_t"], t)
                group_info[gid]["count"] += 1

    sorted_gids = sorted(group_info.keys())
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)
    color_map = {"train": "#2b5c8f", "val": "#d97724", "test": "#2ca02c"}

    for idx, gid in enumerate(sorted_gids):
        info = group_info[gid]
        t0 = info["min_t"]
        t1 = max(info["max_t"], t0 + 1.0)
        dur = t1 - t0
        sp = info["split"]
        ax.barh(0, dur, left=t0, height=0.4, color=color_map[sp], edgecolor="black", linewidth=0.8)
        ax.text((t0 + t1) / 2, 0.28, gid.replace("v1_", ""), ha="center", va="bottom", fontsize=8, rotation=90)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color_map["train"], ec="black", label="Train (412 imgs, 13 grps)"),
        plt.Rectangle((0, 0), 1, 1, color=color_map["val"], ec="black", label="Validation (88 imgs, 5 grps)"),
        plt.Rectangle((0, 0), 1, 1, color=color_map["test"], ec="black", label="Test (89 imgs, 4 grps)")
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=11)
    ax.set_yticks([])
    ax.set_xlabel("Video Timeline (seconds)", fontsize=12)
    ax.set_title("Video 1 Sequence Groups Timeline with Purge Gaps (Alternative A)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlim(0, 680)
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()
    timeline_paths = [OUTPUT_DIR_FINAL / "temporal_sequence_timeline.png", OUTPUT_DIR_LEGACY / "temporal_sequence_timeline.png"]
    for p in timeline_paths:
        plt.savefig(p)
    plt.close()
    print(f"Saved: {timeline_paths[0]}")

    # 5. Save Comprehensive Phase 2 Final Report
    report_data = {
        "dataset_name": "Southern Railway OHE-MRI Computer Vision Dataset",
        "phase": "2.3_final",
        "allocation_strategy": "explicit_groups_alternative_a",
        "split_summary": summary_data,
        "artifacts_generated": {
            "canonical_mapping_json": "canonical_class_mapping.json",
            "canonical_mapping_csv": "canonical_class_mapping.csv",
            "unified_coco": "04_datasets/processed/unified_coco.json",
            "exclusion_log": "04_datasets/processed/exclusion_log.json",
            "image_manifest": "04_datasets/processed/image_manifest.csv",
            "train_coco": "04_datasets/splits/train_coco.json",
            "val_coco": "04_datasets/splits/val_coco.json",
            "test_coco": "04_datasets/splits/test_coco.json",
            "train_csv": "04_datasets/splits/train.csv",
            "val_csv": "04_datasets/splits/validation.csv",
            "test_csv": "04_datasets/splits/test.csv",
            "manifest_splits_csv": "04_datasets/splits/manifest_splits.csv",
            "split_summary_json": "04_datasets/splits/split_summary.json",
            "split_verification_report": "04_datasets/splits/split_verification_report.json"
        },
        "charts_generated": [
            str(OUTPUT_DIR_FINAL / "split_distribution.png"),
            str(OUTPUT_DIR_FINAL / "class_distribution_by_split.png"),
            str(OUTPUT_DIR_FINAL / "scenario_distribution_by_split.png"),
            str(OUTPUT_DIR_FINAL / "temporal_sequence_timeline.png")
        ]
    }
    phase2_report_paths = [OUTPUT_DIR_FINAL / "phase2_split_report.json", OUTPUT_DIR_LEGACY / "phase2_split_report.json"]
    for p in phase2_report_paths:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)
    print(f"Saved: {phase2_report_paths[0]}")


if __name__ == "__main__":
    visualize_splits()
