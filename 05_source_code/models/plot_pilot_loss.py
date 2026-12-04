"""
Plot Phase 3B.1 Pilot Loss Curve.
"""

from pathlib import Path
import json
import matplotlib.pyplot as plt

project_root = Path(r"C:\AiSpry")
summary_path = project_root / "08_outputs" / "phase3b1_pilot" / "pilot_summary.json"

with open(summary_path, "r", encoding="utf-8") as f:
    data = json.load(f)

history = data["batch_history"]
batches = [h["batch_index"] for h in history]
total_loss = [h["total_loss"] for h in history]
cls_loss = [h["loss_classifier"] for h in history]
box_loss = [h["loss_box_reg"] for h in history]
mask_loss = [h["loss_mask"] for h in history]
obj_loss = [h["loss_objectness"] for h in history]
rpn_loss = [h["loss_rpn_box_reg"] for h in history]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

# Left: Total Loss
ax1.plot(batches, total_loss, marker="o", linewidth=2.5, color="#1f77b4", label="Total Loss")
ax1.set_title("Phase 3B.1 Pilot Total Loss Progression (10 Batches, CPU)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Batch Index", fontsize=10)
ax1.set_ylabel("Total Loss", fontsize=10)
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.set_xticks(batches)
for b, l in zip(batches, total_loss):
    ax1.annotate(f"{l:.2f}", (b, l), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax1.legend()

# Right: Component Losses
ax2.plot(batches, cls_loss, marker="s", linewidth=1.8, label="Classifier Loss")
ax2.plot(batches, box_loss, marker="^", linewidth=1.8, label="Box Reg Loss")
ax2.plot(batches, mask_loss, marker="d", linewidth=1.8, label="Mask Loss")
ax2.plot(batches, obj_loss, marker="v", linewidth=1.8, label="Objectness Loss")
ax2.plot(batches, rpn_loss, marker="x", linewidth=1.8, label="RPN Box Reg Loss")
ax2.set_title("Loss Breakdown by Component", fontsize=11, fontweight="bold")
ax2.set_xlabel("Batch Index", fontsize=10)
ax2.set_ylabel("Loss Value", fontsize=10)
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.set_xticks(batches)
ax2.legend()

plt.tight_layout()
out_plot = project_root / "08_outputs" / "phase3b1_pilot" / "pilot_loss_curve.png"
plt.savefig(out_plot, bbox_inches="tight")
plt.close()
print(f"Saved plot: {out_plot}")
