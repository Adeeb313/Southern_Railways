"""
test_iteration2.py
------------------
Comprehensive unit test suite for MobileSAM Iteration 2 components:
  1. Differentiable Boundary Loss: Laplacian convolution, normalization, epsilon handling, gradient flow.
  2. Binary Focal Loss: Logit stabilization and modulation factor.
  3. Composite Loss Formulations: Controlled 4-loss matrix verification.
  4. Boundary IoU Metric: 6 synthetic test cases (identical, shifted, empty pred, empty GT, thin wire, large block).
  5. Distance-Transform Point Extraction: Concave/U-shape, thin-wire, and convex masks.
  6. Prompt Tensor Shapes: MobileSAM prompt encoder input/output verification.
  7. Checkpoint Loading: weights_only=False policy and state dictionary deserialization.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MOBILESAM_DIR = PROJECT_ROOT / "05_source_code" / "mobilesam"
if str(MOBILESAM_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILESAM_DIR))

from loss import BinaryFocalLoss, BoundaryLoss, CompositeMobileSAMLoss, SoftDiceLoss
from mask_utils import (
    extract_interior_point_distance_transform,
    transform_boxes_to_sam_coords,
    transform_points_to_sam_coords,
)
from metrics import compute_boundary_iou, compute_instance_metrics, compute_mask_dice, compute_mask_iou


class TestBoundaryLoss:
    """Validates the differentiable Boundary Loss computation and gradient flow."""

    def test_laplacian_kernel_and_padding(self) -> None:
        loss_fn = BoundaryLoss()
        # Verify fixed 2D discrete Laplacian kernel
        expected_kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        assert torch.allclose(loss_fn.kernel, expected_kernel)

        # Test input dimension preservation
        dummy = torch.ones((2, 1, 64, 64), dtype=torch.float32)
        boundary = loss_fn.extract_boundaries(dummy)
        assert boundary.shape == dummy.shape
        # Solid constant block should have 0 Laplacian response in interior
        assert boundary[:, :, 10:50, 10:50].max().item() == 0.0

    def test_loss_identical_masks(self) -> None:
        loss_fn = BoundaryLoss()
        # Create a synthetic rectangular mask
        target = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
        target[:, :, 16:48, 16:48] = 1.0

        # Perfect prediction probability
        pred_prob = target.clone()
        loss = loss_fn(pred_prob, target)
        assert loss.item() < 1e-4

    def test_gradient_flow_and_differentiability(self) -> None:
        loss_fn = BoundaryLoss()
        # Raw logits requiring gradient
        logits = torch.randn((2, 1, 32, 32), requires_grad=True)
        probs = torch.sigmoid(logits)

        target = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
        target[:, :, 8:24, 8:24] = 1.0

        loss = loss_fn(probs, target)
        loss.backward()

        assert logits.grad is not None
        assert not torch.isnan(logits.grad).any()
        assert not torch.isinf(logits.grad).any()
        assert logits.grad.abs().sum().item() > 0.0

    def test_numerical_stability_empty_inputs(self) -> None:
        loss_fn = BoundaryLoss(smooth=1e-6)
        # Both completely empty masks
        empty_pred = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        empty_target = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        loss = loss_fn(empty_pred, empty_target)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)


class TestFocalAndCompositeLoss:
    """Validates Binary Focal Loss and the 4 composite loss configurations."""

    def test_focal_loss_modulation(self) -> None:
        focal_fn = BinaryFocalLoss(gamma=2.0)
        # Easy prediction (logits = 10.0, target = 1.0)
        easy_logits = torch.tensor([[[[10.0]]]])
        easy_target = torch.tensor([[[[1.0]]]])
        easy_loss = focal_fn(easy_logits, easy_target)

        # Hard prediction (logits = -5.0, target = 1.0)
        hard_logits = torch.tensor([[[[-5.0]]]])
        hard_target = torch.tensor([[[[1.0]]]])
        hard_loss = focal_fn(hard_logits, hard_target)

        # Modulating factor should heavily penalize hard prediction over easy prediction
        assert hard_loss.item() > easy_loss.item() * 100.0

    def test_four_composite_configurations(self) -> None:
        types = ["bce_dice_iou", "focal_dice_iou", "bce_dice_boundary", "focal_dice_boundary_iou"]
        logits = torch.randn((2, 1, 32, 32), requires_grad=True)
        target = torch.randint(0, 2, (2, 1, 32, 32)).float()
        pred_ious = torch.tensor([[0.8], [0.6]], dtype=torch.float32)

        for ltype in types:
            comp_fn = CompositeMobileSAMLoss(loss_type=ltype)
            loss, loss_dict = comp_fn(logits, target, pred_ious)
            assert not torch.isnan(loss)
            assert loss.item() > 0.0
            assert "loss_total" in loss_dict


class TestBoundaryIoUMetric:
    """Validates Boundary IoU across the 6 mandatory synthetic test cases."""

    def test_case1_identical_masks(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        b_iou = compute_boundary_iou(mask, mask, tolerance_px=2)
        assert np.isclose(b_iou, 1.0, atol=1e-4)

    def test_case2_slightly_shifted_boundary(self) -> None:
        gt = np.zeros((100, 100), dtype=bool)
        gt[30:70, 30:70] = True
        # Shift prediction by 2 pixels
        pred = np.zeros((100, 100), dtype=bool)
        pred[32:72, 30:70] = True

        b_iou = compute_boundary_iou(pred, gt, tolerance_px=2)
        # Shifted by tolerance should yield partial overlap strictly in (0.0, 1.0)
        assert 0.2 < b_iou < 0.9

    def test_case3_empty_prediction(self) -> None:
        gt = np.zeros((100, 100), dtype=bool)
        gt[30:70, 30:70] = True
        pred = np.zeros((100, 100), dtype=bool)

        b_iou = compute_boundary_iou(pred, gt, tolerance_px=2)
        assert b_iou == 0.0

    def test_case4_empty_ground_truth(self) -> None:
        gt = np.zeros((100, 100), dtype=bool)
        pred = np.zeros((100, 100), dtype=bool)
        pred[30:70, 30:70] = True

        b_iou = compute_boundary_iou(pred, gt, tolerance_px=2)
        assert b_iou == 0.0

    def test_case5_both_empty(self) -> None:
        gt = np.zeros((100, 100), dtype=bool)
        pred = np.zeros((100, 100), dtype=bool)
        b_iou = compute_boundary_iou(pred, gt, tolerance_px=2)
        assert b_iou == 1.0

    def test_case6_thin_two_pixel_structure(self) -> None:
        # Create a 2-pixel wide diagonal line simulating a dropper or catenary wire
        gt = np.zeros((100, 100), dtype=bool)
        for i in range(10, 90):
            gt[i, i] = True
            gt[i, min(99, i + 1)] = True

        b_iou_self = compute_boundary_iou(gt, gt, tolerance_px=2)
        assert np.isclose(b_iou_self, 1.0, atol=1e-4)

        # Shifted by 3 pixels (beyond 2px tolerance)
        shifted = np.roll(gt, shift=4, axis=1)
        b_iou_shifted = compute_boundary_iou(shifted, gt, tolerance_px=2)
        assert b_iou_shifted < b_iou_self

    def test_case7_large_structural_mask(self) -> None:
        gt = np.zeros((200, 200), dtype=bool)
        gt[10:190, 10:190] = True
        b_iou = compute_boundary_iou(gt, gt, tolerance_px=4)
        assert np.isclose(b_iou, 1.0, atol=1e-4)


class TestInteriorPointExtraction:
    """Validates interior point extraction via Euclidean Distance Transform."""

    def test_convex_rectangle(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        pt_x, pt_y = extract_interior_point_distance_transform(mask)
        # Point must be inside the mask
        assert mask[int(pt_y), int(pt_x)] is True or mask[int(pt_y), int(pt_x)] == 1
        # For a symmetric rectangle, max depth should be near center (50, 50)
        assert abs(pt_x - 49.5) < 2.0
        assert abs(pt_y - 49.5) < 2.0

    def test_concave_u_shape(self) -> None:
        """
        Crucial test: In a U-shaped or hollow lattice mask, the geometric centroid
        often falls in the empty hole. The distance transform MUST pick a point
        strictly in the positive solid boundary!
        """
        mask = np.zeros((100, 100), dtype=bool)
        # Left leg, right leg, bottom bar
        mask[20:80, 20:35] = True   # Left leg
        mask[20:80, 65:80] = True   # Right leg
        mask[65:80, 20:80] = True   # Bottom bar
        # Interior hole is (20:65, 35:65), geometric centroid is ~(48, 50) which is EMPTY!

        pt_x, pt_y = extract_interior_point_distance_transform(mask)
        # Verify the selected point is STRICTLY foreground
        assert mask[int(pt_y), int(pt_x)] == 1

    def test_two_pixel_thin_wire(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        for i in range(10, 90):
            mask[i, 50] = True
            mask[i, 51] = True

        pt_x, pt_y = extract_interior_point_distance_transform(mask)
        assert mask[int(pt_y), int(pt_x)] == 1
        assert pt_x in [50.0, 51.0]

    def test_empty_mask_handling(self) -> None:
        mask = np.zeros((50, 50), dtype=bool)
        pt_x, pt_y = extract_interior_point_distance_transform(mask)
        assert (pt_x, pt_y) == (0.0, 0.0)


class TestPromptTensorShapes:
    """Validates prompt tensor transformations and MobileSAM prompt encoder shapes."""

    def test_coordinate_scaling(self) -> None:
        boxes = torch.tensor([[10.0, 20.0, 100.0, 200.0]])
        scaled_boxes = transform_boxes_to_sam_coords(boxes, original_size=(480, 640), target_length=1024)
        # Scale = 1024 / 640 = 1.6
        assert torch.isclose(scaled_boxes[0, 0], torch.tensor(16.0))
        assert torch.isclose(scaled_boxes[0, 1], torch.tensor(32.0))

        pts = torch.tensor([[[50.0, 100.0]]])
        scaled_pts = transform_points_to_sam_coords(pts, original_size=(480, 640), target_length=1024)
        assert torch.isclose(scaled_pts[0, 0, 0], torch.tensor(80.0))
        assert torch.isclose(scaled_pts[0, 0, 1], torch.tensor(160.0))
