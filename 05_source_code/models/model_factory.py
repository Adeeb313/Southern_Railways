"""
TorchVision Mask R-CNN Architecture Factory for OHE Inspection.

Architecture:
- Backbone: ResNet-50-FPN
- Head: Custom FastRCNNPredictor & MaskRCNNPredictor for 16 classes (15 foreground + 1 background)
- License: BSD 3-Clause (Permissive, commercially safe for Southern Railway production)
"""

from typing import Optional
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights

def get_ohe_maskrcnn_model(
    num_classes: int = 16,
    pretrained: bool = False,
    weights_path: Optional[str] = None
):
    """
    Constructs a Mask R-CNN model with a ResNet-50-FPN backbone tailored for OHE.
    
    Args:
        num_classes: Total number of classes including __background__ (default 16 for OHE).
        pretrained: If True, attempts to load DEFAULT COCO pretrained backbone weights.
        weights_path: Optional local path to pre-downloaded weights file.
        
    Returns:
        torchvision.models.detection.MaskRCNN: Configured PyTorch model.
    """
    if weights_path:
        model = maskrcnn_resnet50_fpn(weights=None)
        import torch
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
    elif pretrained:
        try:
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            model = maskrcnn_resnet50_fpn(weights=weights)
        except Exception as e:
            print(f"Warning: Could not fetch online pretrained weights ({e}). Initializing without pretrained weights.")
            model = maskrcnn_resnet50_fpn(weights=None)
    else:
        model = maskrcnn_resnet50_fpn(weights=None)
        
    # Replace the box predictor head
    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)
    
    # Replace the mask predictor head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
    )
    
    return model
