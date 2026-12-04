"""
Environment and Dependency Verification for Phase 3B.1 Training Pipeline.
"""

import sys
import platform
import os

print("=" * 60)
print("PHASE 3B.1 ENVIRONMENT VERIFICATION")
print("=" * 60)

# 1. Python & Platform
print(f"Python Executable: {sys.executable}")
print(f"Python Version: {platform.python_version()}")
print(f"Platform: {platform.platform()}")

# 2. PyTorch
try:
    import torch
    print(f"PyTorch Version: {torch.__version__}")
    print(f"PyTorch File: {torch.__file__}")
    print(f"PyTorch CUDA Version: {torch.version.cuda}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"CPU Device: {torch.device('cpu')}")
    print(f"PyTorch Num Threads: {torch.get_num_threads()}")
    
    # Check basic tensor op on CPU
    x = torch.randn(2, 3)
    y = x @ x.T
    print(f"Basic CPU Tensor Op: OK (shape {y.shape})")
except Exception as e:
    print(f"PyTorch Error: {e}")

# 3. TorchVision & Compiled Operators
try:
    import torchvision
    print(f"TorchVision Version: {torchvision.__version__}")
    print(f"TorchVision File: {torchvision.__file__}")
    
    # Test compiled ops (NMS, RoIAlign)
    from torchvision.ops import nms, roi_align
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], dtype=torch.float32)
    scores = torch.tensor([0.8, 0.9], dtype=torch.float32)
    keep = nms(boxes, scores, iou_threshold=0.5)
    print(f"TorchVision NMS Op: OK (kept indices: {keep.tolist()})")
    
    feats = torch.randn(1, 1, 32, 32)
    rois = torch.tensor([[0.0, 0.0, 0.0, 10.0, 10.0]])
    aligned = roi_align(feats, rois, output_size=(7, 7))
    print(f"TorchVision RoIAlign Op: OK (aligned shape: {aligned.shape})")
except Exception as e:
    print(f"TorchVision Error: {e}")

# 4. Model Construction
try:
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
    print("Mask R-CNN import: OK")
except Exception as e:
    print(f"Mask R-CNN Import Error: {e}")

# 5. Check MLflow, PyYAML, psutil
for pkg in ["mlflow", "yaml", "psutil", "PIL", "cv2"]:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"Package '{pkg}': OK (version {ver})")
    except ImportError:
        print(f"Package '{pkg}': MISSING")

print("=" * 60)
