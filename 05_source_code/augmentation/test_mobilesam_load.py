import torch
from mobile_sam import sam_model_registry, SamPredictor

checkpoint = "06_models/mobilesam/mobile_sam.pt"

model = sam_model_registry["vit_t"](
    checkpoint=checkpoint
)

model.to(device="cpu")
model.eval()

predictor = SamPredictor(model)

print("MobileSAM model loaded successfully!")
print("Device: CPU")
print("Model type: vit_t")
print("Predictor initialized successfully!")