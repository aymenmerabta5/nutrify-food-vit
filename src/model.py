"""
Vision Transformer model for Food-101 (101 classes).
Extracted from working_lab/ModelBuilding.ipynb
"""
import torch
from torch import nn
from torchvision.models import vit_b_16

def build_model(weights, num_classes: int, device: str):
    """Create ViT-B/16 with frozen backbone and new classification head."""
    model = vit_b_16(weights=weights).to(device)
    for param in model.parameters():
        param.requires_grad = False
    model.heads = nn.Sequential(
        nn.Linear(in_features=768, out_features=num_classes).to(device)
    )
    # Enable TF32 and compile for speed (CUDA only)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"[warn] torch.compile failed: {e}")
    return model

def load_trained_model(weights, num_classes: int, checkpoint_path: str, device: str):
    """Load fine-tuned weights into freshly built model."""
    model = vit_b_16(weights=None)
    # need classes to infer num_classes if not provided
    model.heads = nn.Sequential(nn.Linear(768, num_classes))
    state = torch.load(checkpoint_path, map_location=device)
    # handle compiled model prefix "_orig_mod."
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(cleaned)
    model.to(device).eval()
    return model
