"""
Single-image inference helper.
"""
import torch
from PIL import Image
from torchvision.models import vit_b_16
from src.model import load_trained_model
from src.dataset import get_weights_and_transform
import json

def predict(image_path: str, checkpoint: str = "api/nutrify_v1.2.pth", labels_path: str = "api/classesArr.json", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(labels_path) as f:
        labels = json.load(f)
    _, transformer = get_weights_and_transform()
    # Build model and load
    from torchvision.models import ViT_B_16_Weights
    weights = ViT_B_16_Weights.DEFAULT
    model = load_trained_model(weights=None, num_classes=len(labels), checkpoint_path=checkpoint, device=device)
    # For inference we rebuild with weights=None then load; transformer from weights
    img = Image.open(image_path).convert("RGB")
    tensor = transformer(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        pred = torch.argmax(torch.softmax(logits, dim=1), dim=1).item()
    return labels[pred], pred

if __name__ == "__main__":
    import sys
    print(predict(*sys.argv[1:]))
