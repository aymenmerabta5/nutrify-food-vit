"""
Evaluate checkpoint on Food-101 test split.
"""
import torch, json, argparse
from src.dataset import get_dataloaders
from src.model import load_trained_model

def evaluate(checkpoint, labels_path="api/classesArr.json"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(labels_path) as f:
        labels = json.load(f)
    _, test_data, _, test_loader, _ = get_dataloaders(batch_size=64)
    model = load_trained_model(None, len(labels), checkpoint, device)
    correct, total = 0, 0
    with torch.inference_mode():
        for X,y in test_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X).argmax(1)
            correct += (pred==y).sum().item()
            total += y.size(0)
    print(f"Accuracy: {correct/total:.4f} ({correct}/{total})")

if __name__ == "__main__":
    import sys
    evaluate(sys.argv[1] if len(sys.argv)>1 else "api/nutrify_v1.2.pth")
