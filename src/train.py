"""
Training loop for Nutrify ViT — extracted from ModelBuilding.ipynb.
Usage:
  python src/train.py --epochs 10 --batch-size 64 --lr 1e-3 --data-root food_101
"""
import argparse
import torch
from torch import nn
from tqdm.auto import tqdm
import torch.backends.cudnn as cudnn

from dataset import get_dataloaders, get_classes
from model import build_model

def train_step(model, dataLoader, loss_fn, optimizer, device):
    model.train()
    train_loss, train_acc = 0, 0
    batch_progress = tqdm(dataLoader, desc="Training batches", leave=False)
    scaler = torch.amp.GradScaler("cuda") if device.startswith("cuda") else None
    for batch, (X, y) in enumerate(batch_progress):
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(y_pred)
        batch_progress.set_postfix({"Loss": f"{train_loss/(batch+1):.4f}", "Batch": f"{batch+1}/{len(dataLoader)}"})
    return train_loss / len(dataLoader), train_acc / len(dataLoader)

def test_step(model, dataLoader, loss_fn, device):
    model.eval()
    test_loss, test_acc = 0, 0
    with torch.inference_mode():
        for X, y in dataLoader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            test_loss += loss.item()
            y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
            test_acc += (y_pred_class == y).sum().item() / len(y_pred)
    return test_loss / len(dataLoader), test_acc / len(dataLoader)

def train_model(model, train_dataloader, test_dataloader, optimizer, loss_fn, device, epochs=10):
    results = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    for epoch in tqdm(range(epochs), desc="Epochs"):
        train_loss, train_acc = train_step(model, train_dataloader, loss_fn, optimizer, device)
        test_loss, test_acc = test_step(model, test_dataloader, loss_fn, device)
        print(f"Epoch {epoch} | train_loss {train_loss:.4f} | train_acc {train_acc:.4f} | test_loss {test_loss:.4f} | test_acc {test_acc:.4f}")
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-root", type=str, default="food_101")
    parser.add_argument("--save-path", type=str, default="nutrify_v1.2.pth")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device.startswith("cuda"):
        cudnn.benchmark = True

    train_data, test_data, train_loader, test_loader, weights = get_dataloaders(root=args.data_root, batch_size=args.batch_size)
    classes = get_classes(train_data)
    print(f"Classes: {len(classes)}")

    model = build_model(weights, len(classes), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    results = train_model(model, train_loader, test_loader, optimizer, loss_fn, device, epochs=args.epochs)
    # Unwrap compiled model before saving for portability
    to_save = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(to_save.state_dict(), args.save_path)
    print(f"Saved to {args.save_path}")

if __name__ == "__main__":
    main()
