"""
Food-101 dataset utilities for Nutrify.
Extracted from working_lab/ModelBuilding.ipynb
"""
import torch
from torchvision import datasets
from torchvision.models import ViT_B_16_Weights
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn

def get_weights_and_transform():
    weights = ViT_B_16_Weights.DEFAULT
    transformer = weights.transforms()
    return weights, transformer

def get_dataloaders(root="food_101", batch_size=64, num_workers=4):
    weights, transformer = get_weights_and_transform()
    train_data = datasets.Food101(root=root, split="train", transform=transformer, download=True)
    test_data = datasets.Food101(root=root, split="test", transform=transformer, download=True)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=True)
    return train_data, test_data, train_loader, test_loader, weights

def get_classes(train_data):
    return train_data.classes
