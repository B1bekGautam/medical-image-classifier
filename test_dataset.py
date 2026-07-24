# test_dataset.py
import sys
sys.path.append(".")

import torch
from src.utils import load_config, set_seed
from src.dataset import build_dataloaders

config = load_config("configs/config.yaml")
set_seed(config["training"]["random_seed"])

print("Building dataloaders...\n")
train_loader, val_loader, test_loader = build_dataloaders(config)

print(f"\nTrain batches : {len(train_loader)}")
print(f"Val batches   : {len(val_loader)}")
print(f"Test batches  : {len(test_loader)}")

# Grab one batch and inspect it
images, labels = next(iter(train_loader))

print(f"\nOne batch:")
print(f"  images shape : {images.shape}")
print(f"  labels shape : {labels.shape}")
print(f"  labels       : {labels}")
print(f"  image dtype  : {images.dtype}")
print(f"  pixel range  : [{images.min():.3f}, {images.max():.3f}]")