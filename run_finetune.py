# run_finetune.py
import sys
sys.path.append(".")

import json
from pathlib import Path
import torch
import torch.nn as nn

from src.utils import load_config, set_seed, get_device, compute_class_weights
from src.dataset import build_dataloaders
from src.model import build_model
from src.train import train_one_epoch, evaluate, save_checkpoint, load_checkpoint

# ── Setup ──────────────────────────────────────────────────────────────
config = load_config("configs/config.yaml")
set_seed(config["training"]["random_seed"])
device = get_device()

# ── Data ───────────────────────────────────────────────────────────────
print("\nBuilding dataloaders...")
train_loader, val_loader, _ = build_dataloaders(config)

# ── Model — load from frozen checkpoint ────────────────────────────────
print("\nLoading frozen ResNet18 checkpoint...")
model = build_model(config)
load_checkpoint("checkpoints/best_resnet18.pth", model)
model = model.to(device)

# ── Unfreeze backbone ──────────────────────────────────────────────────
print("\nUnfreezing backbone for fine-tuning...")
for param in model.parameters():
    param.requires_grad = True

total      = sum(p.numel() for p in model.parameters())
trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params after unfreeze: {trainable:,} / {total:,}")

# ── Loss ───────────────────────────────────────────────────────────────
class_counts  = {"NORMAL": 1341, "PNEUMONIA": 3875}
class_weights = compute_class_weights(class_counts).to(device)
criterion     = nn.CrossEntropyLoss(weight=class_weights)

# ── Optimizer — much smaller learning rate ─────────────────────────────
# Why 10x smaller?
# The backbone weights are already good. A large lr would overwrite
# pretrained knowledge before it can adapt. Small lr = gentle nudge.
finetune_lr = config["training"]["finetune_lr"]
optimizer   = torch.optim.Adam(
    model.parameters(),
    lr=finetune_lr,
)

# ── Directories ────────────────────────────────────────────────────────
checkpoint_dir = Path(config["paths"]["checkpoints"])
results_dir    = Path(config["paths"]["results"])

# ── Fine-tuning loop ───────────────────────────────────────────────────
num_epochs    = 10           # fewer epochs — we're fine-tuning not training
best_val_loss = float("inf")
history       = {"train_loss": [], "train_acc": [],
                 "val_loss":   [], "val_acc":   []}

print(f"\nFine-tuning for {num_epochs} epochs at lr={finetune_lr}...\n")
print(f"{'Epoch':>5} {'Train Loss':>11} {'Train Acc':>10} "
      f"{'Val Loss':>9} {'Val Acc':>8}")
print("-" * 50)

for epoch in range(1, num_epochs + 1):

    train_metrics = train_one_epoch(
        model, train_loader, criterion, optimizer, device, epoch
    )
    val_metrics = evaluate(
        model, val_loader, criterion, device, split="Val"
    )

    history["train_loss"].append(train_metrics["loss"])
    history["train_acc"].append(train_metrics["accuracy"])
    history["val_loss"].append(val_metrics["loss"])
    history["val_acc"].append(val_metrics["accuracy"])

    print(
        f"{epoch:>5} "
        f"{train_metrics['loss']:>11.4f} "
        f"{train_metrics['accuracy']:>10.4f} "
        f"{val_metrics['loss']:>9.4f} "
        f"{val_metrics['accuracy']:>8.4f}"
    )

    if val_metrics["loss"] < best_val_loss:
        best_val_loss = val_metrics["loss"]
        save_checkpoint(
            model, optimizer, epoch, val_metrics,
            path=str(checkpoint_dir / "best_resnet18_finetuned.pth")
        )

history_path = results_dir / "history_resnet18_finetuned.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)

print(f"\nHistory saved → {history_path}")
print(f"Best val loss : {best_val_loss:.4f}")