# run_training.py
import sys
sys.path.append(".")

import json
from pathlib import Path
import torch   
import torch.nn as nn

from src.utils import load_config, set_seed, get_device, compute_class_weights
from src.dataset import build_dataloaders
from src.model import build_model
from src.train import train_one_epoch, evaluate, save_checkpoint

# ── Setup ──────────────────────────────────────────────────────────────
config = load_config("configs/config.yaml")
set_seed(config["training"]["random_seed"])
device = get_device()

architecture = config["model"]["architecture"]

# ── Data ───────────────────────────────────────────────────────────────
print("\nBuilding dataloaders...")
train_loader, val_loader, _ = build_dataloaders(config)

# ── Model ──────────────────────────────────────────────────────────────
print("\nBuilding model...")
model = build_model(config)
model = model.to(device)

# ── Loss ───────────────────────────────────────────────────────────────
print("\nComputing class weights...")
class_counts  = {"NORMAL": 1341, "PNEUMONIA": 3875}
class_weights = compute_class_weights(class_counts).to(device)
criterion     = nn.CrossEntropyLoss(weight=class_weights)

# ── Optimizer ──────────────────────────────────────────────────────────
# Only pass parameters where requires_grad=True
# Passing frozen parameters would waste computation
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=config["training"]["learning_rate"],
)

# ── Directories ────────────────────────────────────────────────────────
checkpoint_dir = Path(config["paths"]["checkpoints"])
results_dir    = Path(config["paths"]["results"])
checkpoint_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

# ── Training loop ──────────────────────────────────────────────────────
num_epochs    = config["training"]["num_epochs"]
best_val_loss = float("inf")
history       = {"train_loss": [], "train_acc": [],
                 "val_loss":   [], "val_acc":   []}

print(f"\nStarting training for {num_epochs} epochs...\n")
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
            path=str(checkpoint_dir / f"best_{architecture}.pth")
        )

# Save history for plotting
history_path = results_dir / f"history_{architecture}.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
print(f"\nHistory saved → {history_path}")
print(f"Best validation loss: {best_val_loss:.4f}")