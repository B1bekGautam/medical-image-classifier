# run_evaluation.py
import sys
sys.path.append(".")

from pathlib import Path
import torch

from src.utils import load_config, set_seed, get_device
from src.dataset import build_dataloaders
from src.model import build_model
from src.train import load_checkpoint
from src.evaluate import get_predictions, plot_confusion_matrix, plot_roc_curve, print_metrics

# ── Setup ──────────────────────────────────────────────────────────────
config = load_config("configs/config.yaml")
set_seed(config["training"]["random_seed"])
device = get_device()

# ── Data ───────────────────────────────────────────────────────────────
print("\nLoading test data...")
_, _, test_loader = build_dataloaders(config)

# ── Model ──────────────────────────────────────────────────────────────
print("\nLoading best model from checkpoint...")
model = build_model(config)
load_checkpoint("checkpoints/best_resnet18_finetuned.pth", model)
model = model.to(device)

# ── Predict ────────────────────────────────────────────────────────────
print("\nRunning inference on test set...")
classes = config["data"]["classes"]
labels, preds, probs = get_predictions(model, test_loader, device)

# ── Metrics ────────────────────────────────────────────────────────────
results_dir = Path(config["paths"]["results"])
results_dir.mkdir(parents=True, exist_ok=True)

print_metrics(labels, preds, probs, classes)

plot_confusion_matrix(
    labels, preds, classes,
    save_path=str(results_dir / "confusion_matrix.png")
)

plot_roc_curve(
    labels, probs,
    save_path=str(results_dir / "roc_curve.png")
)