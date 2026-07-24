# run_plots.py
import sys
sys.path.append(".")

import json
import matplotlib.pyplot as plt
from pathlib import Path

# We'll save history during training and load it here
# First let's retrain and save history to a file
# For now, paste your training numbers manually

history = {
    "train_loss": [0.4014, 0.3169, 0.2723, 0.2416, 0.2189, 0.2011,
                   0.2126, 0.1995, 0.1846, 0.1716, 0.1492, 0.1655,
                   0.1744, 0.1478, 0.1437],
    "val_loss"  : [0.3448, 0.3717, 0.2980, 0.1942, 0.1589, 0.2529,
                   0.1938, 0.2731, 0.1258, 0.1381, 0.0936, 0.1667,
                   0.1804, 0.2021, 0.6184],
    "train_acc" : [0.8221, 0.8703, 0.8881, 0.9046, 0.9132, 0.9235,
                   0.9142, 0.9238, 0.9219, 0.9307, 0.9413, 0.9348,
                   0.9350, 0.9434, 0.9420],
    "val_acc"   : [0.8190, 0.8036, 0.9176, 0.8985, 0.9272, 0.8563,
                   0.9511, 0.8630, 0.9425, 0.9282, 0.9713, 0.9607,
                   0.9579, 0.9061, 0.7184],
}

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

epochs = range(1, len(history["train_loss"]) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ── Loss curve ─────────────────────────────────────────────────────────
ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
ax1.plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
ax1.axvline(x=11, color="green", linestyle="--", label="Best Epoch (11)")
ax1.set_title("Loss Curve", fontsize=13)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Accuracy curve ─────────────────────────────────────────────────────
ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
ax2.plot(epochs, history["val_acc"],   "r-o", label="Val Acc",   markersize=4)
ax2.axvline(x=11, color="green", linestyle="--", label="Best Epoch (11)")
ax2.set_title("Accuracy Curve", fontsize=13)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle("Custom CNN — Training History", fontsize=14)
plt.tight_layout()
plt.savefig(results_dir / "training_curves.png", dpi=150)
plt.show()
print("Saved → results/training_curves.png")