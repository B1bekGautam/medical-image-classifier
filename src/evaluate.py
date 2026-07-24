# src/evaluate.py

from typing import Dict, Tuple
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt
import seaborn as sns


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run model on all batches and collect:
    - true labels
    - predicted labels
    - predicted probabilities (for ROC-AUC)
    """
    model.eval()

    all_labels  = []
    all_preds   = []
    all_probs   = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)                         # logits [B, 2]
        probs   = torch.softmax(outputs, dim=1)         # probabilities [B, 2]
        preds   = outputs.argmax(dim=1)                 # predicted class [B]

        all_labels.extend(labels.numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())     # prob of PNEUMONIA

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    classes: list,
    save_path: str,
) -> None:
    """
    Plot and save confusion matrix.

    The confusion matrix shows:
    - True Positives  (PNEUMONIA correctly identified)
    - True Negatives  (NORMAL correctly identified)
    - False Positives (NORMAL wrongly called PNEUMONIA)
    - False Negatives (PNEUMONIA wrongly called NORMAL) ← most dangerous
    """
    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix — Test Set", fontsize=13)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


def plot_roc_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    save_path: str,
) -> float:
    """
    Plot ROC curve and return AUC score.

    ROC-AUC measures how well the model separates the two classes
    across all possible decision thresholds.
    - AUC = 1.0 → perfect separation
    - AUC = 0.5 → random guessing
    - AUC < 0.5 → worse than random (labels may be flipped)
    """
    auc   = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="steelblue", lw=2,
             label=f"ROC Curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve — Test Set", fontsize=13)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  ROC curve saved → {save_path}")

    return auc


def print_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    classes: list,
) -> None:
    """
    Print precision, recall, F1-score per class.

    Why accuracy alone isn't enough for medical AI:
    - Precision: of all images flagged as PNEUMONIA, how many actually were?
    - Recall:    of all actual PNEUMONIA cases, how many did we catch?
    - F1:        harmonic mean of precision and recall

    In medical diagnosis, Recall (sensitivity) is the critical metric.
    Missing a pneumonia case (False Negative) is far more dangerous
    than a false alarm (False Positive).
    """
    auc = roc_auc_score(labels, probs)

    print("\n" + "=" * 55)
    print("  EVALUATION RESULTS — TEST SET")
    print("=" * 55)

    accuracy = (labels == preds).mean()
    print(f"\n  Overall Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  ROC-AUC Score    : {auc:.4f}")

    print("\n" + classification_report(labels, preds, target_names=classes))
    print("=" * 55)