# src/train.py

from typing import Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    """
    Run one full pass over the training data.

    Returns a dict of metrics: {"loss": float, "accuracy": float}

    The four things that must happen every batch:
        1. optimizer.zero_grad() — clear gradients from previous batch
        2. forward pass          — get predictions
        3. loss.backward()       — compute gradients
        4. optimizer.step()      — update weights
    """
    model.train()   # tells BatchNorm and Dropout to behave in training mode

    running_loss     = 0.0
    correct          = 0
    total            = 0

    # tqdm wraps the loader and shows a live progress bar
    loop = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for images, labels in loop:
        # Move data to the same device as the model
        images = images.to(device)
        labels = labels.to(device)

        # Step 1: Clear gradients
        # Why? Gradients accumulate by default. Without this,
        # each backward() adds to the previous batch's gradients.
        optimizer.zero_grad()

        # Step 2: Forward pass
        outputs = model(images)           # shape: [B, num_classes]

        # Step 3: Compute loss
        loss = criterion(outputs, labels)

        # Step 4: Backward pass — compute gradients for all parameters
        loss.backward()

        # Step 5: Update weights using the computed gradients
        optimizer.step()

        # Track metrics
        running_loss += loss.item() * images.size(0)
        predicted     = outputs.argmax(dim=1)   # index of highest logit
        correct      += (predicted == labels).sum().item()
        total        += labels.size(0)

        # Update progress bar
        loop.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss     = running_loss / total
    epoch_accuracy = correct / total

    return {"loss": epoch_loss, "accuracy": epoch_accuracy}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    split: str = "Val",
) -> Dict[str, float]:
    """
    Evaluate the model on val or test data.

    @torch.no_grad() disables gradient computation entirely.
    Why? During evaluation we never call backward(), so tracking
    gradients wastes memory and time. This decorator is the
    professional way to turn it off for an entire function.
    """
    model.eval()    # tells BatchNorm and Dropout to behave in inference mode

    running_loss = 0.0
    correct      = 0
    total        = 0

    loop = tqdm(loader, desc=f"       [{split}]  ", leave=False)

    for images, labels in loop:
        images = images.to(device)
        labels = labels.to(device)

        outputs  = model(images)
        loss     = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        predicted     = outputs.argmax(dim=1)
        correct      += (predicted == labels).sum().item()
        total        += labels.size(0)

    epoch_loss     = running_loss / total
    epoch_accuracy = correct / total

    return {"loss": epoch_loss, "accuracy": epoch_accuracy}


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    path: str,
) -> None:
    """
    Save model weights and training state to disk.

    We save the optimizer state too — so training can be resumed
    exactly where it left off if interrupted.
    """
    checkpoint = {
        "epoch"           : epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics"         : metrics,
    }
    torch.save(checkpoint, path)
    print(f"  Checkpoint saved → {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer = None,
) -> dict:
    """
    Load a saved checkpoint back into model (and optionally optimizer).
    """
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"Checkpoint loaded from {path} (epoch {checkpoint['epoch']})")
    return checkpoint