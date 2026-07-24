# src/utils.py

import os
import random
import numpy as np
import torch
import yaml
from pathlib import Path


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int) -> None:
    """
    Fix all random seeds for reproducibility.
    
    Why this matters: without fixing seeds, your model trains differently
    every run. You can't tell if an improvement came from your code change
    or from lucky random initialization. Professionals always fix seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Makes CUDA operations deterministic (slightly slower, more reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Return the best available device.
    
    Your code should never hardcode 'cpu' or 'cuda' — always use this
    function so the same code runs on your laptop and on a GPU server.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def create_directories(config: dict) -> None:
    """Create output directories if they don't exist."""
    paths = config.get("paths", {})
    for path_name, path_value in paths.items():
        Path(path_value).mkdir(parents=True, exist_ok=True)
        print(f"Directory ready: {path_value}")


def compute_class_weights(class_counts: dict) -> torch.Tensor:
    """
    Compute class weights to handle imbalanced data.
    
    The formula is: weight_for_class = total_samples / (num_classes * count_of_class)
    
    This means minority classes get higher weights — the model is penalized
    more heavily when it misclassifies them. Exactly what we need.
    
    Args:
        class_counts: {"NORMAL": 1341, "PNEUMONIA": 3875}
    
    Returns:
        Tensor of weights, one per class, in class index order.
    """
    total = sum(class_counts.values())
    num_classes = len(class_counts)
    
    weights = []
    for cls, count in class_counts.items():
        weight = total / (num_classes * count)
        weights.append(weight)
        print(f"  Class '{cls}': count={count}, weight={weight:.4f}")
    
    return torch.tensor(weights, dtype=torch.float32)