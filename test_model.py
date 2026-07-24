# test_model.py
import sys
sys.path.append(".")

import torch
from src.utils import load_config, set_seed
from src.model import build_model

config = load_config("configs/config.yaml")
set_seed(config["training"]["random_seed"])

model = build_model(config)
print()

# Simulate one batch passing through the model
batch_size = 4
dummy_input = torch.randn(batch_size, 3, 224, 224)
print(f"Input shape  : {dummy_input.shape}")

output = model(dummy_input)
print(f"Output shape : {output.shape}")
print(f"Output values: {output}")
print()
print("What are these output values?")
print("Raw scores (logits) — one per class, not probabilities yet.")
print("To get probabilities: torch.softmax(output, dim=1)")

probs = torch.softmax(output, dim=1)
print(f"Probabilities: {probs}")
print(f"Each row sums to: {probs.sum(dim=1)}")