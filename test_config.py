# test_config.py
import sys
sys.path.append(".")

from src.utils import load_config, set_seed, get_device, compute_class_weights

# Load config
config = load_config("configs/config.yaml")
print("Config loaded:")
print(f"  Image size: {config['data']['image_size']}")
print(f"  Batch size: {config['training']['batch_size']}")
print(f"  Learning rate: {config['training']['learning_rate']}")
print()

config = load_config("configs/config.yaml")
print("Raw config:", config)  # Add this

# Set seed
set_seed(config['training']['random_seed'])
print(f"Seed set to: {config['training']['random_seed']}")
print()

# Get device
device = get_device()
print()

# Test class weight calculation
print("Class weights for our imbalanced dataset:")
class_counts = {"NORMAL": 1341, "PNEUMONIA": 3875}
weights = compute_class_weights(class_counts)
print(f"  Weight tensor: {weights}")
print(f"  NORMAL gets {weights[0]:.2f}x weight (minority class, penalized more)")
print(f"  PNEUMONIA gets {weights[1]:.2f}x weight (majority class, penalized less)")
