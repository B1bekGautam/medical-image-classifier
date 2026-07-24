# run_gradcam.py
import sys
sys.path.append(".")

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from pathlib import Path
from torchvision import transforms

from src.utils import load_config, get_device
from src.model import build_model
from src.train import load_checkpoint
from src.dataset import IMAGENET_MEAN, IMAGENET_STD


# ── Grad-CAM Implementation ────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Hooks into the target layer to capture:
    - activations (forward pass output of that layer)
    - gradients  (backward pass gradient at that layer)

    Then combines them to produce a spatial importance map.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.activations  = None
        self.gradients    = None

        # Hooks are callbacks that PyTorch calls automatically
        # during forward and backward passes
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            # Called during forward pass — capture the feature maps
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            # Called during backward pass — capture the gradients
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        Generate Grad-CAM heatmap for the given input.

        Args:
            input_tensor : preprocessed image [1, 3, 224, 224]
            class_idx    : which class to explain (None = predicted class)

        Returns:
            heatmap as numpy array [H, W] with values in [0, 1]
        """
        self.model.eval()

        # Forward pass — need gradients so don't use no_grad here
        output = self.model(input_tensor)         # [1, num_classes]

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Zero gradients, then backward from the target class score
        self.model.zero_grad()
        output[0, class_idx].backward()

        # Global average pool the gradients → importance weight per channel
        # Shape: [1, C, H, W] → [C]
        weights = self.gradients.mean(dim=[2, 3])[0]

        # Weighted sum of activation maps
        # activations shape: [1, C, H, W]
        cam = torch.zeros(
            self.activations.shape[2],
            self.activations.shape[3]
        )

        for i, w in enumerate(weights):
            cam += w * self.activations[0, i]

        # ReLU — only keep positive influences
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to input image size
        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        return cam.numpy(), class_idx


def overlay_heatmap(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay the Grad-CAM heatmap on the original image.

    alpha controls heatmap transparency:
    0.0 = only original image
    1.0 = only heatmap
    0.4 = good balance for visualization
    """
    # Resize original to 224x224 for alignment
    img_resized = original_image.resize((224, 224))
    img_array   = np.array(img_resized).astype(np.float32) / 255.0

    # Apply colormap to heatmap (jet: blue→green→red)
    colormap     = plt.get_cmap("jet")
    heatmap_colored = colormap(heatmap)[:, :, :3]  # drop alpha channel

    # Blend
    overlaid = (1 - alpha) * img_array + alpha * heatmap_colored
    overlaid = np.clip(overlaid, 0, 1)

    return overlaid


def run_gradcam_on_image(image_path: str, true_label: str, model, device, classes):
    """Full pipeline: load image → predict → Grad-CAM → visualize."""

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Load image
    original = Image.open(image_path).convert("RGB")
    tensor   = transform(original).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    # Target layer — last conv layer of ResNet18
    # layer4[-1].conv2 has the richest high-level spatial features
    target_layer = model.layer4[-1].conv2

    # Generate Grad-CAM
    gradcam          = GradCAM(model, target_layer)
    heatmap, pred_idx = gradcam.generate(tensor)

    predicted = classes[pred_idx]

    # Get confidence
    with torch.no_grad():
        output    = model(tensor)
        probs     = torch.softmax(output, dim=1)[0]
        confidence = probs[pred_idx].item()

    # Create overlay
    overlaid = overlay_heatmap(original, heatmap)

    return original, heatmap, overlaid, predicted, confidence


# ── Setup ──────────────────────────────────────────────────────────────
config  = load_config("configs/config.yaml")
device  = get_device()
classes = config["data"]["classes"]

model = build_model(config)
load_checkpoint("checkpoints/best_resnet18_finetuned.pth", model)
model = model.to(device)

# ── Run on one NORMAL and one PNEUMONIA image ──────────────────────────
test_images = {
    "NORMAL"    : str(list(Path("data/raw/chest_xray/test/NORMAL").glob("*.jpeg"))[0]),
    "PNEUMONIA" : str(list(Path("data/raw/chest_xray/test/PNEUMONIA").glob("*.jpeg"))[0]),
}

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
col_titles = ["Original", "Grad-CAM Heatmap", "Overlay"]

for row, (true_label, image_path) in enumerate(test_images.items()):
    print(f"\nProcessing: {Path(image_path).name}  (true: {true_label})")

    original, heatmap, overlaid, predicted, confidence = run_gradcam_on_image(
        image_path, true_label, model, device, classes
    )

    correct = "✅" if predicted == true_label else "❌"
    print(f"Predicted : {predicted} ({confidence*100:.1f}%) {correct}")

    # Column 0 — original image
    axes[row, 0].imshow(original, cmap="gray")
    axes[row, 0].set_title(f"Original\nTrue: {true_label}", fontsize=11)
    axes[row, 0].axis("off")

    # Column 1 — raw heatmap
    axes[row, 1].imshow(heatmap, cmap="jet")
    axes[row, 1].set_title("Grad-CAM Heatmap\n(red = most important)", fontsize=11)
    axes[row, 1].axis("off")

    # Column 2 — overlay
    axes[row, 2].imshow(overlaid)
    color = "red" if predicted == "PNEUMONIA" else "green"
    axes[row, 2].set_title(
        f"Overlay\nPredicted: {predicted} ({confidence*100:.1f}%)",
        fontsize=11, color=color, fontweight="bold"
    )
    axes[row, 2].axis("off")

for col, title in enumerate(col_titles):
    axes[0, col].set_title(
        f"{title}\n" + axes[0, col].get_title().split("\n")[-1],
        fontsize=11
    )

plt.suptitle("Grad-CAM — What the Model Looks At", fontsize=14, y=1.01)
plt.tight_layout()

out_path = Path("results") / "gradcam.png"
plt.savefig(out_path, bbox_inches="tight", dpi=150)
plt.show()
print(f"\nSaved → {out_path}")