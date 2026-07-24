# run_inference.py
import sys
sys.path.append(".")

import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

from src.utils import load_config, get_device
from src.model import build_model
from src.train import load_checkpoint
from src.dataset import IMAGENET_MEAN, IMAGENET_STD

# ── Setup ──────────────────────────────────────────────────────────────
config  = load_config("configs/config.yaml")
device  = get_device()
classes = config["data"]["classes"]

# ── Load model ─────────────────────────────────────────────────────────
model = build_model(config)
load_checkpoint("checkpoints/best_resnet18_finetuned.pth", model)
model = model.to(device)
model.eval()

# ── Transform — same as val/test, no augmentation ─────────────────────
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def predict(image_path: str) -> dict:
    """
    Run inference on a single image.

    Returns a dict with predicted class, confidence, and all probabilities.
    """
    # Load and preprocess
    image = Image.open(image_path).convert("RGB")
    tensor = inference_transform(image).unsqueeze(0)  # add batch dim [1,3,224,224]
    tensor = tensor.to(device)

    # Inference
    with torch.no_grad():
        outputs = model(tensor)                        # logits [1, 2]
        probs   = torch.softmax(outputs, dim=1)[0]    # probabilities [2]
        pred_idx = probs.argmax().item()

    return {
        "predicted_class" : classes[pred_idx],
        "confidence"      : probs[pred_idx].item(),
        "probabilities"   : {cls: probs[i].item() for i, cls in enumerate(classes)},
    }


def visualize_prediction(image_path: str, result: dict) -> None:
    """Show the image alongside the prediction."""
    image = Image.open(image_path).convert("RGB")

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image, cmap="gray")
    ax.axis("off")

    pred  = result["predicted_class"]
    conf  = result["confidence"] * 100
    color = "red" if pred == "PNEUMONIA" else "green"

    ax.set_title(
        f"Prediction: {pred}\nConfidence: {conf:.1f}%",
        fontsize=14,
        color=color,
        fontweight="bold",
        pad=15,
    )

    prob_text = "  |  ".join(
        f"{cls}: {p*100:.1f}%"
        for cls, p in result["probabilities"].items()
    )
    fig.text(0.5, 0.02, prob_text, ha="center", fontsize=11, color="gray")

    plt.tight_layout()
    out_path = Path("results") / "inference_result.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out_path}")


# ── Run on a test image ────────────────────────────────────────────────
# Pick one image from each class to test
test_images = {
    "NORMAL"    : list(Path("data/raw/chest_xray/test/NORMAL").glob("*.jpeg"))[0],
    "PNEUMONIA" : list(Path("data/raw/chest_xray/test/PNEUMONIA").glob("*.jpeg"))[0],
}

for true_label, image_path in test_images.items():
    print(f"\nImage    : {image_path.name}")
    print(f"True label: {true_label}")

    result = predict(str(image_path))

    print(f"Predicted : {result['predicted_class']}")
    print(f"Confidence: {result['confidence']*100:.1f}%")
    print(f"All probs : {result['probabilities']}")

    correct = "✅ CORRECT" if result["predicted_class"] == true_label else "❌ WRONG"
    print(f"Result    : {correct}")

visualize_prediction(str(list(test_images.values())[0]), predict(str(list(test_images.values())[0])))