# src/dataset.py

from pathlib import Path
from typing import Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(image_size: int, mode: str) -> transforms.Compose:
    """
    Build the image transformation pipeline.

    mode='train' : includes augmentation (random flips, rotation)
    mode='val'   : only resize and normalize (no augmentation)
    mode='test'  : same as val

    Why different transforms for train vs val/test?
    During training we augment images to artificially increase variety.
    During validation and testing we want deterministic inputs so
    metrics are comparable across runs.
    """
    assert mode in ("train", "val", "test"), f"mode must be train/val/test, got {mode}"

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class ChestXRayDataset(Dataset):
    """
    Custom Dataset for Chest X-Ray Pneumonia classification.

    Folder structure expected:
        root/
            NORMAL/   *.jpeg
            PNEUMONIA/ *.jpeg
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        classes: list = None,
    ):
        self.root_dir      = Path(root_dir)
        self.transform     = transform
        self.classes       = classes or ["NORMAL", "PNEUMONIA"]
        self.class_to_idx  = {cls: idx for idx, cls in enumerate(self.classes)}
        self.samples       = self._load_samples()

        print(f"Dataset loaded from: {self.root_dir}")
        print(f"  Total samples : {len(self.samples)}")
        for cls in self.classes:
            count = sum(1 for _, lbl in self.samples if lbl == self.class_to_idx[cls])
            print(f"  {cls:12s}: {count}")

    def _load_samples(self) -> list:
        samples = []
        for cls in self.classes:
            cls_dir = self.root_dir / cls
            if not cls_dir.exists():
                raise FileNotFoundError(f"Class directory not found: {cls_dir}")
            label = self.class_to_idx[cls]
            for ext in ("*.jpeg", "*.jpg", "*.png"):
                for img_path in cls_dir.glob(ext):
                    samples.append((img_path, label))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class TransformedSubset(Dataset):
    """
    Wraps a Subset and applies a transform to each item.

    Why we need this: PyTorch's built-in Subset doesn't support
    per-split transforms. This wrapper solves that cleanly.

    Defined at module level (not inside a function) so that
    Python's multiprocessing can pickle it correctly.
    """

    def __init__(self, subset: Subset, transform: transforms.Compose):
        self.subset    = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.subset.dataset.samples[self.subset.indices[idx]]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train, validation, and test DataLoaders.
    """
    data_root   = Path(config["data"]["data_root"])
    image_size  = config["data"]["image_size"]
    val_split   = config["data"]["val_split"]
    batch_size  = config["training"]["batch_size"]
    num_workers = config["training"]["num_workers"]
    seed        = config["training"]["random_seed"]
    classes     = config["data"]["classes"]

    # Load full training set (no transform yet — just to collect samples)
    full_train = ChestXRayDataset(
        root_dir=data_root / "train",
        transform=None,
        classes=classes,
    )

    # Split indices into train and val, preserving class ratio
    indices = list(range(len(full_train)))
    labels  = [full_train.samples[i][1] for i in indices]

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_split,
        stratify=labels,
        random_state=seed,
    )

    print(f"\nSplit sizes → Train: {len(train_indices)}, Val: {len(val_indices)}")

    # Build transforms per split
    train_transform = get_transforms(image_size, mode="train")
    val_transform   = get_transforms(image_size, mode="val")
    test_transform  = get_transforms(image_size, mode="test")

    # Wrap subsets with their respective transforms
    train_dataset = TransformedSubset(Subset(full_train, train_indices), train_transform)
    val_dataset   = TransformedSubset(Subset(full_train, val_indices),   val_transform)

    test_dataset = ChestXRayDataset(
        root_dir=data_root / "test",
        transform=test_transform,
        classes=classes,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader