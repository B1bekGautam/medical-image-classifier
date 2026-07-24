# src/model.py

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """
    Reusable Conv → BatchNorm → ReLU → (optional) MaxPool block.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 padding=1, pool=False):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """
    Custom CNN built from scratch.
    Input:  [B, 3, 224, 224]
    Output: [B, num_classes]
    """
    def __init__(self, num_classes=2, dropout_rate=0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3,   32,  pool=True),
            ConvBlock(32,  64,  pool=True),
            ConvBlock(64,  128, pool=True),
            ConvBlock(128, 256, pool=True),
        )
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_avg_pool(x)
        x = self.classifier(x)
        return x


def build_resnet18(num_classes: int, dropout_rate: float) -> nn.Module:
    """
    Load pretrained ResNet18 and replace its classification head.

    Key decisions:
    1. weights=IMAGENET1K_V1  → load weights trained on ImageNet
    2. Freeze all backbone layers → only our new head will train
    3. Replace fc layer → match our number of classes

    Why freeze the backbone?
    The pretrained layers already detect edges, textures, and shapes
    excellently. Retraining them on only 4,000 images would destroy
    that knowledge — a phenomenon called catastrophic forgetting.
    We preserve what ResNet already knows and only teach it the
    final classification step.
    """
    # Load pretrained backbone
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all backbone parameters
    # requires_grad=False means these weights won't be updated during training
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final fully connected layer
    # ResNet18's fc layer outputs 512 features → we redirect to num_classes
    in_features = model.fc.in_features   # 512

    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout_rate),
        nn.Linear(256, num_classes),      # only this head is trainable
    )

    # The new fc layers have requires_grad=True by default
    # so only they will receive gradient updates

    return model


def build_model(config: dict) -> nn.Module:
    """
    Factory function — returns the model specified in config.
    Adding a new architecture = adding one elif block here.
    """
    architecture = config["model"]["architecture"]
    num_classes  = config["model"]["num_classes"]
    dropout_rate = config["model"]["dropout_rate"]

    if architecture == "custom_cnn":
        model = CustomCNN(num_classes=num_classes, dropout_rate=dropout_rate)

    elif architecture == "resnet18":
        model = build_resnet18(num_classes=num_classes, dropout_rate=dropout_rate)

    else:
        raise ValueError(f"Unknown architecture: '{architecture}'")

    # Count parameters — notice the difference between total and trainable
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)

    print(f"Model        : {architecture}")
    print(f"Total params     : {total_params:,}")
    print(f"Trainable params : {trainable_params:,}")
    print(f"Frozen params    : {total_params - trainable_params:,}")

    return model