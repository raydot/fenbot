import torch
import torch.nn as nn
from torchvision import models
from config import NUM_CLASSES

# -------------------------------------------
# Model 1: Wee CNN from scratch
# -------------------------------------------

class ChessCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1), # 64x64x3 -> 64x64x32
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 64x64x32 -> 32x32x32

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 32x32x64
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 32x32x64 -> 16x16x64

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # 16x16x64 -> 16x16x128
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 16x16x128 -> 8x8x128
            
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8192, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# -------------------------------------------
# Model 2: Transfer Learning with MobileNetV3
# -------------------------------------------

def get_transfer_model(freeze_backbone=False):
    model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final classifier layer
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, NUM_CLASSES)
    
    return model
