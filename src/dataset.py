import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from config import FOLDER_TO_LABEL, LABEL_TO_FOLDER, NUM_CLASSES, SQUARE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, DATA_DIR

# # Label mapping - arbitrary but consistent
# PIECE_TO_LABEL = {
#     "w_K": 0, "w_Q": 1, "w_R": 2, "w_B": 3, "w_N": 4, "w_P": 5,
#     "b_K": 6, "b_Q": 7, "b_R": 8, "b_B": 9, "b_N": 10, "b_P": 11,
#     "empty": 12
# }

# LABEL_TO_PIECE = {v: k for k, v in PIECE_TO_LABEL.items()}

# standard transforms for training
TRANSFORM = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ChessSquareDataset(Dataset):
    def __init__(self, data_dir, transform=TRANSFORM):
        self.transform = transform
        self.samples = []

        data_dir = Path(data_dir)
        for piece_name, label in FOLDER_TO_LABEL.items():
            folder = data_dir / piece_name
            if not folder.exists():
                continue
            for img_path in folder.glob("*.png"):
                self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

