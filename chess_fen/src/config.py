# src/config.py

from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "squares"
MODELS_DIR = BASE_DIR / "models"

# --- Data ---
PIECE_TO_FOLDER = {
    "K": "w_K", "Q": "w_Q", "R": "w_R", "B": "w_B", "N": "w_N", "P": "w_P",
    "k": "b_K", "q": "b_Q", "r": "b_R", "b": "b_B", "n": "b_N", "p": "b_P",
    ".": "empty"
}

FOLDERS = list(PIECE_TO_FOLDER.values())
FOLDER_TO_LABEL = {folder: idx for idx, folder in enumerate(FOLDERS)}
LABEL_TO_FOLDER = {idx: folder for idx, folder in enumerate(FOLDERS)}
NUM_CLASSES = len(FOLDERS)  # 13

# --- Image ---
SQUARE_SIZE = 64

# --- Training ---
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 10

# --- ImageNet normalization stats ---
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]