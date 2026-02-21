# src/config.py

from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "squares"
MODELS_DIR = BASE_DIR / "models"
PIECE_SETS_DIR = BASE_DIR.parent / "lila" / "public" / "piece"

# --- Single source of truth ---
# Lichess filename stem → FEN character
LICHESS_TO_FEN = {
    "wK": "K", "wQ": "Q", "wR": "R", "wB": "B", "wN": "N", "wP": "P",
    "bK": "k", "bQ": "q", "bR": "r", "bB": "b", "bN": "n", "bP": "p",
}

# Derived — everything else flows from LICHESS_TO_FEN
PIECE_FOLDERS = list(LICHESS_TO_FEN.keys()) + ["empty"]
FOLDER_TO_LABEL = {folder: idx for idx, folder in enumerate(PIECE_FOLDERS)}
LABEL_TO_FOLDER = {idx: folder for idx, folder in enumerate(PIECE_FOLDERS)}
NUM_CLASSES = len(PIECE_FOLDERS)  # 13

# --- Image ---
SQUARE_SIZE = 64

# --- Training ---
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 10

# --- ImageNet normalization ---
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD  = [0.229, 0.224, 0.225]

# --- Board themes ---
BOARD_THEMES = [
    ("#f0d9b5", "#b58863"),
    ("#eeeed2", "#769656"),
    ("#dee3e6", "#8ca2ad"),
    ("#e8ebcd", "#4a7c59"),
    ("#f0e9c5", "#c5a256"),
]