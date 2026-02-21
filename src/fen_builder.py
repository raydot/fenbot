# src/fen_builder.py

import torch
import sys
from PIL import Image
from torchvision import transforms
from pathlib import Path

from config import (
    MODELS_DIR, SQUARE_SIZE, LABEL_TO_FOLDER,
    NORMALIZE_MEAN, NORMALIZE_STD, LICHESS_TO_FEN
)


# -------------------------------------------------------
# Load model
# -------------------------------------------------------

def load_model(model_path=None, use_transfer=False):
    if use_transfer:
        from model import get_transfer_model
        model = get_transfer_model(freeze_backbone=False)
        if model_path is None:
            model_path = MODELS_DIR / "best_transfer.pth"
    else:
        from model import ChessCNN
        model = ChessCNN()
        if model_path is None:
            model_path = MODELS_DIR / "best_scratch.pth"

    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


# -------------------------------------------------------
# Image preprocessing
# -------------------------------------------------------

TRANSFORM = transforms.Compose([
    transforms.Resize((SQUARE_SIZE, SQUARE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
])


def preprocess(image):
    """PIL Image → tensor ready for model."""
    return TRANSFORM(image).unsqueeze(0)


# -------------------------------------------------------
# Board image → 64 square images
# -------------------------------------------------------

def extract_squares(image):
    """Slice a board PIL Image into 64 squares.
    Order: a8..h8, a7..h7, ... a1..h1 (top to bottom, left to right)
    """
    w, h = image.size
    sq_w, sq_h = w // 8, h // 8
    squares = []
    for rank in range(8):
        for file in range(8):
            x = file * sq_w
            y = rank * sq_h
            squares.append(image.crop((x, y, x + sq_w, y + sq_h)))
    return squares


# -------------------------------------------------------
# Predict pieces for all 64 squares
# -------------------------------------------------------

def predict_board(image, model):
    """Given a board PIL Image, return 8x8 list of folder-name predictions."""
    squares = extract_squares(image)
    board_labels = []

    for sq_image in squares:
        tensor = preprocess(sq_image)
        with torch.no_grad():
            output = model(tensor)
            pred = output.argmax(1).item()
        board_labels.append(LABEL_TO_FOLDER[pred])

    return [board_labels[i*8:(i+1)*8] for i in range(8)]


# -------------------------------------------------------
# 8x8 predictions → FEN placement string
# -------------------------------------------------------

def board_to_fen(board_8x8):
    """Convert 8x8 folder-name grid to FEN piece placement string."""
    ranks = []
    for rank in board_8x8:
        fen_rank = ""
        empty_count = 0
        for folder in rank:
            fen_char = LICHESS_TO_FEN.get(folder)
            if fen_char is None:
                empty_count += 1
            else:
                if empty_count:
                    fen_rank += str(empty_count)
                    empty_count = 0
                fen_rank += fen_char
        if empty_count:
            fen_rank += str(empty_count)
        ranks.append(fen_rank)
    return "/".join(ranks)


# -------------------------------------------------------
# End-to-end: image path → FEN string
# -------------------------------------------------------

def image_to_fen(image_path, model=None, use_transfer=False):
    if model is None:
        model = load_model(use_transfer=use_transfer)
    image = Image.open(image_path).convert("RGB")
    board_8x8 = predict_board(image, model)
    return board_to_fen(board_8x8)


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":
    use_transfer = "--transfer" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    image_path = Path(args[0]) if args else Path("data/test_board.png")

    model_name = "transfer" if use_transfer else "scratch"
    print(f"Using {model_name} model")

    fen = image_to_fen(image_path, use_transfer=use_transfer)
    print(f"Predicted FEN: {fen}")