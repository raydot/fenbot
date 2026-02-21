import chess
import chess.svg
import cairosvg
from PIL import Image
import numpy as np 
import random
import io
import os
from pathlib import Path
from config import PIECE_TO_FOLDER, SQUARE_SIZE, DATA_DIR

# sniff test
# board = chess.Board()
# svg = chess.svg.board(board)
# png = cairosvg.svg2png(bytestring=svg.encode())
# print("✅ Lovely")

# --- Configuration ---
# SQUARE_SIZE = 64 # pixels per square in training data
BOARD_SIZE = SQUARE_SIZE * 8 # full board render size
SAMPLES_PER_CLASS = 2000 # images to generate per piece type
# OUTPUT_DIR = Path("data/squares") # where to save generated images

# # Map python-chess piece symbols to folder names
# # python-chess uses "." for empty — we need "empty" for filesystem
# PIECE_TO_FOLDER = {
#     "K": "w_K", "Q": "w_Q", "R": "w_R", "B": "w_B", "N": "w_N", "P": "w_P",
#     "k": "b_K", "q": "b_Q", "r": "b_R", "b": "b_B", "n": "b_N", "p": "b_P",
#     ".": "empty"
# }

# Lichess board themes: (light color, dark color)
# Lichess board themes: (light square color, dark square color)
BOARD_THEMES = [
    ("#f0d9b5", "#b58863"),  # classic brown
    ("#eeeed2", "#769656"),  # green
    ("#dee3e6", "#8ca2ad"),  # blue-gray
    ("#e8ebcd", "#4a7c59"),  # dark green
    ("#f0e9c5", "#c5a256"),  # tan/gold
]

def render_board(board, theme, size=BOARD_SIZE):
    """Render a chess board with a given theme."""
    light, dark = theme

    svg_string = chess.svg.board(
        board,
        size=size,
        colors={"square light": light, "square dark": dark}
    )

    png_bytes = cairosvg.svg2png(bytestring=svg_string.encode())
    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return image

def extract_squares(image):
    """Slice a board image into 64 square images, returns dict of square->Image."""
    sq_size = image.width // 8
    squares = {}

    for rank in range(8):
        for file in range(8):
            x = file * sq_size
            y = rank * sq_size
            crop = image.crop((x, y, x + sq_size, y + sq_size))
            resized = crop.resize((SQUARE_SIZE, SQUARE_SIZE), Image.LANCZOS)
            # Convert to algebraic index
            square = chess.square(file, 7-rank)
            squares[square] = resized
    return squares

def random_board():
    """Generate a random legal-ish board position"""
    board = chess.Board()

    # Make between 10 and 60 random legal moves from starting position
    num_moves = random.randint(10, 60)
    for _ in range(num_moves):
        if board.is_game_over():
            break
        move = random.choice(list(board.legal_moves))
        board.push(move)

    return board

def get_piece_symbol(board, square):
    """Return piece symbol at square, or "." if empty."""
    piece = board.piece_at(square)
    return piece.symbol() if piece else "."

def generate_dataset():
    # Track how many samples we've generated per class
    counts = {folder: 0 for folder in PIECE_TO_FOLDER.values()}
    target = SAMPLES_PER_CLASS

    print("Generating dataset...")

    while min(counts.values()) < target:
        board = random_board()
        theme = random.choice(BOARD_THEMES)
        image = render_board(board, theme)
        squares = extract_squares(image)

        for square, sq_image in squares.items():
            symbol = get_piece_symbol(board, square)
            folder = PIECE_TO_FOLDER[symbol]

            # Skip if this class is full
            if counts[folder] >= target:
                continue

            path = OUTPUT_DIR / folder / f"img_{counts[folder]:05d}.png"
            sq_image.save(path)
            counts[folder] += 1

            # report progress
            min_count = min(counts.values())
            if min_count % 100 == 0:
                print(f"  <in class count: {min_count}/{target}  {counts}")

        print("Done!")

if __name__ == "__main__":
    generate_dataset()




