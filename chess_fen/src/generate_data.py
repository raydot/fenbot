# src/generate_data.py

import cairosvg
from PIL import Image, ImageEnhance, ImageFilter
import random
import io
from pathlib import Path

from config import (
    DATA_DIR, PIECE_SETS_DIR, LICHESS_TO_FEN,
    PIECE_FOLDERS, BOARD_THEMES, SQUARE_SIZE
)

SAMPLES_PER_CLASS = 2000
VARIANTS_PER_COMBO = 5


def create_dirs():
    for folder in PIECE_FOLDERS:
        (DATA_DIR / folder).mkdir(parents=True, exist_ok=True)


def augment(image):
    factor = random.uniform(0.7, 1.3)
    image = ImageEnhance.Brightness(image).enhance(factor)

    factor = random.uniform(0.8, 1.2)
    image = ImageEnhance.Contrast(image).enhance(factor)

    if random.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(
            radius=random.uniform(0.3, 0.8)))

    if random.random() < 0.5:
        scale = random.uniform(0.85, 1.0)
        new_size = int(SQUARE_SIZE * scale)
        padding = (SQUARE_SIZE - new_size) // 2
        image = image.resize((new_size, new_size), Image.LANCZOS)
        padded = Image.new("RGB", (SQUARE_SIZE, SQUARE_SIZE),
                           image.getpixel((0, 0)))
        padded.paste(image, (padding, padding))
        image = padded

    return image


def render_piece(piece_set_name, lichess_stem, square_color):
    svg_path = PIECE_SETS_DIR / piece_set_name / f"{lichess_stem}.svg"

    if not svg_path.exists():
        return None

    bg = Image.new("RGB", (SQUARE_SIZE, SQUARE_SIZE), square_color)
    png_bytes = cairosvg.svg2png(
        url=str(svg_path.resolve()),
        output_width=SQUARE_SIZE,
        output_height=SQUARE_SIZE
    )
    piece_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg.paste(piece_img, (0, 0), piece_img)
    return bg


def render_empty(square_color):
    return Image.new("RGB", (SQUARE_SIZE, SQUARE_SIZE), square_color)


def generate_dataset():
    piece_sets = [d for d in PIECE_SETS_DIR.iterdir() if d.is_dir()]
    print(f"Found {len(piece_sets)} piece sets")

    # Initialize counts from existing files on disk
    counts = {}
    for folder in PIECE_FOLDERS:
        counts[folder] = len(list((DATA_DIR / folder).glob("*.png")))
    print(f"Resuming from: {counts}")

    target = SAMPLES_PER_CLASS

    for piece_set in piece_sets:
        for light, dark in BOARD_THEMES:
            for square_color in [light, dark]:

                for lichess_stem in LICHESS_TO_FEN.keys():
                    if counts[lichess_stem] >= target:
                        continue

                    base_img = render_piece(
                        piece_set.name, lichess_stem, square_color)
                    if base_img is None:
                        continue

                    for _ in range(VARIANTS_PER_COMBO):
                        if counts[lichess_stem] >= target:
                            break
                        img = augment(base_img.copy())
                        path = DATA_DIR / lichess_stem / \
                            f"img_{counts[lichess_stem]:05d}.png"
                        img.save(path)
                        counts[lichess_stem] += 1

                for _ in range(VARIANTS_PER_COMBO):
                    if counts["empty"] >= target:
                        break
                    img = augment(render_empty(square_color))
                    path = DATA_DIR / "empty" / \
                        f"img_{counts['empty']:05d}.png"
                    img.save(path)
                    counts["empty"] += 1

        print(f"  After {piece_set.name}: "
              f"min={min(counts.values())}/{target}")

    print(f"\nFinal counts: {counts}")
    print("Done!")


if __name__ == "__main__":
    create_dirs()
    generate_dataset()