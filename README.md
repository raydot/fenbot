# FenBot

A supervised learning pipeline that converts chess board images into FEN notation using PyTorch.

## What It Does

Feed in a screenshot of a chess board, get back the FEN piece placement string. For example:

```
python src/fen_builder.py path/to/board.png
Predicted FEN: r1bq1rk1/pp3ppp/2n1pn2/2pp4/1bPP4/2NBPN2/PP3PPP/R1BQ1RK1
```

## How It Works

The problem is decomposed into four steps:

1. **Extract** — slice the board image into 64 individual square images
2. **Classify** — run a 13-class CNN on each square (6 white pieces, 6 black pieces, empty)
3. **Assemble** — stitch the 64 predictions into a valid FEN string

## Training Data

Training data is generated programmatically — no manual labeling required. The generator renders chess pieces from 36 open-source Lichess piece sets across 5 board color themes, with augmentation (brightness, contrast, blur, scale variation) applied to each sample.

- 2,000 images per class × 13 classes = 26,000 total training samples
- 80/20 train/validation split

## Models

Two models are included:

| Model                  | Val Accuracy | Notes                                               |
| ---------------------- | ------------ | --------------------------------------------------- |
| Scratch CNN            | 97.81%       | 3-layer CNN trained from scratch                    |
| Fine-tuned MobileNetV3 | 98.17%       | Pretrained on ImageNet, fine-tuned on chess squares |

The scratch CNN is recommended — faster to train, nearly identical accuracy, better domain fit for SVG graphics.

## Project Structure

```
chess_fen/
├── data/
│   └── squares/          # 26,000 labeled training images
├── src/
│   ├── config.py         # single source of truth for all constants
│   ├── generate_data.py  # programmatic training data generator
│   ├── dataset.py        # PyTorch Dataset class
│   ├── model.py          # CNN architectures
│   ├── train.py          # training loop
│   └── fen_builder.py    # end-to-end inference
├── models/               # saved model checkpoints
└── requirements.txt
```

## Setup

```bash
# Install system dependency
brew install cairo

# Clone Lichess piece sets (required for data generation)
git clone --depth 1 --filter=blob:none --sparse https://github.com/lichess-org/lila.git
cd lila && git sparse-checkout set public/piece

# Install Python dependencies
pip install torch torchvision python-chess cairosvg Pillow numpy
```

## Usage

### Generate training data

```bash
python src/generate_data.py
```

### Train

```bash
python src/train.py
```

### Inference

```bash
# Scratch model (default)
python src/fen_builder.py path/to/board.png

# Transfer model
python src/fen_builder.py path/to/board.png --transfer
```

## Limitations

- Input must be a clean crop of just the board — no UI chrome, rank/file labels, or margins
- Optimized for SVG-rendered digital boards (Lichess, Chess.com)
- Pixel art and non-standard piece styles will produce errors
- FEN output covers piece placement only — side to move, castling rights, and en passant cannot be inferred from a static image

## Dependencies

- [python-chess](https://python-chess.readthedocs.io) — board logic and SVG rendering
- [PyTorch](https://pytorch.org) — model training and inference
- [Lichess piece sets](https://github.com/lichess-org/lila) — open source SVG piece artwork
- [CairoSVG](https://cairosvg.org) — SVG to PNG rendering
