import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path

from config import DATA_DIR, MODELS_DIR, BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS
from dataset import ChessSquareDataset
from model import ChessCNN, get_transfer_model

def train(use_transfer=False):
    # --- Device ---
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # -- Data ---
    dataset = ChessSquareDataset(DATA_DIR)
    print (f"Total samples: {len(dataset)}")
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- Model ---
    model = get_transfer_model() if use_transfer else ChessCNN()
    model = model.to(device)

    # --- Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    # --- Training loop ===
    best_val_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        # --- Train Phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_correct += (outputs.argmax(1) == labels).sum().item()

        # --- Stats ---
        train_acc = train_correct / train_size
        val_acc = val_correct / val_size
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}: "
            f"| train_loss: {train_loss/len(train_loader):.4f}"
            f"| train_acc: {train_acc:.4f}"
            f"| val_loss: {val_loss/len(val_loader):.4f}"
            f"| val_acc: {val_acc:.4f}")
            
        # --- Save best model ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            name = "transfer_" if use_transfer else "scratch"
            torch.save(model.state_dict(), MODELS_DIR / f"best_{name}.pth")
            print(f"  ✅ Saved best model (val acc: {val_acc:.4f})")

    print(f"\nDone. Best val accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train(use_transfer=False)