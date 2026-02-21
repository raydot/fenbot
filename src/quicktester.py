from dataset import ChessSquareDataset
from model import ChessCNN
from config import DATA_DIR, MODELS_DIR, LABEL_TO_FOLDER
import torch

model = ChessCNN()
model.load_state_dict(torch.load(MODELS_DIR / "best_scratch.pth", map_location="cpu"))
model.eval()

dataset = ChessSquareDataset(DATA_DIR)

# Find all rook samples and see what the model predicts
rook_label = [k for k,v in LABEL_TO_FOLDER.items() if v == "w_R"][0]
rook_samples = [(img, lbl) for img, lbl in dataset.samples if lbl == rook_label]

wrong = 0
for img_path, label in rook_samples[:100]:
    from PIL import Image
    from torchvision import transforms
    from config import SQUARE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD
    
    transform = transforms.Compose([
        transforms.Resize((SQUARE_SIZE, SQUARE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD)
    ])
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        pred = model(tensor).argmax(1).item()
    if pred != label:
        wrong += 1
        print(f"Misclassified as: {LABEL_TO_FOLDER[pred]}")

print(f"\nWrong: {wrong}/100")