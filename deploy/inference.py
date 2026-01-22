import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image

from models.efficientnet import build_efficientnet
from data.transforms import get_val_transforms

# -----------------------------
# Device
# -----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = ROOT / "weights" / "BEST.pt"

# -----------------------------
# Model Configuration
# -----------------------------
NUM_CLASSES = 3

CLASS_NAMES = {
    0: "Bad",
    1: "Usable",
    2: "Good"
}

# -----------------------------
# Load Model
# -----------------------------
model = build_efficientnet(num_classes=NUM_CLASSES)

model.load_state_dict(
    torch.load(WEIGHTS_PATH, map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

# -----------------------------
# Transform (SAME AS TEST)
# -----------------------------
transform = get_val_transforms()

# -----------------------------
# Inference Function
# -----------------------------
def predict(image: Image.Image):
    img = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)

        pred_class = torch.argmax(probs, dim=1).item()

    return {
        "predicted_class": CLASS_NAMES[pred_class],
        "class_index": pred_class,
        "probabilities": {
            "Bad": round(probs[0][0].item(), 4),
            "Usable": round(probs[0][1].item(), 4),
            "Good": round(probs[0][2].item(), 4),
        }
    }
