import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image
import os
from utils import ConvertToRGB

# ── DEVICE ─────────────────────────────────────────────
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ── MODEL PATH ─────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "outputs/best_model.pth")

# ── CLASSES ────────────────────────────────────────────
NUM_CLASSES = 4
CLASS_NAMES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]

# ── TRANSFORMS ─────────────────────────────────────────
predict_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    ConvertToRGB(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── LOAD MODEL ─────────────────────────────────────────
model = efficientnet_b0(weights=None)

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(1280, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, NUM_CLASSES)
)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

if isinstance(checkpoint, dict) and "model_state" in checkpoint:
    model.load_state_dict(checkpoint["model_state"])
else:
    model.load_state_dict(checkpoint)

model = model.to(DEVICE)
model.eval()

# ── PREDICTION FUNCTION ────────────────────────────────
def predict_image(image_path):
    try:
        img = Image.open(image_path)
        img_tensor = predict_tf(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            pred_class = probabilities.argmax().item()
            confidence = probabilities[pred_class].item() * 100

        # ✅ RETURN EXACTLY 2 VALUES
        return CLASS_NAMES[pred_class], confidence

    except Exception as e:
        print(f"Error: {e}")
        return "Error", 0