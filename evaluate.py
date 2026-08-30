import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from utils import ConvertToRGB

# ── CONFIG ──────────────────────────────────────────────────
DATA_PATH   = r"/Users/samridz/.cache/kagglehub/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented/versions/1/combined_images"
MODEL_PATH  = "outputs/best_model.pth"
BATCH_SIZE  = 32
SEED        = 42
NUM_CLASSES = 4

# ── DEVICE ──────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print(f"Using device : {DEVICE}")

# ── TRANSFORM (same as val_tf in train.py — no augmentation)
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    ConvertToRGB(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ── DATASET (reproduce exact same test split as training) ───
full_plain = datasets.ImageFolder(DATA_PATH)
n          = len(full_plain)
n_train    = int(0.8 * n)
n_val      = int(0.1 * n)
n_test     = n - n_train - n_val

# Must use same SEED as train.py to get identical test indices
indices  = torch.randperm(
    n, generator=torch.Generator().manual_seed(SEED)
).tolist()
test_idx = indices[n_train + n_val:]

test_dataset = datasets.ImageFolder(DATA_PATH, transform=val_tf)
test_set     = Subset(test_dataset, test_idx)
test_loader  = DataLoader(test_set, batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

print(f"Test samples : {n_test}")

# ── LOAD MODEL ──────────────────────────────────────────────
checkpoint  = torch.load(MODEL_PATH, map_location=DEVICE)
CLASS_NAMES = checkpoint['classes']
print(f"Classes      : {CLASS_NAMES}")
print(f"Saved epoch  : {checkpoint['epoch']}")
print(f"Saved val acc: {checkpoint['val_acc']:.2f}%")

# Rebuild model with same architecture as train.py
model = efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(256, NUM_CLASSES)
)
model.load_state_dict(checkpoint['model_state'])
model = model.to(DEVICE)
model.eval()
print("Model loaded ✅")

# ── EVALUATE ────────────────────────────────────────────────
criterion  = nn.CrossEntropyLoss(label_smoothing=0.1)
loss_sum, correct, total = 0, 0, 0
all_preds, all_labels    = [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        out          = model(imgs)
        loss_sum    += criterion(out, labels).item()
        preds        = out.argmax(1)
        correct     += preds.eq(labels).sum().item()
        total       += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_loss = loss_sum / len(test_loader)
test_acc  = 100. * correct / total

print("\n" + "━" * 60)
print(f"  Test Loss : {test_loss:.4f}")
print(f"  Test Acc  : {test_acc:.2f}%")

# ── CLASSIFICATION REPORT ───────────────────────────────────
print("\n" + "━" * 60)
print("📋 Precision / Recall / F1 per class")
print("━" * 60)
print(classification_report(
    all_labels, all_preds,
    target_names=CLASS_NAMES,
    digits=4
))

# ── CONFUSION MATRIX ────────────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    linewidths=0.5
)
ax.set_title('Confusion Matrix — Test Set', fontsize=13, pad=15)
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.show()
print("✅ Confusion matrix saved → outputs/confusion_matrix.png")
