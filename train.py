import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from utils import ConvertToRGB, RandomGamma, AddGaussianNoise

# ── CONFIG ──────────────────────────────────────────────────
DATA_PATH      = r"/Users/sambarikakshetri/.cache/kagglehub/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented/versions/1/combined_images"
BATCH_SIZE     = 32
NUM_EPOCHS     = 40
LR             = 5e-4          # raised — head needs to learn faster
NUM_CLASSES    = 4
PATIENCE       = 8
UNFREEZE_EPOCH = 3             # unfreeze earlier — frozen head wasn't working
MIXUP_ALPHA    = 0.1           # reduced — less aggressive blending
SEED           = 42

torch.manual_seed(SEED)

# ── DEVICE ──────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print(f"Using device : {DEVICE}")

# ── TRANSFORMS ──────────────────────────────────────────────
# Reduced augmentation intensity — too many transforms was
# making training too hard for the model to learn anything

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    ConvertToRGB(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),    # reduced from 15
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),               # reduced from 0.1
        scale=(0.95, 1.05)                    # reduced from 0.9-1.1
    ),
    RandomGamma(),
    transforms.ColorJitter(
        brightness=0.2,                       # reduced from 0.3
        contrast=0.2                          # reduced from 0.3
    ),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
    AddGaussianNoise(std=0.01),
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    ConvertToRGB(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ── DATASET SPLIT (no leakage) ──────────────────────────────
full_plain  = datasets.ImageFolder(DATA_PATH)
n           = len(full_plain)
n_train     = int(0.8 * n)
n_val       = int(0.1 * n)
n_test      = n - n_train - n_val
CLASS_NAMES = full_plain.classes

print(f"Classes      : {CLASS_NAMES}")
print(f"Total        : {n}  |  Train: {n_train}  Val: {n_val}  Test: {n_test}")

indices   = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).tolist()
train_idx = indices[:n_train]
val_idx   = indices[n_train : n_train + n_val]
test_idx  = indices[n_train + n_val:]

train_dataset = datasets.ImageFolder(DATA_PATH, transform=train_tf)
val_dataset   = datasets.ImageFolder(DATA_PATH, transform=val_tf)
test_dataset  = datasets.ImageFolder(DATA_PATH, transform=val_tf)

train_set = Subset(train_dataset, train_idx)
val_set   = Subset(val_dataset,   val_idx)
test_set  = Subset(test_dataset,  test_idx)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

# ── MIXUP ───────────────────────────────────────────────────
def mixup_data(x, y, alpha=0.1):
    lam   = torch.distributions.Beta(
                torch.tensor(alpha), torch.tensor(alpha)
            ).sample().item() if alpha > 0 else 1.0
    idx   = torch.randperm(x.size(0)).to(x.device)
    mixed = lam * x + (1 - lam) * x[idx]
    return mixed, y, y[idx], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ── MODEL ───────────────────────────────────────────────────
model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(256, NUM_CLASSES)
)
model = model.to(DEVICE)
print(f"Model        : EfficientNet-B0  |  Phase 1: head only")

# ── LOSS & OPTIMIZER ────────────────────────────────────────
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(
    model.classifier.parameters(),
    lr=LR, weight_decay=1e-3
)

# verbose removed
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=3
)

# ── EARLY STOPPING ──────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=8):
        self.patience = patience
        self.counter  = 0
        self.best_acc = 0.0
        self.stop     = False

    def check(self, val_acc):
        if val_acc > self.best_acc + 0.001:
            self.best_acc = val_acc
            self.counter  = 0
        else:
            self.counter += 1
            print(f"  ⚠️  No improvement  {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.stop = True

early_stopping = EarlyStopping(patience=PATIENCE)

# ── EVALUATE ────────────────────────────────────────────────
def evaluate(loader, model, criterion, device):
    model.eval()
    loss_sum, correct, total = 0, 0, 0
    all_preds, all_labels    = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out          = model(imgs)
            loss_sum    += criterion(out, labels).item()
            preds        = out.argmax(1)
            correct     += preds.eq(labels).sum().item()
            total       += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return loss_sum / len(loader), 100. * correct / total, all_preds, all_labels

# ── TRAINING LOOP ───────────────────────────────────────────
train_losses, val_losses = [], []
train_accs,   val_accs   = [], []
best_val_acc = 0.0

print("\n🔒 Phase 1 — Classifier head only (backbone frozen)")
print("━" * 60)

for epoch in range(NUM_EPOCHS):

    # ── Phase 2: unfreeze backbone ───────────────────────────
    if epoch == UNFREEZE_EPOCH:
        print("\n🔓 Phase 2 — Full fine-tuning (backbone unfrozen)")
        print("━" * 60)
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW([
            {'params': model.features.parameters(),
             'lr': 1e-5, 'weight_decay': 1e-4},
            {'params': model.classifier.parameters(),
             'lr': 1e-4, 'weight_decay': 1e-3}
        ])
        # verbose removed
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3
        )

    # ── Train ────────────────────────────────────────────────
    model.train()
    loss_sum, correct, total = 0, 0, 0

    for imgs, labels in tqdm(
        train_loader,
        desc=f"Epoch {epoch+1:02d}/{NUM_EPOCHS}",
        ncols=80
    ):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        # Phase 1: no MixUp — frozen backbone needs clean signal
        # Phase 2: light MixUp to prevent memorization
        if epoch < UNFREEZE_EPOCH:
            out  = model(imgs)
            loss = criterion(out, labels)
        else:
            mixed, y_a, y_b, lam = mixup_data(imgs, labels, MIXUP_ALPHA)
            out  = model(mixed)
            loss = mixup_criterion(criterion, out, y_a, y_b, lam)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_sum += loss.item()
        correct  += out.argmax(1).eq(labels).sum().item()
        total    += labels.size(0)

    t_loss = loss_sum / len(train_loader)
    t_acc  = 100. * correct / total
    train_losses.append(t_loss)
    train_accs.append(t_acc)

    # ── Validate ─────────────────────────────────────────────
    v_loss, v_acc, _, _ = evaluate(val_loader, model, criterion, DEVICE)
    val_losses.append(v_loss)
    val_accs.append(v_acc)

    gap   = abs(t_acc - v_acc)
    phase = "🔒" if epoch < UNFREEZE_EPOCH else "🔓"
    ovf   = " ← overfit!" if gap > 10 else ""

    print(f"\n{phase} Epoch [{epoch+1:02d}/{NUM_EPOCHS}]")
    print(f"  Train → Loss: {t_loss:.4f}  Acc: {t_acc:.2f}%")
    print(f"  Val   → Loss: {v_loss:.4f}  Acc: {v_acc:.2f}%")
    print(f"  Gap   → {gap:.2f}%{ovf}")

    scheduler.step(v_acc)

    if v_acc > best_val_acc:
        best_val_acc = v_acc
        torch.save({
            'epoch'      : epoch + 1,
            'model_state': model.state_dict(),
            'val_acc'    : best_val_acc,
            'classes'    : CLASS_NAMES,
        }, "outputs/best_model.pth")
        print(f"  ✅ Best model saved → {v_acc:.2f}%")

    early_stopping.check(v_acc)
    if early_stopping.stop:
        print(f"\n🛑 Early stopping at epoch {epoch+1}")
        break

# ── FINAL TEST EVALUATION ───────────────────────────────────
print("\n" + "━" * 60)
print("📊 Final Test Set Evaluation")
print("━" * 60)

checkpoint = torch.load("outputs/best_model.pth", map_location=DEVICE)
model.load_state_dict(checkpoint['model_state'])

test_loss, test_acc, test_preds, test_labels = evaluate(
    test_loader, model, criterion, DEVICE
)
print(f"  Test Loss : {test_loss:.4f}")
print(f"  Test Acc  : {test_acc:.2f}%")
print(f"  Saved at epoch {checkpoint['epoch']} "
      f"with val acc {checkpoint['val_acc']:.2f}%")

# ── CLASSIFICATION REPORT ───────────────────────────────────
print("\n" + "━" * 60)
print("📋 Precision / Recall / F1")
print("━" * 60)
print(classification_report(
    test_labels, test_preds,
    target_names=CLASS_NAMES, digits=4
))

# ── CONFUSION MATRIX ────────────────────────────────────────
cm = confusion_matrix(test_labels, test_preds)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.5)
ax.set_title('Confusion Matrix — Test Set', fontsize=13, pad=15)
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.show()

# ── TRAINING CURVES ─────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label='Train', linewidth=2)
ax1.plot(val_losses,   label='Val',   linewidth=2)
ax1.axvline(x=UNFREEZE_EPOCH, color='red',
            linestyle='--', alpha=0.5, label='Unfrozen')
ax1.set_title('Loss'); ax1.set_xlabel('Epoch')
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(train_accs, label='Train', linewidth=2)
ax2.plot(val_accs,   label='Val',   linewidth=2)
ax2.axvline(x=UNFREEZE_EPOCH, color='red',
            linestyle='--', alpha=0.5, label='Unfrozen')
ax2.set_title('Accuracy (%)'); ax2.set_xlabel('Epoch')
ax2.legend(); ax2.grid(alpha=0.3)

plt.suptitle("EfficientNet-B0 — Alzheimer's MRI", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/training_curves.png", dpi=150)
plt.show()

print(f"\n✅ Done!  Val: {best_val_acc:.2f}%  |  Test: {test_acc:.2f}%")