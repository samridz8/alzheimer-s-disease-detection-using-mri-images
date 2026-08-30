from PIL import Image
from torchvision import datasets
from collections import Counter

# ← Paste your downloaded path here
DATA_PATH = r"/Users/sambarikakshetri/.cache/kagglehub/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented/versions/1"

dataset = datasets.ImageFolder(root=DATA_PATH)

print(f"Classes : {dataset.classes}")
print(f"Total   : {len(dataset)} images\n")

# Class distribution
counts = Counter([label for _, label in dataset.samples])
for i, cls in enumerate(dataset.classes):
    print(f"  {cls}: {counts[i]} images")

# Scan for corrupt files
print("\nScanning for corrupt images...")
corrupt = []
for img_path, _ in dataset.samples:
    try:
        Image.open(img_path).verify()
    except:
        corrupt.append(img_path)

if corrupt:
    print(f"⚠️  Found {len(corrupt)} corrupt files")
else:
    print("✅ All images are valid!")

# Check modes (RGB vs grayscale)
modes = set()
for img_path, _ in dataset.samples[:50]:
    modes.add(Image.open(img_path).mode)
print(f"\nImage modes: {modes}")
print("✅ Dataset looks good — ready to train!" if not corrupt else "⚠️  Fix corrupt files first.")
