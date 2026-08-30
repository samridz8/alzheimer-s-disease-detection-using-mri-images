import kagglehub
import os

print("Downloading Alzheimer's dataset...")

path = kagglehub.dataset_download(
    "aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented"
)


print(f"✅ Dataset downloaded to: {path}")

# Show folder structure
print("\nDataset structure:")
for root, dirs, files in os.walk(path):
    level = root.replace(path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    if level == 1:
        print(f"{indent}  → {len(files)} images")