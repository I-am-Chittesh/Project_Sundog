import json
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/InfraredSolarModules")
OUT_DIR = Path("data")

with open(RAW_DIR / "module_metadata.json", "r") as f:
    metadata = json.load(f)

filepaths = []
labels = []

for entry in metadata.values():
    filepaths.append(RAW_DIR / entry["image_filepath"])
    labels.append(entry["anomaly_class"])

train_files, val_files, train_labels, val_labels = train_test_split(
    filepaths, labels, test_size=0.2, stratify=labels, random_state=42
)

for split_name, files, split_labels in [
    ("train", train_files, train_labels),
    ("val", val_files, val_labels),
]:
    for src_path, label in zip(files, split_labels):
        dest_dir = OUT_DIR / split_name / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_dir / src_path.name)

print(f"Done: {len(train_files)} train images, {len(val_files)} val images across {len(set(labels))} classes.")
