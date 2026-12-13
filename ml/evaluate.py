import json
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
from model import ThermalAnomalyCNN

IMG_SIZE = 64
BATCH_SIZE = 64

with open("class_names.json") as f:
    class_names = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val_tfms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

val_ds = datasets.ImageFolder("data/val", transform=val_tfms)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

model = ThermalAnomalyCNN(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device, weights_only=True))
model.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        preds = model(imgs).argmax(dim=1).cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

print("\n=== Per-Class Evaluation Report ===")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=3, zero_division=0))

cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
ax.set(
    xticks=range(len(class_names)),
    yticks=range(len(class_names)),
    xticklabels=class_names,
    yticklabels=class_names,
    ylabel="True Class",
    xlabel="Predicted Class",
    title="Thermal Anomaly Confusion Matrix"
)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=8)

fig.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
print("Saved confusion_matrix.png")
