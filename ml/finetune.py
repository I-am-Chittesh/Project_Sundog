import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ThermalAnomalyCNN

DATA_DIR = "data"
BATCH_SIZE = 64
EPOCHS = 40
LR = 1e-4
IMG_SIZE = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

train_tfms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

val_tfms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_tfms)
val_ds = datasets.ImageFolder(f"{DATA_DIR}/val", transform=val_tfms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

with open("class_names.json", "w") as f:
    json.dump(train_ds.classes, f, indent=2)

class_counts = torch.bincount(torch.tensor(train_ds.targets)).float()
class_weights = 1.0 / torch.sqrt(class_counts)
class_weights = (class_weights / class_weights.sum() * len(train_ds.classes)).to(device)

model = ThermalAnomalyCNN(num_classes=len(train_ds.classes)).to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))
print('Loaded best_model.pth for 40-epoch fine-tuning')
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

best_acc = 0.771

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total
    scheduler.step(val_acc)
    current_lr = optimizer.param_groups[0]["lr"]

    print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | LR: {current_lr:.1e} | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2%}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"  -> Saved new best model ({best_acc:.2%})")
