import sys
import json
import torch
from PIL import Image
from torchvision import transforms
from model import ThermalAnomalyCNN

IMG_SIZE = 64

with open("class_names.json") as f:
    class_names = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ThermalAnomalyCNN(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def predict_thermal_image(image_path: str):
    img = Image.open(image_path).convert("L")
    tensor = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    predicted_class = class_names[idx.item()]
    is_anomaly = predicted_class != "No-Anomaly"

    return {
        "status": "ANOMALY" if is_anomaly else "NORMAL",
        "defect_type": predicted_class,
        "confidence": round(conf.item() * 100, 2)
    }

if __name__ == "__main__":
    print(predict_thermal_image(sys.argv[1]))
