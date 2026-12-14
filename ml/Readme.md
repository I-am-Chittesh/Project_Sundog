# Thermal Anomaly Classifier (`ml/`)

CNN-based solar panel thermal anomaly classifier for Project SunDog (64x64 grayscale patches, 12 classes).

## Folder Contents
- `model.py` — `ThermalAnomalyCNN` architecture
- `train.py` — Training pipeline with class weighting and learning-rate scheduling
- `evaluate.py` — Validation metrics and confusion matrix generator (`confusion_matrix.png`)
- `predict.py` — CLI inference and live frame API (`predict_frame()`)
- `prepare_data.py` — Dataset train/validation split script
- `class_names.json` — Index-to-class mapping for the 12 thermal classes
- `requirements.txt` — Python dependencies

## Setup
```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
- **CLI Inference:** `python predict.py <path_to_image>`
- **ROS 2 / Live Frame Integration:**
  ```python
  from ml.predict import predict_frame
  result = predict_frame(gray_64x64_frame)
  # Returns: {"status": "NORMAL" | "ANOMALY", "defect_type": str, "confidence": float}
  ```

> Note: `best_model.pth` and `data/` are excluded via `.gitignore`; place `best_model.pth` inside `ml/` before running inference.
