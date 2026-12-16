# Project SunDog — Thermal Anomaly Detection & Array Simulation (`ml/`)

Machine learning classification and 10×10 array inspection pipeline for detecting and prioritizing photovoltaic (PV) module anomalies from aerial infrared thermal imagery.

---

## What Was Built & Accomplished

- **Dataset Preparation (`InfraredSolarModules`):** Processed 20,000 aerial infrared thermal module crops (24×40 px native resolution across 12 classes: `No-Anomaly` and 11 fault categories) into an 80/20 stratified split (`16,000` training images, `4,000` validation images) normalized to 64×64 grayscale tensors.
- **Custom Thermal CNN (`ThermalAnomalyCNN`):** Built and trained a lightweight convolutional neural network tailored for low-resolution thermal defect signatures.
- **Class-Imbalance & False-Alarm Optimization:** Retrained with inverse square-root class weights ($1 / \sqrt{N}$), label smoothing (`0.05`), Adam optimization, and `ReduceLROnPlateau` scheduling—improving overall validation accuracy from **64.2%** to **77.1%** while raising healthy-panel (`No-Anomaly`) recall to **93.8%**.
- **Fine-Tuning Pipeline:** Added a 40-epoch fine-tuning workflow (`lr = 1e-4`) that resumes from saved `best_model.pth` weights and checkpoints only on validation improvement.
- **10×10 Virtual Array Simulation & Severity Ranking:** Built a randomized 100-panel grid simulator (`#1`–`#100`, numbered left-to-right, bottom-to-top) that evaluates each panel, assigns a 0%–100% fault severity score combining defect criticality with model confidence, ranks all 100 panels from worst to best, identifies the highest-priority target panel, and renders an annotated visual array map.

---

## Repository Scripts (`ml/`)

| File | Description |
| :--- | :--- |
| `prepare_data.py` | Parses `module_metadata.json` and splits the 20,000 thermal images into `data/train/` (16,000) and `data/val/` (4,000). |
| `model.py` | Defines the `ThermalAnomalyCNN` architecture (64×64 single-channel grayscale input → 12 class logits). |
| `train.py` | Trains `ThermalAnomalyCNN` from scratch with `1 / sqrt(N)` class weights, label smoothing (`0.05`), and learning-rate scheduling, saving the top checkpoint to `best_model.pth`. |
| `finetune.py` | Loads `best_model.pth` and runs 40 fine-tuning epochs at `lr = 1e-4` to refine class boundaries without overwriting stronger checkpoints. |
| `evaluate.py` | Evaluates `best_model.pth` on all 4,000 validation images, prints per-class precision/recall/F1 metrics, and generates `confusion_matrix.png`. |
| `predict.py` | Runs single-frame thermal inference using `best_model.pth` and `class_names.json`, outputting predicted status, defect class, and confidence score. |
| `simulate_grid.py` | Samples 100 random validation panels into a 10×10 grid (`#1` bottom-left to `#100` top-right), computes per-panel fault severity percentages, prints the worst-to-best ranking table, outputs the worst panel target, and saves/displays `grid_inspection.png`. |
| `class_names.json` | Maps class indices (`0`–`11`) to the 12 thermal anomaly labels. |
| `requirements.txt` | Lists Python dependencies (`torch`, `torchvision`, `numpy`, `Pillow`, `scikit-learn`, `matplotlib`). |

---

## Model Evaluation Summary

Evaluated across **4,000** unseen validation images (`evaluate.py`):

- **Overall Validation Accuracy:** `77.1%`
- **Weighted F1-Score:** `0.763` | **Macro F1-Score:** `0.613`
- **Strongest Classes:**
  - `No-Anomaly`: **0.904 F1** (`0.874` precision / `0.938` recall)
  - `Diode`: **0.902 F1** (`0.885` precision / `0.920` recall)
  - `Diode-Multi`: **0.730 F1** (`0.692` precision / `0.771` recall)
  - `Cracking`: **0.692 F1** (`0.755` precision / `0.638` recall)
  - `Shadowing`: **0.656 F1** (`0.653` precision / `0.659` recall)

---

## Setup & Usage

> **Note:** Model weights (`*.pth`), datasets (`data/`), and virtual environments (`.venv/`) are excluded from Git via `.gitignore`. Place `best_model.pth` inside `ml/` before running evaluation, prediction, or grid simulation.

```bash
cd ~/jazzy_ws/src/Project_Sundog/ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Scripts

```bash
# 1. Prepare 80/20 train/validation split (requires InfraredSolarModules in ml/data/)
python prepare_data.py

# 2. Train from scratch or fine-tune existing best_model.pth
python train.py
python finetune.py

# 3. Evaluate on the 4,000-image validation set and regenerate confusion_matrix.png
python evaluate.py

# 4. Run single-image inference
python predict.py path/to/thermal_crop.jpg

# 5. Run the 10x10 random array simulation, worst-to-best ranking, and visual grid popup
python simulate_grid.py
```