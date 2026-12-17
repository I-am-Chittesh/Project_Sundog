import inspect
import json
import os
import random
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

# Pick a working GUI backend if available; otherwise use Agg + Windows viewer fallback
_gui_ready = False
if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
    try:
        import tkinter  # noqa: F401
        matplotlib.use("TkAgg")
        _gui_ready = True
    except Exception:
        pass

if not _gui_ready:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import predict as predict_module

SEVERITY_WEIGHTS = {
    "Offline-Module": 1.00,
    "Hot-Spot-Multi": 0.95,
    "Hot-Spot": 0.90,
    "Diode-Multi": 0.85,
    "Diode": 0.80,
    "Cracking": 0.72,
    "Cell-Multi": 0.65,
    "Cell": 0.55,
    "Vegetation": 0.45,
    "Shadowing": 0.30,
    "Soiling": 0.25,
    "No-Anomaly": 0.00,
}

SHORT_LABELS = {
    "Offline-Module": "Offline",
    "Hot-Spot-Multi": "HotSpot-M",
    "Hot-Spot": "HotSpot",
    "Diode-Multi": "Diode-M",
    "Diode": "Diode",
    "Cracking": "Cracking",
    "Cell-Multi": "Cell-M",
    "Cell": "Cell",
    "Vegetation": "Veget.",
    "Shadowing": "Shadow",
    "Soiling": "Soiling",
    "No-Anomaly": "Healthy",
}


def compute_fault_severity(defect_type: str, confidence: float) -> float:
    """Compute a 0.0% to 100.0% per-panel fault severity score."""
    conf = confidence / 100.0 if confidence > 1.0 else float(confidence)
    conf = max(0.0, min(1.0, conf))

    if defect_type == "No-Anomaly":
        return round((1.0 - conf) * 9.9, 2)

    base_weight = SEVERITY_WEIGHTS.get(defect_type, 0.50)
    severity = base_weight * (0.40 + 0.60 * conf) * 100.0
    return round(min(100.0, max(10.0, severity)), 2)


def load_class_names() -> list[str]:
    raw_classes = json.loads(Path("class_names.json").read_text())
    if isinstance(raw_classes, dict):
        first_k = next(iter(raw_classes))
        if str(first_k).isdigit():
            return [raw_classes[str(i)] for i in range(len(raw_classes))]
        return [k for k, _ in sorted(raw_classes.items(), key=lambda x: x[1])]
    return list(raw_classes)


def build_predictor():
    """Use predict.py if it exposes a predictor function; otherwise run best_model.pth directly."""
    fn = None
    for name in ("predict_frame", "predict_image", "predict", "classify", "infer"):
        cand = getattr(predict_module, name, None)
        if callable(cand):
            fn = cand
            break

    if fn is None:
        local_fns = [
            obj for _, obj in inspect.getmembers(predict_module, inspect.isfunction)
            if obj.__module__ == predict_module.__name__ and not obj.__name__.startswith("_")
        ]
        if len(local_fns) == 1:
            fn = local_fns[0]

    class_names = load_class_names()
    from model import ThermalAnomalyCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = ThermalAnomalyCNN(num_classes=len(class_names)).to(device)
    except TypeError:
        model = ThermalAnomalyCNN().to(device)
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    model.eval()

    tfms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    def infer(pil_img: Image.Image, img_path: Path):
        if fn is not None:
            for candidate in (pil_img, np.array(pil_img), str(img_path)):
                try:
                    out = fn(candidate)
                    if isinstance(out, dict):
                        defect = out.get("defect_type") or out.get("class") or out.get("label") or out.get("prediction")
                        conf = out.get("confidence") or out.get("score") or out.get("prob") or 0.0
                        return str(defect), float(conf)
                    if isinstance(out, (tuple, list)):
                        if len(out) >= 3 and str(out[0]).upper() in {"NORMAL", "ANOMALY", "HEALTHY", "FAULTY"}:
                            return str(out[1]), float(out[2])
                        return str(out[0]), float(out[1])
                except Exception:
                    continue

        tensor = tfms(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            conf, idx = torch.max(probs, dim=0)
        return class_names[int(idx)], float(conf) * 100.0

    return infer


def sample_100_panels(data_dir: Path) -> list[Path]:
    """Randomly sample 100 solar panel thermal images without replacement."""
    image_paths = sorted(
        p for p in data_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(image_paths) < 100:
        raise RuntimeError(f"Found only {len(image_paths)} images in {data_dir}; need at least 100.")
    return random.sample(image_paths, 100)


def open_image_window(image_path: Path):
    """Display the Matplotlib figure window, falling back to Windows viewer on WSL."""
    if matplotlib.get_backend().lower() != "agg":
        try:
            plt.show()
            return
        except Exception:
            pass

    try:
        win_path = subprocess.check_output(["wslpath", "-w", str(image_path.resolve())], text=True).strip()
        subprocess.Popen(["cmd.exe", "/c", "start", "", win_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        print(f"[Info] Could not auto-open window ({exc}). Open {image_path} directly in VS Code.")


def main():
    val_dir = Path("data/val")
    if not val_dir.exists():
        val_dir = Path("data/train")

    selected_paths = sample_100_panels(val_dir)
    infer = build_predictor()

    # Evaluate panels numbered 1 to 100 (left-to-right, bottom-to-top)
    results = []
    for panel_num in range(1, 101):
        img_path = selected_paths[panel_num - 1]
        pil_img = Image.open(img_path).convert("RGB")

        defect_type, confidence = infer(pil_img, img_path)
        conf_pct = confidence if confidence > 1.0 else confidence * 100.0
        severity_pct = compute_fault_severity(defect_type, confidence)

        idx = panel_num - 1
        row_from_bottom = (idx // 10) + 1
        col_from_left = (idx % 10) + 1

        results.append({
            "panel_num": panel_num,
            "row_bottom": row_from_bottom,
            "col_left": col_from_left,
            "path": img_path,
            "actual_class": img_path.parent.name,
            "predicted_class": defect_type,
            "confidence_pct": round(conf_pct, 2),
            "severity_pct": severity_pct,
        })

    # Rank from WORST panel (highest fault severity) to BEST panel (lowest fault severity)
    ranked = sorted(
        results,
        key=lambda r: (r["severity_pct"], r["confidence_pct"]),
        reverse=True,
    )

    print("\n=== 10x10 SOLAR ARRAY EVALUATION (WORST TO BEST) ===")
    print(f"{'Rank':<5} {'Panel':<7} {'Grid(R,C)':<10} {'Predicted':<17} {'Conf %':<8} {'Severity %':<11} {'Actual'}")
    print("-" * 78)
    for rank, item in enumerate(ranked, start=1):
        marker = " <-- WORST" if rank == 1 else ""
        grid_pos = f"({item['row_bottom']},{item['col_left']})"
        print(
            f"{rank:<5} #{item['panel_num']:<6} {grid_pos:<10} "
            f"{item['predicted_class']:<17} {item['confidence_pct']:<8.1f} "
            f"{item['severity_pct']:<11.2f} {item['actual_class']}{marker}"
        )

    worst = ranked[0]
    anomaly_count = sum(1 for r in results if r["predicted_class"] != "No-Anomaly")

    print("\n" + "=" * 78)
    print(f"WORST PANEL NUMBER : #{worst['panel_num']} (Row {worst['row_bottom']} from bottom, Col {worst['col_left']} from left)")
    print(f"FAULT SEVERITY     : {worst['severity_pct']:.2f}%")
    print(f"PREDICTED DEFECT   : {worst['predicted_class']} (Confidence: {worst['confidence_pct']:.1f}% | Actual: {worst['actual_class']})")
    print(f"ARRAY SUMMARY      : {anomaly_count}/100 anomalies detected | {100 - anomaly_count}/100 healthy")
    print("=" * 78 + "\n")

    # Build the 10x10 visual grid (Panel #1 bottom-left -> Panel #100 top-right)
    fig, axes = plt.subplots(10, 10, figsize=(17, 18), facecolor="#121212")
    fig.suptitle(
        f"Project SunDog — 10x10 Thermal Array Inspection  |  "
        f"Worst Target: Panel #{worst['panel_num']} ({worst['predicted_class']} — {worst['severity_pct']:.1f}% Severity)",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    for item in results:
        idx = item["panel_num"] - 1
        ax_row = 9 - (idx // 10)
        ax_col = idx % 10
        ax = axes[ax_row, ax_col]

        gray = np.array(Image.open(item["path"]).convert("L"))
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])

        is_worst = item["panel_num"] == worst["panel_num"]
        is_anomaly = item["predicted_class"] != "No-Anomaly"

        if is_worst:
            border_color = "#ff2a2a"
            lw = 3.5
            title_color = "#ff4d4d"
        elif is_anomaly:
            border_color = "#ffaa00"
            lw = 1.8
            title_color = "#ffcc66"
        else:
            border_color = "#2e7d32"
            lw = 1.0
            title_color = "#a5d6a7"

        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(lw)

        short_cls = SHORT_LABELS.get(item["predicted_class"], item["predicted_class"])
        top_tag = f"#{item['panel_num']} ({item['severity_pct']:.0f}%)"
        bottom_tag = f"WORST: {short_cls}" if is_worst else short_cls

        ax.set_title(top_tag, color=title_color, fontsize=7.5, fontweight="bold", pad=2)
        ax.set_xlabel(bottom_tag, color="white" if is_anomaly else "#bbbbbb", fontsize=6.8, labelpad=2)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.03, wspace=0.18, hspace=0.48)
    output_img = Path("grid_inspection.png")
    plt.savefig(output_img, dpi=180, facecolor=fig.get_facecolor())
    print(f"Saved visual 10x10 grid to {output_img.resolve()}")

    open_image_window(output_img)


if __name__ == "__main__":
    main()