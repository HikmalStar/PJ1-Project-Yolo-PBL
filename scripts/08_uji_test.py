from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent

model_path = (
    ROOT
    / "runs"
    / "detect"
    / "hasil_praktik"
    / "E1_pretrained"
    / "weights"
    / "best.pt"
)

model = YOLO(str(model_path))

hasil = model.val(
    data=str(ROOT / "data.yaml"),
    split="test",
    imgsz=416,
    batch=4,
    device=0,
    workers=0,
    plots=True,
)

print("\nHASIL TEST E1_PRETRAINED")
print(f"mAP50     : {hasil.box.map50:.4f}")
print(f"mAP50-95  : {hasil.box.map:.4f}")
print(f"Precision : {hasil.box.mp:.4f}")
print(f"Recall    : {hasil.box.mr:.4f}")
