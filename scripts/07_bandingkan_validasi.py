from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent
DATA = ROOT / "data.yaml"

eksperimen = {
    "E1_pretrained": ROOT / "runs" / "detect" / "hasil_praktik" / "E1_pretrained" / "weights" / "best.pt",
    "E2_scratch": ROOT / "runs" / "detect" / "hasil_praktik" / "E2_scratch" / "weights" / "best.pt",
    "E3_tuning": ROOT / "runs" / "detect" / "hasil_praktik" / "E3_tuning" / "weights" / "best.pt",
}

hasil = {}

for nama, model_path in eksperimen.items():
    print(f"\nValidasi {nama}...")
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(DATA),
        split="val",
        imgsz=640 if nama == "E3_tuning" else 416,
        batch=4,
        device=0,
        workers=0,
        plots=False,
    )

    hasil[nama] = {
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
    }

print("\nHASIL VALIDASI")
print("-" * 70)

for nama, nilai in hasil.items():
    print(
        f"{nama:16s} "
        f"mAP50={nilai['mAP50']:.4f} "
        f"mAP50-95={nilai['mAP50-95']:.4f} "
        f"P={nilai['precision']:.4f} "
        f"R={nilai['recall']:.4f}"
    )

terbaik = max(hasil, key=lambda nama: hasil[nama]["mAP50-95"])
print(f"\nModel terbaik berdasarkan mAP50-95 validation: {terbaik}")
