from pathlib import Path
import random
import shutil

ROOT = Path(__file__).parent

train_images = ROOT / "train" / "images"
train_labels = ROOT / "train" / "labels"
valid_images = ROOT / "valid" / "images"
valid_labels = ROOT / "valid" / "labels"

valid_images.mkdir(parents=True, exist_ok=True)
valid_labels.mkdir(parents=True, exist_ok=True)

pairs = []

for image in train_images.iterdir():
    if image.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        label = train_labels / f"{image.stem}.txt"
        if label.exists():
            pairs.append((image, label))

random.seed(42)
random.shuffle(pairs)

jumlah_valid = round(len(pairs) * 0.20)
valid_pairs = pairs[:jumlah_valid]

for image, label in valid_pairs:
    shutil.move(str(image), str(valid_images / image.name))
    shutil.move(str(label), str(valid_labels / label.name))

print(f"Data train awal : {len(pairs)}")
print(f"Data valid      : {jumlah_valid}")
print(f"Data train akhir: {len(pairs) - jumlah_valid}")
