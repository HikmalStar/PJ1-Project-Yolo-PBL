from pathlib import Path
import random
import shutil

ROOT = Path(__file__).parent

train_images = ROOT / "train" / "images"
train_labels = ROOT / "train" / "labels"
valid_images = ROOT / "valid" / "images"
valid_labels = ROOT / "valid" / "labels"

# Kembalikan semua data valid ke train
for image in valid_images.iterdir():
    if image.is_file():
        label = valid_labels / f"{image.stem}.txt"
        shutil.move(str(image), str(train_images / image.name))
        if label.exists():
            shutil.move(str(label), str(train_labels / label.name))

# Pastikan valid kosong
for file in valid_images.iterdir():
    if file.is_file():
        file.unlink()

for file in valid_labels.iterdir():
    if file.is_file():
        file.unlink()

# Ambil ulang 20% dari total train untuk valid
pairs = []
for image in train_images.iterdir():
    if image.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        label = train_labels / f"{image.stem}.txt"
        if label.exists():
            pairs.append((image, label))

random.seed(42)
random.shuffle(pairs)

jumlah_valid = round(len(pairs) * 0.20)

for image, label in pairs[:jumlah_valid]:
    shutil.move(str(image), str(valid_images / image.name))
    shutil.move(str(label), str(valid_labels / label.name))

print(f"Train : {len(pairs) - jumlah_valid} gambar")
print(f"Valid : {jumlah_valid} gambar")
print("Test  : tetap tidak diubah")
