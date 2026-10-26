from pathlib import Path
import yaml

ROOT = Path(__file__).parent
DATA_YAML = ROOT / "data.yaml"

data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))

print("Isi data.yaml:")
print(data)

for nama in ["train", "val", "test"]:
    folder = ROOT / data[nama]
    jumlah = len(
        list((folder).glob("*.jpg"))
        + list((folder).glob("*.jpeg"))
        + list((folder).glob("*.png"))
    )
    print(f"{nama:5s}: {folder} -> {jumlah} gambar")

print(f"names: {data['names']}")
print(f"nc   : {data['nc']}")
