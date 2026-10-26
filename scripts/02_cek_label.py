from pathlib import Path

ROOT = Path(__file__).parent
jumlah_gambar = 0
jumlah_label = 0
jumlah_kotak = 0
masalah = []

for bagian in ["train", "valid", "test"]:
    image_dir = ROOT / bagian / "images"
    label_dir = ROOT / bagian / "labels"

    images = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg")) + list(image_dir.glob("*.png"))

    for image in images:
        jumlah_gambar += 1
        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            masalah.append(f"{bagian}: label tidak ada untuk {image.name}")
            continue

        jumlah_label += 1

        for nomor_baris, baris in enumerate(label.read_text().splitlines(), 1):
            if not baris.strip():
                continue

            nilai = baris.split()

            if len(nilai) != 5:
                masalah.append(
                    f"{label}: baris {nomor_baris} harus memiliki 5 nilai"
                )
                continue

            try:
                kelas = int(nilai[0])
                angka = [float(x) for x in nilai[1:]]
            except ValueError:
                masalah.append(f"{label}: berisi nilai bukan angka")
                continue

            if kelas != 0:
                masalah.append(f"{label}: class_id harus 0, ditemukan {kelas}")

            if not all(0 <= x <= 1 for x in angka):
                masalah.append(f"{label}: koordinat tidak berada di antara 0 dan 1")

            jumlah_kotak += 1

print(f"Jumlah gambar : {jumlah_gambar}")
print(f"Jumlah label  : {jumlah_label}")
print(f"Jumlah kotak  : {jumlah_kotak}")
print(f"Jumlah masalah: {len(masalah)}")

if masalah:
    print("\nContoh masalah:")
    for masalah_satu in masalah[:20]:
        print("-", masalah_satu)
else:
    print("\nSemua label valid.")
