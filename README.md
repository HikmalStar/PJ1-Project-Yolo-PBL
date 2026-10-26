# Deteksi Api dengan YOLO

Dokumentasi praktik training dan evaluasi object detection YOLO untuk
mendeteksi satu kelas, yaitu `fire`.

## 1. Dataset

Dataset berasal dari project Roboflow `fire-bxkxw`, berformat YOLO, dan
memiliki satu kelas:

```text
0: fire
```

Pembagian data yang digunakan:

| Bagian | Jumlah gambar |
|---|---:|
| Train | 348 |
| Validation | 87 |
| Test | 63 |
| Total | 498 |

Jumlah anotasi bounding box pada seluruh dataset adalah **703**. Semua
gambar memiliki file label dan pemeriksaan format menghasilkan **0 masalah**.

Konfigurasi dataset berada pada [`data.yaml`](data.yaml):

```yaml
path: .
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['fire']
```

## 2. Metode eksperimen

Semua eksperimen menggunakan dataset dan pembagian data yang sama,
`epochs=30`, `batch=4`, GPU RTX 4050, serta `workers=0` agar kompatibel
dengan Windows.

| Eksperimen | Model awal | Ukuran input | Tujuan |
|---|---|---:|---|
| E1 pretrained | `yolov8n.pt` | 416 | Baseline dengan transfer learning |
| E2 scratch | `yolov8n.yaml` | 416 | Membandingkan training dari bobot acak |
| E3 tuning | `yolov8n.pt` | 640 | Menguji satu perubahan, yaitu ukuran input |

E1 dan E3 memakai bobot pretrained yang sama. Perbedaan E1 dan E3 hanya
ukuran input, sehingga pengaruh tuning dapat dibandingkan secara lebih adil.

## 3. Hasil validasi

Model dipilih berdasarkan **mAP50-95 pada validation**, bukan berdasarkan
data test.

| Eksperimen | mAP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| E1 pretrained | 0.9057 | **0.5461** | 0.8819 | 0.7951 |
| E2 scratch | 0.3838 | 0.1689 | 0.4236 | 0.4672 |
| E3 tuning | **0.9242** | 0.5281 | 0.8601 | **0.8569** |

### Model terpilih

Model yang dipilih adalah **E1 pretrained**, karena memiliki nilai mAP50-95
validation tertinggi, yaitu **0.5461**. E3 memiliki mAP50 dan recall lebih
tinggi, tetapi mAP50-95-nya sedikit lebih rendah daripada E1.

Perbedaan E1 dan E2 menunjukkan manfaat transfer learning: E1 memperoleh
hasil yang jauh lebih baik daripada model scratch pada dataset dan jumlah
epoch yang sama.

## 4. Hasil pengujian test

Model E1 kemudian diuji satu kali pada data test yang tidak digunakan untuk
memilih model:

| Metrik | Nilai |
|---|---:|
| Jumlah gambar | 63 |
| Jumlah objek | 94 |
| mAP50 | 0.5124 |
| mAP50-95 | 0.2491 |
| Precision | 0.4909 |
| Recall | 0.6053 |

Hasil test lebih rendah daripada hasil validation. Hal ini menunjukkan bahwa
model masih memiliki keterbatasan generalisasi terhadap gambar test, yang
dapat dipengaruhi oleh variasi kondisi gambar, jumlah data, dan perbedaan
distribusi antara validation dan test. Nilai ini dicatat sebagai hasil
evaluasi akhir dan tidak digunakan untuk memilih model.

## 5. Berkas hasil

Berikut artefak penting yang dihasilkan:

```text
data.yaml
train/
valid/
test/

runs/detect/hasil_praktik/E1_pretrained/
├── results.png
├── results.csv
├── confusion_matrix.png
├── confusion_matrix_normalized.png
└── weights/best.pt

runs/detect/hasil_praktik/E2_scratch/
├── results.png
├── results.csv
└── weights/best.pt

runs/detect/hasil_praktik/E3_tuning/
├── results.png
├── results.csv
└── weights/best.pt

runs/detect/val-4/
```

Script yang digunakan:

```text
01_persiapkan_dataset.py
02_cek_label.py
03_cek_data_yaml.py
04_reset_pembagian.py
04_train_e1.py
05_train_e2.py
06_train_e3.py
07_bandingkan_validasi.py
08_uji_test.py
```

Model terbaik untuk deployment atau prediksi adalah:

```text
runs/detect/hasil_praktik/E1_pretrained/weights/best.pt
```

## 6. Perintah prediksi

Jalankan dari folder project menggunakan virtual environment:

```powershell
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO(r'runs\detect\hasil_praktik\E1_pretrained\weights\best.pt').predict(source=r'test\images', save=True, device=0)"
```

Hasil prediksi akan disimpan oleh Ultralytics pada folder `runs/detect/predict`.

## 7. Catatan reproduksi

GPU yang digunakan adalah NVIDIA GeForce RTX 4050 Laptop GPU dengan CUDA
aktif melalui virtual environment `.venv`. Untuk Windows, `workers=0`
digunakan untuk menghindari masalah multiprocessing saat DataLoader
membuat proses pekerja.

Script `01_persiapkan_dataset.py` tidak boleh dijalankan ulang setelah
pembagian data selesai karena script tersebut memindahkan 20% data train ke
validation. Pembagian final yang digunakan dalam eksperimen adalah 348/87/63.

