# 🥚 EggQuality AI: Egg Freshness Classification Using CNN and MobileNetV2 on a Streamlit Web App

Proyek **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin** yang mengklasifikasikan kualitas dan kesegaran telur berbasis citra digital menggunakan dua arsitektur *deep learning* berbeda — **CNN Custom** dan **MobileNetV2 (Transfer Learning)** — serta disajikan melalui aplikasi web interaktif berbasis **Streamlit**.

---

## 📋 Daftar Isi
1. [Latar Belakang & Tujuan](#latar-belakang--tujuan)
2. [Dataset](#dataset)
3. [Struktur Proyek](#struktur-proyek)
4. [Instalasi & Konfigurasi](#instalasi--konfigurasi)
5. [Menjalankan Pipeline Data, Training, dan Aplikasi](#menjalankan-pipeline-data-training-dan-aplikasi)
6. [Deskripsi & Arsitektur Model](#deskripsi--arsitektur-model)
7. [Hasil & Analisis Perbandingan Model](#hasil--analisis-perbandingan-model)
8. [Mengapa MobileNetV2 Lebih Unggul?](#mengapa-mobilenetv2-lebih-unggul)
9. [Panduan Deployment ke Streamlit Community Cloud](#panduan-deployment-ke-streamlit-community-cloud)
10. [Tautan Demo Langsung](#tautan-demo-langsung)

---

## 1. Latar Belakang & Tujuan

Penilaian kualitas dan kesegaran telur secara manual di industri peternakan maupun pasar tradisional sering kali memakan waktu, subjektif, dan rentan terhadap kesalahan manusia. Dengan memanfaatkan *Computer Vision* dan *Deep Learning*, klasifikasi kualitas telur dapat dilakukan secara otomatis, cepat, dan konsisten hanya dari citra telur.

Tujuan proyek ini adalah:
- Mengimplementasikan pipeline klasifikasi citra telur lengkap mulai dari pengunduhan data, pembagian data (*train/val/test split*), augmentasi, pelatihan, hingga evaluasi.
- Membandingkan performa dua model *deep learning* (**CNN Custom** dan **MobileNetV2**) berdasarkan metrik *Accuracy*, *Precision*, *Recall*, dan *F1-Score*.
- Membangun antarmuka web **Streamlit** yang responsif, informatif, dan mudah digunakan oleh pengguna akhir.

---

## 2. Dataset

- **Nama Dataset:** [MMU Egg Grading Dataset](https://www.kaggle.com/datasets/xinyaowong/mmu-egg-grading-dataset)
- **Slug Kaggle:** `xinyaowong/mmu-egg-grading-dataset`
- **Jenis Data:** Citra RGB (diubah ukurannya menjadi `224×224` piksel)
- **Jumlah Total Data:** **5.580 gambar** (memenuhi syarat minimal UAP ≥ 5.000 gambar)
- **Kelas Target (6 Kelas):** `A`, `AA`, `B`, `C`, `D`, `E` (memenuhi syarat minimal UAP ≥ 3 kelas)
- **Pembagian Data:** **80% Train / 10% Val / 10% Test**

---

## 3. Struktur Proyek

```text
eggquality-ai/
├── data/
│   ├── raw/                     # Dataset mentah dari Kaggle (diabaikan git)
│   └── egg_dataset/             # Dataset siap latih (diabaikan git)
│       ├── train/<kelas>/       # Data latih (80%)
│       ├── val/<kelas>/         # Data validasi (10%)
│       └── test/<kelas>/        # Data uji (10%)
├── results/                     # Grafik evaluasi & tabel metrics.csv
│   ├── history_cnn.png
│   ├── history_mobilenet.png
│   └── metrics.csv
├── src/
│   ├── model/
│   │   ├── cnn_custom.keras     # Model 1 hasil training
│   │   ├── mobilenetv2.keras    # Model 2 hasil training
│   │   └── class_names.json     # Urutan label kelas model (A, AA, B, C, D, E)
│   └── app.py                   # Aplikasi web Streamlit
├── training/
│   ├── download_dataset.py      # Unduh dataset otomatis via Kaggle API
│   ├── prepare_data.py          # Split data, augmentasi & penyeimbangan kelas
│   └── train.py                 # Training, evaluasi, & simpan model/grafik
├── pyproject.toml               # Konfigurasi proyek & dependensi PDM
├── requirements.txt             # Ekspor dependensi untuk deployment Streamlit
├── README.md
└── .gitignore
```

---

## 4. Instalasi & Konfigurasi

### Prasyarat
- Python `>= 3.10`
- [PDM (Python Dependency Manager)](https://pdm-project.org/)
- Akun Kaggle untuk mengunduh dataset (opsional jika dataset sudah ada di `data/raw/`)

### Langkah Instalasi

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/sheeper494-beep/eggquality-ai.git
   cd eggquality-ai
   ```

2. **Install dependensi menggunakan PDM:**
   ```bash
   pdm install
   ```

3. **Konfigurasi `kaggle.json` (opsional, untuk unduh dataset otomatis):**
   - Login ke [Kaggle](https://www.kaggle.com/) → **Settings** → **API** → **Create Legacy API Key** (atau **Create New Token**).
   - Simpan `kaggle.json` di:
     - **Linux / macOS:** `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`)
     - **Windows:** `C:\Users\<Username>\.kaggle\kaggle.json`

---

## 5. Menjalankan Pipeline Data, Training, dan Aplikasi

### A. Unduh Dataset dari Kaggle
```bash
pdm run python training/download_dataset.py
```

### B. Persiapan Data
```bash
pdm run python training/prepare_data.py
```

### C. Latih dan Evaluasi Kedua Model
```bash
pdm run python training/train.py
```
Opsi hyperparameter:
```bash
pdm run python training/train.py --epochs 15 --batch-size 32 --img-size 224
```

### D. Jalankan Aplikasi Web Streamlit
```bash
pdm run streamlit run src/app.py
```

---

## 6. Deskripsi & Arsitektur Model

### Model 1: CNN Custom (Baseline dari Nol)
- Input: `(224, 224, 3)` dengan rescale `1/255`
- Blok 1: `Conv2D(32, 3×3, relu, same)` → `MaxPooling2D(2×2)`
- Blok 2: `Conv2D(64, 3×3, relu, same)` → `MaxPooling2D(2×2)`
- Blok 3: `Conv2D(128, 3×3, relu, same)` → `MaxPooling2D(2×2)`
- Classifier Head: `Flatten` → `Dense(128, relu)` → `Dropout(0.4)` → `Dense(6, softmax)`
- Optimizer: `Adam(lr=1e-3)` | Loss: `categorical_crossentropy` | Callback: `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`

### Model 2: MobileNetV2 (Transfer Learning)
- Input: `(224, 224, 3)` dengan rescale `1/255`
- Backbone: `MobileNetV2(include_top=False, weights='imagenet')` dengan status **frozen** (`trainable=False`)
- Classifier Head: `GlobalAveragePooling2D` → `Dropout(0.4)` → `Dense(128, relu)` → `Dense(6, softmax)`
- Optimizer: `Adam(lr=1e-3)` | Loss: `categorical_crossentropy` | Callback: `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`

---

## 7. Hasil & Analisis Perbandingan Model

Evaluasi dilakukan pada **test set** (6 kelas: `A, AA, B, C, D, E`) dan disimpan otomatis ke `results/metrics.csv`:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **CNN Custom** | 84.23% (`0.8423`) | 84.85% (`0.8485`) | 84.23% (`0.8423`) | 84.03% (`0.8403`) |
| **MobileNetV2** | **86.92%** (`0.8692`) | **87.54%** (`0.8754`) | **86.92%** (`0.8692`) | **86.86%** (`0.8686`) |

**MobileNetV2** unggul pada seluruh metrik evaluasi dibandingkan CNN Custom: **+2.69%** Accuracy, **+2.69%** Precision, **+2.69%** Recall, dan **+2.83%** F1-Score.

### Grafik Riwayat Pelatihan

**CNN Custom:**
![History CNN Custom](results/history_cnn.png)

**MobileNetV2 (Transfer Learning):**
![History MobileNetV2](results/history_mobilenet.png)

---

## 8. Mengapa MobileNetV2 Lebih Unggul?

1. **Transfer Learning (Pretrained ImageNet):** MobileNetV2 telah mempelajari fitur visual umum (tepi, tekstur cangkang, warna, bayangan, bentuk) dari jutaan gambar ImageNet sehingga lebih cepat mengenali pola pada 6 kelas kualitas telur (`A, AA, B, C, D, E`).
2. **Arsitektur Lebih Ringan & Efisien:** Penggunaan *Depthwise Separable Convolutions* dan *Inverted Residual Bottlenecks* dengan `GlobalAveragePooling2D` membuat jumlah parameter latih jauh lebih hemat dibandingkan `Flatten -> Dense(128)` pada CNN Custom.
3. **Konvergensi Lebih Stabil:** Risiko *overfitting* cenderung lebih rendah pada jumlah epoch yang sama. *(Apabila pada hasil eksperimen tertentu CNN Custom mencatat skor lebih tinggi, hal tersebut dapat terjadi karena fitur spesifik dataset telur yang sangat sederhana atau perlu penyesuaian fine-tuning & preprocessing pada MobileNetV2.)*

---

## 9. Panduan Deployment ke Streamlit Community Cloud

### Langkah 1 — Pastikan `requirements.txt` & File Hasil Training Siap
```bash
pdm export -o requirements.txt --without-hashes
```
Pastikan file berikut ada di repositori:
- `src/app.py`
- `src/model/cnn_custom.keras`
- `src/model/mobilenetv2.keras`
- `src/model/class_names.json`
- `results/metrics.csv`
- `results/history_cnn.png`
- `results/history_mobilenet.png`
- `requirements.txt`

### Langkah 2 — Menangani File `.keras` Berukuran Besar (> 100 MB)
GitHub menolak file biasa di atas **100 MB**. Gunakan salah satu metode berikut:

- **Opsi A — Git LFS (Direkomendasikan untuk Streamlit Cloud):**
  ```bash
  git lfs install
  git lfs track "*.keras"
  git add .gitattributes src/model/*.keras src/model/class_names.json results/
  git commit -m "Add trained models and evaluation results"
  git push origin main
  ```
- **Opsi B — GitHub Releases (Jika kuota Git LFS terbatas):**
  1. Buka halaman repositori di GitHub → **Releases** → **Create a new release**.
  2. Upload `cnn_custom.keras` dan `mobilenetv2.keras` sebagai asset release.
  3. Tambahkan logika unduh otomatis (`urllib`/`requests`) di `src/app.py` bila file belum ada di `src/model/`.

### Langkah 3 — Deploy di Streamlit Community Cloud
1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub Anda.
2. Klik **New app**.
3. Isi konfigurasi:
   - **Repository:** `sheeper494-beep/eggquality-ai`
   - **Branch:** `main`
   - **Main file path:** `src/app.py`
4. Klik **Deploy!** dan tunggu proses instalasi dependensi dari `requirements.txt` selesai.

---

## 10. Tautan Demo Langsung

- **Streamlit Community Cloud:** `<!-- Tempel URL demo setelah deploy, contoh: https://eggquality-ai.streamlit.app -->`
- **Repositori GitHub:** https://github.com/sheeper494-beep/eggquality-ai

---

## Lisensi

Proyek ini menggunakan lisensi MIT. Lihat file [LICENSE](LICENSE) untuk informasi lebih lanjut.
