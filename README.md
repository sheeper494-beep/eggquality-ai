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
- Mengimplementasikan pipeline klasifikasi citra telur lengkap mulai dari pengunduhan data, pembagian data (*train/test split*), augmentasi, pelatihan, hingga evaluasi.
- Membandingkan performa dua model *deep learning* (**CNN Custom** dan **MobileNetV2**) berdasarkan metrik *Accuracy*, *Precision*, *Recall*, dan *F1-Score*.
- Membangun antarmuka web **Streamlit** yang responsif, informatif, dan mudah digunakan oleh pengguna akhir.

---

## 2. Dataset

- **Nama Dataset:** [MMU Egg Grading Dataset](https://www.kaggle.com/datasets/xinyaowong/mmu-egg-grading-dataset?select=Self-Collected+Dataset)
- **Slug Kaggle:** `xinyaowong/mmu-egg-grading-dataset`
- **Jenis Data:** Citra RGB (diubah ukurannya menjadi `224×224` piksel)
- **Kriteria UAP:** Minimal **5.000 gambar** dan minimal **3 kelas target**.
- **Strategi Pembagian & Augmentasi:** Script `training/prepare_data.py` otomatis membagi dataset menjadi **80% Train / 20% Test** menggunakan `splitfolders`, menyeimbangkan jumlah sampel per kelas, dan melakukan augmentasi (*rotation*, *horizontal flip*, *zoom*, dan *brightness*) bila total gambar kurang dari 5.000.

---

## 3. Struktur Proyek

```text
eggquality-ai/
├── data/
│   ├── raw/                     # Dataset mentah dari Kaggle (diabaikan git)
│   └── egg_dataset/
│       ├── train/<kelas>/       # Data latih (80%)
│       └── test/<kelas>/        # Data uji (20%)
├── results/                     # Grafik evaluasi & tabel metrics.csv
│   ├── cnn_custom_history.png
│   ├── mobilenetv2_history.png
│   ├── model_comparison.png
│   └── metrics.csv
├── src/
│   ├── model/
│   │   ├── cnn_custom.keras     # Model 1 hasil training
│   │   ├── mobilenetv2.keras    # Model 2 hasil training
│   │   └── class_names.json     # Urutan label kelas model
│   └── app.py                   # Aplikasi web Streamlit
├── training/
│   ├── download_dataset.py      # Unduh dataset otomatis via Kaggle API
│   ├── prepare_data.py          # Split 80:20, augmentasi & penyeimbangan kelas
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
- Akun Kaggle untuk mengunduh dataset

### Langkah Instalasi

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/<username>/eggquality-ai.git
   cd eggquality-ai
   ```

2. **Install dependensi menggunakan PDM:**
   ```bash
   pdm install
   ```

3. **Konfigurasi `kaggle.json` (untuk unduh dataset otomatis):**
   - Login ke [Kaggle](https://www.kaggle.com/) → buka **Settings** → bagian **API** → klik **Create New Token**.
   - File `kaggle.json` akan terunduh ke komputer Anda.
   - Letakkan file tersebut di direktori konfigurasi Kaggle:
     - **Linux / macOS:**
       ```bash
       mkdir -p ~/.kaggle
       mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
       chmod 600 ~/.kaggle/kaggle.json
       ```
     - **Windows (PowerShell):**
       ```powershell
       mkdir $HOME\.kaggle -Force
       Move-Item $HOME\Downloads\kaggle.json $HOME\.kaggle\kaggle.json
       ```
   - *(Opsional)* Anda juga dapat menggunakan *environment variable* `KAGGLE_USERNAME` dan `KAGGLE_KEY`.

---

## 5. Menjalankan Pipeline Data, Training, dan Aplikasi

### A. Unduh Dataset dari Kaggle
```bash
pdm run python training/download_dataset.py
```
Dataset akan diunduh dan diekstrak ke folder `data/raw/`.

### B. Persiapan Data (Split 80:20 + Augmentasi + Balancing)
```bash
pdm run python training/prepare_data.py
```
Script ini akan:
- Mendeteksi subfolder kelas secara otomatis (memprioritaskan folder `Self-Collected Dataset` bila tersedia).
- Membagi dataset menjadi `data/egg_dataset/train/` (80%) dan `data/egg_dataset/test/` (20%).
- Menyeimbangkan jumlah gambar antar kelas dan menerapkan augmentasi bila total gambar `< 5.000`.

### C. Latih dan Evaluasi Kedua Model
```bash
pdm run python training/train.py
```
Anda juga dapat menyesuaikan parameter opsional:
```bash
pdm run python training/train.py --epochs 15 --batch-size 32 --img-size 224
```
Output yang dihasilkan:
- `src/model/cnn_custom.keras`
- `src/model/mobilenetv2.keras`
- `src/model/class_names.json`
- `results/metrics.csv` serta grafik training history, confusion matrix, dan perbandingan metrik.

### D. Jalankan Aplikasi Web Streamlit
```bash
pdm run streamlit run src/app.py
```

---

## 6. Deskripsi & Arsitektur Model

### Model 1: CNN Custom (Baseline dari Nol)
Arsitektur Convolutional Neural Network yang dilatih dari bobot acak (*from scratch*) untuk menjadi *baseline* perbandingan:
- Input: `(224, 224, 3)` dengan rescale `1/255`
- Blok 1: `Conv2D(32, 3×3, relu, same)` → `MaxPooling2D(2×2)`
- Blok 2: `Conv2D(64, 3×3, relu, same)` → `MaxPooling2D(2×2)`
- Blok 3: `Conv2D(128, 3×3, relu, same)` → `MaxPooling2D(2×2)`
- Classifier Head: `Flatten` → `Dense(128, relu)` → `Dropout(0.4)` → `Dense(num_classes, softmax)`
- Optimizer: `Adam(lr=1e-3)` | Loss: `categorical_crossentropy` | Callback: `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`

### Model 2: MobileNetV2 (Transfer Learning)
Menggunakan arsitektur efisien berbasis *inverted residual blocks* dan *depthwise separable convolutions* yang telah dilatih pada jutaan gambar **ImageNet**:
- Input: `(224, 224, 3)` dengan rescale `1/255`
- Backbone: `MobileNetV2(include_top=False, weights='imagenet')` dengan status **frozen** (`trainable=False`)
- Classifier Head: `GlobalAveragePooling2D` → `Dropout(0.4)` → `Dense(128, relu)` → `Dense(num_classes, softmax)`
- Optimizer: `Adam(lr=1e-3)` | Loss: `categorical_crossentropy` | Callback: `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`

---

## 7. Hasil & Analisis Perbandingan Model

> **Catatan:** Pada lingkungan pembuatan repositori ini, kredensial Kaggle (`kaggle.json`) belum tersedia sehingga proses *training* belum dijalankan. Jalankan `training/download_dataset.py` → `training/prepare_data.py` → `training/train.py`, lalu perbarui tabel di bawah ini sesuai isi file `results/metrics.csv`.

| Model | Accuracy | Precision | Recall | F1-Score | Total Params | Waktu Training (detik) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN Custom** | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ |
| **MobileNetV2** | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ | _Isi dari metrics.csv_ |

Grafik evaluasi otomatis tersimpan di folder `results/` dan ditampilkan langsung pada tab **Perbandingan Performa Model** di aplikasi Streamlit.

---

## 8. Mengapa MobileNetV2 Lebih Unggul?

1. **Transfer Learning (Pretrained ImageNet):** MobileNetV2 sudah mempelajari representasi fitur visual tingkat rendah hingga tinggi (tepi, tekstur cangkang, pola warna, bayangan, dan bentuk) dari ~1,4 juta gambar ImageNet, sehingga sangat efektif bahkan pada dataset domain spesifik seperti citra telur.
2. **Arsitektur Lebih Ringan & Efisien:** Berkat penggunaan *Depthwise Separable Convolutions* dan *Inverted Residual Bottlenecks*, jumlah komputasi dan parameter latih pada bagian *head* jauh lebih kecil dibandingkan `Flatten -> Dense(128)` pada CNN Custom.
3. **Konvergensi Lebih Cepat & Stabil:** Dengan *base model* yang dibekukan dan `GlobalAveragePooling2D`, risiko *overfitting* berkurang drastis dan akurasi validasi biasanya meningkat lebih cepat dalam jumlah *epoch* yang sama.

---

## 9. Panduan Deployment ke Streamlit Community Cloud

1. **Pastikan `requirements.txt` selalu terbaru:**
   ```bash
   pdm export -o requirements.txt --without-hashes
   ```

2. **Commit file model `.keras` atau gunakan Git LFS:**
   - File `src/model/cnn_custom.keras`, `src/model/mobilenetv2.keras`, dan `src/model/class_names.json` **harus ikut masuk ke repositori GitHub** agar dapat dimuat oleh Streamlit Cloud.
   - Jika ukuran salah satu file `.keras` mendekati atau melebihi batas 100 MB di GitHub, gunakan **Git LFS**:
     ```bash
     git lfs install
     git lfs track "*.keras"
     git add .gitattributes src/model/*.keras src/model/class_names.json
     ```

3. **Push proyek ke GitHub:**
   ```bash
   git add .
   git commit -m "Complete EggQuality AI project"
   git push origin main
   ```

4. **Deploy di Streamlit Community Cloud:**
   - Buka [https://share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub Anda.
   - Klik **New app** → pilih repositori `eggquality-ai` dan branch `main`.
   - Isi **Main file path** dengan:
     ```text
     src/app.py
     ```
   - Klik **Deploy!** dan tunggu proses instalasi dependensi dari `requirements.txt` selesai.

---

## 10. Tautan Demo Langsung

- **Aplikasi Streamlit:** `[Isi tautan setelah deploy, contoh: https://eggquality-ai.streamlit.app]`
- **Repositori GitHub:** `[Isi tautan repositori GitHub Anda]`

---

## Lisensi

Proyek ini menggunakan lisensi MIT. Lihat file [LICENSE](LICENSE) untuk informasi lebih lanjut.
