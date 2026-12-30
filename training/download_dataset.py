"""
Script untuk mengunduh dataset MMU Egg Grading dari Kaggle ke folder data/raw/.

Pastikan Anda sudah mengonfigurasi kredensial Kaggle API (`kaggle.json`) terlebih dahulu:
- Linux/macOS : ~/.kaggle/kaggle.json (chmod 600 ~/.kaggle/kaggle.json)
- Windows     : C:\\Users\\<NamaUser>\\.kaggle\\kaggle.json
- Atau via env: KAGGLE_USERNAME dan KAGGLE_KEY
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Konfigurasi dataset dan lokasi penyimpanan
DATASET_SLUG = "xinyaowong/mmu-egg-grading-dataset"
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"


def check_kaggle_credentials() -> bool:
    """Memeriksa ketersediaan file kaggle.json atau environment variable Kaggle."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_ready = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    return kaggle_json.is_file() or env_ready


def download_mmu_egg_dataset(output_dir: Path = RAW_DATA_DIR) -> None:
    """Mengunduh dan mengekstrak dataset MMU Egg Grading dari Kaggle."""
    if not check_kaggle_credentials():
        print(
            "[ERROR] Kredensial Kaggle API tidak ditemukan!\n"
            "Langkah konfigurasi:\n"
            "1. Login ke https://www.kaggle.com -> Settings -> API -> 'Create New Token'.\n"
            "2. Simpan file `kaggle.json` yang terunduh ke:\n"
            "   - Linux/macOS : ~/.kaggle/kaggle.json (jalankan: chmod 600 ~/.kaggle/kaggle.json)\n"
            "   - Windows     : C:\\Users\\<Username>\\.kaggle\\kaggle.json\n"
            "3. Jalankan ulang script ini: pdm run python training/download_dataset.py\n"
        )
        sys.exit(1)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print(
            "[ERROR] Library 'kaggle' belum terpasang. "
            "Jalankan: pdm install"
        )
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengautentikasi ke Kaggle API...")
    api = KaggleApi()
    api.authenticate()

    print(f"[INFO] Mengunduh dataset '{DATASET_SLUG}' ke '{output_dir}'...")
    api.dataset_download_files(
        dataset=DATASET_SLUG,
        path=str(output_dir),
        unzip=True,
        quiet=False,
    )

    print(f"\n[SUKSES] Dataset berhasil diunduh dan diekstrak ke: {output_dir}")
    print("[INFO] Struktur direktori teratas di data/raw/:")
    for item in sorted(output_dir.iterdir()):
        jenis = "DIR " if item.is_dir() else "FILE"
        print(f"  - [{jenis}] {item.name}")

    print(
        "\n[LANGKAH BERIKUTNYA] Jalankan script persiapan data:\n"
        "  pdm run python training/prepare_data.py"
    )


if __name__ == "__main__":
    download_mmu_egg_dataset()
