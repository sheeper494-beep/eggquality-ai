"""
Script persiapan dataset untuk proyek EggQuality AI.

Fungsi utama:
1. Membaca dataset mentah dari folder `data/raw/` (otomatis mendeteksi subfolder kelas).
2. Menggabungkan ke direktori staging sementara dengan kelas bersih.
3. Membagi dataset menjadi train (80%) dan test (20%) menggunakan `splitfolders`.
4. Melakukan penyeimbangan kelas dan augmentasi data (rotasi, flip horizontal,
   zoom, dan penyesuaian brightness) apabila total gambar < 5.000 agar memenuhi
   standar minimal UAP (>= 5.000 gambar dan >= 3 kelas target).
5. Mencetak ringkasan jumlah gambar per kelas sebelum dan sesudah proses.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import splitfolders
from PIL import Image, ImageEnhance

# Ekstensi gambar yang didukung
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
STAGING_DIR = BASE_DIR / "data" / "_staging"
OUTPUT_DATASET_DIR = BASE_DIR / "data" / "egg_dataset"

# Batas minimal jumlah gambar sesuai panduan UAP
MIN_TOTAL_IMAGES = 5000
MIN_CLASSES = 3
TRAIN_RATIO = 0.8
TEST_RATIO = 0.2
RANDOM_SEED = 42


def is_image_file(path: Path) -> bool:
    """Mengecek apakah file adalah gambar berdasarkan ekstensi."""
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def find_class_directories(root_dir: Path) -> Dict[str, List[Path]]:
    """
    Mencari folder-folder kelas secara rekursif di dalam `root_dir`.
    Mendukung struktur bersarang seperti `data/raw/Self-Collected Dataset/<kelas>/`.
    """
    class_images: Dict[str, List[Path]] = {}

    if not root_dir.exists():
        return class_images

    # Prioritaskan folder yang berisi "self-collected" jika ada
    search_root = root_dir
    for candidate in root_dir.rglob("*"):
        if candidate.is_dir() and "self-collected" in candidate.name.lower():
            # Cek apakah ada subfolder berisi gambar di dalamnya
            sub_has_images = any(
                is_image_file(f)
                for sub in candidate.rglob("*")
                if sub.is_file()
                for f in [sub]
            )
            if sub_has_images:
                search_root = candidate
                print(f"[INFO] Menggunakan subfolder prioritas: {search_root}")
                break

    for directory in sorted(search_root.rglob("*")):
        if not directory.is_dir():
            continue
        images = [p for p in directory.iterdir() if is_image_file(p)]
        if images:
            # Gunakan nama folder sebagai label kelas yang dirapikan
            class_name = directory.name.strip().replace(" ", "_")
            class_images.setdefault(class_name, []).extend(images)

    return class_images


def augment_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Menerapkan augmentasi acak pada gambar PIL:
    - Rotasi (-20° s.d. +20°)
    - Flip horizontal (probabilitas 50%)
    - Zoom acak (crop tengah 80% - 100% lalu resize kembali)
    - Penyesuaian brightness (0.8 - 1.2)
    """
    aug = img.convert("RGB")

    # 1. Flip horizontal
    if rng.random() < 0.5:
        aug = aug.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # 2. Rotasi kecil agar telur tetap realistis
    angle = rng.uniform(-20.0, 20.0)
    aug = aug.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(245, 245, 245))

    # 3. Zoom acak (center crop lalu resize)
    if rng.random() < 0.7:
        w, h = aug.size
        zoom_factor = rng.uniform(0.80, 0.98)
        new_w, new_h = max(1, int(w * zoom_factor)), max(1, int(h * zoom_factor))
        left = rng.randint(0, w - new_w)
        top = rng.randint(0, h - new_h)
        aug = aug.crop((left, top, left + new_w, top + new_h))
        aug = aug.resize((w, h), resample=Image.Resampling.BILINEAR)

    # 4. Penyesuaian kecerahan (brightness)
    brightness_factor = rng.uniform(0.80, 1.20)
    aug = ImageEnhance.Brightness(aug).enhance(brightness_factor)

    return aug


def count_images_per_class(split_dir: Path) -> Dict[str, int]:
    """Menghitung jumlah gambar di setiap subfolder kelas."""
    counts: Dict[str, int] = {}
    if not split_dir.exists():
        return counts
    for cls_dir in sorted(split_dir.iterdir()):
        if cls_dir.is_dir():
            counts[cls_dir.name] = sum(1 for p in cls_dir.iterdir() if is_image_file(p))
    return counts


def print_summary(title: str, counts_map: Dict[str, int]) -> None:
    """Mencetak ringkasan jumlah gambar per kelas secara rapi."""
    print(f"\n=== {title} ===")
    total = 0
    for cls_name, count in counts_map.items():
        print(f"  - {cls_name:<25}: {count:>5} gambar")
        total += count
    print(f"  {'TOTAL':<25}: {total:>5} gambar")


def augment_split_to_target(
    split_dir: Path,
    target_per_class: int,
    rng: random.Random,
    prefix: str = "aug",
) -> None:
    """Menambah gambar pada setiap kelas di `split_dir` hingga mencapai `target_per_class`."""
    for cls_dir in sorted(split_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        originals = [p for p in cls_dir.iterdir() if is_image_file(p)]
        if not originals:
            continue
        current = len(originals)
        needed = target_per_class - current
        if needed <= 0:
            continue

        print(
            f"[AUGMENT] {split_dir.name}/{cls_dir.name}: "
            f"{current} -> {target_per_class} (+{needed} gambar augmentasi)"
        )
        for idx in range(needed):
            src_path = rng.choice(originals)
            try:
                with Image.open(src_path) as im:
                    aug_im = augment_image(im, rng)
                    out_name = f"{prefix}_{cls_dir.name}_{idx:05d}.jpg"
                    aug_im.save(cls_dir / out_name, format="JPEG", quality=92)
            except Exception as exc:
                print(f"  [WARN] Gagal memproses {src_path.name}: {exc}")


def prepare_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = OUTPUT_DATASET_DIR,
    min_total: int = MIN_TOTAL_IMAGES,
    train_ratio: float = TRAIN_RATIO,
    seed: int = RANDOM_SEED,
) -> None:
    """Pipeline lengkap persiapan data: scan -> split 80:20 -> balance & augment."""
    rng = random.Random(seed)
    np.random.seed(seed)

    class_images = find_class_directories(raw_dir)
    if not class_images:
        print(
            f"[ERROR] Tidak ditemukan gambar pada folder '{raw_dir}'.\n"
            "Silakan unduh dataset terlebih dahulu dengan salah satu cara berikut:\n"
            "  1. Otomatis (Kaggle API): pdm run python training/download_dataset.py\n"
            "  2. Manual: unduh dari https://www.kaggle.com/datasets/xinyaowong/mmu-egg-grading-dataset\n"
            "     lalu ekstrak ke folder data/raw/"
        )
        sys.exit(1)

    if len(class_images) < MIN_CLASSES:
        print(
            f"[WARN] Ditemukan hanya {len(class_images)} kelas ({list(class_images.keys())}). "
            f"Panduan UAP mensyaratkan minimal {MIN_CLASSES} kelas target."
        )

    raw_counts = {cls: len(imgs) for cls, imgs in sorted(class_images.items())}
    print_summary("Distribusi Dataset Mentah (data/raw)", raw_counts)

    # Bersihkan folder staging dan output lama agar hasil konsisten
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    # Salin ke staging dengan nama file unik per kelas
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for cls_name, images in sorted(class_images.items()):
        target_cls_dir = STAGING_DIR / cls_name
        target_cls_dir.mkdir(parents=True, exist_ok=True)
        for idx, img_path in enumerate(images):
            dest_name = f"{cls_name}_{idx:05d}{img_path.suffix.lower()}"
            shutil.copy2(img_path, target_cls_dir / dest_name)

    # Bagi dataset menjadi train (80%) dan test (20%) menggunakan splitfolders
    print(f"\n[INFO] Membagi dataset menjadi Train ({int(train_ratio*100)}%) dan Test ({int((1-train_ratio)*100)}%)...")
    splitfolders.ratio(
        input=str(STAGING_DIR),
        output=str(output_dir),
        seed=seed,
        ratio=(train_ratio, 1.0 - train_ratio),
        group_prefix=None,
        move=False,
    )

    # Ganti nama folder 'val' bawaan splitfolders menjadi 'test' agar sesuai struktur proyek
    val_dir = output_dir / "val"
    test_dir = output_dir / "test"
    if val_dir.exists():
        val_dir.rename(test_dir)

    # Hapus folder staging sementara
    shutil.rmtree(STAGING_DIR, ignore_errors=True)

    train_dir = output_dir / "train"
    train_counts = count_images_per_class(train_dir)
    test_counts = count_images_per_class(test_dir)
    num_classes = len(train_counts)
    current_total = sum(train_counts.values()) + sum(test_counts.values())

    # Hitung target jumlah gambar per kelas agar seimbang dan total >= min_total (5.000)
    if num_classes > 0:
        max_train = max(train_counts.values()) if train_counts else 0
        max_test = max(test_counts.values()) if test_counts else 0

        if current_total < min_total:
            target_total_per_class = math.ceil(min_total / num_classes)
            target_train = math.ceil(target_total_per_class * train_ratio)
            target_test = target_total_per_class - target_train
        else:
            # Tetap seimbangkan kelas ke kelas terbanyak
            target_train = max_train
            target_test = max_test

        # Pastikan target minimal >= jumlah kelas terbanyak saat ini
        target_train = max(target_train, max_train)
        target_test = max(target_test, max_test)

        # Lakukan augmentasi & penyeimbangan pada train dan test
        # (Catatan: hanya lakukan augmentasi test bila total gambar mentah < min_total)
        augment_split_to_target(train_dir, target_train, rng, prefix="aug_train")
        if current_total < min_total:
            augment_split_to_target(test_dir, target_test, rng, prefix="aug_test")

    # Cetak ringkasan akhir
    final_train = count_images_per_class(train_dir)
    final_test = count_images_per_class(test_dir)
    print_summary("Ringkasan Akhir - TRAIN SET", final_train)
    print_summary("Ringkasan Akhir - TEST SET", final_test)
    grand_total = sum(final_train.values()) + sum(final_test.values())
    print(f"\n[SELESAI] Total keseluruhan gambar siap latih & uji: {grand_total} gambar")
    print(f"[INFO] Lokasi dataset: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persiapan dataset EggQuality AI")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Folder dataset mentah")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DATASET_DIR, help="Folder output train/test")
    parser.add_argument("--min-total", type=int, default=MIN_TOTAL_IMAGES, help="Minimal total gambar")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO, help="Rasio data train")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        min_total=args.min_total,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )
