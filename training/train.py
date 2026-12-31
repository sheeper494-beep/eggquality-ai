"""
Script pelatihan dan evaluasi model untuk proyek EggQuality AI.

Model yang dibandingkan:
1. CNN Custom:
   - 3 blok Conv2D + MaxPooling2D (32 -> 64 -> 128 filter)
   - Flatten -> Dense(128, relu) -> Dropout(0.4) -> Dense(num_classes, softmax)
2. MobileNetV2 (Transfer Learning):
   - Pretrained ImageNet (include_top=False, base model frozen)
   - GlobalAveragePooling2D -> Dropout(0.4) -> Dense(128, relu) -> Dense(num_classes, softmax)

Output yang dihasilkan:
- src/model/cnn_custom.keras
- src/model/mobilenetv2.keras
- src/model/class_names.json
- results/history_cnn.png
- results/history_mobilenet.png
- results/model_comparison.png
- results/metrics.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Gunakan backend non-interaktif agar aman di server/headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Konfigurasi path proyek
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "egg_dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"
MODEL_DIR = BASE_DIR / "src" / "model"
RESULTS_DIR = BASE_DIR / "results"

# Hyperparameter default sesuai spesifikasi UAP (6 kelas: A, AA, B, C, D, E)
DEFAULT_IMG_SIZE = (224, 224)
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 15
RANDOM_SEED = 42


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Mengatur random seed agar hasil eksperimen lebih konsisten."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def create_data_generators(
    train_dir: Path,
    val_dir: Path,
    test_dir: Path,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
):
    """Membuat ImageDataGenerator untuk train (augmentasi), validation, dan test."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.85, 1.15],
        fill_mode="nearest",
    )

    eval_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=RANDOM_SEED,
    )

    # Gunakan folder val/ jika tersedia (split 80/10/10), jika tidak fallback ke test/
    effective_val_dir = val_dir if val_dir.exists() else test_dir
    val_generator = eval_datagen.flow_from_directory(
        directory=str(effective_val_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    test_generator = eval_datagen.flow_from_directory(
        directory=str(test_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, val_generator, test_generator


def build_cnn_custom(input_shape: Tuple[int, int, int], num_classes: int) -> models.Model:
    """Membangun arsitektur Model 1: CNN Custom dengan 3 blok Conv2D + MaxPooling2D."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            # Blok Konvolusi 1
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            # Blok Konvolusi 2
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            # Blok Konvolusi 3
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            # Classifier Head
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="CNN_Custom",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenetv2(input_shape: Tuple[int, int, int], num_classes: int) -> models.Model:
    """Membangun arsitektur Model 2: MobileNetV2 Transfer Learning (ImageNet, frozen base)."""
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    # Bekukan bobot feature extractor agar pelatihan lebih cepat dan stabil
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_TL")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history, model_label: str, output_path: Path) -> None:
    """Menyimpan grafik akurasi dan loss selama pelatihan."""
    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(f"Riwayat Pelatihan - {model_label}", fontsize=14, fontweight="bold")

    # Grafik Accuracy
    axes[0].plot(epochs_range, history.history["accuracy"], label="Train Accuracy", marker="o")
    axes[0].plot(epochs_range, history.history["val_accuracy"], label="Val Accuracy", marker="s")
    axes[0].set_title("Akurasi per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Grafik Loss
    axes[1].plot(epochs_range, history.history["loss"], label="Train Loss", marker="o")
    axes[1].plot(epochs_range, history.history["val_loss"], label="Val Loss", marker="s")
    axes[1].set_title("Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], model_label: str, output_path: Path
) -> None:
    """Menyimpan visualisasi confusion matrix untuk data uji."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Confusion Matrix - {model_label}",
        ylabel="Label Sebenarnya",
        xlabel="Label Prediksi",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Menyimpan grafik batang perbandingan performa kedua model."""
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(metric_cols))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = ["#4A90D9", "#2ECC71"]

    for idx, (_, row) in enumerate(metrics_df.iterrows()):
        values = [row[col] for col in metric_cols]
        offset = (idx - 0.5) * width
        bars = ax.bar(x + offset, values, width, label=row["Model"], color=colors[idx % len(colors)])
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Performa Model: CNN Custom vs MobileNetV2", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model: models.Model,
    test_generator,
    class_names: List[str],
    model_label: str,
    training_time_sec: float,
) -> Dict[str, object]:
    """Mengevaluasi model pada test set dan mencetak classification report."""
    test_generator.reset()
    y_true = test_generator.classes
    y_probs = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(y_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n=== Classification Report: {model_label} ===")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    slug = model_label.lower().replace(" ", "_")
    plot_confusion_matrix(cm, class_names, model_label, RESULTS_DIR / f"{slug}_cm.png")

    return {
        "Model": model_label,
        "Accuracy": round(float(acc), 4),
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "F1-Score": round(float(f1), 4),
        "Total_Params": int(model.count_params()),
        "Training_Time_Sec": round(float(training_time_sec), 2),
    }


def save_class_names(class_indices: Dict[str, int], output_path: Path) -> List[str]:
    """Menyimpan daftar nama kelas sesuai urutan indeks model ke file JSON."""
    ordered_classes = [name for name, _ in sorted(class_indices.items(), key=lambda x: x[1])]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ordered_classes, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Nama kelas disimpan ke: {output_path} -> {ordered_classes}")
    return ordered_classes


def train_and_evaluate_all(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> None:
    """Menjalankan pelatihan dan evaluasi kedua model (CNN Custom & MobileNetV2)."""
    set_reproducibility()

    if not train_dir.exists() or not test_dir.exists():
        print(
            f"[ERROR] Folder dataset tidak ditemukan di '{train_dir}' atau '{test_dir}'.\n"
            "Jalankan terlebih dahulu:\n"
            "  1. pdm run python training/download_dataset.py\n"
            "  2. pdm run python training/prepare_data.py"
        )
        sys.exit(1)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_gen, val_gen, test_gen = create_data_generators(
        train_dir, val_dir, test_dir, img_size, batch_size
    )
    if train_gen.samples == 0 or test_gen.samples == 0:
        print(
            "[ERROR] Tidak ada gambar di folder train/ atau test/. "
            "Pastikan `prepare_data.py` sudah dijalankan."
        )
        sys.exit(1)

    class_names = save_class_names(train_gen.class_indices, MODEL_DIR / "class_names.json")
    num_classes = len(class_names)
    input_shape = (img_size[0], img_size[1], 3)

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    metrics_records: List[Dict[str, object]] = []

    # ---------------------------------------------------------
    # MODEL 1: CNN Custom
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("MELATIH MODEL 1: CNN Custom")
    print("=" * 60)
    cnn_model = build_cnn_custom(input_shape, num_classes)
    cnn_model.summary()

    start_cnn = time.time()
    cnn_history = cnn_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[early_stopping],
    )
    cnn_duration = time.time() - start_cnn

    cnn_model_path = MODEL_DIR / "cnn_custom.keras"
    cnn_model.save(cnn_model_path)
    print(f"[INFO] Model CNN Custom disimpan ke: {cnn_model_path}")

    plot_training_history(cnn_history, "CNN Custom", RESULTS_DIR / "history_cnn.png")
    cnn_metrics = evaluate_model(cnn_model, test_gen, class_names, "CNN Custom", cnn_duration)
    metrics_records.append(cnn_metrics)

    # ---------------------------------------------------------
    # MODEL 2: MobileNetV2 (Transfer Learning)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("MELATIH MODEL 2: MobileNetV2 (Transfer Learning)")
    print("=" * 60)
    mobilenet_model = build_mobilenetv2(input_shape, num_classes)
    mobilenet_model.summary()

    start_mobilenet = time.time()
    mobilenet_history = mobilenet_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[early_stopping],
    )
    mobilenet_duration = time.time() - start_mobilenet

    mobilenet_model_path = MODEL_DIR / "mobilenetv2.keras"
    mobilenet_model.save(mobilenet_model_path)
    print(f"[INFO] Model MobileNetV2 disimpan ke: {mobilenet_model_path}")

    plot_training_history(mobilenet_history, "MobileNetV2", RESULTS_DIR / "history_mobilenet.png")
    mobilenet_metrics = evaluate_model(
        mobilenet_model, test_gen, class_names, "MobileNetV2", mobilenet_duration
    )
    metrics_records.append(mobilenet_metrics)

    # Simpan ringkasan metrik ke results/metrics.csv dan grafik perbandingan
    metrics_df = pd.DataFrame(metrics_records)
    metrics_csv_path = RESULTS_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    plot_model_comparison(metrics_df, RESULTS_DIR / "model_comparison.png")

    print("\n=== TABEL PERBANDINGAN METRIK ===")
    print(metrics_df.to_string(index=False))
    print(f"\n[SELESAI] Metrik disimpan ke: {metrics_csv_path}")
    print(f"[INFO] Grafik evaluasi disimpan di folder: {RESULTS_DIR}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training & evaluasi model EggQuality AI")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Jumlah epoch pelatihan")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Ukuran batch")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE[0], help="Ukuran sisi gambar (px)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate_all(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=(args.img_size, args.img_size),
    )
