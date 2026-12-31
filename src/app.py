"""
EggQuality AI - Aplikasi Web Streamlit
Klasifikasi kesegaran/kualitas telur menggunakan CNN Custom dan MobileNetV2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# Konfigurasi path proyek
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "src" / "model"
RESULTS_DIR = BASE_DIR / "results"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

IMG_SIZE = (224, 224)

MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "MobileNetV2 (Transfer Learning)": {
        "filename": "mobilenetv2.keras",
        "short_name": "MobileNetV2",
        "description": (
            "Model pretrained ImageNet dengan arsitektur inverted residual dan "
            "depthwise separable convolution. Base layer dibekukan (frozen), "
            "dilanjutkan GlobalAveragePooling2D, Dropout(0.4), Dense(128), dan Softmax."
        ),
        "strength": "Lebih ringan, konvergensi cepat, dan generalisasi fitur visual lebih baik.",
    },
    "CNN Custom": {
        "filename": "cnn_custom.keras",
        "short_name": "CNN Custom",
        "description": (
            "Arsitektur Convolutional Neural Network yang dibangun dari nol (scratch) "
            "dengan 3 blok Conv2D + MaxPooling2D (32, 64, 128 filter), Flatten, "
            "Dense(128), Dropout(0.4), dan output Softmax."
        ),
        "strength": "Sederhana, mudah dipahami, dan menjadi baseline perbandingan performa.",
    },
}

# Konfigurasi halaman Streamlit (layout wide)
st.set_page_config(
    page_title="EggQuality AI",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling ringan untuk mempercantik tampilan UI
st.markdown(
    """
    <style>
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #fff8e7 0%, #fde68a 100%);
        border: 1px solid #f59e0b33;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #78350f;
        margin: 0;
    }
    .hero-subtitle {
        color: #92400e;
        font-size: 1.02rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .result-card {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        background-color: #f8fafc;
        border-left: 5px solid #f59e0b;
        margin-bottom: 1rem;
    }
    .stProgress > div > div > div > div {
        background-color: #f59e0b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model deep learning...")
def _load_keras_model(model_path_str: str) -> tf.keras.Model:
    """Memuat model Keras dari disk dan menyimpannya di cache resource."""
    return tf.keras.models.load_model(model_path_str)


def load_model_cached(model_path_str: str) -> Optional[tf.keras.Model]:
    """Memeriksa keberadaan file model sebelum memuat agar nilai None tidak ter-cache."""
    model_path = Path(model_path_str)
    if not model_path.is_file():
        return None
    return _load_keras_model(str(model_path))


@st.cache_data
def load_class_names(path_str: str) -> List[str]:
    """Membaca daftar nama kelas dari src/model/class_names.json."""
    path = Path(path_str)
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    """Menormalisasi nama kolom metrics.csv agar case-insensitive (mis. 'f1' -> 'F1-Score')."""
    alias_map = {
        "model": "Model",
        "model_name": "Model",
        "nama_model": "Model",
        "accuracy": "Accuracy",
        "acc": "Accuracy",
        "precision": "Precision",
        "prec": "Precision",
        "recall": "Recall",
        "rec": "Recall",
        "f1": "F1-Score",
        "f1-score": "F1-Score",
        "f1_score": "F1-Score",
        "f1score": "F1-Score",
        "total_params": "Total Params",
        "params": "Total Params",
        "training_time_sec": "Training Time (s)",
        "training_time": "Training Time (s)",
    }

    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in alias_map:
            renamed[col] = alias_map[key]

    return df.rename(columns=renamed)


def format_metric_pct(value: object) -> str:
    """Memformat nilai metrik menjadi persentase (mendukung skala 0..1 maupun 0..100)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if num <= 1.0:
        num *= 100.0
    return f"{num:.2f}%"


def metric_to_float_01(value: object) -> float:
    """Mengubah nilai metrik ke float skala 0..1 untuk perbandingan dan grafik."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return num / 100.0 if num > 1.0 else num


@st.cache_data
def load_metrics(path_str: str) -> Optional[pd.DataFrame]:
    """Membaca dan menormalisasi tabel perbandingan metrik dari results/metrics.csv."""
    path = Path(path_str)
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    return normalize_metrics_df(df)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Mengubah gambar PIL menjadi tensor input (1, 224, 224, 3) ter-rescale 0..1."""
    img_rgb = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


def format_class_label(label: str) -> str:
    """Merapikan nama kelas agar enak dibaca di antarmuka pengguna."""
    return label.replace("_", " ").replace("-", " ").title()


def predict_egg_quality(
    model: tf.keras.Model, image: Image.Image, class_names: List[str]
) -> Tuple[str, float, pd.DataFrame]:
    """Menjalankan prediksi kualitas telur dan mengembalikan kelas, confidence, & tabel probabilitas."""
    input_tensor = preprocess_image(image)
    probs = model.predict(input_tensor, verbose=0)[0]

    # Pastikan jumlah label sesuai output model
    labels = class_names if len(class_names) == len(probs) else [f"Kelas {i}" for i in range(len(probs))]
    top_idx = int(np.argmax(probs))
    pred_label = format_class_label(labels[top_idx])
    confidence = float(probs[top_idx])

    prob_df = pd.DataFrame(
        {
            "Kelas": [format_class_label(lbl) for lbl in labels],
            "Probabilitas": [float(p) for p in probs],
        }
    ).sort_values(by="Probabilitas", ascending=False)

    return pred_label, confidence, prob_df


def render_sidebar() -> str:
    """Menampilkan panel sidebar untuk memilih model serta melihat info dataset & model."""
    with st.sidebar:
        st.image(
            "https://img.icons8.com/color/96/eggs.png",
            width=72,
        )
        st.title("⚙️ Panel Kontrol")

        selected_model_key = st.selectbox(
            "Pilih Model Prediksi",
            options=list(MODEL_REGISTRY.keys()),
            index=0,
            help="Pilih antara model MobileNetV2 (Transfer Learning) atau CNN Custom.",
        )

        info = MODEL_REGISTRY[selected_model_key]
        model_path = MODEL_DIR / info["filename"]
        status_badge = "✅ Tersedia" if model_path.is_file() else "⚠️ Belum Dilatih"

        st.markdown("---")
        st.subheader("🧠 Informasi Model")
        st.markdown(f"**Status File:** {status_badge}")
        st.markdown(f"**Arsitektur:** {info['description']}")
        st.markdown(f"**Keunggulan:** {info['strength']}")

        st.markdown("---")
        st.subheader("📦 Informasi Dataset")
        st.markdown(
            "- **Sumber:** [MMU Egg Grading Dataset](https://www.kaggle.com/datasets/xinyaowong/mmu-egg-grading-dataset)\n"
            "- **Jenis Data:** Citra RGB (224×224 px)\n"
            "- **Jumlah Data:** 5.580 gambar (6 kelas: A, AA, B, C, D, E)\n"
            "- **Pembagian:** 80% Train / 10% Val / 10% Test"
        )

        st.markdown("---")
        st.caption("Proyek UAP Pembelajaran Mesin • EggQuality AI")

    return selected_model_key


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    """Mengembalikan path pertama yang tersedia dari daftar kandidat."""
    for path in candidates:
        if path.is_file():
            return path
    return None


def render_comparison_section() -> None:
    """Menampilkan tabel dan grafik perbandingan performa kedua model dari results/metrics.csv."""
    st.markdown("---")
    st.header("📊 Perbandingan Performa Model")

    metrics_df = load_metrics(str(METRICS_PATH))
    if metrics_df is None or metrics_df.empty:
        st.info(
            "File `results/metrics.csv` belum tersedia. Jalankan script pelatihan "
            "`pdm run python training/train.py` setelah dataset siap untuk melihat "
            "perbandingan metrik CNN Custom dan MobileNetV2 secara langsung."
        )
        return

    # Tentukan kolom pengurutan terbaik secara aman tanpa memicu KeyError
    metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score"] if c in metrics_df.columns]
    sort_col = "F1-Score" if "F1-Score" in metrics_df.columns else (metric_cols[0] if metric_cols else None)
    model_col = "Model" if "Model" in metrics_df.columns else metrics_df.columns[0]

    best_row = metrics_df.sort_values(by=sort_col, ascending=False).iloc[0] if sort_col else metrics_df.iloc[0]
    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("🏆 Model Terbaik", str(best_row[model_col]))
    mcol2.metric("🎯 Best Accuracy", format_metric_pct(best_row["Accuracy"]) if "Accuracy" in best_row else "-")
    mcol3.metric("⚖️ Best F1-Score", format_metric_pct(best_row["F1-Score"]) if "F1-Score" in best_row else "-")
    mcol4.metric("🔎 Best Recall", format_metric_pct(best_row["Recall"]) if "Recall" in best_row else "-")

    # Tabel perbandingan
    st.subheader("Tabel Metrik Evaluasi (Test Set)")
    display_df = metrics_df.copy()
    for col in metric_cols:
        display_df[col] = display_df[col].apply(format_metric_pct)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Tampilkan grafik evaluasi yang tersimpan (mendukung dua konvensi nama file)
    comp_img = _find_first_existing([RESULTS_DIR / "model_comparison.png"])
    cnn_hist = _find_first_existing([RESULTS_DIR / "history_cnn.png", RESULTS_DIR / "cnn_custom_history.png"])
    mobilenet_hist = _find_first_existing(
        [RESULTS_DIR / "history_mobilenet.png", RESULTS_DIR / "mobilenetv2_history.png"]
    )

    chart_tabs = st.tabs(["Perbandingan Metrik", "Riwayat CNN Custom", "Riwayat MobileNetV2"])
    with chart_tabs[0]:
        if comp_img is not None:
            st.image(str(comp_img), caption="Perbandingan Accuracy, Precision, Recall, dan F1-Score", use_container_width=True)
        elif metric_cols:
            chart_data = metrics_df.set_index(model_col)[metric_cols].map(metric_to_float_01)
            st.bar_chart(chart_data)
    with chart_tabs[1]:
        if cnn_hist is not None:
            st.image(str(cnn_hist), caption="Training History - CNN Custom", use_container_width=True)
        else:
            st.caption("Grafik `results/history_cnn.png` belum tersedia.")
    with chart_tabs[2]:
        if mobilenet_hist is not None:
            st.image(str(mobilenet_hist), caption="Training History - MobileNetV2", use_container_width=True)
        else:
            st.caption("Grafik `results/history_mobilenet.png` belum tersedia.")


def main() -> None:
    """Titik masuk utama aplikasi Streamlit EggQuality AI."""
    selected_model_key = render_sidebar()
    model_info = MODEL_REGISTRY[selected_model_key]
    model_path = MODEL_DIR / model_info["filename"]

    # Header utama
    st.markdown(
        """
        <div class="hero-box">
            <h1 class="hero-title">🥚 EggQuality AI</h1>
            <p class="hero-subtitle">
                Klasifikasi Kesegaran &amp; Kualitas Telur berbasis Deep Learning menggunakan
                <b>CNN Custom</b> dan <b>MobileNetV2 (Transfer Learning)</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_upload, col_result = st.columns([1, 1.15], gap="large")

    with col_upload:
        st.subheader("📤 Unggah Gambar Telur")
        uploaded_file = st.file_uploader(
            "Pilih gambar telur (JPG, JPEG, atau PNG)",
            type=["jpg", "jpeg", "png"],
            help="Gunakan foto telur yang jelas dengan pencahayaan cukup agar hasil prediksi akurat.",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption=f"Gambar Input: {uploaded_file.name}", use_container_width=True)
        else:
            st.info("Silakan unggah gambar telur terlebih dahulu untuk memulai prediksi.")

    with col_result:
        st.subheader("🔍 Hasil Prediksi")
        if uploaded_file is None:
            st.write("Menunggu gambar input... Hasil klasifikasi dan grafik probabilitas akan muncul di sini.")
        else:
            model = load_model_cached(str(model_path))
            class_names = load_class_names(str(CLASS_NAMES_PATH))

            if model is None:
                st.warning(
                    f"Model **{model_info['short_name']}** (`src/model/{model_info['filename']}`) "
                    "belum ditemukan.\n\n"
                    "Jalankan langkah berikut untuk melatih dan menyimpan model:\n"
                    "1. `pdm run python training/download_dataset.py`\n"
                    "2. `pdm run python training/prepare_data.py`\n"
                    "3. `pdm run python training/train.py`"
                )
            else:
                with st.spinner(f"Menganalisis gambar dengan {model_info['short_name']}..."):
                    pred_label, confidence, prob_df = predict_egg_quality(model, image, class_names)

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div style="font-size:0.9rem;color:#64748b;">Model Aktif: <b>{model_info['short_name']}</b></div>
                        <div style="font-size:1.65rem;font-weight:800;color:#0f172a;margin-top:0.25rem;">
                            Prediksi: {pred_label}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2 = st.columns(2)
                m1.metric("🏷️ Kelas Terdeteksi", pred_label)
                m2.metric("📈 Confidence", f"{confidence * 100:.2f}%")
                st.progress(min(max(confidence, 0.0), 1.0))

                st.subheader("📉 Probabilitas Semua Kelas")
                chart_df = prob_df.set_index("Kelas")
                st.bar_chart(chart_df, horizontal=False, height=280)

                with st.expander("Lihat detail nilai probabilitas"):
                    formatted_probs = prob_df.copy()
                    formatted_probs["Probabilitas"] = formatted_probs["Probabilitas"].apply(
                        lambda x: f"{x * 100:.2f}%"
                    )
                    st.dataframe(formatted_probs, use_container_width=True, hide_index=True)

    render_comparison_section()


if __name__ == "__main__":
    main()
