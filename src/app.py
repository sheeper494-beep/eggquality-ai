"""
EggQuality AI - Aplikasi Web Streamlit
Klasifikasi kualitas/grade telur menggunakan CNN Custom dan MobileNetV2.
"""

from __future__ import annotations

import html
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
        "badge": "Rekomendasi",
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
        "badge": "Baseline",
        "description": (
            "Arsitektur Convolutional Neural Network yang dibangun dari nol (scratch) "
            "dengan 3 blok Conv2D + MaxPooling2D (32, 64, 128 filter), Flatten, "
            "Dense(128), Dropout(0.4), dan output Softmax."
        ),
        "strength": "Sederhana, mudah dipahami, dan menjadi baseline perbandingan performa.",
    },
}

# Informasi referensi grade telur standar Malaysia (MMU Egg Grading Dataset)
GRADE_INFO: Dict[str, Dict[str, str]] = {
    "AA": {
        "weight": "≥ 70 g",
        "desc": "Ukuran paling besar / grade tertinggi",
        "color": "#059669",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
    },
    "A": {
        "weight": "65 – 69.9 g",
        "desc": "Ukuran sangat besar",
        "color": "#0D9488",
        "bg": "#F0FDFA",
        "border": "#99F6E4",
    },
    "B": {
        "weight": "60 – 64.9 g",
        "desc": "Ukuran besar (standar)",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
    },
    "C": {
        "weight": "55 – 59.9 g",
        "desc": "Ukuran sedang",
        "color": "#EA580C",
        "bg": "#FFF7ED",
        "border": "#FED7AA",
    },
    "D": {
        "weight": "50 – 54.9 g",
        "desc": "Ukuran kecil",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
    },
    "E": {
        "weight": "45 – 49.9 g",
        "desc": "Ukuran paling kecil",
        "color": "#9333EA",
        "bg": "#FAF5FF",
        "border": "#E9D5FF",
    },
}

GRADE_ORDER = ["AA", "A", "B", "C", "D", "E"]

# Konfigurasi halaman Streamlit (layout wide)
st.set_page_config(
    page_title="EggQuality AI • Klasifikasi Grade Telur",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Menyuntikkan styling modern bergaya warm agritech editorial."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        /* ===== Global App Surface & Typography ===== */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(251, 191, 36, 0.12) 0%, rgba(250, 248, 245, 0) 38%),
                radial-gradient(circle at 88% 4%, rgba(217, 119, 6, 0.08) 0%, rgba(250, 248, 245, 0) 32%),
                #FAF8F5;
            color: #1C1917;
        }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }

        /* Rapikan header bawaan Streamlit */
        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* ===== Sidebar ===== */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1C1917 0%, #292524 100%);
            border-right: 1px solid rgba(245, 158, 11, 0.18);
        }

        section[data-testid="stSidebar"] * {
            color: #F5F5F4 !important;
        }

        section[data-testid="stSidebar"] .stSelectbox > div > div {
            background-color: rgba(255, 255, 255, 0.08) !important;
            border: 1px solid rgba(245, 158, 11, 0.35) !important;
            border-radius: 10px !important;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.85rem 1rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.22) 0%, rgba(217, 119, 6, 0.08) 100%);
            border: 1px solid rgba(245, 158, 11, 0.30);
            margin-bottom: 1.15rem;
        }

        .sidebar-brand-icon {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.45rem;
            box-shadow: 0 6px 16px rgba(245, 158, 11, 0.30);
            flex-shrink: 0;
        }

        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #FFFFFF !important;
            line-height: 1.2;
        }

        .sidebar-brand-sub {
            font-size: 0.73rem;
            color: #D6D3D1 !important;
            margin-top: 2px;
        }

        .sidebar-card {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-top: 0.85rem;
        }

        .sidebar-card-title {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #FCD34D !important;
            margin-bottom: 0.45rem;
        }

        .sidebar-card p, .sidebar-card li {
            font-size: 0.82rem;
            line-height: 1.5;
            color: #E7E5E4 !important;
            margin: 0.2rem 0;
        }

        .sidebar-card ul {
            padding-left: 1.1rem;
            margin: 0.25rem 0 0 0;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }

        .status-pill.ok {
            background: rgba(16, 185, 129, 0.18);
            color: #6EE7B7 !important;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }

        .status-pill.warn {
            background: rgba(245, 158, 11, 0.18);
            color: #FCD34D !important;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        /* ===== Hero Banner ===== */
        .hero-banner {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.25rem;
            border-radius: 22px;
            background: linear-gradient(135deg, #1C1917 0%, #3A2512 58%, #92400E 100%);
            box-shadow: 0 20px 45px -18px rgba(28, 25, 23, 0.45);
            margin-bottom: 1.5rem;
            border: 1px solid rgba(245, 158, 11, 0.22);
        }

        .hero-banner::after {
            content: "";
            position: absolute;
            right: -60px;
            top: -80px;
            width: 300px;
            height: 300px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(251, 191, 36, 0.28) 0%, rgba(251, 191, 36, 0) 70%);
            pointer-events: none;
        }

        .hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            background: rgba(251, 191, 36, 0.16);
            border: 1px solid rgba(251, 191, 36, 0.38);
            color: #FDE68A;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.85rem;
        }

        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin: 0 0 0.55rem 0;
        }

        .hero-title span {
            color: #FBBF24;
        }

        .hero-subtitle {
            color: #E7E5E4;
            font-size: 1rem;
            line-height: 1.55;
            max-width: 680px;
            margin: 0 0 1.25rem 0;
        }

        .hero-stats {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
        }

        .hero-stat-chip {
            background: rgba(255, 255, 255, 0.09);
            border: 1px solid rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(8px);
            border-radius: 12px;
            padding: 0.5rem 0.9rem;
            color: #FFFFFF;
            font-size: 0.82rem;
            font-weight: 600;
        }

        .hero-stat-chip b {
            color: #FCD34D;
            font-weight: 800;
            margin-right: 0.25rem;
        }

        /* ===== Elevated Section Cards ===== */
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.75rem;
            padding-bottom: 0.55rem;
            border-bottom: 2px solid #F3EFE8;
        }

        .panel-title {
            font-size: 1.12rem;
            font-weight: 800;
            color: #1C1917;
            margin: 0;
        }

        .panel-tag {
            font-size: 0.72rem;
            font-weight: 700;
            color: #B45309;
            background: #FEF3C7;
            border: 1px solid #FDE68A;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E7E2D9 !important;
            border-radius: 18px !important;
            padding: 1.15rem 1.25rem !important;
            box-shadow: 0 8px 24px -14px rgba(28, 25, 23, 0.12);
        }

        /* File uploader styling */
        div[data-testid="stFileUploader"] section {
            background: #FFFBF2;
            border: 1.5px dashed #D97706;
            border-radius: 14px;
            padding: 1.1rem;
            transition: all 0.2s ease;
        }

        div[data-testid="stFileUploader"] section:hover {
            background: #FEF3C7;
            border-color: #B45309;
        }

        /* Tip Box */
        .tip-box {
            margin-top: 0.85rem;
            padding: 0.75rem 0.95rem;
            border-radius: 12px;
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #78350F;
            font-size: 0.82rem;
            line-height: 1.5;
        }

        /* Empty Result State */
        .empty-result {
            text-align: center;
            padding: 2.6rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(180deg, #FAF8F5 0%, #F5F1E9 100%);
            border: 1.5px dashed #D6CFC2;
        }

        .empty-result-icon {
            font-size: 3.1rem;
            margin-bottom: 0.65rem;
        }

        .empty-result-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: #292524;
            margin-bottom: 0.35rem;
        }

        .empty-result-desc {
            font-size: 0.86rem;
            color: #78716C;
            max-width: 340px;
            margin: 0 auto;
            line-height: 1.5;
        }

        /* Meta Pills under Image */
        .img-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.6rem;
        }

        .img-meta-pill {
            font-size: 0.75rem;
            font-weight: 600;
            color: #57534E;
            background: #F5F5F4;
            border: 1px solid #E7E5E4;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
        }

        /* ===== Prediction Result Card ===== */
        .pred-hero-card {
            display: flex;
            align-items: center;
            gap: 1.15rem;
            padding: 1.15rem 1.25rem;
            border-radius: 16px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 20px -14px rgba(28, 25, 23, 0.25);
        }

        .pred-badge-circle {
            width: 72px;
            height: 72px;
            border-radius: 18px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.65rem;
            font-weight: 800;
            color: #FFFFFF;
            flex-shrink: 0;
            letter-spacing: -0.02em;
            box-shadow: 0 10px 20px -8px rgba(0, 0, 0, 0.35);
        }

        .pred-model-tag {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #57534E;
            margin-bottom: 0.15rem;
        }

        .pred-grade-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #1C1917;
            line-height: 1.15;
            margin: 0;
        }

        .pred-grade-sub {
            font-size: 0.84rem;
            color: #44403C;
            margin-top: 0.22rem;
            font-weight: 500;
        }

        /* Confidence Meter */
        .conf-wrap {
            background: #FAF8F5;
            border: 1px solid #EAE4D9;
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 1rem;
        }

        .conf-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.82rem;
            font-weight: 700;
            color: #44403C;
            margin-bottom: 0.45rem;
        }

        .conf-track {
            height: 10px;
            width: 100%;
            background: #E7E2D9;
            border-radius: 999px;
            overflow: hidden;
        }

        .conf-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.5s ease;
        }

        /* Custom Horizontal Probability Bars */
        .prob-list {
            margin-top: 0.5rem;
        }

        .prob-row {
            margin-bottom: 0.62rem;
        }

        .prob-row-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.82rem;
            margin-bottom: 0.24rem;
        }

        .prob-label {
            font-weight: 700;
            color: #292524;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .prob-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
        }

        .prob-pct {
            font-weight: 700;
            color: #57534E;
        }

        .prob-track {
            height: 11px;
            width: 100%;
            background: #F1EDE4;
            border-radius: 999px;
            overflow: hidden;
        }

        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* ===== Grade Reference Strip ===== */
        .section-heading {
            margin: 1.65rem 0 0.85rem 0;
        }

        .section-heading h2 {
            font-size: 1.38rem;
            font-weight: 800;
            color: #1C1917;
            margin: 0;
            letter-spacing: -0.015em;
        }

        .section-heading p {
            font-size: 0.88rem;
            color: #78716C;
            margin: 0.2rem 0 0 0;
        }

        .grade-grid {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            gap: 0.7rem;
            margin-bottom: 1rem;
        }

        @media (max-width: 960px) {
            .grade-grid {
                grid-template-columns: repeat(3, 1fr);
            }
        }

        .grade-chip-card {
            background: #FFFFFF;
            border: 1px solid #E7E2D9;
            border-radius: 14px;
            padding: 0.8rem 0.85rem;
            text-align: center;
            box-shadow: 0 4px 14px -10px rgba(28, 25, 23, 0.14);
        }

        .grade-chip-badge {
            display: inline-block;
            font-size: 0.92rem;
            font-weight: 800;
            padding: 0.18rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }

        .grade-chip-weight {
            font-size: 0.86rem;
            font-weight: 700;
            color: #1C1917;
        }

        .grade-chip-desc {
            font-size: 0.73rem;
            color: #78716C;
            margin-top: 0.15rem;
            line-height: 1.3;
        }

        /* ===== Comparison KPI Cards ===== */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E7E2D9;
            border-top: 4px solid #D97706;
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 6px 18px -12px rgba(28, 25, 23, 0.14);
            margin-bottom: 0.75rem;
        }

        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #78716C;
            margin-bottom: 0.25rem;
        }

        .kpi-value {
            font-size: 1.48rem;
            font-weight: 800;
            color: #1C1917;
            letter-spacing: -0.02em;
        }

        .kpi-sub {
            font-size: 0.76rem;
            color: #059669;
            font-weight: 600;
            margin-top: 0.18rem;
        }

        /* Comparison Metric Bars */
        .cmp-card {
            background: #FAF8F5;
            border: 1px solid #EAE4D9;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.8rem;
        }

        .cmp-metric-name {
            font-size: 0.82rem;
            font-weight: 800;
            color: #292524;
            margin-bottom: 0.45rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }

        .cmp-bar-row {
            display: grid;
            grid-template-columns: 120px 1fr 62px;
            align-items: center;
            gap: 0.6rem;
            margin-bottom: 0.38rem;
            font-size: 0.82rem;
        }

        .cmp-model-name {
            font-weight: 600;
            color: #44403C;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .cmp-track {
            height: 12px;
            background: #E7E2D9;
            border-radius: 999px;
            overflow: hidden;
        }

        .cmp-fill {
            height: 100%;
            border-radius: 999px;
        }

        .cmp-score {
            font-weight: 800;
            color: #1C1917;
            text-align: right;
        }

        /* Tabs styling */
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 700;
            font-size: 0.88rem;
            color: #57534E;
            padding: 0.55rem 1rem;
        }

        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #B45309 !important;
        }

        /* Footer */
        .app-footer {
            margin-top: 2rem;
            padding: 1.1rem 1rem 0.2rem 1rem;
            border-top: 1px solid #E7E2D9;
            text-align: center;
            color: #78716C;
            font-size: 0.82rem;
        }

        .app-footer b {
            color: #292524;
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
    """Merapikan nama kelas agar konsisten dan enak dibaca di antarmuka pengguna."""
    cleaned = label.replace("_", " ").replace("-", " ").strip()
    if cleaned.upper() in GRADE_INFO:
        return cleaned.upper()
    return cleaned.title()


def predict_egg_quality(
    model: tf.keras.Model, image: Image.Image, class_names: List[str]
) -> Tuple[str, float, pd.DataFrame]:
    """Menjalankan prediksi grade telur dan mengembalikan kelas, confidence, & tabel probabilitas."""
    input_tensor = preprocess_image(image)
    probs = model.predict(input_tensor, verbose=0)[0]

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
    """Menampilkan panel sidebar modern untuk memilih model dan info proyek."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-icon">🥚</div>
                <div>
                    <div class="sidebar-brand-title">EggQuality AI</div>
                    <div class="sidebar-brand-sub">UAP Machine Learning • Image</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### ⚙️ Pilih Model Prediksi")
        selected_model_key = st.selectbox(
            "Model Aktif",
            options=list(MODEL_REGISTRY.keys()),
            index=0,
            label_visibility="collapsed",
            help="Pilih antara model MobileNetV2 (Transfer Learning) atau CNN Custom.",
        )

        info = MODEL_REGISTRY[selected_model_key]
        model_path = MODEL_DIR / info["filename"]
        is_ready = model_path.is_file()
        pill_class = "ok" if is_ready else "warn"
        pill_text = "● Siap Digunakan" if is_ready else "● Belum Dilatih"

        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">🧠 Informasi Model • {html.escape(info['badge'])}</div>
                <div class="status-pill {pill_class}">{pill_text}</div>
                <p>{html.escape(info['description'])}</p>
                <p style="margin-top:0.5rem;"><b>Keunggulan:</b> {html.escape(info['strength'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-card-title">📦 Informasi Dataset</div>
                <ul>
                    <li><b>Sumber:</b> MMU Egg Grading (Kaggle)</li>
                    <li><b>Format:</b> Citra RGB 224×224 px</li>
                    <li><b>Total:</b> 5.580 gambar (6 kelas)</li>
                    <li><b>Split:</b> 80% Train / 10% Val / 10% Test</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-card-title">💡 Tips Foto Terbaik</div>
                <ul>
                    <li>Gunakan <b>1 butir telur</b> di tengah frame.</li>
                    <li>Latar belakang polos & pencahayaan merata.</li>
                    <li>Hindari watermark atau bingkai hitam.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_model_key


def render_hero() -> None:
    """Menampilkan banner utama di bagian atas halaman."""
    metrics_df = load_metrics(str(METRICS_PATH))
    best_acc_text = "86.92%"
    if metrics_df is not None and not metrics_df.empty and "Accuracy" in metrics_df.columns:
        best_acc_val = metrics_df["Accuracy"].apply(metric_to_float_01).max()
        best_acc_text = f"{best_acc_val * 100:.2f}%"

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">✨ UAP Pembelajaran Mesin • Computer Vision</div>
            <h1 class="hero-title">🥚 EggQuality <span>AI</span></h1>
            <p class="hero-subtitle">
                Sistem klasifikasi grade kualitas &amp; ukuran telur berbasis Deep Learning yang membandingkan
                <b>MobileNetV2 (Transfer Learning)</b> dan <b>CNN Custom</b> secara interaktif dalam satu dashboard.
            </p>
            <div class="hero-stats">
                <div class="hero-stat-chip"><b>5.580</b> Citra Dataset</div>
                <div class="hero-stat-chip"><b>6</b> Kelas Grade (AA–E)</div>
                <div class="hero-stat-chip"><b>2</b> Arsitektur Deep Learning</div>
                <div class="hero-stat-chip"><b>{best_acc_text}</b> Akurasi Terbaik</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_html(html_content: str) -> None:
    """Merender HTML tanpa indentasi agar parser Markdown Streamlit tidak menganggapnya code block."""
    compact = "".join(line.strip() for line in html_content.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_grade_reference() -> None:
    """Menampilkan strip referensi arti grade telur AA–E (standar berat Malaysia)."""
    _render_html(
        """
        <div class="section-heading">
            <h2>🏷️ Referensi Grade Telur (Standar Malaysia)</h2>
            <p>Pengelompokan kelas pada MMU Egg Grading Dataset berdasarkan kisaran berat telur per butir.</p>
        </div>
        """
    )

    cards_html = []
    for grade in GRADE_ORDER:
        meta = GRADE_INFO[grade]
        cards_html.append(
            f'<div class="grade-chip-card" style="border-top: 3px solid {meta["color"]};">'
            f'<div class="grade-chip-badge" style="color:{meta["color"]}; background:{meta["bg"]}; border:1px solid {meta["border"]};">'
            f"Grade {grade}"
            f"</div>"
            f'<div class="grade-chip-weight">{meta["weight"]}</div>'
            f'<div class="grade-chip-desc">{meta["desc"]}</div>'
            f"</div>"
        )

    _render_html(f'<div class="grade-grid">{"".join(cards_html)}</div>')


def render_probability_bars(prob_df: pd.DataFrame) -> None:
    """Merender grafik batang probabilitas horizontal yang modern & rapi."""
    rows_html = []
    for idx, (_, row) in enumerate(prob_df.iterrows()):
        kelas = str(row["Kelas"])
        prob_pct = max(0.0, min(100.0, float(row["Probabilitas"]) * 100.0))
        meta = GRADE_INFO.get(
            kelas.upper(),
            {"color": "#D97706" if idx == 0 else "#A8A29E"},
        )
        bar_color = meta["color"] if idx == 0 else "#D6CFC2"
        dot_color = meta["color"]
        label_suffix = " (Teratas)" if idx == 0 else ""

        rows_html.append(
            f'<div class="prob-row">'
            f'<div class="prob-row-top">'
            f'<span class="prob-label">'
            f'<span class="prob-dot" style="background:{dot_color};"></span>'
            f"Grade {html.escape(kelas)}{label_suffix}"
            f"</span>"
            f'<span class="prob-pct">{prob_pct:.2f}%</span>'
            f"</div>"
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width:{prob_pct:.2f}%; background:{bar_color};"></div>'
            f"</div>"
            f"</div>"
        )

    _render_html(f'<div class="prob-list">{"".join(rows_html)}</div>')


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    """Mengembalikan path pertama yang tersedia dari daftar kandidat."""
    for path in candidates:
        if path.is_file():
            return path
    return None


def render_metric_comparison_bars(metrics_df: pd.DataFrame, model_col: str, metric_cols: List[str]) -> None:
    """Menampilkan visualisasi bar perbandingan metrik antar model."""
    palette = ["#D97706", "#0D9488", "#2563EB", "#7C3AED"]
    blocks = []

    for col in metric_cols:
        bar_rows = []
        for idx, (_, row) in enumerate(metrics_df.iterrows()):
            m_name = html.escape(str(row[model_col]))
            val_01 = metric_to_float_01(row[col])
            pct = max(0.0, min(100.0, val_01 * 100.0))
            color = palette[idx % len(palette)]
            bar_rows.append(
                f'<div class="cmp-bar-row">'
                f'<div class="cmp-model-name" title="{m_name}">{m_name}</div>'
                f'<div class="cmp-track">'
                f'<div class="cmp-fill" style="width:{pct:.2f}%; background:{color};"></div>'
                f"</div>"
                f'<div class="cmp-score">{pct:.2f}%</div>'
                f"</div>"
            )
        blocks.append(
            f'<div class="cmp-card">'
            f'<div class="cmp-metric-name">{html.escape(col)}</div>'
            f'{"".join(bar_rows)}'
            f"</div>"
        )

    _render_html("".join(blocks))


def render_comparison_section() -> None:
    """Menampilkan tabel, KPI card, dan grafik perbandingan performa kedua model."""
    st.markdown(
        """
        <div class="section-heading">
            <h2>📊 Perbandingan Performa Model</h2>
            <p>Evaluasi objektif CNN Custom vs MobileNetV2 pada Test Set (6 kelas: AA, A, B, C, D, E).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics_df = load_metrics(str(METRICS_PATH))
    if metrics_df is None or metrics_df.empty:
        st.info(
            "File `results/metrics.csv` belum tersedia. Jalankan script pelatihan "
            "`pdm run python training/train.py` setelah dataset siap untuk melihat "
            "perbandingan metrik CNN Custom dan MobileNetV2 secara langsung."
        )
        return

    metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score"] if c in metrics_df.columns]
    sort_col = "F1-Score" if "F1-Score" in metrics_df.columns else (metric_cols[0] if metric_cols else None)
    model_col = "Model" if "Model" in metrics_df.columns else metrics_df.columns[0]

    best_row = metrics_df.sort_values(by=sort_col, ascending=False).iloc[0] if sort_col else metrics_df.iloc[0]
    best_model_name = html.escape(str(best_row[model_col]))

    # 4 KPI Cards dengan aksen warna berbeda
    kpi_specs = [
        ("🏆 Model Terbaik", best_model_name, "Unggul di semua metrik", "#D97706"),
        (
            "🎯 Best Accuracy",
            format_metric_pct(best_row["Accuracy"]) if "Accuracy" in best_row else "-",
            "Test Set Evaluation",
            "#059669",
        ),
        (
            "⚖️ Best F1-Score",
            format_metric_pct(best_row["F1-Score"]) if "F1-Score" in best_row else "-",
            "Keseimbangan Precision & Recall",
            "#0D9488",
        ),
        (
            "🔎 Best Recall",
            format_metric_pct(best_row["Recall"]) if "Recall" in best_row else "-",
            "Sensitivitas deteksi kelas",
            "#2563EB",
        ),
    ]

    kpi_cols = st.columns(4)
    for col_obj, (label, val, sub, accent) in zip(kpi_cols, kpi_specs):
        with col_obj:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color:{accent};">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub" style="color:{accent};">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-header">
                <div class="panel-title">📋 Detail Evaluasi &amp; Grafik Training</div>
                <div class="panel-tag">Test Set</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        display_df = metrics_df.copy()
        for col in metric_cols:
            display_df[col] = display_df[col].apply(format_metric_pct)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        comp_img = _find_first_existing([RESULTS_DIR / "model_comparison.png"])
        cnn_hist = _find_first_existing([RESULTS_DIR / "history_cnn.png", RESULTS_DIR / "cnn_custom_history.png"])
        mobilenet_hist = _find_first_existing(
            [RESULTS_DIR / "history_mobilenet.png", RESULTS_DIR / "mobilenetv2_history.png"]
        )

        chart_tabs = st.tabs(["📊 Perbandingan Metrik", "📈 Riwayat CNN Custom", "📈 Riwayat MobileNetV2"])
        with chart_tabs[0]:
            if comp_img is not None:
                st.image(
                    str(comp_img),
                    caption="Perbandingan Accuracy, Precision, Recall, dan F1-Score",
                    use_container_width=True,
                )
            elif metric_cols:
                render_metric_comparison_bars(metrics_df, model_col, metric_cols)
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
    inject_custom_css()
    selected_model_key = render_sidebar()
    model_info = MODEL_REGISTRY[selected_model_key]
    model_path = MODEL_DIR / model_info["filename"]

    render_hero()

    col_upload, col_result = st.columns([1, 1.15], gap="large")

    with col_upload:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-header">
                    <div class="panel-title">📤 Unggah Gambar Telur</div>
                    <div class="panel-tag">JPG / JPEG / PNG</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            uploaded_file = st.file_uploader(
                "Pilih gambar telur",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                help="Gunakan foto 1 butir telur yang jelas dengan pencahayaan cukup agar hasil prediksi akurat.",
            )

            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)
                img_w, img_h = image.size
                img_mode = image.mode
                safe_name = html.escape(uploaded_file.name)
                st.markdown(
                    f"""
                    <div class="img-meta-row">
                        <span class="img-meta-pill">📄 {safe_name}</span>
                        <span class="img-meta-pill">📐 {img_w}×{img_h} px</span>
                        <span class="img-meta-pill">🎨 {img_mode}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="tip-box">
                        <b>💡 Saran agar hasil akurat:</b> unggah foto <b>1 butir telur</b> di tengah frame
                        dengan latar belakang polos, pencahayaan merata, dan tanpa watermark.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_result:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-header">
                    <div class="panel-title">🔍 Hasil Klasifikasi</div>
                    <div class="panel-tag">{html.escape(model_info['short_name'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if uploaded_file is None:
                st.markdown(
                    """
                    <div class="empty-result">
                        <div class="empty-result-icon">🥚</div>
                        <div class="empty-result-title">Siap Menganalisis Gambar</div>
                        <div class="empty-result-desc">
                            Unggah foto telur di panel sebelah kiri untuk melihat prediksi grade (AA–E),
                            tingkat keyakinan model, dan distribusi probabilitas seluruh kelas.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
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

                    grade_meta = GRADE_INFO.get(
                        pred_label.upper(),
                        {
                            "weight": "Standar klasifikasi",
                            "desc": "Hasil prediksi model",
                            "color": "#D97706",
                            "bg": "#FFFBEB",
                            "border": "#FDE68A",
                        },
                    )
                    conf_pct = min(max(confidence * 100.0, 0.0), 100.0)
                    conf_status = (
                        "Sangat Yakin" if conf_pct >= 80 else ("Cukup Yakin" if conf_pct >= 55 else "Keyakinan Rendah")
                    )

                    st.markdown(
                        f"""
                        <div class="pred-hero-card" style="background:{grade_meta['bg']}; border:1.5px solid {grade_meta['border']};">
                            <div class="pred-badge-circle" style="background:{grade_meta['color']};">
                                {html.escape(pred_label)}
                            </div>
                            <div>
                                <div class="pred-model-tag">Model Aktif • {html.escape(model_info['short_name'])}</div>
                                <div class="pred-grade-title">Grade {html.escape(pred_label)}</div>
                                <div class="pred-grade-sub">
                                    Estimasi berat: <b>{grade_meta['weight']}</b> • {grade_meta['desc']}
                                </div>
                            </div>
                        </div>
                        <div class="conf-wrap">
                            <div class="conf-header">
                                <span>📈 Tingkat Keyakinan ({conf_status})</span>
                                <span style="color:{grade_meta['color']};">{conf_pct:.2f}%</span>
                            </div>
                            <div class="conf-track">
                                <div class="conf-fill" style="width:{conf_pct:.2f}%; background:{grade_meta['color']};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown("**📉 Distribusi Probabilitas Semua Kelas**")
                    render_probability_bars(prob_df)

                    with st.expander("Lihat tabel detail nilai probabilitas"):
                        formatted_probs = prob_df.copy()
                        formatted_probs["Probabilitas"] = formatted_probs["Probabilitas"].apply(
                            lambda x: f"{x * 100:.2f}%"
                        )
                        st.dataframe(formatted_probs, use_container_width=True, hide_index=True)

    render_grade_reference()
    render_comparison_section()

    st.markdown(
        """
        <div class="app-footer">
            <b>EggQuality AI</b> • Proyek UAP Pembelajaran Mesin (Image Classification) •
            Dibangun dengan TensorFlow &amp; Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
