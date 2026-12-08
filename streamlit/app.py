"""Streamlit entrypoint for Wheat Head Detection and Counting Across Sites."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STREAMLIT_DIR = Path(__file__).resolve().parent
for p in (str(PROJECT_ROOT), str(STREAMLIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

st.set_page_config(
    page_title="Wheat Head Detection and Counting Across Sites",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

from shared import inject_custom_css, load_protocol
from views.audit import render_page as render_audit
from views.deteksi import render_page as render_deteksi
from views.evaluasi import render_page as render_evaluasi

inject_custom_css()
protocol = load_protocol()
run_id = str(protocol.get("run_id", "baseline-01"))
rec_mode = str(protocol.get("recommended_mode", "whole_image"))
default_thr = float(protocol.get("comparators", {}).get(rec_mode, {}).get("score_threshold", 0.70))
default_tiled_iou = float(protocol.get("comparators", {}).get("tiled", {}).get("nms_iou", 0.40))

with st.sidebar:
    st.markdown("### Navigasi")
    page = st.radio(
        "Pilih Halaman",
        options=[
            "Deteksi & Hitung",
            "Evaluasi Lintas Lokasi",
            "Audit Data & Contoh Lapang",
        ],
        index=0,
    )
    st.divider()
    st.caption(f"Checkpoint: `{run_id}` Mode Default:\n`{rec_mode}`")

    if page == "Deteksi & Hitung":
        st.divider()
        st.markdown("### Pengaturan Inferensi")
        mode = st.radio(
            "Mode Inferensi",
            options=["whole_image", "tiled"],
            index=0 if rec_mode == "whole_image" else 1,
            help="whole_image (1024×1024) direkomendasikan; tiled (640×640) untuk perbandingan kanopi sangat rapat.",
        )
        score_thresh = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=default_thr,
            step=0.05,
        )
        tiled_nms_iou = st.slider(
            "Global NMS IoU (Tiled)",
            min_value=0.10,
            max_value=0.90,
            value=default_tiled_iou,
            step=0.05,
            disabled=(mode != "tiled"),
        )
    else:
        mode = rec_mode
        score_thresh = default_thr
        tiled_nms_iou = default_tiled_iou

if page == "Deteksi & Hitung":
    render_deteksi(mode=mode, score_thresh=score_thresh, tiled_nms_iou=tiled_nms_iou)
elif page == "Evaluasi Lintas Lokasi":
    render_evaluasi()
else:
    render_audit()
