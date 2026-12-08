"""Page 1: Deteksi & Hitung Malai Gandum (wheat_head)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from shared import (
    PROJECT_ROOT,
    load_cached_detector,
    load_sample_catalog,
    pil_to_png_bytes,
)
from src.transforms_and_model import predict_tiled_image_raw, predict_whole_image_raw


def _draw_green_boxes(img_pil: Image.Image, boxes_xyxy: list[list[float]]) -> Image.Image:
    vis = img_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    for x1, y1, x2, y2 in boxes_xyxy:
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 118), width=2)
    return vis


def _plot_score_histogram(scores: list[float], score_thresh: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 2.8), facecolor="#0E1117")
    ax.set_facecolor("#161B26")
    bin_start = max(0.0, float(np.floor((score_thresh - 0.02) / 0.02 + 1e-9) * 0.02))
    n_edges = max(10, int(round((1.0 - bin_start) / 0.02)) + 1)
    bins = np.linspace(bin_start, 1.0, n_edges)
    ax.hist(scores, bins=bins, color="#00E676", edgecolor="#0E1117", linewidth=1.0)
    ax.set_title("Distribusi Confidence Box Terpilih", color="#F3F4F6", fontsize=12, pad=10)
    ax.set_xlabel("Confidence Score", color="#CBD5E1", fontsize=10)
    ax.set_ylabel("Jumlah Box", color="#CBD5E1", fontsize=10)
    ax.tick_params(colors="#CBD5E1", labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#334155")
    ax.grid(axis="y", color="#334155", alpha=0.35, linestyle="--")
    fig.tight_layout()
    return fig


def render_page(mode: str, score_thresh: float, tiled_nms_iou: float) -> None:
    st.markdown("# Deteksi & Hitung Malai Gandum ( `wheat_head` )")
    st.markdown(
        "Unggah foto petak gandum atau pilih sampel lokal untuk melokalisasi malai, "
        "menghitung total, dan mengunduh overlay serta JSON hasil menggunakan checkpoint & "
        "preprocessing terverifikasi."
    )

    model, protocol, device = load_cached_detector()
    catalog = load_sample_catalog()
    labels = [item["label"] for item in catalog]

    c_up, c_sel = st.columns(2)
    with c_up:
        uploaded = st.file_uploader(
            "Unggah Foto Petak (PNG/JPG/BMP/TIFF/WEBP)",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            help="Gambar diproses pada resolusi asli menggunakan letterbox 1024×1024.",
        )
    with c_sel:
        selected_label = st.selectbox(
            "Atau Pilih Sampel Lokal",
            options=labels if labels else ["Tidak ada sampel lokal"],
            index=0,
        )

    img_pil: Image.Image | None = None
    input_rel = ""

    if uploaded is not None:
        try:
            img_pil = Image.open(uploaded).convert("RGB")
            input_rel = uploaded.name
        except Exception as exc:
            st.error(f"Gagal membaca gambar unggahan: {exc}")
            return
    elif catalog:
        chosen = next((item for item in catalog if item["label"] == selected_label), catalog[0])
        img_path = Path(chosen["abs_path"])
        try:
            img_pil = Image.open(img_path).convert("RGB")
            input_rel = chosen["rel_path"]
        except Exception as exc:
            st.error(f"Gagal membuka sampel lokal: {exc}")
            return

    if img_pil is None:
        st.warning("Unggah gambar atau pastikan sampel dataset lokal tersedia.")
        return

    orig_w, orig_h = img_pil.size
    mode_cfg = protocol["comparators"][mode]

    if mode == "tiled":
        raw = predict_tiled_image_raw(
            model,
            img_pil,
            device,
            tile_size=int(mode_cfg["tile_size"]),
            overlap_ratio=float(mode_cfg["overlap_ratio"]),
            pad_value=int(mode_cfg["pad_value"]),
            tile_pre_nms_score_thresh=float(mode_cfg["tile_pre_nms_score_thresh"]),
            global_nms_iou=float(tiled_nms_iou),
        )
    else:
        raw = predict_whole_image_raw(
            model,
            img_pil,
            device,
            input_size=int(mode_cfg["input_size"]),
            pad_value=int(mode_cfg["pad_value"]),
            pre_score_thresh=float(mode_cfg["pre_score_thresh"]),
        )

    filt_boxes: list[list[float]] = []
    filt_scores: list[float] = []
    for b, s in zip(raw["boxes_xyxy"], raw["scores"]):
        if float(s) >= score_thresh:
            filt_boxes.append([round(float(v), 2) for v in b])
            filt_scores.append(round(float(s), 5))

    count = len(filt_boxes)
    mean_conf = f"{float(np.mean(filt_scores)):.3f}" if filt_scores else "N/A"
    latency_ms = float(raw["latency_ms"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Malai Terdeteksi", f"{count}")
    m2.metric("Rata-rata Confidence", mean_conf)
    m3.metric("Latensi Inferensi", f"{latency_ms:.1f} ms")
    m4.metric("Dimensi Asli", f"{orig_w} × {orig_h}")

    overlay_pil = _draw_green_boxes(img_pil, filt_boxes)

    col_orig, col_ov = st.columns(2)
    with col_orig:
        st.markdown("### Gambar Asli")
        st.image(img_pil, caption=f"Input: {input_rel}", width="stretch")
    with col_ov:
        st.markdown("### Overlay Deteksi")
        st.image(
            overlay_pil,
            caption=f"Mode: {mode} | Threshold: {score_thresh:.2f} | Hitungan: {count}",
            width="stretch",
        )

    if filt_scores:
        fig = _plot_score_histogram(filt_scores, score_thresh=score_thresh)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("Tidak ada bounding box di atas threshold saat ini (0 deteksi).")

    stem = Path(input_rel).stem
    overlay_bytes = pil_to_png_bytes(overlay_pil)
    payload = {
        "input_file": input_rel,
        "image_width": orig_w,
        "image_height": orig_h,
        "mode": mode,
        "score_threshold": score_thresh,
        "nms_iou": float(tiled_nms_iou if mode == "tiled" else mode_cfg["nms_iou"]),
        "count": count,
        "boxes_xyxy": filt_boxes,
        "scores": filt_scores,
        "latency_ms": round(latency_ms, 2),
    }
    json_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Unduh Overlay PNG",
            data=overlay_bytes,
            file_name=f"{stem}_{mode}_overlay.png",
            mime="image/png",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Unduh Hasil JSON",
            data=json_bytes,
            file_name=f"{stem}_{mode}_predictions.json",
            mime="application/json",
            width="stretch",
        )
