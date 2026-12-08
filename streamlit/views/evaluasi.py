"""Page 2: Evaluasi Lintas Lokasi & Perbandingan Mode."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from shared import PROJECT_ROOT, load_json_safe, load_protocol


def render_page() -> None:
    st.markdown("# Evaluasi Lintas Lokasi & Perbandingan Mode")

    protocol = load_protocol()
    run_id = str(protocol.get("run_id", "baseline-01"))
    arch = str(protocol.get("arch", "fasterrcnn_resnet50_fpn_v2"))
    rec_mode = str(protocol.get("recommended_mode", "whole_image"))
    train_med = float(protocol.get("train_median_count", 45.0))

    st.markdown(
        f"**Run Terpilih:** `{run_id}` | **Arsitektur:** `{arch}` | "
        f"**Mode Rekomendasi:** `{rec_mode}` | **Median Train:** `{train_med:.1f}` malai/gambar"
    )

    val_whole = load_json_safe("artifacts/evaluation/validation/inrae_1/whole_image/metrics.json")
    val_tiled = load_json_safe("artifacts/evaluation/validation/inrae_1/tiled/metrics.json")
    holdout_summary = load_json_safe("artifacts/evaluation/holdout/holdout_summary.json")

    rows: list[dict[str, str | int]] = []

    def _fmt(val: object) -> str:
        if isinstance(val, (int, float)):
            return f"{float(val):.4f}"
        return str(val)

    for mode_name, m_obj in [("whole_image", val_whole), ("tiled", val_tiled)]:
        if not m_obj:
            continue
        cm = m_obj.get("count_metrics", {})
        coco = m_obj.get("coco_metrics_full_curve", {})
        op = m_obj.get("operating_point", {})
        rows.append(
            {
                "Phase": "Validation",
                "Split": "inrae_1",
                "Mode": mode_name,
                "Support": int(cm.get("support", 0)),
                "mAP50-95": _fmt(coco.get("map_50_95", "-")),
                "AP50": _fmt(coco.get("ap_50", "-")),
                "MAE": _fmt(cm.get("mae", "-")),
                "RMSE": _fmt(cm.get("rmse", "-")),
                "Bias (Pred-GT)": _fmt(cm.get("bias", "-")),
                "Median Baseline MAE": _fmt(cm.get("baseline_median_mae", "-")),
                "Latency (ms/img)": _fmt(op.get("mean_latency_ms", 0.0)),
            }
        )

    for split_key in ["rres_1", "usask_1", "combined"]:
        if split_key not in holdout_summary:
            continue
        for mode_name in ["whole_image", "tiled"]:
            entry = holdout_summary[split_key].get(mode_name)
            if not entry:
                continue
            cm = entry.get("count_metrics", {})
            coco = entry.get("coco_metrics_full_curve", {})
            rows.append(
                {
                    "Phase": "Holdout",
                    "Split": split_key,
                    "Mode": mode_name,
                    "Support": int(cm.get("support", 0)),
                    "mAP50-95": _fmt(coco.get("map_50_95", "-")),
                    "AP50": _fmt(coco.get("ap_50", "-")),
                    "MAE": _fmt(cm.get("mae", "-")),
                    "RMSE": _fmt(cm.get("rmse", "-")),
                    "Bias (Pred-GT)": _fmt(cm.get("bias", "-")),
                    "Median Baseline MAE": _fmt(cm.get("baseline_median_mae", "-")),
                    "Latency (ms/img)": _fmt(entry.get("mean_latency_ms", 0.0)),
                }
            )

    st.markdown("### Ringkasan Metrik Validation & Holdout")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("### Visualisasi Evaluasi Utama")
    fig_dir = PROJECT_ROOT / "figures"
    figs = [
        ("03_training_and_precision_recall.png", "Kurva Training & Precision-Recall"),
        ("04_actual_vs_predicted_count.png", "Scatter Aktual vs Prediksi (Holdout)"),
        ("05_count_error_by_site.png", "MAE & Bias per Lokasi vs Median Train"),
    ]
    for fname, cap in figs:
        fpath = fig_dir / fname
        if fpath.exists():
            st.image(str(fpath), caption=cap, width="stretch")
