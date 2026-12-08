"""Page 3: Audit Data & Contoh Lapang."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from shared import PROJECT_ROOT, load_json_safe


def render_page() -> None:
    st.markdown("# Audit Data & Contoh Lapang")

    audit = load_json_safe("artifacts/data/audit.json")
    totals = audit.get("totals", {})
    site_stats = audit.get("summary", {}).get("site_stats", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gambar Berlabel Valid", f"{int(totals.get('labeled_images_valid', 0)):,}")
    m2.metric("Total Box Valid", f"{int(totals.get('total_valid_boxes', 0)):,}")
    m3.metric("Negatif Tervalidasi (arvalis_3)", f"{int(totals.get('validated_negative_images', 0)):,}")
    m4.metric("Gambar Tanpa Label (Kualitatif)", f"{int(totals.get('unlabeled_qualitative_images', 0)):,}")

    st.markdown("### Inventaris Per Lokasi")
    if site_stats:
        inv_rows = []
        for site, info in site_stats.items():
            split_name = str(info.get("split", ""))
            dims = info.get("dimensions", {})
            dim_str = ", ".join(dims.keys()) if isinstance(dims, dict) and dims else "1024x1024"
            is_unlabeled = split_name == "unlabeled"
            inv_rows.append(
                {
                    "Site": site,
                    "Split": split_name,
                    "Images": int(info.get("valid_images", 0)),
                    "Valid Boxes": "N/A (unlabeled)" if is_unlabeled else str(int(info.get("valid_boxes", 0))),
                    "Negatives": int(info.get("validated_negative_images", 0)),
                    "Dimensions": dim_str,
                }
            )
        st.dataframe(
            pd.DataFrame(inv_rows),
            width="stretch",
            hide_index=True,
            height=min(460, 35 * (len(inv_rows) + 1) + 8),
        )

    fig_dir = PROJECT_ROOT / "figures"
    figs = [
        ("01_site_coverage.png", "Cakupan Gambar & Box per Lokasi"),
        ("02_wheat_heads_per_image.png", "Distribusi Jumlah Malai per Gambar & Kelompok Kepadatan"),
        ("06_field_examples.png", "Contoh Lapang: Ground Truth vs Whole-Image vs Tiled"),
    ]
    for fname, cap in figs:
        fpath = fig_dir / fname
        if fpath.exists():
            st.image(str(fpath), caption=cap, width="stretch")

    st.markdown("### Verifikasi Visual Sampel Negatif ( `arvalis_3` )")
    neg_path = PROJECT_ROOT / "artifacts" / "data" / "arvalis_3_negative_samples.png"
    if neg_path.exists():
        st.image(
            str(neg_path),
            caption="Sampel arvalis_3 tanpa malai gandum (tanah/jerami/gulma)",
            width="stretch",
        )
