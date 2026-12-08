"""Shared paths, CSS, artifact loaders, and cached Faster R-CNN model."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import load_model_from_checkpoint
from src.utils import load_config, load_json


def resolve_artifact_path(raw_path: str | Path) -> Path:
    """Resolve paths relative to PROJECT_ROOT, stripping legacy 'outputs/' prefixes."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    direct = PROJECT_ROOT / p
    if direct.exists():
        return direct
    parts = p.parts
    if parts and parts[0] == "outputs":
        if len(parts) >= 2 and parts[1] == "visualizations":
            fig_candidate = PROJECT_ROOT / "figures" / Path(*parts[2:])
            if fig_candidate.exists():
                return fig_candidate
        stripped = PROJECT_ROOT / Path(*parts[1:])
        if stripped.exists():
            return stripped
        return stripped
    return direct


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        div[data-testid="stMetric"] {
            background: rgba(22, 27, 38, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_project_config() -> dict[str, Any]:
    return load_config(PROJECT_ROOT / "configs" / "project.yaml")


@st.cache_data(show_spinner=False)
def load_protocol() -> dict[str, Any]:
    return load_json(PROJECT_ROOT / "artifacts" / "evaluation" / "protocol.json")


@st.cache_data(show_spinner=False)
def load_json_safe(rel_path: str) -> dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return {}
    return load_json(p)


@st.cache_resource(show_spinner="Memuat model Faster R-CNN ResNet50-FPN v2...")
def load_cached_detector() -> tuple[torch.nn.Module, dict[str, Any], torch.device]:
    protocol = load_protocol()
    cfg = load_project_config()
    exp_name = str(protocol.get("experiment", "baseline"))
    exp_cfg = cfg["experiments"][exp_name]

    ckpt_path = resolve_artifact_path(protocol["checkpoint_path"])
    if not ckpt_path.exists():
        run_id = str(protocol.get("run_id", "baseline-01"))
        ckpt_path = PROJECT_ROOT / "artifacts" / "runs" / run_id / "best_checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, exp_cfg, device)
    return model, protocol, device


@st.cache_data(show_spinner=False)
def load_sample_catalog() -> list[dict[str, str]]:
    raw_base = PROJECT_ROOT / "dataset" / "raw" / "global-wheat-codalab-official"
    candidates = [
        ("Holdout rres_1 (Dense Sample)", "dataset/raw/global-wheat-codalab-official/rres_1/00256898-dfb4-4e77-a205-938da0ce1821.png"),
        ("Holdout rres_1 (Dense Canopy Success)", "dataset/raw/global-wheat-codalab-official/rres_1/1370b7d2-0f0c-4009-b00b-cb4f296db052.png"),
        ("Holdout usask_1 (Cross-Site Sample)", "dataset/raw/global-wheat-codalab-official/usask_1/13dab944-fe23-4101-8bee-e4278a7e9f81.png"),
        ("Train arvalis_1 (Sample)", "dataset/raw/global-wheat-codalab-official/arvalis_1/00ac89bb-a4e6-444a-92e5-4ec5243de209.png"),
        ("Train arvalis_3 (Validated Negative)", "dataset/raw/global-wheat-codalab-official/arvalis_3/acd5b676-7004-48cd-ac12-2390ca942afc.png"),
    ]
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for label, rel in candidates:
        p = PROJECT_ROOT / rel
        if p.exists():
            out.append({"label": label, "rel_path": rel, "abs_path": str(p)})
            seen.add(rel)

    # Add one sample from inrae_1 and uq_1 if available
    for site, tag in [("inrae_1", "Validation inrae_1 (Sample)"), ("uq_1", "Unlabeled uq_1 (Qualitative)")]:
        site_dir = raw_base / site
        if site_dir.exists():
            files = sorted(site_dir.glob("*.png"))
            if files:
                rel = files[0].relative_to(PROJECT_ROOT).as_posix()
                if rel not in seen:
                    out.append({"label": tag, "rel_path": rel, "abs_path": str(files[0])})
                    seen.add(rel)
    return out


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
