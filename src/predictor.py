"""CLI inference engine supporting single image, mixed folder, error handling, and empty outputs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from src.evaluator import load_model_from_checkpoint
from src.transforms_and_model import predict_tiled_image_raw, predict_whole_image_raw
from src.utils import ensure_dir, load_json, save_json, sha256_file

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _infer_site_from_path(p: Path, known_sites: set[str], unlabeled_sites: set[str]) -> tuple[str | None, bool]:
    """Infer site name from parent directory if it matches a known dataset site."""
    for part in p.parts:
        if part in known_sites:
            return part, part in unlabeled_sites
    return None, True


def _draw_overlay(img_pil: Image.Image, boxes_xyxy: list[list[float]], scores: list[float]) -> Image.Image:
    vis = img_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    for (x1, y1, x2, y2), sc in zip(boxes_xyxy, scores):
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 118), width=2)
    return vis


def run_predict(
    cfg: dict[str, Any],
    protocol_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
    mode_override: str | None = None,
    score_thresh_override: float | None = None,
) -> dict[str, Any]:
    """Run inference on a single image or folder and write overlays, JSONs, and CSV summary."""
    protocol = load_json(protocol_path)
    ckpt_path = Path(protocol["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if sha256_file(ckpt_path) != protocol["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint SHA-256 does not match protocol.json")

    mode = mode_override or protocol["recommended_mode"]
    mode_cfg = protocol["comparators"][mode]
    score_thresh = float(score_thresh_override if score_thresh_override is not None else mode_cfg["score_threshold"])

    in_p = Path(input_path)
    out_root = ensure_dir(output_dir)
    if not in_p.exists():
        err_msg = f"Input path not found: {input_path}"
        save_json({"status": "error", "error": err_msg, "input": str(input_path)}, out_root / "error.json")
        return {"status": "error", "exit_code": 2, "error": err_msg, "results": []}

    exp_cfg = cfg["experiments"][protocol["experiment"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, exp_cfg, device)

    known_sites = set(
        cfg["data"]["sites"]["train"]
        + cfg["data"]["sites"]["validation"]
        + cfg["data"]["sites"]["holdout"]
        + cfg["data"]["sites"]["unlabeled"]
    )
    unlabeled_sites = set(cfg["data"]["sites"]["unlabeled"])

    if in_p.is_file():
        files = [in_p]
        is_folder = False
    else:
        files = sorted([f for f in in_p.rglob("*") if f.is_file()])
        is_folder = True

    overlays_dir = ensure_dir(out_root / "overlays")
    json_dir = ensure_dir(out_root / "json")

    summary_rows: list[dict[str, Any]] = []
    for idx, fpath in enumerate(files):
        ext = fpath.suffix.lower()
        site_name, is_qual = _infer_site_from_path(fpath, known_sites, unlabeled_sites)
        rel_tag = fpath.relative_to(in_p).as_posix() if is_folder else fpath.name
        safe_stem = rel_tag.replace("/", "__").replace("\\", "__")
        safe_stem = f"{idx:04d}_{Path(safe_stem).stem}"

        if ext not in SUPPORTED_EXTS:
            summary_rows.append({
                "input_file": fpath.as_posix(),
                "status": "error_unsupported_format",
                "error": f"Unsupported file extension: {ext}",
                "site": site_name or "unknown",
                "qualitative_only": is_qual,
                "count": "",
                "latency_ms": "",
                "json_output": "",
                "overlay_output": "",
            })
            continue

        try:
            with Image.open(fpath) as im:
                im.load()
                orig_w, orig_h = im.size
                if mode == "tiled":
                    raw = predict_tiled_image_raw(
                        model,
                        im,
                        device,
                        tile_size=int(mode_cfg["tile_size"]),
                        overlap_ratio=float(mode_cfg["overlap_ratio"]),
                        pad_value=int(mode_cfg["pad_value"]),
                        tile_pre_nms_score_thresh=float(mode_cfg["tile_pre_nms_score_thresh"]),
                        global_nms_iou=float(mode_cfg["nms_iou"]),
                    )
                else:
                    raw = predict_whole_image_raw(
                        model,
                        im,
                        device,
                        input_size=int(mode_cfg["input_size"]),
                        pad_value=int(mode_cfg["pad_value"]),
                        pre_score_thresh=float(mode_cfg["pre_score_thresh"]),
                    )

                filt_boxes = []
                filt_scores = []
                for b, s in zip(raw["boxes_xyxy"], raw["scores"]):
                    if float(s) >= score_thresh:
                        filt_boxes.append([round(float(v), 2) for v in b])
                        filt_scores.append(round(float(s), 5))

                # Explicit consistency check: count == len(boxes)
                count = len(filt_boxes)
                assert count == len(filt_scores)

                vis = _draw_overlay(im, filt_boxes, filt_scores)
                ov_path = overlays_dir / f"{safe_stem}_overlay.png"
                vis.save(ov_path)

                pred_payload = {
                    "input_file": fpath.as_posix(),
                    "image_width": orig_w,
                    "image_height": orig_h,
                    "site": site_name,
                    "qualitative_only": is_qual,
                    "mode": mode,
                    "score_threshold": score_thresh,
                    "nms_iou": float(mode_cfg["nms_iou"]),
                    "count": count,
                    "boxes_xyxy": filt_boxes,
                    "boxes_coco": [
                        [round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2), round(b[3] - b[1], 2)]
                        for b in filt_boxes
                    ],
                    "scores": filt_scores,
                    "latency_ms": round(float(raw["latency_ms"]), 2),
                }
                js_path = json_dir / f"{safe_stem}.json"
                save_json(pred_payload, js_path)

                summary_rows.append({
                    "input_file": fpath.as_posix(),
                    "status": "ok",
                    "error": "",
                    "site": site_name or "unknown",
                    "qualitative_only": is_qual,
                    "count": count,
                    "latency_ms": round(float(raw["latency_ms"]), 2),
                    "json_output": js_path.as_posix(),
                    "overlay_output": ov_path.as_posix(),
                })
        except Exception as exc:
            summary_rows.append({
                "input_file": fpath.as_posix(),
                "status": "error_corrupt_image",
                "error": str(exc),
                "site": site_name or "unknown",
                "qualitative_only": is_qual,
                "count": "",
                "latency_ms": "",
                "json_output": "",
                "overlay_output": "",
            })

    if summary_rows:
        csv_path = out_root / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    ok_count = sum(1 for r in summary_rows if r["status"] == "ok")
    err_count = len(summary_rows) - ok_count
    manifest = {
        "status": "ok" if ok_count > 0 else "error",
        "exit_code": 0 if ok_count > 0 else 1,
        "input": str(input_path),
        "mode": mode,
        "score_threshold": score_thresh,
        "total_files": len(summary_rows),
        "ok_files": ok_count,
        "error_files": err_count,
        "summary_csv": (out_root / "summary.csv").as_posix() if summary_rows else "",
        "results": summary_rows,
    }
    save_json(manifest, out_root / "prediction_manifest.json")
    return manifest
