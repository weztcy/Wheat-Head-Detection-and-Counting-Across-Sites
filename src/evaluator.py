"""Evaluation engine: COCOeval mAP, count metrics (MAE/RMSE/bias), validation selection, and holdout evaluation."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import nms
from tqdm import tqdm

from src.transforms_and_model import (
    build_detector,
    generate_tile_windows,
    invert_boxes_to_original,
    preprocess_image_v2,
)
from src.utils import ensure_dir, load_json, save_json, sha256_file


def compute_count_metrics(
    gt_counts: list[int], pred_counts: list[int], train_median: float
) -> dict[str, Any]:
    """Compute MAE, RMSE, bias (pred - gt), and constant train-median baseline."""
    n = len(gt_counts)
    if n == 0:
        return {
            "support": 0,
            "mae": "N/A",
            "rmse": "N/A",
            "bias": "N/A",
            "baseline_median_mae": "N/A",
            "baseline_median_rmse": "N/A",
            "baseline_median_bias": "N/A",
        }
    gt = np.asarray(gt_counts, dtype=np.float64)
    pr = np.asarray(pred_counts, dtype=np.float64)
    err = pr - gt
    med_err = float(train_median) - gt
    return {
        "support": int(n),
        "gt_total": int(gt.sum()),
        "pred_total": int(pr.sum()),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "baseline_median_value": float(train_median),
        "baseline_median_mae": round(float(np.mean(np.abs(med_err))), 4),
        "baseline_median_rmse": round(float(np.sqrt(np.mean(med_err**2))), 4),
        "baseline_median_bias": round(float(np.mean(med_err)), 4),
    }


def assign_density_bin(gt_count: int, density_bins: dict[str, Any]) -> str:
    """Assign density bin based on train ground-truth tertile thresholds."""
    q_low = float(density_bins["low_max_inclusive"])
    q_med = float(density_bins["medium_max_inclusive"])
    if gt_count <= q_low:
        return "low"
    if gt_count <= q_med:
        return "medium"
    return "high"


def run_coco_eval(
    coco_gt_path: str | Path,
    detections_coco: list[dict[str, Any]],
    max_dets: list[int],
) -> dict[str, Any]:
    """Run pycocotools COCOeval with explicit maxDets and extract AP metrics + PR curves."""
    coco_gt_dict = load_json(coco_gt_path)
    if len(coco_gt_dict.get("annotations", [])) == 0:
        return {
            "map_50_95": "N/A",
            "ap_50": "N/A",
            "ap_75": "N/A",
            "ap_small": "N/A",
            "ap_medium": "N/A",
            "ap_large": "N/A",
            "ar_max_dets": "N/A",
            "pr_curve": None,
            "reason": "Zero ground-truth annotations in split",
        }

    with redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(coco_gt_path))
        if not detections_coco:
            return {
                "map_50_95": 0.0,
                "ap_50": 0.0,
                "ap_75": 0.0,
                "ap_small": 0.0,
                "ap_medium": 0.0,
                "ap_large": 0.0,
                "ar_max_dets": 0.0,
                "pr_curve": {
                    "recall": [round(i * 0.01, 2) for i in range(101)],
                    "precision_ap50": [0.0] * 101,
                    "precision_map50_95": [0.0] * 101,
                },
            }
        coco_dt = coco_gt.loadRes(detections_coco)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.maxDets = list(max_dets)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    # precision shape: [T=10, R=101, K=1, A=4, M=len(maxDets)]
    prec = coco_eval.eval["precision"]
    m_idx = len(max_dets) - 1
    p_iou50 = prec[0, :, 0, 0, m_idx]
    p_all = prec[:, :, 0, 0, m_idx]
    # pycocotools stats[0] hardcodes maxDets=100; compute mAP50-95 directly at max_dets[m_idx]
    map_50_95_val = float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else -1.0
    # Replace -1 sentinel with 0.0 for curve serialization
    p_iou50_clean = np.where(p_iou50 < 0, 0.0, p_iou50)
    p_all_clean = np.where(p_all < 0, 0.0, p_all).mean(axis=0)

    return {
        "map_50_95": round(map_50_95_val, 4) if map_50_95_val >= 0 else "N/A",
        "ap_50": round(float(stats[1]), 4) if stats[1] >= 0 else "N/A",
        "ap_75": round(float(stats[2]), 4) if stats[2] >= 0 else "N/A",
        "ap_small": round(float(stats[3]), 4) if stats[3] >= 0 else "N/A",
        "ap_medium": round(float(stats[4]), 4) if stats[4] >= 0 else "N/A",
        "ap_large": round(float(stats[5]), 4) if stats[5] >= 0 else "N/A",
        "ar_max_dets": round(float(stats[8]), 4) if stats[8] >= 0 else "N/A",
        "pr_curve": {
            "recall": [round(i * 0.01, 2) for i in range(101)],
            "precision_ap50": [round(float(v), 5) for v in p_iou50_clean],
            "precision_map50_95": [round(float(v), 5) for v in p_all_clean],
        },
    }


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    exp_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Instantiate detector and load checkpoint weights."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_detector(exp_cfg, load_pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


@torch.inference_mode()
def collect_raw_whole_predictions(
    model: torch.nn.Module,
    coco_dict: dict[str, Any],
    device: torch.device,
    input_size: int = 1024,
    pad_value: int = 0,
    pre_score_thresh: float = 0.05,
) -> list[dict[str, Any]]:
    """Run whole-image inference once and retain boxes/scores >= pre_score_thresh."""
    results = []
    for im_entry in tqdm(coco_dict["images"], desc="Whole-image inference", leave=False):
        with Image.open(im_entry["image_path"]) as im:
            import time
            t0 = time.perf_counter()
            img_t, _, meta = preprocess_image_v2(im, target_size=input_size, pad_value=pad_value)
            out = model([img_t.to(device)])[0]
            boxes = invert_boxes_to_original(out["boxes"].detach().cpu(), meta)
            scores = out["scores"].detach().cpu()
            keep = scores >= pre_score_thresh
            ws = boxes[:, 2] - boxes[:, 0]
            hs = boxes[:, 3] - boxes[:, 1]
            keep = keep & (ws >= 1.0) & (hs >= 1.0)
            boxes = boxes[keep]
            scores = scores[keep]
            latency_ms = (time.perf_counter() - t0) * 1000.0
        results.append({
            "image_id": int(im_entry["id"]),
            "unique_id": im_entry["unique_id"],
            "site": im_entry["site"],
            "image_path": im_entry["image_path"],
            "width": im_entry["width"],
            "height": im_entry["height"],
            "gt_count": int(im_entry["valid_box_count"]),
            "boxes_xyxy": boxes,
            "scores": scores,
            "latency_ms": latency_ms,
        })
    return results


@torch.inference_mode()
def collect_raw_tiled_predictions(
    model: torch.nn.Module,
    coco_dict: dict[str, Any],
    device: torch.device,
    tile_size: int = 640,
    overlap_ratio: float = 0.20,
    pad_value: int = 0,
    tile_pre_nms_score_thresh: float = 0.10,
) -> list[dict[str, Any]]:
    """Run tiled inference once per image and retain unmerged global-coord boxes/scores."""
    import time
    results = []
    for im_entry in tqdm(coco_dict["images"], desc="Tiled inference", leave=False):
        with Image.open(im_entry["image_path"]) as im:
            t0 = time.perf_counter()
            rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            windows = generate_tile_windows(orig_w, orig_h, tile_size=tile_size, overlap_ratio=overlap_ratio)
            tile_tensors = []
            tile_metas = []
            for x0, y0, x1, y1 in windows:
                crop = rgb.crop((x0, y0, x1, y1))
                t_img, _, t_meta = preprocess_image_v2(crop, target_size=tile_size, pad_value=pad_value)
                t_meta["offset_x"] = x0
                t_meta["offset_y"] = y0
                tile_tensors.append(t_img.to(device))
                tile_metas.append(t_meta)
            outputs = model(tile_tensors)

            all_boxes = []
            all_scores = []
            for out, t_meta in zip(outputs, tile_metas):
                t_boxes = invert_boxes_to_original(out["boxes"].detach().cpu(), t_meta)
                t_scores = out["scores"].detach().cpu()
                if t_boxes.numel() == 0:
                    continue
                keep = t_scores >= tile_pre_nms_score_thresh
                t_boxes = t_boxes[keep]
                t_scores = t_scores[keep]
                if t_boxes.numel() == 0:
                    continue
                t_boxes[:, [0, 2]] = (t_boxes[:, [0, 2]] + float(t_meta["offset_x"])).clamp(0.0, float(orig_w))
                t_boxes[:, [1, 3]] = (t_boxes[:, [1, 3]] + float(t_meta["offset_y"])).clamp(0.0, float(orig_h))
                ws = t_boxes[:, 2] - t_boxes[:, 0]
                hs = t_boxes[:, 3] - t_boxes[:, 1]
                valid = (ws >= 1.0) & (hs >= 1.0)
                if valid.any():
                    all_boxes.append(t_boxes[valid])
                    all_scores.append(t_scores[valid])

            if all_boxes:
                cat_boxes = torch.cat(all_boxes, dim=0)
                cat_scores = torch.cat(all_scores, dim=0)
            else:
                cat_boxes = torch.zeros((0, 4), dtype=torch.float32)
                cat_scores = torch.zeros((0,), dtype=torch.float32)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        results.append({
            "image_id": int(im_entry["id"]),
            "unique_id": im_entry["unique_id"],
            "site": im_entry["site"],
            "image_path": im_entry["image_path"],
            "width": im_entry["width"],
            "height": im_entry["height"],
            "gt_count": int(im_entry["valid_box_count"]),
            "boxes_xyxy": cat_boxes,
            "scores": cat_scores,
            "latency_ms": latency_ms,
        })
    return results


def _apply_nms_and_threshold(
    raw_items: list[dict[str, Any]],
    nms_iou: float | None,
    score_thresh: float,
    apply_nms: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Apply optional global NMS and score threshold; return COCO detections & per-image records."""
    import time
    coco_dets_full: list[dict[str, Any]] = []
    per_image: list[dict[str, Any]] = []
    extra_nms_ms_total = 0.0

    for item in raw_items:
        boxes = item["boxes_xyxy"]
        scores = item["scores"]
        t0 = time.perf_counter()
        if apply_nms and nms_iou is not None and boxes.numel() > 0:
            keep_idx = nms(boxes, scores, float(nms_iou))
            boxes = boxes[keep_idx]
            scores = scores[keep_idx]
        nms_ms = (time.perf_counter() - t0) * 1000.0 if apply_nms else 0.0
        extra_nms_ms_total += nms_ms

        # Store full post-NMS detections (>=0.05) for standard COCO AP curve
        for b, s in zip(boxes.tolist(), scores.tolist()):
            x1, y1, x2, y2 = b
            coco_dets_full.append({
                "image_id": item["image_id"],
                "category_id": 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(s), 5),
            })

        mask = scores >= score_thresh
        sel_boxes = boxes[mask].tolist()
        sel_scores = scores[mask].tolist()
        per_image.append({
            "image_id": item["image_id"],
            "unique_id": item["unique_id"],
            "site": item["site"],
            "image_path": item["image_path"],
            "gt_count": item["gt_count"],
            "pred_count": len(sel_boxes),
            "error": len(sel_boxes) - item["gt_count"],
            "abs_error": abs(len(sel_boxes) - item["gt_count"]),
            "boxes_xyxy": [[round(v, 2) for v in bx] for bx in sel_boxes],
            "scores": [round(float(sc), 5) for sc in sel_scores],
            "latency_ms": round(item["latency_ms"] + nms_ms, 2),
        })

    mean_latency = float(np.mean([r["latency_ms"] for r in per_image])) if per_image else 0.0
    return coco_dets_full, per_image, round(mean_latency, 2)


def _write_evaluation_bundle(
    out_dir: Path,
    run_id: str,
    checkpoint_path: str,
    checkpoint_sha256: str,
    phase: str,
    split_name: str,
    experiment_name: str,
    operating_point: dict[str, Any],
    coco_gt_path: Path,
    coco_dets_full: list[dict[str, Any]],
    per_image: list[dict[str, Any]],
    mean_latency_ms: float,
    train_median: float,
    density_bins: dict[str, Any],
    max_dets: list[int],
) -> dict[str, Any]:
    """Write metrics.json, per_image_counts.csv, per_slice_metrics.csv, predictions.json."""
    ensure_dir(out_dir)

    # Operating-point COCO detections (filtered by operating score_thresh)
    score_t = float(operating_point["score_threshold"])
    coco_dets_op = [d for d in coco_dets_full if d["score"] >= score_t]

    coco_full = run_coco_eval(coco_gt_path, coco_dets_full, max_dets=max_dets)
    coco_op = run_coco_eval(coco_gt_path, coco_dets_op, max_dets=max_dets)

    gt_counts = [r["gt_count"] for r in per_image]
    pred_counts = [r["pred_count"] for r in per_image]
    count_metrics = compute_count_metrics(gt_counts, pred_counts, train_median)

    # Slice metrics: per density bin and per site
    slice_rows: list[dict[str, Any]] = []
    slice_rows.append({
        "slice_type": "overall",
        "slice_name": split_name,
        **count_metrics,
        "map_50_95_full": coco_full["map_50_95"],
        "ap_50_full": coco_full["ap_50"],
        "map_50_95_op": coco_op["map_50_95"],
        "ap_50_op": coco_op["ap_50"],
        "mean_latency_ms": mean_latency_ms,
    })

    for bname in ["low", "medium", "high"]:
        sub = [r for r in per_image if assign_density_bin(r["gt_count"], density_bins) == bname]
        cm = compute_count_metrics([r["gt_count"] for r in sub], [r["pred_count"] for r in sub], train_median)
        slice_rows.append({
            "slice_type": "density_bin",
            "slice_name": bname,
            **cm,
            "map_50_95_full": "N/A",
            "ap_50_full": "N/A",
            "map_50_95_op": "N/A",
            "ap_50_op": "N/A",
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in sub])), 2) if sub else "N/A",
        })

    for site_name in sorted({r["site"] for r in per_image}):
        sub = [r for r in per_image if r["site"] == site_name]
        cm = compute_count_metrics([r["gt_count"] for r in sub], [r["pred_count"] for r in sub], train_median)
        slice_rows.append({
            "slice_type": "site",
            "slice_name": site_name,
            **cm,
            "map_50_95_full": "N/A",
            "ap_50_full": "N/A",
            "map_50_95_op": "N/A",
            "ap_50_op": "N/A",
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in sub])), 2) if sub else "N/A",
        })

    # Write per_image_counts.csv
    with (out_dir / "per_image_counts.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["unique_id", "site", "density_bin", "gt_count", "pred_count", "error", "abs_error", "latency_ms"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in per_image:
            writer.writerow({
                "unique_id": r["unique_id"],
                "site": r["site"],
                "density_bin": assign_density_bin(r["gt_count"], density_bins),
                "gt_count": r["gt_count"],
                "pred_count": r["pred_count"],
                "error": r["error"],
                "abs_error": r["abs_error"],
                "latency_ms": r["latency_ms"],
            })

    # Write per_slice_metrics.csv
    with (out_dir / "per_slice_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(slice_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in slice_rows:
            writer.writerow(row)

    # Write predictions.json keyed by unique_id
    preds_by_uid = {
        r["unique_id"]: {
            "unique_id": r["unique_id"],
            "site": r["site"],
            "image_path": r["image_path"],
            "gt_count": r["gt_count"],
            "pred_count": r["pred_count"],
            "boxes_xyxy": r["boxes_xyxy"],
            "scores": r["scores"],
            "latency_ms": r["latency_ms"],
        }
        for r in per_image
    }
    save_json(preds_by_uid, out_dir / "predictions.json")

    metrics_payload = {
        "phase": phase,
        "split": split_name,
        "experiment": experiment_name,
        "run_id": run_id,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "operating_point": operating_point,
        "detection_limit_max_dets": max_dets,
        "aggregation_formula": (
            "Pooled image-level aggregation across sites: MAE = (1/N)*sum(|pred_i - gt_i|), "
            "RMSE = sqrt((1/N)*sum((pred_i - gt_i)^2)), Bias = (1/N)*sum(pred_i - gt_i); "
            "AP computed via pycocotools.COCOeval over pooled images."
        ),
        "count_metrics": count_metrics,
        "coco_metrics_full_curve": coco_full,
        "coco_metrics_at_operating_point": coco_op,
        "mean_latency_ms": mean_latency_ms,
        "slices": slice_rows,
    }
    save_json(metrics_payload, out_dir / "metrics.json")
    return metrics_payload


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float]:
    """Sort key: min MAE, max mAP50-95, min latency_ms."""
    mae = float(row["mae"])
    m = row["map_50_95"]
    map_val = float(m) if isinstance(m, (int, float)) else -1.0
    lat = float(row["mean_latency_ms"])
    return (mae, -map_val, lat)


def run_validation_evaluation(cfg: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Compare whole_image vs tiled modes on validation (inrae_1) and freeze protocol.json."""
    prep_dir = Path(cfg["paths"]["prepared_dir"])
    prep_summary = load_json(prep_dir / "prepare_summary.json")
    splits_sha = sha256_file(Path(cfg["paths"]["data_artifacts_dir"]) / "splits.csv")
    if splits_sha != prep_summary["splits_csv_sha256"]:
        raise RuntimeError("splits.csv SHA-256 mismatch with prepare_summary.json")

    run_dir = Path(cfg["paths"]["runs_dir"]) / run_id
    run_cfg = load_json(run_dir / "run_config.json")
    exp_name = run_cfg["experiment"]
    exp_cfg = cfg["experiments"][exp_name]
    ckpt_path = run_dir / "best_checkpoint.pt"
    ckpt_sha = sha256_file(ckpt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, exp_cfg, device)

    val_coco_path = prep_dir / "val_coco.json"
    val_coco = load_json(val_coco_path)
    max_dets = list(cfg["evaluation"]["max_dets"])
    train_median = float(prep_summary["train_median_count"])
    density_bins = prep_summary["density_bins"]

    val_out_root = ensure_dir(Path(cfg["paths"]["evaluation_dir"]) / "validation" / "inrae_1")

    # 1. Whole-image sweep
    whole_cfg = cfg["inference"]["whole_image"]
    raw_whole = collect_raw_whole_predictions(
        model,
        val_coco,
        device,
        input_size=int(cfg["preprocessing"]["input_size"]),
        pad_value=int(cfg["preprocessing"]["pad_value"]),
        pre_score_thresh=float(exp_cfg["box_score_thresh"]),
    )
    whole_sweep = []
    whole_coco_full, _, _ = _apply_nms_and_threshold(raw_whole, nms_iou=None, score_thresh=0.5, apply_nms=False)
    whole_coco_res_full = run_coco_eval(val_coco_path, whole_coco_full, max_dets=max_dets)
    for st in whole_cfg["score_thresholds"]:
        _, per_img, mean_lat = _apply_nms_and_threshold(raw_whole, nms_iou=None, score_thresh=float(st), apply_nms=False)
        cm = compute_count_metrics([r["gt_count"] for r in per_img], [r["pred_count"] for r in per_img], train_median)
        whole_sweep.append({
            "mode": "whole_image",
            "nms_iou": float(exp_cfg["box_nms_thresh"]),
            "score_threshold": float(st),
            "mae": cm["mae"],
            "rmse": cm["rmse"],
            "bias": cm["bias"],
            "map_50_95": whole_coco_res_full["map_50_95"],
            "ap_50": whole_coco_res_full["ap_50"],
            "mean_latency_ms": mean_lat,
        })
    best_whole = min(whole_sweep, key=_selection_key)
    coco_dets_w, per_img_w, lat_w = _apply_nms_and_threshold(
        raw_whole, nms_iou=None, score_thresh=best_whole["score_threshold"], apply_nms=False
    )
    whole_bundle = _write_evaluation_bundle(
        val_out_root / "whole_image",
        run_id,
        ckpt_path.as_posix(),
        ckpt_sha,
        "validation",
        "inrae_1",
        "whole_image",
        best_whole,
        val_coco_path,
        coco_dets_w,
        per_img_w,
        lat_w,
        train_median,
        density_bins,
        max_dets,
    )
    with (val_out_root / "whole_image" / "sweep_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(whole_sweep[0].keys()))
        w.writeheader()
        w.writerows(whole_sweep)

    # 2. Tiled sweep
    tiled_cfg = cfg["inference"]["tiled"]
    raw_tiled = collect_raw_tiled_predictions(
        model,
        val_coco,
        device,
        tile_size=int(tiled_cfg["tile_size"]),
        overlap_ratio=float(tiled_cfg["overlap_ratio"]),
        pad_value=int(cfg["preprocessing"]["pad_value"]),
        tile_pre_nms_score_thresh=float(tiled_cfg["tile_pre_nms_score_thresh"]),
    )
    tiled_sweep = []
    for nms_iou in tiled_cfg["nms_iou_thresholds"]:
        coco_dets_t, _, _ = _apply_nms_and_threshold(raw_tiled, nms_iou=float(nms_iou), score_thresh=0.5, apply_nms=True)
        coco_res_t = run_coco_eval(val_coco_path, coco_dets_t, max_dets=max_dets)
        for st in tiled_cfg["score_thresholds"]:
            _, per_img_t, mean_lat_t = _apply_nms_and_threshold(raw_tiled, nms_iou=float(nms_iou), score_thresh=float(st), apply_nms=True)
            cm_t = compute_count_metrics([r["gt_count"] for r in per_img_t], [r["pred_count"] for r in per_img_t], train_median)
            tiled_sweep.append({
                "mode": "tiled",
                "nms_iou": float(nms_iou),
                "score_threshold": float(st),
                "mae": cm_t["mae"],
                "rmse": cm_t["rmse"],
                "bias": cm_t["bias"],
                "map_50_95": coco_res_t["map_50_95"],
                "ap_50": coco_res_t["ap_50"],
                "mean_latency_ms": mean_lat_t,
            })
    best_tiled = min(tiled_sweep, key=_selection_key)
    coco_dets_t_best, per_img_t_best, lat_t_best = _apply_nms_and_threshold(
        raw_tiled, nms_iou=best_tiled["nms_iou"], score_thresh=best_tiled["score_threshold"], apply_nms=True
    )
    tiled_bundle = _write_evaluation_bundle(
        val_out_root / "tiled",
        run_id,
        ckpt_path.as_posix(),
        ckpt_sha,
        "validation",
        "inrae_1",
        "tiled",
        best_tiled,
        val_coco_path,
        coco_dets_t_best,
        per_img_t_best,
        lat_t_best,
        train_median,
        density_bins,
        max_dets,
    )
    with (val_out_root / "tiled" / "sweep_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tiled_sweep[0].keys()))
        w.writeheader()
        w.writerows(tiled_sweep)

    recommended = min([best_whole, best_tiled], key=_selection_key)["mode"]

    protocol = {
        "project_name": cfg["project"]["name"],
        "seed": int(cfg["project"]["seed"]),
        "splits_csv_path": prep_summary["splits_csv_path"],
        "splits_csv_sha256": prep_summary["splits_csv_sha256"],
        "run_id": run_id,
        "experiment": exp_name,
        "arch": exp_cfg["arch"],
        "weights_source": exp_cfg["weights_source"],
        "checkpoint_path": ckpt_path.as_posix(),
        "checkpoint_sha256": ckpt_sha,
        "validation_split": "inrae_1",
        "holdout_splits": ["rres_1", "usask_1", "combined"],
        "evaluator": cfg["evaluation"],
        "preprocessing": cfg["preprocessing"],
        "train_median_count": train_median,
        "density_bins": density_bins,
        "recommended_mode": recommended,
        "comparators": {
            "whole_image": {
                "mode": "whole_image",
                "input_size": int(cfg["preprocessing"]["input_size"]),
                "pad_value": int(cfg["preprocessing"]["pad_value"]),
                "pre_score_thresh": float(exp_cfg["box_score_thresh"]),
                "nms_iou": float(best_whole["nms_iou"]),
                "score_threshold": float(best_whole["score_threshold"]),
                "validation_mae": best_whole["mae"],
                "validation_map_50_95": whole_bundle["coco_metrics_full_curve"]["map_50_95"],
                "validation_ap_50": whole_bundle["coco_metrics_full_curve"]["ap_50"],
                "validation_latency_ms": lat_w,
            },
            "tiled": {
                "mode": "tiled",
                "tile_size": int(tiled_cfg["tile_size"]),
                "overlap_ratio": float(tiled_cfg["overlap_ratio"]),
                "pad_value": int(cfg["preprocessing"]["pad_value"]),
                "tile_pre_nms_score_thresh": float(tiled_cfg["tile_pre_nms_score_thresh"]),
                "nms_iou": float(best_tiled["nms_iou"]),
                "score_threshold": float(best_tiled["score_threshold"]),
                "validation_mae": best_tiled["mae"],
                "validation_map_50_95": tiled_bundle["coco_metrics_full_curve"]["map_50_95"],
                "validation_ap_50": tiled_bundle["coco_metrics_full_curve"]["ap_50"],
                "validation_latency_ms": lat_t_best,
            },
        },
    }
    protocol_path = Path(cfg["paths"]["evaluation_dir"]) / "protocol.json"
    save_json(protocol, protocol_path)
    save_json(
        {
            "recommended_mode": recommended,
            "whole_image_best": best_whole,
            "tiled_best": best_tiled,
            "protocol_path": protocol_path.as_posix(),
        },
        val_out_root / "comparison_summary.json",
    )
    return protocol


def run_holdout_evaluation(cfg: dict[str, Any], protocol_path: str | Path) -> dict[str, Any]:
    """Evaluate frozen protocol comparators on rres_1, usask_1, combined holdout, and unlabeled samples."""
    protocol = load_json(protocol_path)
    splits_sha = sha256_file(protocol["splits_csv_path"])
    if splits_sha != protocol["splits_csv_sha256"]:
        raise RuntimeError("splits.csv SHA-256 mismatch with protocol.json")

    ckpt_path = Path(protocol["checkpoint_path"])
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != protocol["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint SHA-256 mismatch with protocol.json")

    exp_cfg = cfg["experiments"][protocol["experiment"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, exp_cfg, device)

    prep_dir = Path(cfg["paths"]["prepared_dir"])
    holdout_splits = {
        "rres_1": prep_dir / "holdout_rres_1_coco.json",
        "usask_1": prep_dir / "holdout_usask_1_coco.json",
        "combined": prep_dir / "holdout_coco.json",
    }

    max_dets = list(protocol["evaluator"]["max_dets"])
    train_median = float(protocol["train_median_count"])
    density_bins = protocol["density_bins"]

    summary_results: dict[str, Any] = {}
    for split_name, coco_path in holdout_splits.items():
        coco_dict = load_json(coco_path)
        summary_results[split_name] = {}

        # Whole-image comparator
        w_cfg = protocol["comparators"]["whole_image"]
        raw_w = collect_raw_whole_predictions(
            model,
            coco_dict,
            device,
            input_size=int(w_cfg["input_size"]),
            pad_value=int(w_cfg["pad_value"]),
            pre_score_thresh=float(w_cfg["pre_score_thresh"]),
        )
        dets_w, per_img_w, lat_w = _apply_nms_and_threshold(
            raw_w, nms_iou=None, score_thresh=float(w_cfg["score_threshold"]), apply_nms=False
        )
        out_w = Path(cfg["paths"]["evaluation_dir"]) / "holdout" / split_name / "whole_image"
        summary_results[split_name]["whole_image"] = _write_evaluation_bundle(
            out_w,
            protocol["run_id"],
            ckpt_path.as_posix(),
            ckpt_sha,
            "holdout",
            split_name,
            "whole_image",
            w_cfg,
            coco_path,
            dets_w,
            per_img_w,
            lat_w,
            train_median,
            density_bins,
            max_dets,
        )

        # Tiled comparator
        t_cfg = protocol["comparators"]["tiled"]
        raw_t = collect_raw_tiled_predictions(
            model,
            coco_dict,
            device,
            tile_size=int(t_cfg["tile_size"]),
            overlap_ratio=float(t_cfg["overlap_ratio"]),
            pad_value=int(t_cfg["pad_value"]),
            tile_pre_nms_score_thresh=float(t_cfg["tile_pre_nms_score_thresh"]),
        )
        dets_t, per_img_t, lat_t = _apply_nms_and_threshold(
            raw_t, nms_iou=float(t_cfg["nms_iou"]), score_thresh=float(t_cfg["score_threshold"]), apply_nms=True
        )
        out_t = Path(cfg["paths"]["evaluation_dir"]) / "holdout" / split_name / "tiled"
        summary_results[split_name]["tiled"] = _write_evaluation_bundle(
            out_t,
            protocol["run_id"],
            ckpt_path.as_posix(),
            ckpt_sha,
            "holdout",
            split_name,
            "tiled",
            t_cfg,
            coco_path,
            dets_t,
            per_img_t,
            lat_t,
            train_median,
            density_bins,
            max_dets,
        )

    # Qualitative inference on unlabeled images (4 per site across nau_1, uq_1, utokyo_1, utokyo_2)
    unlabeled_idx = load_json(prep_dir / "unlabeled_index.json")
    rec_mode = protocol["recommended_mode"]
    rec_cfg = protocol["comparators"][rec_mode]
    qual_dir = ensure_dir(Path(cfg["paths"]["evaluation_dir"]) / "qualitative_unlabeled")
    qual_results = []
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in unlabeled_idx:
        by_site[item["site"]].append(item)

    for site_name in sorted(by_site.keys()):
        for item in by_site[site_name][:4]:
            with Image.open(item["image_path"]) as im:
                if rec_mode == "tiled":
                    from src.transforms_and_model import predict_tiled_image_raw
                    raw = predict_tiled_image_raw(
                        model,
                        im,
                        device,
                        tile_size=int(rec_cfg["tile_size"]),
                        overlap_ratio=float(rec_cfg["overlap_ratio"]),
                        pad_value=int(rec_cfg["pad_value"]),
                        tile_pre_nms_score_thresh=float(rec_cfg["tile_pre_nms_score_thresh"]),
                        global_nms_iou=float(rec_cfg["nms_iou"]),
                    )
                else:
                    from src.transforms_and_model import predict_whole_image_raw
                    raw = predict_whole_image_raw(
                        model,
                        im,
                        device,
                        input_size=int(rec_cfg["input_size"]),
                        pad_value=int(rec_cfg["pad_value"]),
                        pre_score_thresh=float(rec_cfg["pre_score_thresh"]),
                    )
                st = float(rec_cfg["score_threshold"])
                boxes = [b for b, s in zip(raw["boxes_xyxy"], raw["scores"]) if s >= st]
                scores = [s for s in raw["scores"] if s >= st]

                vis = im.convert("RGB").copy()
                draw = ImageDraw.Draw(vis)
                for x1, y1, x2, y2 in boxes:
                    draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 118), width=2)
                ov_path = qual_dir / f"{site_name}_{Path(item['file_name'] if 'file_name' in item else item['image_path']).stem}_overlay.png"
                vis.save(ov_path)

            qual_results.append({
                "unique_id": item["unique_id"],
                "site": site_name,
                "image_path": item["image_path"],
                "qualitative_only": True,
                "mode": rec_mode,
                "pred_count": len(boxes),
                "boxes_xyxy": [[round(v, 2) for v in b] for b in boxes],
                "scores": [round(float(s), 5) for s in scores],
                "overlay_path": ov_path.as_posix(),
            })

    save_json(qual_results, qual_dir / "qualitative_predictions.json")
    save_json(summary_results, Path(cfg["paths"]["evaluation_dir"]) / "holdout" / "holdout_summary.json")
    return summary_results
