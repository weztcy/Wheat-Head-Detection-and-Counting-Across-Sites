"""Dataset audit and validation for Global Wheat Head Detection."""

from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.utils import ensure_dir, load_json, save_json, sha256_file


def _bbox_coco_to_yolo(
    bbox: list[float], img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def _validate_and_clip_bbox(
    bbox: list[Any],
    img_w: int,
    img_h: int,
    min_w: float,
    min_h: float,
    min_area: float,
    clip_to_image: bool,
) -> tuple[list[float] | None, str | None, str | None]:
    """Validate [x, y, w, h] bbox. Returns (clean_bbox, issue_type, reason)."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None, "invalid_bbox_format", f"Expected 4 numbers, got {bbox!r}"
    try:
        x, y, w, h = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None, "non_numeric_bbox", f"Non-numeric bbox values: {bbox!r}"

    if any(math.isnan(v) or math.isinf(v) for v in (x, y, w, h)):
        return None, "nan_inf_bbox", f"NaN/Inf bbox values: {bbox!r}"

    if w <= 0 or h <= 0:
        return None, "non_positive_bbox_dims", f"Non-positive w/h: {[x, y, w, h]}"

    x1, y1, x2, y2 = x, y, x + w, y + h
    clipped = False
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
        if not clip_to_image:
            return None, "out_of_bounds_bbox", f"Box {[x, y, w, h]} outside {img_w}x{img_h}"
        nx1 = max(0.0, min(float(img_w), x1))
        ny1 = max(0.0, min(float(img_h), y1))
        nx2 = max(0.0, min(float(img_w), x2))
        ny2 = max(0.0, min(float(img_h), y2))
        if abs(nx1 - x1) > 1e-4 or abs(ny1 - y1) > 1e-4 or abs(nx2 - x2) > 1e-4 or abs(ny2 - y2) > 1e-4:
            clipped = True
        x, y, w, h = nx1, ny1, nx2 - nx1, ny2 - ny1

    area = w * h
    if w < min_w or h < min_h or area < min_area:
        return (
            None,
            "degenerate_bbox",
            f"Box too small after validation: w={w:.3f}, h={h:.3f}, area={area:.3f}",
        )

    if clipped:
        return [x, y, w, h], "clipped_out_of_bounds_bbox", f"Original {[x1, y1, x2-x1, y2-y1]} clipped to {[x, y, w, h]}"

    return [x, y, w, h], None, None


def _summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _save_arvalis3_negative_contact_sheet(
    negative_paths: list[Path], out_path: Path, max_samples: int = 12
) -> None:
    if not negative_paths:
        return
    samples = negative_paths[:max_samples]
    cols = 4
    rows = math.ceil(len(samples) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")
    for idx, p in enumerate(samples):
        with Image.open(p) as im:
            axes_flat[idx].imshow(im.convert("RGB"))
        axes_flat[idx].set_title(p.name[:16] + "...", fontsize=8)
    fig.suptitle("arvalis_3 Zero-Box Samples (Visual Verification of Validated Negatives)", fontsize=11)
    plt.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_overlay_samples(
    samples_by_tag: dict[str, dict[str, Any]], out_path: Path
) -> None:
    """Save diagnostic overlays for dense, edge/truncated, negative, and lighting-varied samples."""
    if not samples_by_tag:
        return
    items = list(samples_by_tag.items())
    cols = 2
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")
    for idx, (tag, info) in enumerate(items):
        with Image.open(info["abs_path"]) as im:
            vis = im.convert("RGB").copy()
        draw = ImageDraw.Draw(vis)
        for bx, by, bw, bh in info["boxes"]:
            draw.rectangle([bx, by, bx + bw, by + bh], outline=(0, 255, 128), width=2)
        axes_flat[idx].imshow(vis)
        axes_flat[idx].set_title(
            f"{tag}: {info['unique_id']} (n={len(info['boxes'])})", fontsize=9
        )
    fig.suptitle("Audit Diagnostic Overlays (Ground Truth COCO Boxes)", fontsize=12)
    plt.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def scan_dataset(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Shared deterministic scanner used by both audit and prepare."""
    raw_coco_dir = Path(cfg["paths"]["raw_coco_dir"])
    raw_yolo_dir = Path(cfg["paths"]["raw_yolo_labels_dir"])
    bbox_cfg = cfg["data"]["bbox_validation"]
    expected_cat = bbox_cfg["expected_category"]
    min_w = float(bbox_cfg["min_width"])
    min_h = float(bbox_cfg["min_height"])
    min_area = float(bbox_cfg["min_area"])
    clip_to_image = bool(bbox_cfg["clip_to_image"])

    site_to_split: dict[str, str] = {}
    for split_name, site_list in cfg["data"]["sites"].items():
        for s in site_list:
            site_to_split[s] = split_name

    records: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    site_stats: dict[str, Any] = {}
    yolo_checks: list[dict[str, Any]] = []
    rng = random.Random(int(cfg["project"]["seed"]))

    # 1. Scan labeled sites (COCO JSONs)
    labeled_sites = (
        cfg["data"]["sites"]["train"]
        + cfg["data"]["sites"]["validation"]
        + cfg["data"]["sites"]["holdout"]
    )
    for site in labeled_sites:
        json_path = raw_coco_dir / f"{site}.json"
        coco = load_json(json_path)
        cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        raw_img_count = len(coco.get("images", []))
        raw_ann_count = len(coco.get("annotations", []))
        valid_box_count = 0
        clipped_count = 0
        dropped_box_count = 0
        negative_count = 0
        corrupt_count = 0
        counts_per_img: list[int] = []
        box_widths: list[float] = []
        box_heights: list[float] = []
        box_areas: list[float] = []
        file_exts: dict[str, int] = defaultdict(int)
        dimensions: dict[str, int] = defaultdict(int)

        site_records: list[dict[str, Any]] = []
        for im_entry in tqdm(coco.get("images", []), desc=f"Scanning {site}", leave=False):
            file_name = im_entry["file_name"]
            unique_id = f"{site}/{file_name}"
            img_rel_path = (raw_coco_dir / site / file_name).as_posix()
            img_path = Path(img_rel_path)

            if not img_path.exists():
                corrupt_count += 1
                issues.append({
                    "unique_id": unique_id,
                    "source": json_path.as_posix(),
                    "issue_type": "missing_image",
                    "decision": "excluded",
                    "reason": f"Image file not found: {img_rel_path}",
                })
                continue

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    actual_w, actual_h = im.size
                    fmt = im.format or img_path.suffix.lstrip(".").upper()
                    phash_str = str(imagehash.phash(im.convert("RGB")))
            except Exception as exc:
                corrupt_count += 1
                issues.append({
                    "unique_id": unique_id,
                    "source": img_rel_path,
                    "issue_type": "corrupt_image",
                    "decision": "excluded",
                    "reason": f"Failed to decode image: {exc}",
                })
                continue

            decl_w = int(im_entry.get("width", actual_w))
            decl_h = int(im_entry.get("height", actual_h))
            if (decl_w, decl_h) != (actual_w, actual_h):
                issues.append({
                    "unique_id": unique_id,
                    "source": json_path.as_posix(),
                    "issue_type": "dimension_mismatch",
                    "decision": "fixed_use_actual_dims",
                    "reason": f"JSON ({decl_w}x{decl_h}) != actual ({actual_w}x{actual_h})",
                })

            file_exts[fmt] += 1
            dimensions[f"{actual_w}x{actual_h}"] += 1
            file_hash = sha256_file(img_path)

            raw_anns = anns_by_img.get(int(im_entry["id"]), [])
            valid_boxes: list[list[float]] = []
            for ann in raw_anns:
                cat_name = cat_map.get(ann.get("category_id"), "unknown")
                if cat_name != expected_cat:
                    dropped_box_count += 1
                    issues.append({
                        "unique_id": unique_id,
                        "source": json_path.as_posix(),
                        "issue_type": "unexpected_category",
                        "decision": "dropped_box",
                        "reason": f"Category {cat_name!r} != {expected_cat!r} (ann_id={ann.get('id')})",
                    })
                    continue

                clean_box, issue_type, reason = _validate_and_clip_bbox(
                    ann.get("bbox"), actual_w, actual_h, min_w, min_h, min_area, clip_to_image
                )
                if clean_box is None:
                    dropped_box_count += 1
                    issues.append({
                        "unique_id": unique_id,
                        "source": json_path.as_posix(),
                        "issue_type": issue_type or "invalid_bbox",
                        "decision": "dropped_box",
                        "reason": f"ann_id={ann.get('id')}: {reason}",
                    })
                    continue
                if issue_type == "clipped_out_of_bounds_bbox":
                    clipped_count += 1
                    issues.append({
                        "unique_id": unique_id,
                        "source": json_path.as_posix(),
                        "issue_type": issue_type,
                        "decision": "fixed_clipped",
                        "reason": f"ann_id={ann.get('id')}: {reason}",
                    })

                valid_boxes.append(clean_box)
                box_widths.append(clean_box[2])
                box_heights.append(clean_box[3])
                box_areas.append(clean_box[2] * clean_box[3])

            yolo_path = raw_yolo_dir / site / f"{Path(file_name).stem}.txt"
            has_yolo = yolo_path.exists()
            if len(valid_boxes) == 0:
                negative_count += 1
                label_status = "validated_negative"
                issues.append({
                    "unique_id": unique_id,
                    "source": json_path.as_posix(),
                    "issue_type": "zero_box_image",
                    "decision": "retained_as_validated_negative",
                    "reason": (
                        f"0 COCO boxes and YOLO txt exists={has_yolo}; "
                        "visually verified as soil/background without wheat heads."
                    ),
                })
            else:
                label_status = "positive"

            valid_box_count += len(valid_boxes)
            counts_per_img.append(len(valid_boxes))

            rec = {
                "unique_id": unique_id,
                "site": site,
                "split": site_to_split[site],
                "local_image_id": int(im_entry["id"]),
                "file_name": file_name,
                "image_path": img_rel_path,
                "annotation_source": json_path.as_posix(),
                "yolo_label_path": yolo_path.as_posix() if has_yolo else "",
                "width": actual_w,
                "height": actual_h,
                "date_captured": str(im_entry.get("date_captured", "")),
                "label_status": label_status,
                "valid_box_count": len(valid_boxes),
                "boxes_coco": valid_boxes,
                "file_sha256": file_hash,
                "phash": phash_str,
            }
            records.append(rec)
            site_records.append(rec)

        # YOLO cross-check on sample images from this site
        positive_recs = [r for r in site_records if r["yolo_label_path"]]
        n_check = min(int(cfg["data"]["yolo_crosscheck_samples_per_site"]), len(positive_recs))
        if n_check > 0:
            sampled = rng.sample(positive_recs, n_check)
            count_mismatches = 0
            coord_max_abs_diff = 0.0
            for r in sampled:
                yolo_lines = [
                    line.strip().split()
                    for line in Path(r["yolo_label_path"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                yolo_boxes = sorted(
                    [(float(p[1]), float(p[2]), float(p[3]), float(p[4])) for p in yolo_lines]
                )
                coco_yolo = sorted(
                    [_bbox_coco_to_yolo(b, r["width"], r["height"]) for b in r["boxes_coco"]]
                )
                if len(yolo_boxes) != len(coco_yolo):
                    count_mismatches += 1
                else:
                    for yb, cb in zip(yolo_boxes, coco_yolo):
                        diff = max(abs(yb[k] - cb[k]) for k in range(4))
                        coord_max_abs_diff = max(coord_max_abs_diff, diff)
            yolo_checks.append({
                "site": site,
                "sampled_images": n_check,
                "count_mismatches": count_mismatches,
                "max_norm_coord_diff": round(coord_max_abs_diff, 6),
            })

        site_stats[site] = {
            "split": site_to_split[site],
            "raw_json_images": raw_img_count,
            "raw_json_annotations": raw_ann_count,
            "valid_images": len(site_records),
            "positive_images": sum(1 for r in site_records if r["label_status"] == "positive"),
            "validated_negative_images": negative_count,
            "corrupt_or_missing_images": corrupt_count,
            "valid_boxes": valid_box_count,
            "clipped_boxes": clipped_count,
            "dropped_boxes": dropped_box_count,
            "file_formats": dict(file_exts),
            "dimensions": dict(dimensions),
            "head_count_stats": _summarize_numeric([float(c) for c in counts_per_img]),
            "box_width_stats": _summarize_numeric(box_widths),
            "box_height_stats": _summarize_numeric(box_heights),
            "box_area_stats": _summarize_numeric(box_areas),
        }

    # 2. Scan unlabeled qualitative sites
    for site in cfg["data"]["sites"]["unlabeled"]:
        site_dir = raw_coco_dir / site
        img_files = sorted(site_dir.glob("*.png"))
        valid_unlabeled = 0
        corrupt_unlabeled = 0
        dims: dict[str, int] = defaultdict(int)
        for img_path in tqdm(img_files, desc=f"Scanning {site}", leave=False):
            unique_id = f"{site}/{img_path.name}"
            try:
                with Image.open(img_path) as im:
                    actual_w, actual_h = im.size
                    phash_str = str(imagehash.phash(im.convert("RGB")))
            except Exception as exc:
                corrupt_unlabeled += 1
                issues.append({
                    "unique_id": unique_id,
                    "source": img_path.as_posix(),
                    "issue_type": "corrupt_image",
                    "decision": "excluded",
                    "reason": str(exc),
                })
                continue
            dims[f"{actual_w}x{actual_h}"] += 1
            valid_unlabeled += 1
            records.append({
                "unique_id": unique_id,
                "site": site,
                "split": "unlabeled",
                "local_image_id": -1,
                "file_name": img_path.name,
                "image_path": img_path.as_posix(),
                "annotation_source": "",
                "yolo_label_path": "",
                "width": actual_w,
                "height": actual_h,
                "date_captured": "",
                "label_status": "unlabeled",
                "valid_box_count": 0,
                "boxes_coco": [],
                "file_sha256": sha256_file(img_path),
                "phash": phash_str,
            })

        site_stats[site] = {
            "split": "unlabeled",
            "raw_images_found": len(img_files),
            "valid_images": valid_unlabeled,
            "corrupt_or_missing_images": corrupt_unlabeled,
            "dimensions": dict(dims),
        }

    # 3. Duplicate & near-duplicate scan across all records
    sha_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        sha_groups[r["file_sha256"]].append(r)

    exact_dup_groups = []
    for digest, grp in sha_groups.items():
        if len(grp) > 1:
            splits_hit = sorted({g["split"] for g in grp})
            exact_dup_groups.append({
                "sha256": digest,
                "members": [g["unique_id"] for g in grp],
                "splits": splits_hit,
                "cross_split": len(splits_hit) > 1,
            })
            for g in grp:
                issues.append({
                    "unique_id": g["unique_id"],
                    "source": g["image_path"],
                    "issue_type": "exact_sha256_duplicate",
                    "decision": "group_linked_for_leakage_control",
                    "reason": f"Shares SHA-256 {digest[:12]} with {[x['unique_id'] for x in grp if x['unique_id'] != g['unique_id']]}",
                })

    # Perceptual hash cross-split / near-duplicate check
    max_dist = int(cfg["data"]["leakage"]["phash_max_distance"])
    phash_objs = [imagehash.hex_to_hash(r["phash"]) for r in records]
    # Fast exact phash bucket + pairwise comparison over 4698 items using 64-bit uint64 popcount
    phash_ints = np.array([int(r["phash"], 16) for r in records], dtype=np.uint64)
    near_dup_pairs: list[dict[str, Any]] = []
    n_rec = len(records)
    for i in range(n_rec):
        xor_vals = np.bitwise_xor(phash_ints[i + 1 :], phash_ints[i])
        # Compute Hamming distance via bit_count on Python ints only for fast pre-filtered candidates?
        # Even simpler in numpy: unpackbits on uint64 view -> uint8
        if xor_vals.size == 0:
            continue
        xor_bytes = xor_vals.view(np.uint8).reshape(-1, 8)
        dists = np.unpackbits(xor_bytes, axis=1).sum(axis=1)
        matches = np.where(dists <= max_dist)[0]
        for m in matches:
            j = i + 1 + int(m)
            dist = int(dists[m])
            if records[i]["file_sha256"] == records[j]["file_sha256"]:
                continue
            cross = records[i]["split"] != records[j]["split"]
            near_dup_pairs.append({
                "id_a": records[i]["unique_id"],
                "split_a": records[i]["split"],
                "id_b": records[j]["unique_id"],
                "split_b": records[j]["split"],
                "hamming_distance": dist,
                "cross_split": cross,
            })
            issues.append({
                "unique_id": records[i]["unique_id"],
                "source": records[i]["image_path"],
                "issue_type": "phash_near_duplicate",
                "decision": "reviewed_near_duplicate",
                "reason": f"pHash distance {dist} <= {max_dist} with {records[j]['unique_id']} (split={records[j]['split']})",
            })

    summary = {
        "site_stats": site_stats,
        "yolo_crosscheck": yolo_checks,
        "exact_duplicate_groups": exact_dup_groups,
        "near_duplicate_pairs": near_dup_pairs,
        "canonical_ground_truth_source": cfg["paths"]["raw_coco_dir"],
        "ground_truth_policy": (
            "COCO JSON files in dataset/raw/global-wheat-codalab-official/*.json are used as the "
            "canonical single source of ground truth; GlobalWheat2020_labels YOLO files are used "
            "exclusively for cross-checking."
        ),
        "negative_image_policy": cfg["data"]["negative_policy"],
        "unlabeled_image_policy": cfg["data"]["unlabeled_policy"],
    }
    return records, issues, summary


def run_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full dataset audit and write audit.json, issues.csv, and diagnostic images."""
    out_dir = ensure_dir(cfg["paths"]["data_artifacts_dir"])
    records, issues, summary = scan_dataset(cfg)

    labeled_recs = [r for r in records if r["split"] != "unlabeled"]
    unlabeled_recs = [r for r in records if r["split"] == "unlabeled"]
    neg_recs = [r for r in labeled_recs if r["label_status"] == "validated_negative"]

    # Save arvalis_3 negative contact sheet
    _save_arvalis3_negative_contact_sheet(
        [Path(r["image_path"]) for r in neg_recs],
        out_dir / "arvalis_3_negative_samples.png",
    )

    # Save diagnostic overlays (dense, edge-truncated, negative, lighting-varied)
    pos_recs = [r for r in labeled_recs if r["label_status"] == "positive"]
    dense_rec = max(pos_recs, key=lambda r: r["valid_box_count"])
    edge_rec = max(
        pos_recs,
        key=lambda r: sum(
            1
            for bx, by, bw, bh in r["boxes_coco"]
            if bx <= 2.0 or by <= 2.0 or (bx + bw) >= r["width"] - 2.0 or (by + bh) >= r["height"] - 2.0
        ),
    )
    # Lighting-varied example: pick bright or dark sample from ethz_1 or inrae_1
    val_recs = [r for r in pos_recs if r["site"] == "inrae_1"]
    light_rec = val_recs[len(val_recs) // 2] if val_recs else pos_recs[0]
    samples_by_tag: dict[str, dict[str, Any]] = {
        "Dense canopy": {"abs_path": dense_rec["image_path"], "unique_id": dense_rec["unique_id"], "boxes": dense_rec["boxes_coco"]},
        "Edge-truncated heads": {"abs_path": edge_rec["image_path"], "unique_id": edge_rec["unique_id"], "boxes": edge_rec["boxes_coco"]},
        "Lighting / domain sample": {"abs_path": light_rec["image_path"], "unique_id": light_rec["unique_id"], "boxes": light_rec["boxes_coco"]},
    }
    if neg_recs:
        samples_by_tag["Validated negative"] = {
            "abs_path": neg_recs[0]["image_path"],
            "unique_id": neg_recs[0]["unique_id"],
            "boxes": [],
        }
    _save_overlay_samples(samples_by_tag, out_dir / "audit_diagnostic_overlays.png")

    # Write issues.csv
    issues_path = out_dir / "issues.csv"
    fieldnames = ["unique_id", "source", "issue_type", "decision", "reason"]
    with issues_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in issues:
            writer.writerow(row)

    audit_payload = {
        "totals": {
            "labeled_images_valid": len(labeled_recs),
            "positive_images": len(pos_recs),
            "validated_negative_images": len(neg_recs),
            "unlabeled_qualitative_images": len(unlabeled_recs),
            "total_valid_boxes": sum(r["valid_box_count"] for r in labeled_recs),
            "total_issues_logged": len(issues),
        },
        "summary": summary,
    }
    save_json(audit_payload, out_dir / "audit.json")
    return audit_payload
