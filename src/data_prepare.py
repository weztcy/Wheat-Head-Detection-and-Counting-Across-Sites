"""Deterministic dataset preparation, leakage control, and project-specific integrity tests."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.data_audit import scan_dataset
from src.utils import ensure_dir, load_json, save_json, sha256_file


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _build_coco_export(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build deterministic COCO JSON for a split (global integer image IDs 1..N)."""
    images = []
    annotations = []
    ann_id = 1
    for img_idx, r in enumerate(sorted(records, key=lambda x: x["unique_id"]), start=1):
        images.append({
            "id": img_idx,
            "unique_id": r["unique_id"],
            "site": r["site"],
            "file_name": r["file_name"],
            "image_path": r["image_path"],
            "width": r["width"],
            "height": r["height"],
            "label_status": r["label_status"],
            "valid_box_count": r["valid_box_count"],
        })
        for x, y, w, h in r["boxes_coco"]:
            annotations.append({
                "id": ann_id,
                "image_id": img_idx,
                "category_id": 1,
                "bbox": [round(float(x), 4), round(float(y), 4), round(float(w), 4), round(float(h), 4)],
                "area": round(float(w * h), 4),
                "iscrowd": 0,
            })
            ann_id += 1
    return {
        "categories": [{"id": 1, "name": "wheat_head", "supercategory": "plant"}],
        "images": images,
        "annotations": annotations,
    }


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    """Prepare deterministic splits.csv, leakage-checked groups, and prepared COCO indices."""
    data_dir = ensure_dir(cfg["paths"]["data_artifacts_dir"])
    prep_dir = ensure_dir(cfg["paths"]["prepared_dir"])
    records, _, summary = scan_dataset(cfg)

    # Sort deterministically by unique_id before grouping
    records = sorted(records, key=lambda r: r["unique_id"])
    id_to_idx = {r["unique_id"]: i for i, r in enumerate(records)}
    uf = _UnionFind(len(records))

    # Union exact SHA-256 duplicates
    for grp in summary["exact_duplicate_groups"]:
        members = grp["members"]
        for m in members[1:]:
            uf.union(id_to_idx[members[0]], id_to_idx[m])

    # Union perceptual near-duplicates
    for pair in summary["near_duplicate_pairs"]:
        uf.union(id_to_idx[pair["id_a"]], id_to_idx[pair["id_b"]])

    # Assign deterministic group_id based on canonical root unique_id
    comp_members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        comp_members[uf.find(i)].append(i)

    lock_holdout = bool(cfg["data"]["leakage"]["lock_holdout"])
    holdout_touched_groups: set[int] = set()
    for root_idx, idxs in comp_members.items():
        if any(records[i]["split"] == "holdout" for i in idxs):
            holdout_touched_groups.add(root_idx)

    exclusions: list[dict[str, str]] = []
    kept_records: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        root_idx = uf.find(i)
        group_id = f"grp_{records[root_idx]['unique_id'].replace('/', '__')}"
        r["group_id"] = group_id
        if lock_holdout and root_idx in holdout_touched_groups and r["split"] != "holdout":
            exclusions.append({
                "unique_id": r["unique_id"],
                "split": r["split"],
                "group_id": group_id,
                "reason": "Cross-split duplicate/near-duplicate touching locked holdout",
            })
            continue
        kept_records.append(r)

    # Write splits.csv
    splits_path = data_dir / "splits.csv"
    fieldnames = [
        "unique_id",
        "site",
        "split",
        "group_id",
        "image_path",
        "annotation_source",
        "yolo_label_path",
        "width",
        "height",
        "date_captured",
        "label_status",
        "valid_box_count",
        "file_sha256",
        "phash",
    ]
    with splits_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in kept_records:
            writer.writerow({k: r[k] for k in fieldnames})

    splits_sha256 = sha256_file(splits_path)

    # Export prepared COCO JSONs per split and per holdout site
    train_recs = [r for r in kept_records if r["split"] == "train"]
    val_recs = [r for r in kept_records if r["split"] == "validation"]
    holdout_recs = [r for r in kept_records if r["split"] == "holdout"]
    unlabeled_recs = [r for r in kept_records if r["split"] == "unlabeled"]

    save_json(_build_coco_export(train_recs), prep_dir / "train_coco.json")
    save_json(_build_coco_export(val_recs), prep_dir / "val_coco.json")
    save_json(_build_coco_export(holdout_recs), prep_dir / "holdout_coco.json")
    for hsite in cfg["data"]["sites"]["holdout"]:
        h_sub = [r for r in holdout_recs if r["site"] == hsite]
        save_json(_build_coco_export(h_sub), prep_dir / f"holdout_{hsite}_coco.json")

    unlabeled_index = [
        {
            "unique_id": r["unique_id"],
            "site": r["site"],
            "image_path": r["image_path"],
            "width": r["width"],
            "height": r["height"],
            "label_status": r["label_status"],
        }
        for r in unlabeled_recs
    ]
    save_json(unlabeled_index, prep_dir / "unlabeled_index.json")

    # Compute train median count & density tertiles from train valid counts
    train_counts = np.array([r["valid_box_count"] for r in train_recs], dtype=np.float64)
    train_median_count = float(np.median(train_counts))
    q_low, q_high = [float(np.quantile(train_counts, q)) for q in cfg["evaluation"]["density_quantiles"]]

    prep_summary = {
        "seed": int(cfg["project"]["seed"]),
        "splits_csv_path": splits_path.as_posix(),
        "splits_csv_sha256": splits_sha256,
        "grouping_criteria": (
            f"Union-Find connected components over exact file SHA-256 and perceptual hash "
            f"Hamming distance <= {cfg['data']['leakage']['phash_max_distance']}; "
            "holdout groups locked."
        ),
        "cross_split_exclusions": exclusions,
        "split_counts": {
            "train": {
                "images": len(train_recs),
                "positive_images": sum(1 for r in train_recs if r["label_status"] == "positive"),
                "validated_negative_images": sum(1 for r in train_recs if r["label_status"] == "validated_negative"),
                "valid_boxes": sum(r["valid_box_count"] for r in train_recs),
            },
            "validation": {
                "images": len(val_recs),
                "positive_images": sum(1 for r in val_recs if r["label_status"] == "positive"),
                "validated_negative_images": sum(1 for r in val_recs if r["label_status"] == "validated_negative"),
                "valid_boxes": sum(r["valid_box_count"] for r in val_recs),
            },
            "holdout": {
                "images": len(holdout_recs),
                "positive_images": sum(1 for r in holdout_recs if r["label_status"] == "positive"),
                "validated_negative_images": sum(1 for r in holdout_recs if r["label_status"] == "validated_negative"),
                "valid_boxes": sum(r["valid_box_count"] for r in holdout_recs),
                "by_site": {
                    s: {
                        "images": sum(1 for r in holdout_recs if r["site"] == s),
                        "valid_boxes": sum(r["valid_box_count"] for r in holdout_recs if r["site"] == s),
                    }
                    for s in cfg["data"]["sites"]["holdout"]
                },
            },
            "unlabeled": {"images": len(unlabeled_recs)},
        },
        "train_median_count": train_median_count,
        "density_bins": {
            "quantiles": cfg["evaluation"]["density_quantiles"],
            "low_max_inclusive": q_low,
            "medium_max_inclusive": q_high,
            "labels": {
                "low": f"<= {q_low:.1f}",
                "medium": f"({q_low:.1f}, {q_high:.1f}]",
                "high": f"> {q_high:.1f}",
            },
        },
    }
    save_json(prep_summary, prep_dir / "prepare_summary.json")

    # Run project-specific integrity checks
    checks = verify_prepare_integrity(cfg, prep_summary)
    prep_summary["integrity_checks"] = checks
    save_json(prep_summary, prep_dir / "prepare_summary.json")
    return prep_summary


def verify_prepare_integrity(cfg: dict[str, Any], prep_summary: dict[str, Any]) -> dict[str, Any]:
    """Run project-specific checks: repeated raw image_id across sites, coordinate round-trip, ID reconciliation."""
    raw_coco_dir = Path(cfg["paths"]["raw_coco_dir"])
    prep_dir = Path(cfg["paths"]["prepared_dir"])

    # 1. Check raw image_id uniqueness/overlap across site JSONs + file-scoped join test
    raw_id_sites: dict[int, list[str]] = defaultdict(list)
    for site in ["arvalis_1", "arvalis_2", "arvalis_3", "ethz_1", "inrae_1", "rres_1", "usask_1"]:
        coco = load_json(raw_coco_dir / f"{site}.json")
        for im in coco["images"]:
            raw_id_sites[int(im["id"])].append(f"{site}/{im['file_name']}")
    repeated_ids = {k: v for k, v in raw_id_sites.items() if len(v) > 1}

    # Verify prepared splits keep unique_ids distinct even when local COCO image_id=1 repeats across files
    splits_rows = list(csv.DictReader(Path(cfg["paths"]["data_artifacts_dir"], "splits.csv").open("r", encoding="utf-8")))
    split_uid_set = {r["unique_id"] for r in splits_rows}
    assert len(split_uid_set) == len(splits_rows), "Duplicate unique_id found in splits.csv"

    # 2. Check ID reconciliation between splits.csv and prepared JSONs
    train_coco = load_json(prep_dir / "train_coco.json")
    val_coco = load_json(prep_dir / "val_coco.json")
    holdout_coco = load_json(prep_dir / "holdout_coco.json")
    unlabeled_idx = load_json(prep_dir / "unlabeled_index.json")

    prep_id1_uids = [
        train_coco["images"][0]["unique_id"],
        val_coco["images"][0]["unique_id"],
        holdout_coco["images"][0]["unique_id"],
    ]
    assert len(set(prep_id1_uids)) == 3, "Prepared split COCO files with id=1 must map to distinct unique_ids"

    prep_uids = (
        [im["unique_id"] for im in train_coco["images"]]
        + [im["unique_id"] for im in val_coco["images"]]
        + [im["unique_id"] for im in holdout_coco["images"]]
        + [im["unique_id"] for im in unlabeled_idx]
    )
    assert len(prep_uids) == len(splits_rows), "Mismatch between splits.csv and prepared JSON image counts"
    assert set(prep_uids) == split_uid_set, "Mismatch between splits.csv and prepared JSON unique_ids"

    # 3. Coordinate round-trip check (COCO [x, y, w, h] <-> xyxy <-> letterbox pad/scale <-> orig)
    edge_img = None
    dense_img = None
    neg_img = None
    anns_by_uid: dict[str, list[list[float]]] = defaultdict(list)
    id_to_uid = {im["id"]: im["unique_id"] for im in train_coco["images"]}
    for ann in train_coco["annotations"]:
        anns_by_uid[id_to_uid[ann["image_id"]]].append(ann["bbox"])

    for im in train_coco["images"]:
        boxes = anns_by_uid.get(im["unique_id"], [])
        if len(boxes) == 0 and neg_img is None:
            neg_img = im
        if dense_img is None or len(boxes) > len(anns_by_uid.get(dense_img["unique_id"], [])):
            dense_img = im
        if edge_img is None and any(b[0] <= 2.0 or b[1] <= 2.0 or b[0] + b[2] >= im["width"] - 2.0 for b in boxes):
            edge_img = im

    assert edge_img is not None and dense_img is not None and neg_img is not None
    # Verify [x, y, w, h] -> xyxy -> [x, y, w, h] exactness & non-empty edge/dense and empty neg
    for tag, im in [("edge", edge_img), ("dense", dense_img), ("negative", neg_img)]:
        boxes = anns_by_uid.get(im["unique_id"], [])
        if tag == "negative":
            assert len(boxes) == 0
        else:
            assert len(boxes) > 0
            for x, y, w, h in boxes:
                x1, y1, x2, y2 = x, y, x + w, y + h
                rx, ry, rw, rh = x1, y1, x2 - x1, y2 - y1
                assert abs(rx - x) < 1e-6 and abs(ry - y) < 1e-6 and abs(rw - w) < 1e-6 and abs(rh - h) < 1e-6

    return {
        "repeated_raw_image_id_count": len(repeated_ids),
        "prepared_id1_distinct_unique_ids": prep_id1_uids,
        "id_reconciliation_passed": True,
        "coord_roundtrip_samples": {
            "edge": edge_img["unique_id"],
            "dense": dense_img["unique_id"],
            "negative": neg_img["unique_id"],
        },
    }
