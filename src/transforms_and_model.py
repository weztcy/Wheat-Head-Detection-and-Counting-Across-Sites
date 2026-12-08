"""TorchVision v2 preprocessing, augmentations, model builder, and whole/tiled inference."""

from __future__ import annotations

import time
from typing import Any

import torch
import torchvision
from PIL import Image
from torchvision import tv_tensors
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import nms
from torchvision.transforms import v2


def preprocess_image_v2(
    img_pil: Image.Image,
    target_size: int = 1024,
    pad_value: int = 0,
    boxes_xyxy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tv_tensors.BoundingBoxes | None, dict[str, Any]]:
    """Deterministic TorchVision v2 letterbox resize + bottom-right pad to square target_size."""
    rgb = img_pil.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_right = target_size - new_w
    pad_bottom = target_size - new_h

    img_tv = tv_tensors.Image(v2.functional.pil_to_tensor(rgb))
    if boxes_xyxy is not None and boxes_xyxy.numel() > 0:
        bbox_tv = tv_tensors.BoundingBoxes(
            boxes_xyxy, format="XYXY", canvas_size=(orig_h, orig_w)
        )
        ops = v2.Compose([
            v2.Resize((new_h, new_w), antialias=True),
            v2.Pad((0, 0, pad_right, pad_bottom), fill=pad_value),
            v2.ToDtype(torch.float32, scale=True),
        ])
        img_out, bbox_out = ops(img_tv, bbox_tv)
    else:
        ops = v2.Compose([
            v2.Resize((new_h, new_w), antialias=True),
            v2.Pad((0, 0, pad_right, pad_bottom), fill=pad_value),
            v2.ToDtype(torch.float32, scale=True),
        ])
        img_out = ops(img_tv)
        bbox_out = None

    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "scale": scale,
        "new_w": new_w,
        "new_h": new_h,
        "pad_left": 0,
        "pad_top": 0,
        "pad_right": pad_right,
        "pad_bottom": pad_bottom,
        "target_size": target_size,
    }
    return img_out, bbox_out, meta


def invert_boxes_to_original(boxes_xyxy: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """Map boxes in letterboxed target_size space back to original image pixel space."""
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy
    out = boxes_xyxy.clone().float()
    scale = float(meta["scale"])
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])
    out[:, [0, 2]] = (out[:, [0, 2]] / scale).clamp(0.0, orig_w)
    out[:, [1, 3]] = (out[:, [1, 3]] / scale).clamp(0.0, orig_h)
    return out


def build_train_augmentations(prep_cfg: dict[str, Any]) -> v2.Compose:
    """Build TorchVision v2 augmentations applied ONLY to training samples."""
    aug = prep_cfg["train_augmentations"]
    cj = aug["color_jitter"]
    return v2.Compose([
        v2.RandomHorizontalFlip(p=float(aug["horizontal_flip_prob"])),
        v2.RandomVerticalFlip(p=float(aug["vertical_flip_prob"])),
        v2.ColorJitter(
            brightness=float(cj["brightness"]),
            contrast=float(cj["contrast"]),
            saturation=float(cj["saturation"]),
            hue=float(cj["hue"]),
        ),
        v2.SanitizeBoundingBoxes(min_size=1.0, labels_getter=None),
    ])


def build_detector(exp_cfg: dict[str, Any], load_pretrained: bool = True) -> torch.nn.Module:
    """Build TorchVision Faster R-CNN ResNet50 FPN v2 configured for 1-class wheat_head."""
    arch = exp_cfg["arch"]
    if arch != "fasterrcnn_resnet50_fpn_v2":
        raise ValueError(f"Unsupported architecture: {arch}")

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if load_pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights,
        min_size=int(exp_cfg["min_size"]),
        max_size=int(exp_cfg["max_size"]),
        box_detections_per_img=int(exp_cfg["box_detections_per_img"]),
        box_score_thresh=float(exp_cfg["box_score_thresh"]),
        box_nms_thresh=float(exp_cfg["box_nms_thresh"]),
        rpn_pre_nms_top_n_train=int(exp_cfg["rpn_pre_nms_top_n_train"]),
        rpn_post_nms_top_n_train=int(exp_cfg["rpn_post_nms_top_n_train"]),
        rpn_pre_nms_top_n_test=int(exp_cfg["rpn_pre_nms_top_n_test"]),
        rpn_post_nms_top_n_test=int(exp_cfg["rpn_post_nms_top_n_test"]),
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def generate_tile_windows(
    width: int, height: int, tile_size: int = 640, overlap_ratio: float = 0.20
) -> list[tuple[int, int, int, int]]:
    """Generate sliding tile windows covering the entire image including right/bottom edges."""
    stride = max(1, int(round(tile_size * (1.0 - overlap_ratio))))

    def _axis_starts(length: int) -> list[int]:
        if length <= tile_size:
            return [0]
        starts = []
        pos = 0
        while pos + tile_size < length:
            starts.append(pos)
            pos += stride
        last_start = max(0, length - tile_size)
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        return starts

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    windows = []
    for y0 in ys:
        y1 = min(height, y0 + tile_size)
        for x0 in xs:
            x1 = min(width, x0 + tile_size)
            windows.append((x0, y0, x1, y1))
    return windows


@torch.inference_mode()
def predict_whole_image_raw(
    model: torch.nn.Module,
    img_pil: Image.Image,
    device: torch.device,
    input_size: int = 1024,
    pad_value: int = 0,
    pre_score_thresh: float = 0.05,
    nms_iou: float | None = None,
) -> dict[str, Any]:
    """Run whole-image inference and return boxes/scores in original coordinates."""
    t0 = time.perf_counter()
    img_t, _, meta = preprocess_image_v2(img_pil, target_size=input_size, pad_value=pad_value)
    outputs = model([img_t.to(device)])[0]
    boxes = invert_boxes_to_original(outputs["boxes"].detach().cpu(), meta)
    scores = outputs["scores"].detach().cpu()

    keep = scores >= pre_score_thresh
    # Filter degenerate boxes after mapping
    ws = boxes[:, 2] - boxes[:, 0]
    hs = boxes[:, 3] - boxes[:, 1]
    keep = keep & (ws >= 1.0) & (hs >= 1.0)
    boxes = boxes[keep]
    scores = scores[keep]

    if nms_iou is not None and boxes.numel() > 0:
        keep_idx = nms(boxes, scores, float(nms_iou))
        boxes = boxes[keep_idx]
        scores = scores[keep_idx]

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "boxes_xyxy": boxes.numpy().tolist(),
        "scores": scores.numpy().tolist(),
        "latency_ms": latency_ms,
        "meta": meta,
    }


@torch.inference_mode()
def predict_tiled_image_raw(
    model: torch.nn.Module,
    img_pil: Image.Image,
    device: torch.device,
    tile_size: int = 640,
    overlap_ratio: float = 0.20,
    pad_value: int = 0,
    tile_pre_nms_score_thresh: float = 0.10,
    global_nms_iou: float = 0.45,
) -> dict[str, Any]:
    """Run tiled inference with edge coverage, inverse mapping, offset addition, and global NMS."""
    t0 = time.perf_counter()
    rgb = img_pil.convert("RGB")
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
        merged_boxes = torch.cat(all_boxes, dim=0)
        merged_scores = torch.cat(all_scores, dim=0)
        keep_idx = nms(merged_boxes, merged_scores, float(global_nms_iou))
        merged_boxes = merged_boxes[keep_idx]
        merged_scores = merged_scores[keep_idx]
    else:
        merged_boxes = torch.zeros((0, 4), dtype=torch.float32)
        merged_scores = torch.zeros((0,), dtype=torch.float32)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "boxes_xyxy": merged_boxes.numpy().tolist(),
        "scores": merged_scores.numpy().tolist(),
        "latency_ms": latency_ms,
        "num_tiles": len(windows),
    }
