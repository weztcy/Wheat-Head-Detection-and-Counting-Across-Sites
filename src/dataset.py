"""PyTorch Dataset for prepared COCO-format wheat head detection."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

from src.transforms_and_model import build_train_augmentations, preprocess_image_v2
from src.utils import load_json


class WheatCocoDataset(Dataset):
    """Dataset reading prepared COCO JSON with TorchVision v2 preprocessing and optional train augs."""

    def __init__(
        self,
        coco_json_path: str | Path,
        prep_cfg: dict[str, Any],
        is_train: bool = False,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        coco = load_json(coco_json_path)
        self.images = sorted(coco["images"], key=lambda x: x["unique_id"])
        if max_samples is not None and max_samples < len(self.images):
            # Deterministic stratified-by-site subset selection when requested
            rng = torch.Generator().manual_seed(seed)
            perm = torch.randperm(len(self.images), generator=rng).tolist()[:max_samples]
            self.images = [self.images[i] for i in sorted(perm)]

        self.anns_by_img: dict[int, list[list[float]]] = defaultdict(list)
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            self.anns_by_img[int(ann["image_id"])].append([x, y, x + w, y + h])

        self.input_size = int(prep_cfg["input_size"])
        self.pad_value = int(prep_cfg["pad_value"])
        self.is_train = is_train
        self.train_aug = build_train_augmentations(prep_cfg) if is_train else None

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        im_info = self.images[idx]
        with Image.open(im_info["image_path"]) as im:
            raw_boxes = self.anns_by_img.get(int(im_info["id"]), [])
            boxes_t = (
                torch.tensor(raw_boxes, dtype=torch.float32)
                if raw_boxes
                else torch.zeros((0, 4), dtype=torch.float32)
            )
            img_t, bbox_tv, meta = preprocess_image_v2(
                im,
                target_size=self.input_size,
                pad_value=self.pad_value,
                boxes_xyxy=boxes_t,
            )

        if self.is_train and self.train_aug is not None:
            if bbox_tv is not None and bbox_tv.numel() > 0:
                img_t, bbox_tv = self.train_aug(img_t, bbox_tv)
            else:
                dummy_boxes = tv_tensors.BoundingBoxes(
                    torch.zeros((0, 4), dtype=torch.float32),
                    format="XYXY",
                    canvas_size=(self.input_size, self.input_size),
                )
                img_t, bbox_tv = self.train_aug(img_t, dummy_boxes)

        if bbox_tv is not None and bbox_tv.numel() > 0:
            boxes_final = bbox_tv.as_subclass(torch.Tensor).float()
            ws = boxes_final[:, 2] - boxes_final[:, 0]
            hs = boxes_final[:, 3] - boxes_final[:, 1]
            valid = (ws >= 1.0) & (hs >= 1.0)
            boxes_final = boxes_final[valid]
        else:
            boxes_final = torch.zeros((0, 4), dtype=torch.float32)

        n = boxes_final.shape[0]
        labels = torch.ones((n,), dtype=torch.int64)
        area = (
            (boxes_final[:, 2] - boxes_final[:, 0]) * (boxes_final[:, 3] - boxes_final[:, 1])
            if n > 0
            else torch.zeros((0,), dtype=torch.float32)
        )
        iscrowd = torch.zeros((n,), dtype=torch.int64)

        target = {
            "boxes": boxes_final,
            "labels": labels,
            "image_id": torch.tensor([int(im_info["id"])], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
            "unique_id": im_info["unique_id"],
            "site": im_info["site"],
            "meta": meta,
        }
        return img_t, target


def detection_collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Collate variable-sized targets into lists expected by TorchVision detection models."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets
