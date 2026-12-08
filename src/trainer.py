"""Training loop with AMP, resume support, per-epoch COCO validation, and smoke-test verification."""

from __future__ import annotations

import csv
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import WheatCocoDataset, detection_collate_fn
from src.evaluator import (
    _apply_nms_and_threshold,
    collect_raw_whole_predictions,
    compute_count_metrics,
    run_coco_eval,
)
from src.transforms_and_model import build_detector
from src.utils import (
    ensure_dir,
    get_hardware_inventory,
    load_json,
    save_json,
    set_seed,
    sha256_file,
)


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"train_{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _verify_smoke_reload_in_fresh_process(
    config_path: str,
    ckpt_path: Path,
    sample_img_path: str,
    overlay_out: Path,
    exp_name: str,
) -> dict[str, Any]:
    """Spawn a brand-new Python process to reload checkpoint, inspect tensors, and save original-size overlay."""
    code = f"""
import json, torch
from PIL import Image, ImageDraw
from src.utils import load_config
from src.evaluator import load_model_from_checkpoint
from src.transforms_and_model import predict_whole_image_raw

cfg = load_config({config_path!r})
exp_cfg = cfg["experiments"][{exp_name!r}]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ckpt = load_model_from_checkpoint({ckpt_path.as_posix()!r}, exp_cfg, device)
with Image.open({sample_img_path!r}) as im:
    orig_w, orig_h = im.size
    res = predict_whole_image_raw(model, im, device, input_size=int(cfg["preprocessing"]["input_size"]), pre_score_thresh=0.05)
    vis = im.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    for b, s in zip(res["boxes_xyxy"], res["scores"]):
        if s >= 0.30:
            draw.rectangle(b, outline=(0, 255, 128), width=2)
    vis.save({overlay_out.as_posix()!r})
print(json.dumps({{
    "reloaded_epoch": ckpt["epoch"],
    "orig_size": [orig_w, orig_h],
    "overlay_size": list(vis.size),
    "num_raw_detections": len(res["boxes_xyxy"]),
    "latency_ms": round(res["latency_ms"], 2),
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_train(
    cfg: dict[str, Any],
    config_path: str,
    experiment: str,
    run_id: str,
    smoke_test: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Train or smoke-test the TorchVision detector and save checkpoints and epoch logs."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    prep_dir = Path(cfg["paths"]["prepared_dir"])
    prep_summary = load_json(prep_dir / "prepare_summary.json")
    splits_path = Path(cfg["paths"]["data_artifacts_dir"]) / "splits.csv"
    splits_sha = sha256_file(splits_path)
    if splits_sha != prep_summary["splits_csv_sha256"]:
        raise RuntimeError("splits.csv SHA-256 mismatch with prepare_summary.json")

    exp_cfg = cfg["experiments"][experiment]
    run_dir = ensure_dir(Path(cfg["paths"]["runs_dir"]) / run_id)
    logger = _setup_logger(run_dir / "train.log")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_inventory()
    logger.info(f"Run {run_id} (experiment={experiment}, smoke_test={smoke_test}) on device={device}")
    logger.info(f"Hardware: {json.dumps(hw)}")

    smoke_cfg = exp_cfg["smoke_test"]
    max_train = int(smoke_cfg["train_samples"]) if smoke_test else None
    max_val = int(smoke_cfg["val_samples"]) if smoke_test else None
    epochs = int(smoke_cfg["epochs"]) if smoke_test else int(exp_cfg["epochs"])
    batch_size = int(smoke_cfg["batch_size"]) if smoke_test else int(exp_cfg["batch_size"])
    num_workers = 0 if smoke_test else int(exp_cfg.get("num_workers", 2))

    train_ds = WheatCocoDataset(
        prep_dir / "train_coco.json",
        cfg["preprocessing"],
        is_train=True,
        max_samples=max_train,
        seed=seed,
    )
    val_coco_path = prep_dir / "val_coco.json"
    val_coco_dict = load_json(val_coco_path)
    if max_val is not None:
        val_imgs = sorted(val_coco_dict["images"], key=lambda x: x["unique_id"])[:max_val]
        val_ids = {im["id"] for im in val_imgs}
        val_coco_eval_dict = {
            "categories": val_coco_dict["categories"],
            "images": val_imgs,
            "annotations": [a for a in val_coco_dict["annotations"] if a["image_id"] in val_ids],
        }
        smoke_val_json = run_dir / "smoke_val_coco.json"
        save_json(val_coco_eval_dict, smoke_val_json)
        eval_coco_path = smoke_val_json
    else:
        val_coco_eval_dict = val_coco_dict
        eval_coco_path = val_coco_path

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_detector(exp_cfg, load_pretrained=True).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(exp_cfg["lr"]),
        weight_decay=float(exp_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(exp_cfg["lr"]) * 0.05
    )
    use_amp = bool(exp_cfg.get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_metric = -1.0
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []

    last_ckpt_path = run_dir / "last_checkpoint.pt"
    best_ckpt_path = run_dir / "best_checkpoint.pt"

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("splits_csv_sha256") != splits_sha or ckpt.get("experiment") != experiment:
            raise RuntimeError("Checkpoint cannot resume: split hash or experiment mismatch.")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))
        history = list(ckpt.get("history", []))
        logger.info(f"Resumed from epoch {ckpt['epoch']} (best_metric={best_metric:.4f})")

    run_config = {
        "run_id": run_id,
        "experiment": experiment,
        "smoke_test": smoke_test,
        "seed": seed,
        "splits_csv_sha256": splits_sha,
        "train_samples": len(train_ds),
        "val_samples": len(val_coco_eval_dict["images"]),
        "epochs": epochs,
        "batch_size": batch_size,
        "amp": use_amp,
        "experiment_config": exp_cfg,
        "preprocessing": cfg["preprocessing"],
        "hardware": hw,
    }
    save_json(run_config, run_dir / "run_config.json")

    max_dets = list(cfg["evaluation"]["max_dets"])
    train_median = float(prep_summary["train_median_count"])
    grad_clip = float(exp_cfg.get("grad_clip_norm", 10.0))
    patience = int(exp_cfg.get("early_stopping_patience", 4))
    warmup_epochs = int(exp_cfg.get("warmup_epochs", 1))

    smoke_tensor_check: dict[str, Any] | None = None

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_cls = 0.0
        total_box = 0.0
        total_obj = 0.0
        total_rpn = 0.0
        steps = 0

        # Warmup scaling during first warmup_epochs
        if epoch <= warmup_epochs and not smoke_test:
            warmup_lr = float(exp_cfg["lr"]) * (0.25 + 0.75 * (epoch / max(1, warmup_epochs)))
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        for step_idx, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)):
            images_gpu = [img.to(device, non_blocking=True) for img in images]
            targets_gpu = [
                {
                    "boxes": t["boxes"].to(device, non_blocking=True),
                    "labels": t["labels"].to(device, non_blocking=True),
                }
                for t in targets
            ]

            if smoke_test and smoke_tensor_check is None:
                all_labels = sorted({int(v) for t in targets for v in t["labels"].tolist()})
                smoke_tensor_check = {
                    "batch_size": len(images),
                    "image_tensor_shape": list(images[0].shape),
                    "image_dtype": str(images[0].dtype),
                    "target0_boxes_shape": list(targets[0]["boxes"].shape),
                    "unique_label_ids": all_labels,
                }
                logger.info(f"Smoke tensor check: {json.dumps(smoke_tensor_check)}")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images_gpu, targets_gpu)
                losses = sum(loss for loss in loss_dict.values())

            if not torch.isfinite(losses):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch}, step={step_idx}: {loss_dict}")

            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(losses.item())
            total_cls += float(loss_dict["loss_classifier"].item())
            total_box += float(loss_dict["loss_box_reg"].item())
            total_obj += float(loss_dict["loss_objectness"].item())
            total_rpn += float(loss_dict["loss_rpn_box_reg"].item())
            steps += 1

        if epoch > warmup_epochs or smoke_test:
            scheduler.step()

        # Validation pass
        model.eval()
        raw_val = collect_raw_whole_predictions(
            model,
            val_coco_eval_dict,
            device,
            input_size=int(cfg["preprocessing"]["input_size"]),
            pad_value=int(cfg["preprocessing"]["pad_value"]),
            pre_score_thresh=float(exp_cfg["box_score_thresh"]),
        )
        dets_val, per_img_val, val_lat = _apply_nms_and_threshold(
            raw_val, nms_iou=None, score_thresh=0.50, apply_nms=False
        )
        coco_res = run_coco_eval(eval_coco_path, dets_val, max_dets=max_dets)
        cnt_res = compute_count_metrics(
            [r["gt_count"] for r in per_img_val], [r["pred_count"] for r in per_img_val], train_median
        )

        val_map = float(coco_res["map_50_95"]) if isinstance(coco_res["map_50_95"], (int, float)) else 0.0
        val_ap50 = float(coco_res["ap_50"]) if isinstance(coco_res["ap_50"], (int, float)) else 0.0
        ep_time = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(total_loss / max(1, steps), 5),
            "loss_classifier": round(total_cls / max(1, steps), 5),
            "loss_box_reg": round(total_box / max(1, steps), 5),
            "loss_objectness": round(total_obj / max(1, steps), 5),
            "loss_rpn_box_reg": round(total_rpn / max(1, steps), 5),
            "val_map_50_95": val_map,
            "val_ap_50": val_ap50,
            "val_mae_at_050": cnt_res["mae"],
            "val_rmse_at_050": cnt_res["rmse"],
            "val_bias_at_050": cnt_res["bias"],
            "val_latency_ms": val_lat,
            "epoch_seconds": round(ep_time, 2),
        }
        history.append(row)
        logger.info(
            f"Epoch {epoch}/{epochs} | loss={row['train_loss']:.4f} | "
            f"val_mAP50-95={val_map:.4f} | val_AP50={val_ap50:.4f} | "
            f"val_MAE@0.50={cnt_res['mae']} | {ep_time:.1f}s"
        )

        is_best = val_map > best_metric
        if is_best:
            best_metric = val_map
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        ckpt_payload = {
            "epoch": epoch,
            "run_id": run_id,
            "experiment": experiment,
            "splits_csv_sha256": splits_sha,
            "best_metric": best_metric,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "history": history,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if is_best or not best_ckpt_path.exists():
            torch.save(ckpt_payload, best_ckpt_path)

        with (run_dir / "metrics_per_epoch.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        if not smoke_test and no_improve_epochs >= patience:
            logger.info(f"Early stopping triggered after {patience} epochs without mAP50-95 improvement.")
            break

    summary: dict[str, Any] = {
        "run_id": run_id,
        "experiment": experiment,
        "smoke_test": smoke_test,
        "best_val_map_50_95": best_metric,
        "best_checkpoint_path": best_ckpt_path.as_posix(),
        "best_checkpoint_sha256": sha256_file(best_ckpt_path),
        "last_checkpoint_path": last_ckpt_path.as_posix(),
        "last_checkpoint_sha256": sha256_file(last_ckpt_path),
        "epochs_completed": len(history),
    }

    if smoke_test:
        sample_val_img = val_coco_eval_dict["images"][0]["image_path"]
        reload_res = _verify_smoke_reload_in_fresh_process(
            config_path=config_path,
            ckpt_path=best_ckpt_path,
            sample_img_path=sample_val_img,
            overlay_out=run_dir / "smoke_overlay.png",
            exp_name=experiment,
        )
        summary["smoke_tensor_check"] = smoke_tensor_check
        summary["smoke_fresh_process_reload"] = reload_res
        logger.info(f"Smoke fresh-process verification passed: {json.dumps(reload_res)}")

    save_json(summary, run_dir / "train_summary.json")
    return summary
