"""Standard CLI entrypoint for Wheat Head Detection and Counting Across Sites."""

from __future__ import annotations

import argparse
import json
import sys

from src.data_audit import run_audit
from src.data_prepare import run_prepare
from src.evaluator import run_holdout_evaluation, run_validation_evaluation
from src.predictor import run_predict
from src.trainer import run_train
from src.utils import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wheat Head Detection and Counting CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit raw COCO/YOLO datasets and images")
    p_audit.add_argument("--config", default="configs/project.yaml")

    p_prep = sub.add_parser("prepare", help="Prepare deterministic splits and COCO indices")
    p_prep.add_argument("--config", default="configs/project.yaml")

    p_train = sub.add_parser("train", help="Train or smoke-test detector")
    p_train.add_argument("--config", default="configs/project.yaml")
    p_train.add_argument("--experiment", default="baseline")
    p_train.add_argument("--run-id", required=True)
    p_train.add_argument("--smoke-test", action="store_true")
    p_train.add_argument("--resume", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate on validation or holdout split")
    p_eval.add_argument("--config", default="configs/project.yaml")
    p_eval.add_argument("--phase", choices=["validation", "holdout"], required=True)
    p_eval.add_argument("--runs", default=None, help="Run ID for validation phase")
    p_eval.add_argument("--protocol", default=None, help="Protocol JSON path for holdout phase")

    p_pred = sub.add_parser("predict", help="Run CLI inference on an image or folder")
    p_pred.add_argument("--config", default="configs/project.yaml")
    p_pred.add_argument("--protocol", required=True)
    p_pred.add_argument("--input", required=True)
    p_pred.add_argument("--output", required=True)
    p_pred.add_argument("--mode", choices=["whole_image", "tiled"], default=None)
    p_pred.add_argument("--score-thresh", type=float, default=None)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "audit":
        res = run_audit(cfg)
        print(json.dumps(res["totals"], indent=2))
        return 0

    if args.command == "prepare":
        res = run_prepare(cfg)
        print(json.dumps({
            "splits_csv_sha256": res["splits_csv_sha256"],
            "split_counts": res["split_counts"],
            "train_median_count": res["train_median_count"],
            "integrity_checks": res["integrity_checks"],
        }, indent=2))
        return 0

    if args.command == "train":
        res = run_train(
            cfg,
            config_path=args.config,
            experiment=args.experiment,
            run_id=args.run_id,
            smoke_test=bool(args.smoke_test),
            resume=bool(args.resume),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "evaluate":
        if args.phase == "validation":
            if not args.runs:
                parser.error("--runs is required when --phase validation")
            res = run_validation_evaluation(cfg, run_id=args.runs)
            print(json.dumps({
                "recommended_mode": res["recommended_mode"],
                "comparators": res["comparators"],
            }, indent=2))
            return 0
        else:
            if not args.protocol:
                parser.error("--protocol is required when --phase holdout")
            res = run_holdout_evaluation(cfg, protocol_path=args.protocol)
            compact = {
                sp: {
                    mode: {
                        "count_metrics": bundle["count_metrics"],
                        "coco_full": {
                            "map_50_95": bundle["coco_metrics_full_curve"]["map_50_95"],
                            "ap_50": bundle["coco_metrics_full_curve"]["ap_50"],
                        },
                    }
                    for mode, bundle in modes.items()
                }
                for sp, modes in res.items()
            }
            print(json.dumps(compact, indent=2))
            return 0

    if args.command == "predict":
        res = run_predict(
            cfg,
            protocol_path=args.protocol,
            input_path=args.input,
            output_dir=args.output,
            mode_override=args.mode,
            score_thresh_override=args.score_thresh,
        )
        print(json.dumps({
            "status": res["status"],
            "total_files": res.get("total_files", 0),
            "ok_files": res.get("ok_files", 0),
            "error_files": res.get("error_files", 0),
        }, indent=2))
        return int(res.get("exit_code", 0))

    return 1


if __name__ == "__main__":
    sys.exit(main())
