#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import logging
from utils import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate Shipsear binary predictions against labels_2class.csv. "
            "Expected binary mapping: ships=0, ambient_or_non_ships=1."
        )
    )
    p.add_argument(
        "--pred-csv",
        required=True,
        help="Prediction CSV with columns: filename,pred_class_num",
    )
    p.add_argument(
        "--labels-2class-csv",
        required=True,
        help="Label CSV with columns: filename,class_num",
    )
    p.add_argument(
        "--out-prefix", default="shipsear_eval_2class", help="Prefix for output files"
    )
    p.add_argument(
        "--ship-id", type=int, default=0, help="Binary class id for ships (default: 0)"
    )
    p.add_argument(
        "--ambient-id",
        type=int,
        default=1,
        help="Binary class id for ambient/non-ships (default: 1)",
    )
    return p.parse_args()


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def main() -> None:
    args = parse_args()

    pred_path = Path(args.pred_csv)
    label_path = Path(args.labels_2class_csv)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(pred_path)
    label_df = pd.read_csv(label_path)

    if "filename" not in pred_df.columns or "pred_class_num" not in pred_df.columns:
        raise ValueError("Prediction CSV must contain: filename,pred_class_num")
    if "filename" not in label_df.columns or "class_num" not in label_df.columns:
        raise ValueError("Labels CSV must contain: filename,class_num")

    merged = pred_df[["filename", "pred_class_num"]].merge(
        label_df[["filename", "class_num"]],
        on="filename",
        how="inner",
    )

    if merged.empty:
        raise RuntimeError(
            "No overlapping filenames between predictions and labels_2class CSV"
        )

    merged = merged.rename(columns={"class_num": "true_class_num"})
    merged["pred_class_num"] = merged["pred_class_num"].astype(int)
    merged["true_class_num"] = merged["true_class_num"].astype(int)

    ship_id = int(args.ship_id)
    ambient_id = int(args.ambient_id)
    labels = [ship_id, ambient_id]

    y_true = merged["true_class_num"].to_numpy()
    y_pred = merged["pred_class_num"].to_numpy()

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # cm rows: true [ship, ambient], cols: pred [ship, ambient]
    tp = int(cm[0, 0])
    fn = int(cm[0, 1])
    fp = int(cm[1, 0])
    tn = int(cm[1, 1])

    ship_detection_rate = safe_div(tp, tp + fn)
    ambient_false_ship_rate = safe_div(fp, fp + tn)
    balanced_acc = (safe_div(tp, tp + fn) + safe_div(tn, tn + fp)) / 2.0

    summary = pd.DataFrame(
        [
            {
                "matched_samples": len(merged),
                "true_ship_samples": int((merged["true_class_num"] == ship_id).sum()),
                "true_ambient_samples": int(
                    (merged["true_class_num"] == ambient_id).sum()
                ),
                "ship_detection_rate": ship_detection_rate,
                "ambient_predicted_as_ship_rate": ambient_false_ship_rate,
                "overall_accuracy": acc,
                "balanced_accuracy": balanced_acc,
                "ship_id": ship_id,
                "ambient_id": ambient_id,
            }
        ]
    )

    report = pd.DataFrame(
        [
            {
                "class": "ships",
                "class_id": ship_id,
                "support": int(support[0]),
                "precision": float(prec[0]),
                "recall": float(rec[0]),
                "f1": float(f1[0]),
            },
            {
                "class": "ambient_or_non_ships",
                "class_id": ambient_id,
                "support": int(support[1]),
                "precision": float(prec[1]),
                "recall": float(rec[1]),
                "f1": float(f1[1]),
            },
            {
                "class": "overall",
                "class_id": -1,
                "support": int(len(merged)),
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
            },
        ]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["true_ships", "true_ambient"],
        columns=["pred_ships", "pred_ambient"],
    )

    summary_path = out_prefix.with_name(out_prefix.name + "_summary.csv")
    report_path = out_prefix.with_name(out_prefix.name + "_classification_report.csv")
    cm_path = out_prefix.with_name(out_prefix.name + "_confusion_matrix.csv")
    details_path = out_prefix.with_name(out_prefix.name + "_details.csv")

    summary.to_csv(summary_path, index=False)
    report.to_csv(report_path, index=False)
    cm_df.to_csv(cm_path)
    merged.to_csv(details_path, index=False)

    logger.info(
        "=== Shipsear 2-class evaluation ===\n%s", summary.to_string(index=False)
    )
    logger.info("=== Classification report ===\n%s", report.to_string(index=False))
    logger.info(
        "=== Confusion matrix (rows=true, cols=pred) ===\n%s", cm_df.to_string()
    )
    logger.info(f"Saved summary: {summary_path}")
    logger.info(f"Saved report: {report_path}")
    logger.info(f"Saved confusion matrix: {cm_path}")
    logger.info(f"Saved details: {details_path}")


if __name__ == "__main__":
    main()
