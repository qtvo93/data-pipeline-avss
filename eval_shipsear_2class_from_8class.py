#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import logging
from utils import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)


ID_TO_NAME = {
    0: "whale",
    1: "fish",
    2: "unidentified",
    3: "physical",
    4: "ships",
    5: "communications",
    6: "sonar",
    7: "torpedo",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate Shipsear 2-class objective from 8-class predictions. "
            "Primary metric: among true 'ships' samples, how often model predicts class 4 ('ships')."
        )
    )
    p.add_argument(
        "--pred-csv", required=True, help="Path to predictions CSV from main.py"
    )
    p.add_argument(
        "--labels-2class-csv",
        required=True,
        help="Path to labels_2class.csv with columns: filename,class_num",
    )
    p.add_argument(
        "--out-prefix",
        default="shipsear_eval",
        help="Prefix for output CSV files (directory and stem)",
    )
    p.add_argument(
        "--ship-2class-id",
        type=int,
        default=0,
        help="2-class id used for ships in labels_2class.csv (default: 0)",
    )
    p.add_argument(
        "--ambient-2class-id",
        type=int,
        default=1,
        help="2-class id used for natural ambient noise in labels_2class.csv (default: 1)",
    )
    p.add_argument(
        "--ship-8class-id",
        type=int,
        default=4,
        help="8-class id corresponding to ships in pretrained model (default: 4)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    pred_csv = Path(args.pred_csv)
    labels_csv = Path(args.labels_2class_csv)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(pred_csv)
    labels_df = pd.read_csv(labels_csv)

    required_pred_cols = {"filename", "pred_class_num"}
    required_label_cols = {"filename", "class_num"}
    if not required_pred_cols.issubset(pred_df.columns):
        raise ValueError(
            f"Prediction CSV must contain columns: {sorted(required_pred_cols)}"
        )
    if not required_label_cols.issubset(labels_df.columns):
        raise ValueError(
            f"Label CSV must contain columns: {sorted(required_label_cols)}"
        )

    merged = pred_df[["filename", "pred_class_num"]].merge(
        labels_df[["filename", "class_num"]],
        on="filename",
        how="inner",
    )
    merged = merged.rename(columns={"class_num": "true_2class_num"})

    if merged.empty:
        raise RuntimeError(
            "No overlapping filenames between predictions and labels_2class CSV"
        )

    ship_df = merged[merged["true_2class_num"] == args.ship_2class_id].copy()
    ambient_df = merged[merged["true_2class_num"] == args.ambient_2class_id].copy()

    if ship_df.empty:
        ship_rate = float("nan")
    else:
        ship_rate = (ship_df["pred_class_num"] == args.ship_8class_id).mean()

    ambient_dist = (
        ambient_df["pred_class_num"]
        .value_counts()
        .sort_index()
        .rename_axis("pred_class_num")
        .reset_index(name="count")
    )
    if not ambient_dist.empty:
        total = ambient_dist["count"].sum()
        ambient_dist["percent"] = ambient_dist["count"] / total * 100.0
        ambient_dist["pred_label"] = (
            ambient_dist["pred_class_num"].map(ID_TO_NAME).fillna("unknown")
        )

    ship_details = ship_df.copy()
    ship_details["ship_correct"] = (
        ship_details["pred_class_num"] == args.ship_8class_id
    ).astype(int)
    ship_details["pred_label"] = (
        ship_details["pred_class_num"].map(ID_TO_NAME).fillna("unknown")
    )

    summary = pd.DataFrame(
        [
            {
                "matched_samples": len(merged),
                "true_ship_samples": len(ship_df),
                "true_ambient_samples": len(ambient_df),
                "ship_predicted_as_ships_rate": ship_rate,
                "ship_8class_id": args.ship_8class_id,
                "ship_2class_id": args.ship_2class_id,
                "ambient_2class_id": args.ambient_2class_id,
            }
        ]
    )

    summary_path = out_prefix.with_name(out_prefix.name + "_summary.csv")
    ship_path = out_prefix.with_name(out_prefix.name + "_ship_details.csv")
    ambient_path = out_prefix.with_name(out_prefix.name + "_ambient_distribution.csv")

    summary.to_csv(summary_path, index=False)
    ship_details.to_csv(ship_path, index=False)
    ambient_dist.to_csv(ambient_path, index=False)

    logger.info(
        "=== Shipsear 2-class from 8-class evaluation ===\n%s",
        summary.to_string(index=False),
    )
    logger.info(f"Saved summary: {summary_path}")
    logger.info(f"Saved ship details: {ship_path}")
    logger.info(f"Saved ambient distribution: {ambient_path}")


if __name__ == "__main__":
    main()
