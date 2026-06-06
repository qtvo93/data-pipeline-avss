#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import logging
from utils import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)


def map_8class_to_binary(pred_class: int, ship_class_id: int) -> int:
    return 0 if int(pred_class) == int(ship_class_id) else 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Convert 8-class prediction CSV to binary prediction CSV using mapping: "
            "ship_class_id -> 0 (ships), all others -> 1 (ambient_or_non_ships)."
        )
    )
    p.add_argument(
        "--pred-csv",
        required=True,
        help="Input predictions CSV with filename and pred_class_num",
    )
    p.add_argument(
        "--out-csv", required=True, help="Output CSV path for binary predictions"
    )
    p.add_argument(
        "--ship-class-id",
        type=int,
        default=4,
        help="8-class id to treat as ships (default: 4)",
    )
    p.add_argument(
        "--pred-col",
        default="pred_class_num",
        help="Prediction class column in input CSV (default: pred_class_num)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    in_path = Path(args.pred_csv)
    out_path = Path(args.out_csv)

    df = pd.read_csv(in_path)
    if "filename" not in df.columns:
        raise ValueError("Input CSV must contain column: filename")
    if args.pred_col not in df.columns:
        raise ValueError(f"Input CSV must contain column: {args.pred_col}")

    pred_8 = df[args.pred_col].astype(int)
    pred_bin = pred_8.map(lambda x: map_8class_to_binary(x, args.ship_class_id)).astype(
        int
    )

    out_df = pd.DataFrame(
        {
            "filename": df["filename"],
            "pred_class_num": pred_bin,
            "pred_label": pred_bin.map({0: "ships", 1: "ambient_or_non_ships"}),
            "pred_class_num_8class": pred_8,
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    total = len(out_df)
    ships = int((out_df["pred_class_num"] == 0).sum())
    ambient = int((out_df["pred_class_num"] == 1).sum())

    logger.info(f"Saved binary predictions: {out_path}")
    logger.info(f"Total rows: {total}")
    logger.info(f"Predicted ships (0): {ships}")
    logger.info(f"Predicted ambient_or_non_ships (1): {ambient}")


if __name__ == "__main__":
    main()
