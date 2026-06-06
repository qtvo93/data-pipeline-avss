#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import logging
from utils import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate reader-friendly Shipsear evaluation artifacts from:\n"
            "- shipsear_eval_summary*.csv\n"
            "- shipsear_eval_ship_details*.csv\n"
            "- shipsear_eval_ambient_distribution*.csv"
        )
    )
    p.add_argument(
        "--summary", required=True, help="Path to shipsear_eval_summary*.csv"
    )
    p.add_argument(
        "--ship-details", required=True, help="Path to shipsear_eval_ship_details*.csv"
    )
    p.add_argument(
        "--ambient-dist",
        required=True,
        help="Path to shipsear_eval_ambient_distribution*.csv",
    )
    p.add_argument(
        "--out-dir",
        default=".",
        help="Output directory for generated report tables/figures",
    )
    p.add_argument(
        "--prefix",
        default="shipsear_report",
        help="Filename prefix for generated outputs",
    )
    return p.parse_args()


def build_binary_metrics(tp: int, fn: int, fp: int, tn: int) -> pd.DataFrame:
    total = tp + fn + fp + tn

    precision_ship = safe_div(tp, tp + fp)
    recall_ship = safe_div(tp, tp + fn)
    f1_ship = safe_div(2 * precision_ship * recall_ship, precision_ship + recall_ship)

    precision_non = safe_div(tn, tn + fn)
    recall_non = safe_div(tn, tn + fp)
    f1_non = safe_div(2 * precision_non * recall_non, precision_non + recall_non)

    overall_acc = safe_div(tp + tn, total)

    ambient_predicted_as_ships_rate = safe_div(fp, fp + tn)
    ambient_predicted_as_non_ships_rate = safe_div(tn, fp + tn)
    balanced_accuracy = (recall_ship + recall_non) / 2.0

    rows = [
        {"metric": "matched_samples", "value": total},
        {"metric": "true_ship_samples", "value": tp + fn},
        {"metric": "true_ambient_samples", "value": fp + tn},
        {"metric": "ship_predicted_as_ships_rate", "value": recall_ship},
        {
            "metric": "ambient_predicted_as_ships_rate",
            "value": ambient_predicted_as_ships_rate,
        },
        {
            "metric": "ambient_predicted_as_non_ships_rate",
            "value": ambient_predicted_as_non_ships_rate,
        },
        {"metric": "overall_accuracy", "value": overall_acc},
        {"metric": "ship_precision_when_predicted_ship", "value": precision_ship},
        {"metric": "ship_f1", "value": f1_ship},
        {"metric": "ambient_precision_when_predicted_non_ship", "value": precision_non},
        {"metric": "ambient_f1", "value": f1_non},
        {"metric": "balanced_accuracy", "value": balanced_accuracy},
    ]
    return pd.DataFrame(rows)


def save_confusion_matrix_figure(cm: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    values = cm.values
    im = ax.imshow(values, cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(cm.shape[1]))
    ax.set_yticks(range(cm.shape[0]))
    ax.set_xticklabels(list(cm.columns))
    ax.set_yticklabels(list(cm.index))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix - ShipsEar Evaluation")

    threshold = values.max() / 2 if values.size else 0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = int(values[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_metrics_overview_figure(metrics: pd.DataFrame, out_path: Path) -> None:
    metric_map = {
        str(row["metric"]): float(row["value"]) for _, row in metrics.iterrows()
    }

    ship_recall = metric_map.get("ship_predicted_as_ships_rate", 0.0)
    ambient_false_ship = metric_map.get("ambient_predicted_as_ships_rate", 0.0)
    ambient_correct_non_ship = metric_map.get(
        "ambient_predicted_as_non_ships_rate", 0.0
    )
    overall_acc = metric_map.get("overall_accuracy", 0.0)
    balanced_acc = metric_map.get("balanced_accuracy", 0.0)
    ship_precision = metric_map.get("ship_precision_when_predicted_ship", 0.0)

    fig, ax_rates = plt.subplots(figsize=(10, 5.5))
    rate_labels = [
        "Ship recall",
        "Ambient -> ship\n(false alarm)",
        "Ambient -> non-ship",
        "Overall accuracy",
        "Balanced accuracy",
        "Ship precision",
    ]
    rate_values = [
        ship_recall,
        ambient_false_ship,
        ambient_correct_non_ship,
        overall_acc,
        balanced_acc,
        ship_precision,
    ]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#17becf", "#ff7f0e"]
    bars = ax_rates.bar(range(len(rate_values)), rate_values, color=colors)
    ax_rates.set_ylim(0, 1)
    ax_rates.set_xticks(range(len(rate_values)))
    ax_rates.set_xticklabels(rate_labels, rotation=20, ha="right")
    ax_rates.set_ylabel("Rate")
    ax_rates.set_title("Core Classification Rates")
    ax_rates.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, rate_values):
        ax_rates.text(
            bar.get_x() + bar.get_width() / 2,
            min(0.985, value + 0.03),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle("Shipsear Classification Report Overview", fontsize=16, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_classification_flow_figure(
    ship_details: pd.DataFrame,
    ambient_dist: pd.DataFrame,
    out_path: Path,
) -> None:
    ship_total = len(ship_details)
    ambient_total = int(ambient_dist["count"].sum()) if not ambient_dist.empty else 0

    fig, ax_cls = plt.subplots(figsize=(12, 6))

    ship_counts = ship_details["pred_class_num"].value_counts().sort_index()
    ambient_counts = (
        ambient_dist.set_index("pred_class_num")["count"]
        if not ambient_dist.empty
        else pd.Series(dtype=float)
    )
    class_ids = sorted(
        set(ship_counts.index.tolist()) | set(ambient_counts.index.tolist())
    )

    ship_total_float = float(ship_total) if ship_total else 1.0
    ambient_total_float = float(ambient_total) if ambient_total else 1.0
    ship_pct = [
        (float(ship_counts.get(cid, 0)) / ship_total_float) for cid in class_ids
    ]
    ambient_pct = [
        (float(ambient_counts.get(cid, 0)) / ambient_total_float) for cid in class_ids
    ]

    class_labels = []
    ambient_label_map = {}
    if "pred_label" in ambient_dist.columns:
        ambient_label_map = dict(
            zip(ambient_dist["pred_class_num"], ambient_dist["pred_label"])
        )
    ship_label_map = {}
    if "pred_label" in ship_details.columns:
        ship_label_map = (
            ship_details[["pred_class_num", "pred_label"]]
            .drop_duplicates(subset=["pred_class_num"])
            .set_index("pred_class_num")["pred_label"]
            .to_dict()
        )

    for cid in class_ids:
        label = ship_label_map.get(cid) or ambient_label_map.get(cid) or "unknown"
        class_labels.append(f"{cid}: {label}")

    xpos = list(range(len(class_ids)))
    bar_w = 0.38
    ax_cls.bar(
        [x - bar_w / 2 for x in xpos],
        ship_pct,
        width=bar_w,
        color="#4e79a7",
        label="True ships",
    )
    ax_cls.bar(
        [x + bar_w / 2 for x in xpos],
        ambient_pct,
        width=bar_w,
        color="#e15759",
        label="True ambient",
    )
    ax_cls.set_ylim(0, 1)
    ax_cls.set_xticks(xpos)
    ax_cls.set_xticklabels(class_labels, rotation=35, ha="right")
    ax_cls.set_ylabel("Class share within group")
    ax_cls.set_title("Predicted 8-class Distribution")
    ax_cls.grid(axis="y", alpha=0.25)
    ax_cls.legend(loc="upper right")

    for x_pos, s_pct, a_pct in zip(xpos, ship_pct, ambient_pct):
        if s_pct >= 0.05:
            ax_cls.text(
                x_pos - bar_w / 2,
                min(0.98, s_pct + 0.02),
                f"{s_pct:.1%}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        if a_pct >= 0.05:
            ax_cls.text(
                x_pos + bar_w / 2,
                min(0.98, a_pct + 0.02),
                f"{a_pct:.1%}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_cls.text(
        0.01,
        1.02,
        f"True ships n={ship_total:,} | True ambient n={ambient_total:,}",
        transform=ax_cls.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
    )

    fig.suptitle("Shipsear Predicted 8-class Distribution", fontsize=15, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(args.summary)
    ship_details = pd.read_csv(args.ship_details)
    ambient_dist = pd.read_csv(args.ambient_dist)

    if summary.empty:
        raise RuntimeError("Summary CSV is empty")

    s0 = summary.iloc[0]
    ship_8class_id = int(s0["ship_8class_id"])
    ship_2class_id = int(s0["ship_2class_id"])
    ambient_2class_id = int(s0["ambient_2class_id"])

    # True ships rows (from detailed per-sample table)
    true_ships = ship_details[ship_details["true_2class_num"] == ship_2class_id]
    tp = int((true_ships["pred_class_num"] == ship_8class_id).sum())
    fn = int(len(true_ships) - tp)

    # True ambient side (from aggregate distribution table)
    ambient_total = int(s0["true_ambient_samples"])
    ambient_ship_row = ambient_dist[ambient_dist["pred_class_num"] == ship_8class_id]
    fp = int(ambient_ship_row["count"].iloc[0]) if not ambient_ship_row.empty else 0
    tn = int(ambient_total - fp)

    cm = pd.DataFrame(
        [[tp, fn], [fp, tn]],
        index=["true_ships", "true_ambient"],
        columns=["pred_ships", "pred_non_ships"],
    )

    metrics = build_binary_metrics(tp=tp, fn=fn, fp=fp, tn=tn)

    cm_csv = out_dir / f"{args.prefix}_binary_confusion_matrix.csv"
    cm_png = out_dir / f"{args.prefix}_binary_confusion_matrix.png"
    metrics_csv = out_dir / f"{args.prefix}_binary_classification_report.csv"
    metrics_png = out_dir / f"{args.prefix}_binary_metrics_overview.png"
    flow_png = out_dir / f"{args.prefix}_classification_flow.png"
    md_path = out_dir / f"{args.prefix}_context_summary.md"

    cm.to_csv(cm_csv)
    metrics.to_csv(metrics_csv, index=False)
    save_confusion_matrix_figure(cm, cm_png)
    save_metrics_overview_figure(metrics, metrics_png)
    save_classification_flow_figure(
        ship_details=ship_details,
        ambient_dist=ambient_dist,
        out_path=flow_png,
    )

    ship_recall = safe_div(tp, tp + fn)
    ambient_false_ship_rate = safe_div(fp, fp + tn)

    md_text = f"""# Shipsear Evaluation Context and Results

## Method context
- Backbone model: pretrained **8-class** classifier.
- Relevant source class in pretrained model: **class {ship_8class_id} = ships**.
- Target evaluation dataset: Shipsear remapped to **2 classes**:
  - `{ship_2class_id}` = ships
  - `{ambient_2class_id}` = ambient noise
- Evaluation rule used here:
  - Predict **ships** iff pretrained prediction equals class `{ship_8class_id}`.
  - Otherwise treat prediction as **non-ships** for binary evaluation.

## Why this is meaningful
- It directly measures how transferable the pretrained 8-class model is for **ship detection**.
- It preserves original pretrained semantics without retraining.
- It also quantifies how often ambient noise is incorrectly flagged as ships.

## Key numbers
- True ships detected as ships (recall): **{ship_recall:.4f}**
- Ambient predicted as ships (false positive rate): **{ambient_false_ship_rate:.4f}**
- Generated files:
  - `{cm_csv.name}`
  - `{cm_png.name}`
  - `{metrics_csv.name}`
    - `{metrics_png.name}`
    - `{flow_png.name}`
"""
    md_path.write_text(md_text)

    metrics_print = metrics.copy()
    metrics_print["value"] = metrics_print["value"].map(lambda x: f"{float(x):.6f}")

    logger.info("Generated:")
    logger.info(f"- {cm_csv}")
    logger.info(f"- {cm_png}")
    logger.info(f"- {metrics_csv}")
    logger.info(f"- {metrics_png}")
    logger.info(f"- {flow_png}")
    logger.info(f"- {md_path}")
    logger.info(
        "Classification report details:\n%s", metrics_print.to_string(index=False)
    )


if __name__ == "__main__":
    main()
