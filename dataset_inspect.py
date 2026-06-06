import pandas as pd
from collections import defaultdict
import logging
from utils import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)


def summarize_dataset(
    csv_path,
    filename_col="filename",
    label_col="label",
    classnum_col="class_num",
    imbalance_ratio_threshold=1.5,
):
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded: {csv_path}")
    logger.info(f"Rows: {len(df):,}")
    logger.info("")

    # Quick peek
    logger.info("Head:\n%s", df.head())

    # Basic checks
    required = [filename_col, label_col, classnum_col]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    # Duplicates / nulls
    dup_fns = df[filename_col].duplicated().sum()
    nulls = df[[filename_col, label_col, classnum_col]].isna().sum()
    logger.info("Nulls per required column:\n%s", nulls.to_string())
    logger.info(f"Duplicate {filename_col} rows: {dup_fns}")

    # Class distribution
    counts = df[label_col].value_counts().sort_index()

    ax = counts.sort_values(ascending=False).plot(kind="bar", title="Class Counts")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")

    percents = (counts / counts.sum() * 100).round(2)
    by_num = df[classnum_col].value_counts().sort_index()

    logger.info(
        "Class distribution (by label):\n%s",
        pd.DataFrame({"count": counts, "percent": percents}),
    )
    logger.info("Class distribution (by class_num):\n%s", by_num.rename("count"))

    # Label ↔ class_num mapping consistency
    # Build mapping from observed pairs
    pairs = df[[label_col, classnum_col]].drop_duplicates()
    mapping = defaultdict(set)
    for _, row in pairs.iterrows():
        mapping[row[label_col]].add(row[classnum_col])

    inconsistent = {lbl: nums for lbl, nums in mapping.items() if len(nums) > 1}
    if inconsistent:
        logger.warning("⚠️ Inconsistent label ↔ class_num mapping detected:")
        for lbl, nums in inconsistent.items():
            logger.warning(
                f"  label '{lbl}' maps to multiple class_num values: {sorted(nums)}"
            )
    else:
        # Also check the inverse: one class_num mapping to multiple labels
        inv = defaultdict(set)
        for _, row in pairs.iterrows():
            inv[row[classnum_col]].add(row[label_col])
        inv_inconsistent = {num: lbls for num, lbls in inv.items() if len(lbls) > 1}
        if inv_inconsistent:
            logger.warning("⚠️ Inconsistent class_num ↔ label mapping detected:")
            for num, lbls in inv_inconsistent.items():
                logger.warning(
                    f"  class_num {num} maps to multiple labels: {sorted(lbls)}"
                )
        else:
            logger.info("✅ label ↔ class_num mapping is one-to-one.")

    # Summary stats
    total_samples = len(df)
    num_classes = counts.shape[0]
    class_names = list(counts.index)

    logger.info(f"Total samples: {total_samples:,}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Class names: {class_names}")

    # Imbalance metrics
    max_c, min_c = counts.max(), counts.min()
    imbalance_ratio = max_c / min_c if min_c > 0 else float("inf")
    logger.info(f"Imbalance ratio (max_count / min_count): {imbalance_ratio:.3f}")
    logger.info(f"Majority class count: {max_c}, Minority class count: {min_c}")

    expected_uniform = total_samples / num_classes if num_classes else 0
    gini = (
        1 - ((counts / total_samples) ** 2).sum()
    )  # Gini impurity (0=all one class, higher=more mixed)
    logger.info(f"Gini impurity: {gini:.4f} (higher means more balanced mix)")

    is_imbalanced = imbalance_ratio > imbalance_ratio_threshold
    verdict = "Imbalanced" if is_imbalanced else "Reasonably balanced"
    logger.info(f"Balance verdict (threshold {imbalance_ratio_threshold}): {verdict}")

    return {
        "total_samples": total_samples,
        "num_classes": num_classes,
        "class_names": class_names,
        "per_class_counts": counts.to_dict(),
        "per_class_percents": percents.to_dict(),
        "imbalance_ratio": imbalance_ratio,
        "gini_impurity": gini,
        "is_imbalanced": is_imbalanced,
    }


if __name__ == "__main__":
    stats = summarize_dataset("data/segments/chunk_labels.csv")
