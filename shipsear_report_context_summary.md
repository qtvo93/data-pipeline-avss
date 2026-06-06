# Shipsear Evaluation Context and Results

## Method context
- Backbone model: pretrained **8-class** classifier.
- Relevant source class in pretrained model: **class 4 = ships**.
- Target evaluation dataset: Shipsear remapped to **2 classes**:
  - `0` = ships
  - `1` = ambient noise
- Evaluation rule used here:
  - Predict **ships** iff pretrained prediction equals class `4`.
  - Otherwise treat prediction as **non-ships** for binary evaluation.

## Why this is meaningful
- It directly measures how transferable the pretrained 8-class model is for **ship detection**.
- It preserves original pretrained semantics without retraining.
- It also quantifies how often ambient noise is incorrectly flagged as ships.

## Key numbers
- True ships detected as ships (recall): **0.4851**
- Ambient predicted as ships (false positive rate): **0.1833**
- Generated files:
  - `shipsear_report_binary_confusion_matrix.csv`
  - `shipsear_report_binary_confusion_matrix.png`
  - `shipsear_report_binary_classification_report.csv`
    - `shipsear_report_binary_metrics_overview.png`
    - `shipsear_report_classification_flow.png`
