Overview
--------
This repository contains the data curation and baseline training pipeline used in the paper. The commands below reproduce the core steps from data preparation through cross-domain evaluation on ShipsEar.

## This codebase was developed as part of the experiments for the following papers
Codebase Author: Quoc Thinh Vo - qv23 [at] drexel [dot] edu

If you find this code useful and use it, in whole or in part, please consider citing the following papers:

#### [Underwater Source Detection and Classification for Signal-Based Surveillance: Audio Dataset Curation and Cross-Domain Evaluation](https://ieeexplore.ieee.org/document/11814749)
Published in 2026 22nd IEEE Conference on Advanced Video and Signal Based Surveillance (AVSS)
```bibtex
@INPROCEEDINGS{Vo2026-datapipeline,
  author={Vo, Quoc Thinh and Han, David},
  booktitle={2026 22nd IEEE International Conference on Advanced Visual and Signal-Based Systems (AVSS)}, 
  title={Underwater Source Detection and Classification for Signal-Based Surveillance: Audio Dataset Curation and Cross-Domain Evaluation}, 
  year={2026},
  pages={1-6},
  doi={10.1109/AVSS69871.2026.11814749}}
}
```

Reproduction steps
------------------
1) Manual curation
- Inspect raw recordings and remove unrelated material (intro, silence, unrelated content). This is a manual step described in the paper (ensure uniform audio format and strict alignment with labels).

2) Fixed-length segmentation (1 second)
- Example: split a single track into 1s MP3 segments and append metadata to a CSV:

```bash
uv run python3 main.py segment path/to/track01.mp3 --label ships --output-dir data/segments --csv-out data/segments/chunk_labels.csv
```

This produces `data/segments/*.mp3` and appends rows to `data/segments/chunk_labels.csv` with columns: `filename,label,class_num`.

3) Train in-domain (8-class)
- Train the baseline Tiny-CNN (8-class) on the prepared 1s segments. The model is trained on the original 8 classes; for cross-domain ShipsEar evaluation we run 8-class inference and then map predictions to binary (class 4 -> ships, others -> ambient):

```bash
uv run python3 main.py train data/segments/chunk_labels.csv data/segments --model tinycnn --epochs 150 --batch-size 62 --save models/tinycnn.pt
```

Outputs:
- `confusion_matrix.png` and `metrics_report.csv` in the working directory
- saved model at `models/tinycnn.pt`

4) In-domain test (inference on the curated test split)
- Run inference with the saved checkpoint:

```bash
uv run python3 main.py infer models/tinycnn.pt data/segments/chunk_labels.csv data/segments --pred-csv out/predictions_in_domain.csv
```

5) Cross-domain test on ShipsEar (zero-shot + feature alignment)
 - Prepare ShipsEar audio as 1s segments and a CSV `shipsEar_labels.csv` with `filename` column referencing the segment stems.
 - Run 8-class inference (optionally with feature alignment computed from the source training set), then convert 8-class predictions to binary using `convert_predictions_8class_to_binary.py`.

Zero-shot (no alignment):
```bash
uv run python3 main.py infer models/tinycnn.pt shipsEar_labels.csv shipsEar_segments --pred-csv out/shipsEar_noalign_8class.csv
uv run python3 convert_predictions_8class_to_binary.py --pred-csv out/shipsEar_noalign_8class.csv --out-csv out/shipsEar_noalign.csv
```

With feature alignment (compute source stats from the training CSV):
```bash
uv run python3 main.py infer models/tinycnn.pt shipsEar_labels.csv shipsEar_segments --pred-csv out/shipsEar_align_8class.csv --align-features 1 --align-source-csv data/segments/chunk_labels.csv --align-source-audio-root data/segments --align-alpha 0.2 --align-clip-std 3.0
uv run python3 convert_predictions_8class_to_binary.py --pred-csv out/shipsEar_align_8class.csv --out-csv out/shipsEar_align.csv
```

To compare predictions (no-align vs aligned) and save deltas:

```bash
uv run python3 main.py infer models/tinycnn.pt shipsEar_labels.csv shipsEar_segments --compare-align-deltas 1 --align-source-csv data/segments/chunk_labels.csv --align-source-audio-root data/segments --pred-csv out/shipsEar_compare.csv --pred-csv-noalign out/shipsEar_noalign.csv --pred-csv-align out/shipsEar_align.csv --pred-delta-csv out/shipsEar_deltas.csv
```

Notes
-----
- The `segment` command is a simple helper for fixed-length 1s segmentation. Manual curation (removing irrelevant parts) must be done before segmentation to ensure label quality.
- The model is trained on the original 8 classes. For evaluation on ShipsEar we run 8-class inference and then map predictions to binary (ships vs ambient) using `convert_predictions_8class_to_binary.py`.
- If you need to install dependencies, use your preferred installer but prefix `python3` VM commands with `uv run` per your environment. The project lists other deps in `pyproject.toml`.
