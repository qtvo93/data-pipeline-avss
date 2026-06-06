# -*- coding: utf-8 -*-

from pathlib import Path
from typing import Optional
import re
import unicodedata

import pandas as pd
from pydub import AudioSegment
import logging
from utils import setup_logging, get_logger


# configure logging for this module
setup_logging()
logger = get_logger(__name__)


SOURCE_AUDIO_DIR = Path(
    "/mnt/researchfiles/ECE IMAPLE/cluster_data/archive/underwater_acoustics/ships_ear/shipsEar_AUDIOS"
)
OUTPUT_ROOT = Path(
    "/mnt/active_storage/qv23/DCASE2024/class/open-data-class/shipsear-data"
)


FIVE_CLASS_DICT = {
    "A": ["fishboat", "trawler", "mussel boat", "tugboat", "dredger"],
    "B": ["motorboat", "pilot ship", "sailboat"],
    "C": ["passengers"],
    "D": ["ocean liner", "roro"],
    "E": ["natural ambient noise"],
}

FIVE_CLASS_ALIASES = {
    "A": ["pesquero", "pesq", "bateero", "draga", "pesquerito"],
    "B": ["lancha", "zodiac", "planeadora", "yate", "motora", "velero"],
    "C": [
        "adventure",
        "pirata",
        "mar de onza",
        "mardeonza",
        "mar de cangas",
        "mardecangas",
        "mar de mouro",
        "mardemouro",
        "minho",
        "miño",
        "piracies",
        "pira cies",
        "autopride",
        "auto pride",
        "discovery",
        "vision",
        "practico",
        "remolcador",
        "arroios",
        "viking",
        "radauno",
        "rada uno",
        "nuevoriaaldan",
        "nuevo ria aldan",
        "adricristuy",
    ],
    "D": ["msc", "eimskip", "reefer", "voyager", "opera"],
    "E": ["corriente", "lluvia", "oleaje", "viento"],
}

FIVE_CLASS_TARGET_DICT = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
}

TWO_CLASS_TARGET_DICT = {
    "ships": 0,
    "natural ambient noise": 1,
}


def _normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    value = value.lower().strip()
    value = value.replace("_", " ").replace("-", " ")
    return " ".join(value.split())


def _build_keyword_to_five_class() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for group, keywords in FIVE_CLASS_DICT.items():
        for keyword in keywords:
            pairs.append((_normalize_text(keyword), group))
    for group, keywords in FIVE_CLASS_ALIASES.items():
        for keyword in keywords:
            pairs.append((_normalize_text(keyword), group))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


KEYWORD_TO_FIVE_CLASS = _build_keyword_to_five_class()


def infer_five_class_from_filename(
    filename_stem: str,
) -> tuple[Optional[str], Optional[str]]:
    raw = filename_stem.lower()

    code_match = re.search(r"__([a-e])__", raw)
    if code_match:
        code = code_match.group(1).upper()
        if code in FIVE_CLASS_TARGET_DICT:
            return code, f"code:{code}"

    normalized = _normalize_text(filename_stem)
    for keyword, group in KEYWORD_TO_FIVE_CLASS:
        if keyword in normalized:
            return group, keyword
    return None, None


def map_five_to_two_class(five_class_group: str) -> tuple[str, int]:
    if five_class_group == "E":
        two_name = "natural ambient noise"
    else:
        two_name = "ships"
    return two_name, TWO_CLASS_TARGET_DICT[two_name]


def map_five_to_two_class_or_unknown(
    five_class_group: Optional[str],
) -> tuple[str, int]:
    if five_class_group is None:
        return "unknown", -1
    return map_five_to_two_class(five_class_group)


def chunk_and_label_shipsear(
    source_audio_dir: Path = SOURCE_AUDIO_DIR,
    output_root: Path = OUTPUT_ROOT,
    chunk_ms: int = 1000,
    drop_last_partial: bool = True,
) -> pd.DataFrame:
    source_audio_dir = Path(source_audio_dir)
    output_root = Path(output_root)
    chunks_dir = output_root / "chunks"

    output_root.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(
        list(source_audio_dir.glob("*.wav")) + list(source_audio_dir.glob("*.WAV"))
    )
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {source_audio_dir}")

    rows = []
    unmatched_files = []

    for wav_path in wav_files:
        five_group, matched_keyword = infer_five_class_from_filename(wav_path.stem)
        if five_group is None:
            unmatched_files.append(wav_path.name)
            five_num = -1
            two_name, two_num = map_five_to_two_class_or_unknown(None)
        else:
            five_num = FIVE_CLASS_TARGET_DICT[five_group]
            two_name, two_num = map_five_to_two_class_or_unknown(five_group)

        audio = AudioSegment.from_file(str(wav_path), format="wav")
        n_full = len(audio) // chunk_ms

        if drop_last_partial:
            n_chunks = n_full
        else:
            n_chunks = n_full + (1 if len(audio) % chunk_ms else 0)

        for index in range(n_chunks):
            start = index * chunk_ms
            end = min((index + 1) * chunk_ms, len(audio))
            chunk = audio[start:end]

            if len(chunk) < chunk_ms:
                if drop_last_partial:
                    continue
                chunk = chunk + AudioSegment.silent(duration=(chunk_ms - len(chunk)))

            chunk_stem = f"{wav_path.stem}_chunk_{index:04d}"
            chunk_path = chunks_dir / f"{chunk_stem}.wav"
            chunk.export(str(chunk_path), format="wav")

            rows.append(
                {
                    "filename": chunk_stem,
                    "audio_path": str(chunk_path),
                    "src_file": wav_path.name,
                    "chunk_index": index,
                    "matched_keyword": matched_keyword,
                    "class_5_group": (
                        five_group if five_group is not None else "unknown"
                    ),
                    "class_5_num": five_num,
                    "class_2_name": two_name,
                    "class_2_num": two_num,
                }
            )

    if not rows:
        raise RuntimeError(
            "No chunks were created. Check source files and path permissions."
        )

    labels_df = pd.DataFrame(rows)

    labels_csv = output_root / "labels.csv"
    labels_df.to_csv(labels_csv, index=False)

    inference_csv = output_root / "inference_filenames.csv"
    labels_df[["filename"]].to_csv(inference_csv, index=False)

    labels_5class_csv = output_root / "labels_5class.csv"
    labels_df[labels_df["class_5_num"] >= 0][["filename", "class_5_num"]].rename(
        columns={"class_5_num": "class_num"}
    ).to_csv(labels_5class_csv, index=False)

    labels_2class_csv = output_root / "labels_2class.csv"
    labels_df[labels_df["class_2_num"] >= 0][["filename", "class_2_num"]].rename(
        columns={"class_2_num": "class_num"}
    ).to_csv(labels_2class_csv, index=False)

    if unmatched_files:
        unmatched_csv = output_root / "unmatched_files.csv"
        pd.DataFrame({"filename": unmatched_files}).to_csv(unmatched_csv, index=False)

    logger.info(f"Created {len(labels_df)} chunks")
    logger.info(f"Saved chunks to: {chunks_dir}")
    logger.info(f"Saved labels CSV to: {labels_csv}")
    logger.info(f"Saved inference filename CSV to: {inference_csv}")
    logger.info(f"Saved 5-class training CSV to: {labels_5class_csv}")
    logger.info(f"Saved 2-class training CSV to: {labels_2class_csv}")
    if unmatched_files:
        logger.warning(
            f"{len(unmatched_files)} source files had no class keyword match and were labeled as unknown (-1)."
        )
        logger.info(f"Saved unmatched list to: {output_root / 'unmatched_files.csv'}")

    return labels_df


def build_two_class_labels(
    labels_csv_path: Path = OUTPUT_ROOT / "labels.csv",
    out_csv_path: Path = OUTPUT_ROOT / "labels_2class.csv",
) -> pd.DataFrame:
    labels_csv_path = Path(labels_csv_path)
    out_csv_path = Path(out_csv_path)

    df = pd.read_csv(labels_csv_path)
    if "class_5_group" not in df.columns:
        raise ValueError("labels.csv must contain 'class_5_group' column")

    two_names = []
    two_nums = []
    for group in df["class_5_group"].tolist():
        name, num = map_five_to_two_class(group)
        two_names.append(name)
        two_nums.append(num)

    out_df = df.copy()
    out_df["class_2_name"] = two_names
    out_df["class_2_num"] = two_nums

    out_df[["filename", "class_2_num"]].rename(
        columns={"class_2_num": "class_num"}
    ).to_csv(out_csv_path, index=False)

    return out_df


if __name__ == "__main__":
    chunk_and_label_shipsear()
