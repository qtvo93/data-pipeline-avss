#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Audio classification (8 classes) from 1-second MP3/WAV clips referenced by a CSV.

CSV columns required:
- filename  (without extension)
- class_num (int in [0..7])

Features:
- Loads MP3/WAV via torchaudio, with librosa fallback
- Log-mel front-end
- Class-weighted CrossEntropy (auto from CSV)
- Models: TinyCNN (default) or MobileNetV3 (transfer learning)
- Optional SpecAugment
- Early stopping + ReduceLROnPlateau
"""

import typer
import os
from pathlib import Path
from copy import deepcopy
from typing import Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader, random_split
import torchaudio
import torchaudio.transforms as T
import random
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score,
)
import logging
from utils import setup_logging, get_logger, CLASS_8

# ==== FOCUS CONFIG (hardcoded) ====
FOCUS_CLASS = 4  # the weak class
WEIGHT_BOOST = 1.35  # multiply CE weight for this class
SAMPLER_BOOST = 3.0  # oversample class 4 ~3x more than base
AUG_PROB_FOCUS = 0.9  # specaugment prob for class 4
AUG_PROB_DEFAULT = 0.5  # specaugment prob for other classes
# ==================================

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# Optional deps
try:
    import librosa  # fallback for MP3 decoding

    _HAS_LIBROSA = True
except Exception:
    _HAS_LIBROSA = False

try:
    import torchvision
    from torchvision import models

    _HAS_TORCHVISION = True
except Exception:
    _HAS_TORCHVISION = False
    warnings.warn(
        "torchvision not found; 'mobilenetv3' model will be unavailable.",
        RuntimeWarning,
    )


# ----------------------------
# Utils
# ----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


# configure logging for this module
setup_logging()
logger = get_logger(__name__)


def map_8class_to_binary(label: int, ship_class_id: int = 4) -> int:
    return 0 if int(label) == ship_class_id else 1


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(
            logits, targets, weight=self.alpha, reduction="none"
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def compute_class_weights_from_csv(
    csv_path: str, label_col="class_num"
) -> torch.Tensor:
    df = pd.read_csv(csv_path)
    counts = df[label_col].astype(int).value_counts().sort_index()
    # ensure contiguous classes 0..C-1
    max_c = int(df[label_col].max()) if not df.empty else 0
    C = max_c + 1
    arr = np.zeros(C, dtype=float)
    for i, c in counts.items():
        if 0 <= int(i) < C:
            arr[int(i)] = c
    inv = 1.0 / np.clip(arr, 1e-9, None)
    weights = inv / inv.mean()
    return torch.tensor(weights, dtype=torch.float32)


def class_distribution_report(csv_path: str, label_col="class_num"):
    df = pd.read_csv(csv_path)
    mapped = (
        df[label_col]
        .map(lambda x: map_8class_to_binary(int(x), ship_class_id=4))
        .astype(int)
    )
    counts = mapped.value_counts().sort_index()
    total = len(df)
    name_map = {0: "ships", 1: "ambient_or_non_ships"}
    logger.info("Class distribution (binary mapped from 8-class):")
    for k, v in counts.items():
        logger.info(
            f"  class {k} ({name_map.get(int(k), 'unknown')}): {v} ({100.0*v/total:.2f}%)"
        )
    logger.info(f"Total samples: {total}")
    if len(counts) > 1:
        ratio = counts.max() / counts.min()
    else:
        ratio = float("inf")
    logger.info(f"Imbalance ratio (max/min): {ratio:.3f}\n")


def save_first_segment_visualization(
    csv_path: str,
    audio_root: str,
    sr: int,
    n_mels: int,
    duration_s: float,
    signal_path: str = "segment_50_signal.png",
    spec_path: str = "segment_50_spectrogram.png",
):
    df = pd.read_csv(csv_path)
    if df.empty or "filename" not in df.columns:
        logger.warning(
            "[viz] Skip first-segment visualization: CSV missing rows or filename column"
        )
        return

    sample_idx = min(49, len(df) - 1)
    stem = str(df.iloc[sample_idx]["filename"])
    audio_root_path = Path(audio_root)
    p_mp3 = audio_root_path / f"{stem}.mp3"
    p_wav = audio_root_path / f"{stem}.wav"
    if p_mp3.exists():
        audio_path = p_mp3
    elif p_wav.exists():
        audio_path = p_wav
    else:
        logger.warning(f"[viz] Skip segment visualization: {stem}.mp3/.wav not found")
        return

    wav = _safe_load_audio(audio_path, sr)
    samples = int(duration_s * sr)
    if wav.shape[-1] < samples:
        wav = torch.nn.functional.pad(wav, (0, samples - wav.shape[-1]))
    else:
        wav = wav[:, :samples]

    waveform = wav.squeeze(0).cpu().numpy()
    time_axis = np.arange(len(waveform)) / float(sr)

    plt.figure(figsize=(10, 4))
    plt.plot(time_axis, waveform)
    plt.title(f"Audio Signal - {stem}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(signal_path, dpi=150, bbox_inches="tight")
    plt.close()

    melspec = T.MelSpectrogram(
        sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels, center=True
    )
    to_db = T.AmplitudeToDB(top_db=80)
    mel_db = to_db(melspec(wav)).squeeze(0).cpu().numpy()

    plt.figure(figsize=(10, 4))
    plt.imshow(mel_db, origin="lower", aspect="auto", cmap="magma")
    plt.title(f"Mel Spectrogram - {stem}")
    plt.xlabel("Frame")
    plt.ylabel("Mel Bin")
    plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    plt.savefig(spec_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"[viz] Saved segment signal to {signal_path}")
    logger.info(f"[viz] Saved segment spectrogram to {spec_path}")


# ----------------------------
# Audio loading + Dataset
# ----------------------------
def _safe_load_audio(path: Path, target_sr: int) -> torch.Tensor:
    """
    Try torchaudio first; if it fails (e.g., mp3 codec issues), fall back to librosa if available.
    Returns Tensor shaped (1, T) mono at target_sr.
    """
    path = Path(path)
    # torchaudio
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*StreamingMediaDecoder.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=".*torchaudio.load_with_torchcodec.*",
                category=UserWarning,
            )
            wav, sr = torchaudio.load(str(path))  # (C, T)

        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        return wav  # (1, T)
    except Exception as e:
        if not _HAS_LIBROSA:
            raise RuntimeError(
                f"Failed to load {path} with torchaudio and librosa not available: {e}"
            )

    # librosa fallback
    y, sr = librosa.load(str(path), sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]  # (1,T)
    else:
        y = y.mean(axis=0, keepdims=True)  # (1,T)
    yt = torch.from_numpy(y.copy())
    if sr != target_sr:
        yt = torchaudio.functional.resample(yt, sr, target_sr)
    return yt  # (1, T)


class MP3AudioDataset(Dataset):
    def __init__(
        self,
        csv_path,
        audio_root,
        sr=16000,
        n_mels=64,
        duration_s=1.0,
        specaug: bool = False,
        time_mask_param: int = 8,
        freq_mask_param: int = 8,
    ):
        self.df = pd.read_csv(csv_path)
        self.audio_root = Path(audio_root)
        self.sr = sr
        self.samples = int(duration_s * sr)

        self.melspec = T.MelSpectrogram(
            sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels, center=True
        )
        self.to_db = T.AmplitudeToDB(top_db=80)

        # SpecAugment (applied only in __getitem__ when enabled)
        self.specaug = specaug
        self._time_mask = T.TimeMasking(time_mask_param=time_mask_param)
        self._freq_mask = T.FrequencyMasking(freq_mask_param=freq_mask_param)

        # Basic checks
        if "filename" not in self.df.columns or "class_num" not in self.df.columns:
            raise ValueError("CSV must contain 'filename' and 'class_num' columns.")

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, stem: str) -> Path:
        p_mp3 = self.audio_root / f"{stem}.mp3"
        if p_mp3.exists():
            return p_mp3
        p_wav = self.audio_root / f"{stem}.wav"
        if p_wav.exists():
            return p_wav
        raise FileNotFoundError(
            f"Could not find {stem}.mp3 or {stem}.wav in {self.audio_root}"
        )

    def __getitem__(self, i):
        row = self.df.iloc[i]
        stem = row["filename"]
        p = self._resolve_path(stem)

        wav = _safe_load_audio(p, self.sr)  # (1, T)

        # Pad/crop to exact length
        if wav.shape[-1] < self.samples:
            wav = torch.nn.functional.pad(wav, (0, self.samples - wav.shape[-1]))
        else:
            wav = wav[:, : self.samples]

        mel = self.melspec(wav)  # (1, n_mels, time)
        mel_db = self.to_db(mel).clamp(min=-80, max=80)
        # per-sample standardization
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        # Optional SpecAugment (only on training set; enable by dataset flag in train split)
        if self.specaug:
            # Apply masks on a clone to be safe
            mel_db = self._freq_mask(self._time_mask(mel_db.clone()))

        y = int(row["class_num"])
        return mel_db, y


class MP3InferenceDataset(Dataset):
    def __init__(
        self,
        csv_path,
        audio_root,
        sr=16000,
        n_mels=64,
        duration_s=1.0,
        per_sample_norm: bool = True,
        align_stats: Optional[Tuple[float, float, float, float]] = None,
        align_alpha: float = 1.0,
        align_clip_std: float = 0.0,
        cache_dir: Optional[str] = None,
    ):
        self.df = pd.read_csv(csv_path)
        self.audio_root = Path(audio_root)
        self.sr = sr
        self.samples = int(duration_s * sr)

        self.melspec = T.MelSpectrogram(
            sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels, center=True
        )
        self.to_db = T.AmplitudeToDB(top_db=80)
        self.per_sample_norm = per_sample_norm
        self.align_stats = align_stats
        self.align_alpha = float(align_alpha)
        self.align_clip_std = float(align_clip_std)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        if "filename" not in self.df.columns:
            raise ValueError("CSV must contain 'filename' column for inference.")

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, stem: str) -> Path:
        p_mp3 = self.audio_root / f"{stem}.mp3"
        if p_mp3.exists():
            return p_mp3
        p_wav = self.audio_root / f"{stem}.wav"
        if p_wav.exists():
            return p_wav
        raise FileNotFoundError(
            f"Could not find {stem}.mp3 or {stem}.wav in {self.audio_root}"
        )

    def __getitem__(self, i):
        row = self.df.iloc[i]
        stem = row["filename"]
        cache_path = None
        if self.cache_dir is not None:
            dur_ms = int(round(float(self.samples) * 1000.0 / float(self.sr)))
            cache_name = f"{stem}__sr{self.sr}_m{self.melspec.n_mels}_d{dur_ms}.pt"
            cache_path = self.cache_dir / cache_name

        if cache_path is not None and cache_path.exists():
            mel_db = torch.load(cache_path, map_location="cpu").float()
        else:
            p = self._resolve_path(stem)

            wav = _safe_load_audio(p, self.sr)
            if wav.shape[-1] < self.samples:
                wav = torch.nn.functional.pad(wav, (0, self.samples - wav.shape[-1]))
            else:
                wav = wav[:, : self.samples]

            mel = self.melspec(wav)
            mel_db = self.to_db(mel).clamp(min=-80, max=80).cpu()
            if cache_path is not None:
                torch.save(mel_db, cache_path)

        if self.align_stats is not None:
            src_mean, src_std, tgt_mean, tgt_std = self.align_stats
            aligned = (mel_db - tgt_mean) / (tgt_std + 1e-6)
            aligned = aligned * (src_std + 1e-6) + src_mean
            alpha = min(max(self.align_alpha, 0.0), 1.0)
            mel_db = (1.0 - alpha) * mel_db + alpha * aligned
            if self.align_clip_std > 0 and alpha > 0:
                lo = src_mean - self.align_clip_std * src_std
                hi = src_mean + self.align_clip_std * src_std
                mel_db = mel_db.clamp(min=lo, max=hi)

        if self.per_sample_norm:
            mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
        return mel_db, stem


def compute_logmel_global_stats(
    csv_path: str,
    audio_root: str,
    sr: int,
    n_mels: int,
    duration_s: float,
    batch_size: int,
    max_samples: int = 0,
    cache_dir: Optional[str] = None,
) -> tuple[float, float]:
    stats_ds = MP3InferenceDataset(
        csv_path=csv_path,
        audio_root=audio_root,
        sr=sr,
        n_mels=n_mels,
        duration_s=duration_s,
        per_sample_norm=False,
        align_stats=None,
        cache_dir=cache_dir,
    )
    loader = DataLoader(
        stats_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )

    total_count = 0
    total_sum = 0.0
    total_sq_sum = 0.0

    for features, _ in loader:
        if max_samples > 0 and total_count >= max_samples:
            break

        batch = features.float()
        if max_samples > 0:
            remaining = max_samples - total_count
            if remaining <= 0:
                break
            if batch.size(0) > remaining:
                batch = batch[:remaining]

        batch_count = batch.numel()
        total_count += int(batch_count)
        total_sum += float(batch.sum().item())
        total_sq_sum += float((batch * batch).sum().item())

    if total_count == 0:
        raise RuntimeError("No samples available to compute log-mel stats.")

    mean = total_sum / total_count
    var = max(total_sq_sum / total_count - mean * mean, 1e-12)
    std = float(np.sqrt(var))
    return float(mean), std


def run_inference_predictions(
    model: nn.Module,
    csv_path: str,
    audio_root: str,
    sr: int,
    n_mels: int,
    duration_s: float,
    batch_size: int,
    device: torch.device,
    class_dict: dict[int, str],
    per_sample_norm: bool,
    align_stats: Optional[Tuple[float, float, float, float]],
    align_alpha: float = 1.0,
    align_clip_std: float = 0.0,
    cache_dir: Optional[str] = None,
) -> pd.DataFrame:
    infer_ds = MP3InferenceDataset(
        csv_path=csv_path,
        audio_root=audio_root,
        sr=sr,
        n_mels=n_mels,
        duration_s=duration_s,
        per_sample_norm=per_sample_norm,
        align_stats=align_stats,
        align_alpha=align_alpha,
        align_clip_std=align_clip_std,
        cache_dir=cache_dir,
    )
    infer_loader = DataLoader(
        infer_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    pred_rows = []
    with torch.no_grad():
        for x, stems in infer_loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(1).cpu().tolist()
            for stem, pred_class in zip(stems, pred):
                pred_rows.append(
                    {
                        "filename": stem,
                        "pred_class_num": int(pred_class),
                        "pred_label": class_dict.get(int(pred_class), str(pred_class)),
                    }
                )

    return pd.DataFrame(pred_rows)


# ----------------------------
# Models
# ----------------------------
class TinyCNN(nn.Module):
    def __init__(self, n_classes=8, base_ch=32):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(1, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, padding=1),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(base_ch * 4, n_classes)

    def forward(self, x):
        x = self.feat(x)
        x = self.gap(x).squeeze(-1).squeeze(-1)
        return self.head(x)


class MobileNetV3Mel(nn.Module):
    """
    Wraps torchvision MobileNetV3-Small for log-mel inputs:
    - Replicates 1-ch to 3-ch
    """

    def __init__(self, n_classes=8, pretrained=True, freeze_backbone=False):
        super().__init__()
        if not _HAS_TORCHVISION:
            raise RuntimeError(
                "torchvision not available. Install torchvision to use mobilenetv3."
            )
        self.backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
        # Replace classifier head
        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, n_classes)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for name, p in self.backbone.features.named_parameters():
                p.requires_grad = False

    def forward(self, x):
        # x: (B,1,H,W) -> (B,3,H,W)
        x = x.repeat(1, 3, 1, 1)
        return self.backbone(x)


# ----------------------------
# Training / Eval
# ----------------------------
def make_loaders(
    csv_path,
    audio_root,
    sr,
    n_mels,
    duration_s,
    batch_size,
    val_frac,
    specaug_train: bool,
    seed: int,
    num_workers: int = 2,
):
    set_seed(seed)
    full = MP3AudioDataset(
        csv_path, audio_root, sr=sr, n_mels=n_mels, duration_s=duration_s, specaug=False
    )
    n_test = int(len(full) * 0.2)
    n_val = int(len(full) * val_frac)
    n_train = len(full) - n_val - n_test
    train_ds, val_ds, test_ds = random_split(
        full, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(seed)
    )

    # Wrap train_ds with specaug if requested by re-instantiating dataset with same indices
    if specaug_train:
        # Create a training dataset with specaug enabled and a custom subset index mapping
        train_indices = (
            train_ds.indices if hasattr(train_ds, "indices") else list(range(n_train))
        )
        train_df = full.df.iloc[train_indices].reset_index(drop=True)

        # Create a temporary CSV in-memory-like by passing DataFrame to a copy of dataset
        # Simpler: write a small wrapper that pulls from original full dataset but toggles specaug
        class _AugView(Dataset):
            def __init__(self, base, indices, specaug=True):
                self.base = base
                self.indices = list(indices)
                self.base.specaug = specaug

            def __len__(self):
                return len(self.indices)

            def __getitem__(self, i):
                return self.base[self.indices[i]]

        train_loader = DataLoader(
            _AugView(full, train_indices, specaug=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


def train(
    model,
    train_loader,
    val_loader,
    class_weights,
    epochs,
    lr,
    weight_decay,
    device,
    patience=8,
    clip_grad=5.0,
):
    # criterion = nn.CrossEntropyLoss(
    #     weight=class_weights.to(device) if class_weights is not None else None
    # )
    # use instead of CE:
    # criterion = FocalLoss(gamma=1.5, alpha=class_weights.to(device)
    # Build a CxC cost matrix (higher = worse)
    # Infer number of classes from class_weights when available, otherwise default to 8
    if class_weights is not None:
        C = int(class_weights.numel())
    else:
        C = 8
    cost = torch.ones(C, C)  # default cost 1
    cost.fill_diagonal_(0.0)  # correct preds cost 0
    cost[0, 1] = 3.0  # <<< make (ships→ambient) 3x more costly

    class CostSensitiveCE(torch.nn.Module):
        def __init__(self, base_weight=None, cost_matrix=None):
            super().__init__()
            self.base_weight = base_weight  # class weights tensor or None
            self.cost = cost_matrix  # [C, C] tensor on device

        def forward(self, logits, targets):
            # standard CE per-sample
            ce = torch.nn.functional.cross_entropy(
                logits, targets, weight=self.base_weight, reduction="none"
            )  # [B]
            with torch.no_grad():
                preds = logits.argmax(dim=1)  # [B]
                # look up cost for (true, pred)
                penalty = self.cost[targets, preds]  # [B]
            return (ce * penalty).mean()

    # # usage
    # cost_t = cost.to(device)
    # criterion = CostSensitiveCE(base_weight=class_weights.to(device), cost_matrix=cost_t)
    import torch.nn.functional as F

    class CostSensitiveCE_Gated(nn.Module):
        def __init__(self, base_weight=None, alpha=1.5, p0_gate=0.20):
            """
            alpha: max extra multiplier when the model believes class 0 strongly
            p0_gate: only apply when p(class 0) >= this threshold (for y==4 samples)
            """
            super().__init__()
            self.base_weight = base_weight
            self.alpha = alpha
            self.p0_gate = p0_gate

        def forward(self, logits, targets):
            ce = F.cross_entropy(
                logits, targets, weight=self.base_weight, reduction="none"
            )  # [B]
            probs = F.softmax(logits, dim=1)  # [B, C]
            p0 = probs[:, 0]  # [B]
            is_c4 = targets == 4

            # penalty = 1 + alpha * p0, but only when y==4 and p0 >= gate
            penalty = torch.ones_like(ce)
            penalty[is_c4 & (p0 >= self.p0_gate)] = (
                1.0 + self.alpha * p0[is_c4 & (p0 >= self.p0_gate)]
            )
            return (ce * penalty).mean()

    # criterion = CostSensitiveCE_Gated(base_weight=class_weights.to(device), alpha=1.2, p0_gate=0.2)
    # # tune alpha in {1.0, 1.2, 1.5}; p0_gate in {0.15, 0.20, 0.25}

    class CEPlusPairMargin(nn.Module):
        def __init__(
            self, base_weight=None, margin=0.5, lam=0.5, symmetric=False, lam0=0.2
        ):
            super().__init__()
            self.base_weight = base_weight
            self.margin = margin
            self.lam = lam
            self.symmetric = symmetric
            self.lam0 = lam0

        def forward(self, logits, targets):
            ce = F.cross_entropy(
                logits, targets, weight=self.base_weight, reduction="mean"
            )
            z0, z4 = logits[:, 0], logits[:, 4]

            # For true class 4: encourage z4 - z0 >= margin
            m4 = F.relu(self.margin - (z4 - z0))[targets == 4]
            pair = m4.mean() if m4.numel() else 0.0

            if self.symmetric:
                # (optional) For true class 0: encourage z0 - z4 >= margin (usually with smaller weight)
                m0 = F.relu(self.margin - (z0 - z4))[targets == 0]
                pair = pair + self.lam0 * (m0.mean() if m0.numel() else 0.0)

            return ce + self.lam * pair

    # criterion = CEPlusPairMargin(base_weight=class_weights.to(device),
    #                          margin=0.5, lam=0.25, symmetric=False)
    # try lam in {0.25, 0.5}; margin in {0.3, 0.5}

    class CEPlusPairMargin_0405(nn.Module):
        def __init__(
            self,
            base_weight=None,
            margin=0.5,
            lam=0.5,
            symmetric=False,
            lam0=0.2,
            lam5=0.2,
        ):
            """
            margin: desired logit gap for target=4 vs {0,5}
            lam:    strength for the (y==4) pair loss terms
            symmetric: if True, also enforce margins for y==0 and y==5 against 4
            lam0/lam5: strengths for the symmetric parts
            """
            super().__init__()
            self.base_weight = base_weight
            self.margin = margin
            self.lam = lam
            self.symmetric = symmetric
            self.lam0 = lam0
            self.lam5 = lam5

        def forward(self, logits, targets):
            ce = F.cross_entropy(
                logits, targets, weight=self.base_weight, reduction="mean"
            )

            z0 = logits[:, 0]
            z4 = logits[:, 4]
            z5 = logits[:, 5]

            # For true class 4: enforce z4 - z0 >= margin and z4 - z5 >= margin
            m40 = F.relu(self.margin - (z4 - z0))[targets == 4]
            m45 = F.relu(self.margin - (z4 - z5))[targets == 4]
            pair = 0.0
            if m40.numel():
                pair = pair + m40.mean()
            if m45.numel():
                pair = pair + m45.mean()
            pair = self.lam * pair

            if self.symmetric:
                # (optional) for true class 0: enforce z0 - z4 >= margin
                m04 = F.relu(self.margin - (z0 - z4))[targets == 0]
                if m04.numel():
                    pair = pair + self.lam0 * m04.mean()

                # (optional) for true class 5: enforce z5 - z4 >= margin
                m54 = F.relu(self.margin - (z5 - z4))[targets == 5]
                if m54.numel():
                    pair = pair + self.lam5 * m54.mean()

            return ce + pair

    # criterion = nn.BCEWithLogitsLoss(
    #     weight=class_weights.to(device) if class_weights is not None else None
    # )
    criterion = CEPlusPairMargin_0405(
        base_weight=class_weights.to(device) if class_weights is not None else None,
        margin=0.5,
        lam=0.5,
        symmetric=False,
        lam0=0.2,
        lam5=0.2,
    )
    logger.info(
        "Using loss: %s",
        criterion.__class__.__name__
        + (f" with class weights" if class_weights is not None else ""),
    )
    # criterion = nn.CrossEntropyLoss(
    #     weight=class_weights.to(device) if class_weights is not None else None
    # )

    optim = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", factor=0.5, patience=3
    )

    best_state, best_val = None, float("inf")
    bad = 0

    for epoch in range(1, epochs + 1):
        # Train
        model.train()

        # if epoch <= 8:
        #     criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        # else:
        #     criterion = FocalLoss(gamma=1.5, alpha=class_weights.to(device))

        tr_loss = tr_correct = tr_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            logits = model(x)
            # criterion expects integer class targets (CrossEntropy-based), pass `y` directly
            loss = criterion(logits, y)
            loss.backward()
            if clip_grad is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optim.step()

            tr_loss += loss.item() * y.size(0)
            tr_correct += (logits.argmax(1) == y).sum().item()
            tr_total += y.size(0)

        tr_loss /= max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        # Validate
        model.eval()
        va_loss = va_correct = va_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                va_loss += loss.item() * y.size(0)
                va_correct += (logits.argmax(1) == y).sum().item()
                va_total += y.size(0)

        va_loss /= max(1, va_total)
        va_acc = va_correct / max(1, va_total)

        sched.step(va_loss)
        logger.info(
            f"Epoch {epoch:02d} | Train: Loss {tr_loss:.4f}/ Accuracy {tr_acc:.3f} | Val: Loss {va_loss:.4f}/ Accuracy {va_acc:.3f}"
        )

        if va_loss < best_val - 1e-4:
            best_val = va_loss
            best_state = deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                logger.info("Early stop.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def evaluate(model, loader, device):
    model.eval()
    ce_correct = 0
    total = 0
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            ce_correct += (pred == y).sum().item()
            total += y.size(0)
            preds.append(pred.cpu().numpy())
            targets.append(y.cpu().numpy())
    acc = ce_correct / max(1, total)
    preds = np.concatenate(preds) if preds else np.array([])
    targets = np.concatenate(targets) if targets else np.array([])
    logger.info(f"Validation accuracy: {acc:.4f}")
    return acc, preds, targets


def make_metrics_and_plots(
    preds,
    targets,
    class_names=None,
    normalize_cm=False,
    cm_path="confusion_matrix.png",
    csv_path="metrics_report.csv",
):
    """
    Build confusion matrix, per-class metrics, and overall accuracy.
    Saves a confusion matrix plot and a CSV of metrics.
    """
    if len(preds) == 0:
        logger.warning("No predictions to evaluate.")
        return

    n_classes = int(max(max(preds), max(targets))) + 1
    if class_names is None or len(class_names) != n_classes:
        class_names = [str(i) for i in range(n_classes)]

    # Confusion matrix
    cm = confusion_matrix(targets, preds, labels=list(range(n_classes)))
    cm_disp = cm.astype(float)
    if normalize_cm:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_disp = cm / row_sums

    # Plot confusion matrix with a lighter, high-contrast colormap
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_disp, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=range(n_classes),
        yticks=range(n_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix" + (" (normalized)" if normalize_cm else ""),
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells
    fmt = ".2f" if normalize_cm else "d"
    thresh = cm_disp.max() / 2.0 if cm_disp.size > 0 else 0.0
    for i in range(n_classes):
        for j in range(n_classes):
            val = cm_disp[i, j]
            ax.text(
                j,
                i,
                format(val, fmt),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved confusion matrix to {cm_path}")

    # Metrics
    overall_acc = accuracy_score(targets, preds)
    prec, rec, f1, support = precision_recall_fscore_support(
        targets, preds, labels=list(range(n_classes)), average=None, zero_division=0
    )
    # "Per-class accuracy" is the same as recall for each class (TP / true count of class)
    per_class_acc = rec

    # Macro/weighted averages
    macro = precision_recall_fscore_support(
        targets, preds, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        targets, preds, average="weighted", zero_division=0
    )

    # Build table (per-class rows + overall summary rows)
    import pandas as pd

    df = pd.DataFrame(
        {
            "class": class_names,
            "support": support,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "per_class_accuracy": per_class_acc,  # same as recall
        }
    )
    # Overall rows
    overall_df = pd.DataFrame(
        [
            {
                "class": "OVERALL",
                "support": support.sum(),
                "precision": "",
                "recall": "",
                "f1": "",
                "per_class_accuracy": "",
            },
            {
                "class": "macro_avg",
                "support": support.sum(),
                "precision": macro[0],
                "recall": macro[1],
                "f1": macro[2],
                "per_class_accuracy": "",
            },
            {
                "class": "weighted_avg",
                "support": support.sum(),
                "precision": weighted[0],
                "recall": weighted[1],
                "f1": weighted[2],
                "per_class_accuracy": "",
            },
            {
                "class": "overall_accuracy",
                "support": support.sum(),
                "precision": "",
                "recall": "",
                "f1": "",
                "per_class_accuracy": overall_acc,
            },
        ]
    )
    full = pd.concat([df, overall_df], ignore_index=True)

    # Pretty print
    with pd.option_context(
        "display.max_rows", None, "display.max_columns", None, "display.width", 120
    ):
        logger.info("=== Classification Metrics ===\n%s", full.to_string(index=False))

    # Save CSV
    full.to_csv(csv_path, index=False)
    logger.info(f"Saved metrics table to {csv_path}")


# ----------------------------
# Typer-based CLI
# ----------------------------
app = typer.Typer(add_completion=False)


@app.command("segment")
def segment(
    input_file: str = typer.Argument(
        ..., help="Input audio file to split into 1s chunks"
    ),
    label: str = typer.Option(
        ..., help="Label string for all produced chunks (one of the 8 classes)"
    ),
    output_dir: str = typer.Option(
        "data/segments", help="Directory to write 1s segments"
    ),
    csv_out: str = typer.Option(
        "data/segments/chunk_labels.csv", help="CSV to append segment metadata"
    ),
):
    """Split a single audio file into non-overlapping 1-second MP3 segments and append CSV rows.

    This automates the fixed-length segmentation (Tsegment = 1s) described in the paper.
    """
    from pydub import AudioSegment
    from pathlib import Path
    import csv

    class_dict = {
        "whale": 0,
        "fish": 1,
        "unidentified": 2,
        "physical": 3,
        "ships": 4,
        "communications": 5,
        "sonar": 6,
        "torpedo": 7,
    }

    p = Path(input_file)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_file(str(p))
    duration_ms = len(audio)
    chunk_ms = 1000
    rows = []
    for i in range(0, duration_ms, chunk_ms):
        chunk = audio[i : i + chunk_ms]
        if len(chunk) < chunk_ms:
            continue
        stem = f"{p.stem}_chunk{i // chunk_ms}_{label}"
        out_path = out_dir / f"{stem}.mp3"
        chunk.export(str(out_path), format="mp3")
        rows.append((stem, label, class_dict[label]))

    csv_p = Path(csv_out)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_p.exists()
    with open(csv_p, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["filename", "label", "class_num"])
        writer.writerows(rows)

    typer.echo(
        f"Exported {len(rows)} segments to {out_dir} and appended metadata to {csv_p}"
    )


@app.command("train")
def train_cmd(
    csv: str = typer.Argument(..., help="CSV with columns: filename, class_num"),
    audio_root: str = typer.Argument(
        ..., help="Directory containing <filename>.mp3 or .wav"
    ),
    model: str = typer.Option("tinycnn", help="Model type: tinycnn or mobilenetv3"),
    epochs: int = 150,
    batch_size: int = 62,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.15,
    seed: int = 42,
    sr: int = 16000,
    n_mels: int = 64,
    duration: float = 1.0,
    specaug: int = 0,
    base_ch: int = 32,
    pretrained: int = 1,
    freeze_backbone: int = 0,
    save: str = "quick-train.pt",
):
    """Train an 8-class classifier on the provided CSV/audio root."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    typer.echo("==== Dataset summary ====")
    class_distribution_report(csv)
    save_first_segment_visualization(csv, audio_root, sr, n_mels, duration)

    class_weights = compute_class_weights_from_csv(csv)
    typer.echo(f"Adjusted class weights: {class_weights.cpu().numpy()}")

    train_loader, val_loader, test_loader = make_loaders(
        csv_path=csv,
        audio_root=audio_root,
        sr=sr,
        n_mels=n_mels,
        duration_s=duration,
        batch_size=batch_size,
        val_frac=val_frac,
        specaug_train=bool(specaug),
        seed=seed,
        num_workers=2,
    )

    typer.echo(
        f"Train samples: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}"
    )

    # determine number of classes
    n_classes = int(class_weights.numel()) if class_weights is not None else 8

    if model == "tinycnn":
        net = TinyCNN(n_classes=n_classes, base_ch=base_ch).to(device)
    else:
        if not _HAS_TORCHVISION:
            raise RuntimeError("torchvision not installed; cannot use mobilenetv3.")
        net = MobileNetV3Mel(
            n_classes=n_classes,
            pretrained=bool(pretrained),
            freeze_backbone=bool(freeze_backbone),
        ).to(device)

    typer.echo(f"Using model: {model} on device: {device}")
    net = train(
        model=net,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
    )

    acc, preds, targets = evaluate(net, test_loader, device)

    # class names (ordered by index)
    class_names = [k for k, v in sorted(CLASS_8.items(), key=lambda kv: kv[1])]
    make_metrics_and_plots(
        preds=preds,
        targets=targets,
        class_names=class_names,
        normalize_cm=True,
        cm_path="confusion_matrix.png",
        csv_path="metrics_report.csv",
    )

    if save:
        out = Path(save)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": net.state_dict(),
                "model": model,
                "n_classes": n_classes,
                "sr": sr,
                "n_mels": n_mels,
            },
            str(out),
        )
        typer.echo(f"Saved best model to: {out}")


@app.command("infer")
def infer_cmd(
    checkpoint: str = typer.Argument(..., help="Path to saved .pt checkpoint"),
    csv: str = typer.Argument(..., help="CSV of target segments to run inference on"),
    audio_root: str = typer.Argument(..., help="Audio root for target CSV"),
    pred_csv: str = typer.Option("predictions.csv", help="Output CSV for predictions"),
    batch_size: int = 62,
    align_features: int = 0,
    align_source_csv: str = "",
    align_source_audio_root: str = "",
    align_max_samples: int = 0,
    align_alpha: float = 0.2,
    align_clip_std: float = 3.0,
    align_per_sample_norm: int = 1,
    compare_align_deltas: int = 0,
    spectrogram_cache_dir: str = "",
    pred_csv_noalign: str = "",
    pred_csv_align: str = "",
    pred_delta_csv: str = "",
):
    """Run inference from a saved checkpoint. Supports optional feature alignment to source stats."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint, map_location=device)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("state_dict", ckpt)
        ckpt_model = ckpt.get("model", "tinycnn")
        ckpt_n_classes = int(ckpt.get("n_classes", 2))
    else:
        state_dict = ckpt
        ckpt_model = "tinycnn"
        ckpt_n_classes = 2

    if ckpt_model == "tinycnn":
        model = TinyCNN(n_classes=ckpt_n_classes).to(device)
    else:
        model = MobileNetV3Mel(
            n_classes=ckpt_n_classes, pretrained=False, freeze_backbone=False
        ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    pred_csv_base = Path(pred_csv)
    pred_csv_noalign_p = (
        Path(pred_csv_noalign)
        if pred_csv_noalign
        else pred_csv_base.with_name(
            f"{pred_csv_base.stem}_noalign{pred_csv_base.suffix or '.csv'}"
        )
    )
    pred_csv_align_p = (
        Path(pred_csv_align)
        if pred_csv_align
        else pred_csv_base.with_name(
            f"{pred_csv_base.stem}_align{pred_csv_base.suffix or '.csv'}"
        )
    )
    pred_delta_csv_p = (
        Path(pred_delta_csv)
        if pred_delta_csv
        else pred_csv_base.with_name(
            f"{pred_csv_base.stem}_deltas{pred_csv_base.suffix or '.csv'}"
        )
    )

    cache_root = Path(spectrogram_cache_dir) if spectrogram_cache_dir else None
    source_cache_dir = str(cache_root / "source") if cache_root is not None else None
    target_cache_dir = str(cache_root / "target") if cache_root is not None else None
    if cache_root is not None:
        (cache_root / "source").mkdir(parents=True, exist_ok=True)
        (cache_root / "target").mkdir(parents=True, exist_ok=True)
        typer.echo(f"Using spectrogram cache root: {cache_root}")

    align_stats = None
    use_alignment = bool(align_features) or bool(compare_align_deltas)
    align_alpha = min(max(float(align_alpha), 0.0), 1.0)
    align_clip_std = max(float(align_clip_std), 0.0)
    align_per_sample_norm = bool(align_per_sample_norm)

    if use_alignment:
        if not align_source_csv or not align_source_audio_root:
            raise ValueError(
                "--align-source-csv and --align-source-audio-root are required when using feature alignment"
            )
        typer.echo("Computing source/target log-mel stats for alignment...")
        src_mean, src_std = compute_logmel_global_stats(
            align_source_csv,
            align_source_audio_root,
            16000,
            64,
            1.0,
            batch_size,
            max_samples=align_max_samples,
            cache_dir=source_cache_dir,
        )
        tgt_mean, tgt_std = compute_logmel_global_stats(
            csv,
            audio_root,
            16000,
            64,
            1.0,
            batch_size,
            max_samples=align_max_samples,
            cache_dir=target_cache_dir,
        )
        align_stats = (src_mean, src_std, tgt_mean, tgt_std)
        typer.echo(
            f"[align] src(mean={src_mean:.4f}, std={src_std:.4f}) | tgt(mean={tgt_mean:.4f}, std={tgt_std:.4f})"
        )

    if bool(compare_align_deltas):
        df_noalign = run_inference_predictions(
            model,
            csv,
            audio_root,
            16000,
            64,
            1.0,
            batch_size,
            device,
            {0: "ships", 1: "ambient_or_non_ships"},
            align_per_sample_norm,
            None,
            align_alpha=0.0,
            align_clip_std=0.0,
            cache_dir=target_cache_dir,
        )
        pred_csv_noalign_p.parent.mkdir(parents=True, exist_ok=True)
        df_noalign.to_csv(pred_csv_noalign_p, index=False)

        df_align = run_inference_predictions(
            model,
            csv,
            audio_root,
            16000,
            64,
            1.0,
            batch_size,
            device,
            {0: "ships", 1: "ambient_or_non_ships"},
            align_per_sample_norm,
            align_stats,
            align_alpha=align_alpha,
            align_clip_std=align_clip_std,
            cache_dir=target_cache_dir,
        )
        pred_csv_align_p.parent.mkdir(parents=True, exist_ok=True)
        df_align.to_csv(pred_csv_align_p, index=False)

        merged = df_noalign.merge(
            df_align, on="filename", suffixes=("_noalign", "_align"), how="inner"
        )
        merged["changed"] = (
            merged["pred_class_num_noalign"] != merged["pred_class_num_align"]
        )
        changed = merged[merged["changed"]].copy()
        changed["transition"] = (
            changed["pred_class_num_noalign"].astype(str)
            + "->"
            + changed["pred_class_num_align"].astype(str)
        )
        pred_delta_csv_p.parent.mkdir(parents=True, exist_ok=True)
        changed.to_csv(pred_delta_csv_p, index=False)
        typer.echo(f"Changed predictions: {len(changed)}/{len(merged)}")
    else:
        df_preds = run_inference_predictions(
            model,
            csv,
            audio_root,
            16000,
            64,
            1.0,
            batch_size,
            device,
            {0: "ships", 1: "ambient_or_non_ships"},
            align_per_sample_norm,
            align_stats if bool(align_features) else None,
            align_alpha=align_alpha if bool(align_features) else 0.0,
            align_clip_std=align_clip_std if bool(align_features) else 0.0,
            cache_dir=target_cache_dir,
        )
        out_csv = Path(pred_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df_preds.to_csv(out_csv, index=False)
        typer.echo(f"Inference complete. Saved predictions to: {out_csv}")


if __name__ == "__main__":
    app()
# # Tiny CNN
# python main.py --csv "data/labels/chunk_labels.csv" --audio-root "data/segments" --model tinycnn

# # MobileNetV3 transfer learning
# python main.py --csv "data/labels/chunk_labels.csv" --audio-root "data/segments" --model mobilenetv3 --freeze-backbone 1

# # With SpecAugment and smaller batch
# python main.py --csv "data/labels/chunk_labels.csv" --audio-root "data/segments" --specaug 1 --batch-size 16
