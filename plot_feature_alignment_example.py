#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
import logging
from utils import setup_logging, get_logger


setup_logging()
logger = get_logger(__name__)

try:
    import librosa

    _HAS_LIBROSA = True
except Exception:
    _HAS_LIBROSA = False


def _safe_load_audio(path: Path, target_sr: int) -> torch.Tensor:
    path = Path(path)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*StreamingMediaDecoder.*", category=UserWarning
            )
            warnings.filterwarnings(
                "ignore",
                message=".*torchaudio.load_with_torchcodec.*",
                category=UserWarning,
            )
            wav, sr = torchaudio.load(str(path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        return wav
    except Exception as exc:
        if not _HAS_LIBROSA:
            raise RuntimeError(
                f"Failed to load {path} and librosa fallback unavailable: {exc}"
            )

    y, sr = librosa.load(str(path), sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]
    else:
        y = y.mean(axis=0, keepdims=True)
    yt = torch.from_numpy(y.copy())
    if sr != target_sr:
        yt = torchaudio.functional.resample(yt, sr, target_sr)
    return yt


def _resolve_audio(stem: str, audio_root: Path) -> Path:
    p_mp3 = audio_root / f"{stem}.mp3"
    if p_mp3.exists():
        return p_mp3
    p_wav = audio_root / f"{stem}.wav"
    if p_wav.exists():
        return p_wav
    raise FileNotFoundError(f"Could not find {stem}.mp3 or {stem}.wav in {audio_root}")


def _compute_logmel_db(
    audio_path: Path, sr: int, n_mels: int, duration_s: float
) -> torch.Tensor:
    wav = _safe_load_audio(audio_path, sr)
    samples = int(duration_s * sr)
    if wav.shape[-1] < samples:
        wav = torch.nn.functional.pad(wav, (0, samples - wav.shape[-1]))
    else:
        wav = wav[:, :samples]

    melspec = T.MelSpectrogram(
        sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels, center=True
    )
    to_db = T.AmplitudeToDB(top_db=80)
    mel_db = to_db(melspec(wav)).clamp(min=-80, max=80)
    return mel_db.cpu()


def _compute_global_stats(
    csv_path: Path,
    audio_root: Path,
    sr: int,
    n_mels: int,
    duration_s: float,
    max_samples: int,
) -> tuple[float, float]:
    df = pd.read_csv(csv_path)
    if "filename" not in df.columns:
        raise ValueError(f"CSV missing 'filename' column: {csv_path}")

    total_count = 0
    total_sum = 0.0
    total_sq_sum = 0.0

    limit = len(df) if max_samples <= 0 else min(max_samples, len(df))
    for idx in range(limit):
        stem = str(df.iloc[idx]["filename"])
        p = _resolve_audio(stem, audio_root)
        mel_db = _compute_logmel_db(p, sr, n_mels, duration_s)
        arr = mel_db.numpy().astype(np.float64)
        total_count += arr.size
        total_sum += float(arr.sum())
        total_sq_sum += float((arr * arr).sum())

    if total_count == 0:
        raise RuntimeError("No samples available to compute global stats.")

    mean = total_sum / total_count
    var = max(total_sq_sum / total_count - mean * mean, 1e-12)
    std = float(np.sqrt(var))
    return float(mean), std


def _pca_2d_from_frames(mel_db: np.ndarray) -> np.ndarray:
    # mel_db shape: [n_mels, time]
    x = mel_db.T  # [time, n_mels]
    x = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, :2] * s[:2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize one-example feature alignment before/after domain matching."
    )
    p.add_argument("--source-csv", required=True)
    p.add_argument("--source-audio-root", required=True)
    p.add_argument("--target-csv", required=True)
    p.add_argument("--target-audio-root", required=True)
    p.add_argument(
        "--example-index",
        type=int,
        default=49,
        help="0-based index in target CSV (49 = chunk 50)",
    )
    p.add_argument(
        "--example-stem",
        default="",
        help="Optional filename stem to override --example-index",
    )
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--n-mels", type=int, default=64)
    p.add_argument("--duration", type=float, default=1.0)
    p.add_argument("--align-alpha", type=float, default=0.3)
    p.add_argument("--align-clip-std", type=float, default=3.0)
    p.add_argument("--stats-max-samples", type=int, default=2000)
    p.add_argument("--out-prefix", default="feature_align_example")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    src_csv = Path(args.source_csv)
    src_root = Path(args.source_audio_root)
    tgt_csv = Path(args.target_csv)
    tgt_root = Path(args.target_audio_root)

    src_mean, src_std = _compute_global_stats(
        src_csv, src_root, args.sr, args.n_mels, args.duration, args.stats_max_samples
    )
    tgt_mean, tgt_std = _compute_global_stats(
        tgt_csv, tgt_root, args.sr, args.n_mels, args.duration, args.stats_max_samples
    )

    tgt_df = pd.read_csv(tgt_csv)
    if "filename" not in tgt_df.columns:
        raise ValueError(f"CSV missing 'filename' column: {tgt_csv}")

    if args.example_stem:
        stem = args.example_stem
    else:
        idx = max(0, min(args.example_index, len(tgt_df) - 1))
        stem = str(tgt_df.iloc[idx]["filename"])

    p = _resolve_audio(stem, tgt_root)
    mel_db = _compute_logmel_db(p, args.sr, args.n_mels, args.duration)
    mel_np = mel_db.squeeze(0).numpy()

    aligned = (mel_np - tgt_mean) / (tgt_std + 1e-6)
    aligned = aligned * (src_std + 1e-6) + src_mean
    alpha = min(max(float(args.align_alpha), 0.0), 1.0)
    aligned = (1.0 - alpha) * mel_np + alpha * aligned

    if args.align_clip_std > 0 and alpha > 0:
        lo = src_mean - args.align_clip_std * src_std
        hi = src_mean + args.align_clip_std * src_std
        aligned = np.clip(aligned, lo, hi)

    diff = aligned - mel_np

    proj_before = _pca_2d_from_frames(mel_np)
    proj_after = _pca_2d_from_frames(aligned)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    im0 = axes[0, 0].imshow(mel_np, origin="lower", aspect="auto", cmap="magma")
    axes[0, 0].set_title("Target Example (Before Alignment)")
    axes[0, 0].set_xlabel("Frame")
    axes[0, 0].set_ylabel("Mel Bin")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(aligned, origin="lower", aspect="auto", cmap="magma")
    axes[0, 1].set_title(f"After Alignment (alpha={alpha:.2f})")
    axes[0, 1].set_xlabel("Frame")
    axes[0, 1].set_ylabel("Mel Bin")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    vmax = max(abs(diff.min()), abs(diff.max()))
    im2 = axes[1, 0].imshow(
        diff, origin="lower", aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax
    )
    axes[1, 0].set_title("Difference (After - Before)")
    axes[1, 0].set_xlabel("Frame")
    axes[1, 0].set_ylabel("Mel Bin")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    axes[1, 1].scatter(
        proj_before[:, 0], proj_before[:, 1], s=10, alpha=0.6, label="before"
    )
    axes[1, 1].scatter(
        proj_after[:, 0], proj_after[:, 1], s=10, alpha=0.6, label="after"
    )
    axes[1, 1].set_title("Frame-wise 2D PCA Projection")
    axes[1, 1].set_xlabel("PC1")
    axes[1, 1].set_ylabel("PC2")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.2)

    fig.suptitle(
        f"Feature Alignment Example: {stem}\n"
        f"source(mean={src_mean:.3f}, std={src_std:.3f}) | target(mean={tgt_mean:.3f}, std={tgt_std:.3f})",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_png = Path(f"{args.out_prefix}_plots.png")
    out_npz = Path(f"{args.out_prefix}_arrays.npz")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        out_npz,
        stem=stem,
        before=mel_np,
        after=aligned,
        diff=diff,
        src_mean=src_mean,
        src_std=src_std,
        tgt_mean=tgt_mean,
        tgt_std=tgt_std,
        align_alpha=alpha,
        align_clip_std=float(args.align_clip_std),
    )

    logger.info(f"Saved plot: {out_png}")
    logger.info(f"Saved arrays: {out_npz}")


if __name__ == "__main__":
    main()
