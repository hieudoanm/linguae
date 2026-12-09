"""Audio decode, resampling and validation helpers."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to float32 mono numpy array + sample rate."""
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)
    return audio[:, 0], sr


def resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    from math import gcd

    g = gcd(src_sr, dst_sr)
    return resample_poly(audio, dst_sr // g, src_sr // g).astype(np.float32)


def to_tensor(audio: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(audio))


def save_wav(path: str, audio: np.ndarray | torch.Tensor, sr: int) -> None:
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(path, audio, sr)


@dataclass
class AudioStats:
    duration_s: float
    peak: float
    rms: float
    silent: bool


def stats(audio: np.ndarray, sr: int, silence_rms: float = 1e-3) -> AudioStats:
    rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
    return AudioStats(
        duration_s=len(audio) / sr,
        peak=float(np.max(np.abs(audio))) if audio.size else 0.0,
        rms=rms,
        silent=rms < silence_rms,
    )
