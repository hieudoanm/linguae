"""Load the Jarvis parquet dataset into text+waveform samples."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .audio import decode_wav, resample, stats


@dataclass
class Sample:
    text: str
    audio: np.ndarray  # float32 mono at target_sr
    speaker_id: str
    duration_s: float


def load_parquet(path: str | Path) -> list[tuple[str, bytes, str]]:
    """Return (text, wav_bytes, speaker_id) rows from a parquet file."""
    table = pq.read_table(str(path))
    rows = []
    names = table.column_names
    for i in range(table.num_rows):
        row = {c: table.column(c)[i].as_py() for c in names}
        audio = row.get("audio") or {}
        rows.append(
            (
                str(row.get("text", "")).strip(),
                audio.get("bytes", b""),
                str(row.get("speaker_id") or row.get("speaker") or "speaker_0"),
            )
        )
    return rows


def load_samples(
    parquet_path: str | Path,
    target_sr: int = 16000,
    min_duration: float = 0.4,
    max_duration: float = 15.0,
    max_samples: int | None = None,
) -> tuple[list[Sample], list[str]]:
    """Decode + resample + validate. Returns (samples, warnings)."""
    samples: list[Sample] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for idx, (text, wav_bytes, speaker) in enumerate(load_parquet(parquet_path)):
        if not text:
            warnings.append(f"row {idx}: empty transcript, skipped")
            continue
        if not wav_bytes:
            warnings.append(f"row {idx}: missing audio, skipped")
            continue
        try:
            audio, sr = decode_wav(wav_bytes)
        except Exception as exc:  # noqa: BLE001 - corrupt audio must not abort the dataset
            warnings.append(f"row {idx}: unreadable audio ({exc}), skipped")
            continue
        st = stats(audio, sr)
        if st.silent:
            warnings.append(f"row {idx}: silent audio, skipped")
            continue
        if not (min_duration <= st.duration_s <= max_duration):
            warnings.append(
                f"row {idx}: duration {st.duration_s:.2f}s outside [{min_duration}, {max_duration}], skipped"
            )
            continue
        h = hashlib.md5(audio.tobytes()).hexdigest()
        if h in seen:
            warnings.append(f"row {idx}: duplicate audio, skipped")
            continue
        seen.add(h)
        audio = resample(audio, sr, target_sr)
        samples.append(
            Sample(
                text=text,
                audio=audio,
                speaker_id=speaker,
                duration_s=len(audio) / target_sr,
            )
        )
        if max_samples and len(samples) >= max_samples:
            break
    return samples, warnings


def split_samples(
    samples: list[Sample], val_fraction: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    n_val = max(1, int(len(samples) * val_fraction))
    val_idx = set(order[:n_val].tolist())
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val


def augment_wave(wav: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Gain jitter, additive noise, and speed perturbation (±10%)."""
    gain_db = rng.uniform(-6.0, 6.0)
    wav = wav * (10.0 ** (gain_db / 20.0))

    rms = wav.pow(2).mean().sqrt().clamp(min=1e-6)
    snr_db = rng.uniform(15.0, 30.0)
    noise = torch.randn_like(wav) * (rms / (10.0 ** (snr_db / 20.0)))
    wav = wav + noise

    speed = rng.uniform(0.9, 1.1)
    if abs(speed - 1.0) > 1e-3:
        n = wav.shape[0]
        new_n = max(int(n / speed), 1)
        wav = torch.nn.functional.interpolate(
            wav.view(1, 1, -1).float(), size=new_n, mode="linear", align_corners=False
        ).view(-1)
    return wav.clamp(-1.0, 1.0)


def collate(
    batch: list[Sample],
    vocab,
    mel_fn,
    sr: int,
    hop: int,
    device: torch.device,
    augment: bool = False,
    seed: int = 0,
) -> dict:
    """Encode texts, compute log-mels and per-char durations (seconds)."""
    rng = random.Random(seed)
    texts = [vocab.encode(s.text) for s in batch]
    max_len = max(len(t) for t in texts)
    text_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    text_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, t in enumerate(texts):
        text_ids[i, : len(t)] = torch.tensor(t)
        text_mask[i, : len(t)] = True

    mels, mel_mask, durations = [], [], []
    for s in batch:
        wav = torch.from_numpy(np.ascontiguousarray(s.audio))
        if augment:
            wav = augment_wave(wav, rng)
        dur_s = float(wav.shape[0]) / sr
        mel = mel_fn(wav, sr)
        mels.append(mel)
        mel_mask.append(torch.ones(mel.shape[1], dtype=torch.bool))
        # distribute audio seconds evenly across characters
        durations.append(torch.full((len(s.text),), dur_s / max(len(s.text), 1)))

    from .mel import pad_mels

    mel_pad, frame_mask = pad_mels(mels)
    # durations per batch padded to max text len
    max_dur = max(len(d) for d in durations)
    dur = torch.zeros(len(batch), max_dur)
    dur_mask = torch.zeros(len(batch), max_dur, dtype=torch.bool)
    for i, d in enumerate(durations):
        dur[i, : len(d)] = d
        dur_mask[i, : len(d)] = True

    return {
        "text_ids": text_ids.to(device),
        "text_mask": text_mask.to(device),
        "mel": mel_pad.to(device),
        "frame_mask": frame_mask.to(device),
        "durations": dur.to(device),
        "dur_mask": dur_mask.to(device),
        "n_mels": mel_pad.shape[1],
        "hop": hop,
    }
