"""Local CPU inference: text + checkpoint -> WAV."""

from __future__ import annotations

from pathlib import Path

import torch

from .audio import save_wav
from .evaluate import load_checkpoint
from .mel import griffin_lim


def synthesize(
    checkpoint: str,
    text: str,
    output: str,
    cfg: dict | None = None,
    gl_iterations: int = 64,
) -> str:
    device = torch.device("cpu")
    model, vocab, model_cfg = load_checkpoint(checkpoint, device)
    mel_cfg = model_cfg["features"]
    sr = model_cfg["audio"]["sample_rate"]
    hop = mel_cfg["hop_length"]
    fps = sr / hop

    ids = vocab.encode(text)
    if not ids:
        raise ValueError("text encodes to zero tokens")
    text_ids = torch.tensor([ids], device=device)
    mask = torch.ones_like(text_ids, dtype=torch.bool)

    model.eval()
    with torch.no_grad():
        mel, _log_dur = model(text_ids, mask, fps)

    wav = griffin_lim(
        mel[0].cpu(),
        sr,
        n_fft=mel_cfg["n_fft"],
        hop_length=hop,
        n_mels=mel_cfg["n_mels"],
        n_iter=gl_iterations,
        fmin=mel_cfg.get("fmin", 0.0),
        fmax=mel_cfg.get("fmax"),
    )
    wav = wav - wav.mean()  # remove DC offset from GL inversion
    peak = wav.abs().max()
    if peak > 1e-6:
        wav = wav / peak * 0.95  # normalize: model output is ~20 dB too quiet
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_wav(str(out), wav.numpy(), sr)
    return str(out)
