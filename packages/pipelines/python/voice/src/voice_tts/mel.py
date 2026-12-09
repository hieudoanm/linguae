"""Log-mel spectrogram features and Griffin-Lim vocoder (torch, CPU)."""

from __future__ import annotations

import numpy as np
import torch


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """(n_mels, n_fft//2+1) triangular mel filterbank."""
    if fmax is None:
        fmax = sr / 2

    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(np.array(fmin)), hz_to_mel(np.array(fmax)), n_mels + 2)
    freqs = mel_to_hz(mels)
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = freqs[i], freqs[i + 1], freqs[i + 2]
        up = (fft_freqs - lo) / max(c - lo, 1e-8)
        down = (hi - fft_freqs) / max(hi - c, 1e-8)
        fb[i] = np.maximum(np.minimum(up, down), 0.0)
    return torch.from_numpy(fb)


def log_mel(
    waveform: torch.Tensor,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """waveform (T,) -> log-mel (n_mels, n_frames)."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    window = torch.hann_window(n_fft)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    power = spec.abs().pow(2)  # (1, F, frames)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    mel = torch.matmul(fb, power.squeeze(0))
    return torch.log(torch.clamp(mel, min=1e-5))


def griffin_lim(
    mel: torch.Tensor,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    n_iter: int = 32,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """Invert a log-mel spectrogram to a waveform via Griffin-Lim."""
    device = mel.device
    mel_exp = mel.exp()  # (n_mels, frames)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax).to(device)
    # pseudo-inverse via least squares on the filterbank
    pinv = torch.linalg.pinv(fb)  # (F, n_mels): mel -> linear power
    power = torch.matmul(pinv, mel_exp)  # (F, frames)
    mag = power.clamp(min=1e-8).sqrt()

    angles = torch.exp(2j * torch.pi * torch.rand(mag.shape, device=device))
    window = torch.hann_window(n_fft, device=device)
    for _ in range(n_iter):
        complex_spec = mag * angles
        wav = torch.istft(
            complex_spec.unsqueeze(0),
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=None,
        ).squeeze(0)
        spec = torch.stft(
            wav.unsqueeze(0),
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        ).squeeze(0)
        angles = spec / spec.abs().clamp(min=1e-8)
    complex_spec = mag * angles
    wav = torch.istft(
        complex_spec.unsqueeze(0),
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=None,
    ).squeeze(0)
    return wav.clamp(-1.0, 1.0)


def pad_mels(
    mels: list[torch.Tensor], pad_value: float = -12.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad list of (n_mels, T_i) to (B, n_mels, T_max); returns tensor + frame mask."""
    t_max = max(m.shape[1] for m in mels)
    n_mels = mels[0].shape[0]
    out = torch.full((len(mels), n_mels, t_max), pad_value)
    mask = torch.zeros(len(mels), t_max, dtype=torch.bool)
    for i, m in enumerate(mels):
        out[i, :, : m.shape[1]] = m
        mask[i, : m.shape[1]] = True
    return out, mask
