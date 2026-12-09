"""Small CPU-compatible TTS baseline: char encoder -> duration -> mel decoder.

Not a production TTS — a functional baseline that produces valid mel
spectrograms, trainable on CPU in minutes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int = 5, dropout: float = 0.0) -> None:
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, kernel, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(cout, cout, kernel, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DurationPredictor(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, dim, T) -> log-duration seconds (B, 1, T)."""
        return self.net(x).squeeze(1)


class MelDecoder(nn.Module):
    def __init__(self, dim: int, n_mels: int, n_layers: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.inp = nn.Conv1d(dim, dim, 5, padding=2)
        self.blocks = nn.ModuleList(ConvBlock(dim, dim, dropout=dropout) for _ in range(n_layers))
        self.out = nn.Conv1d(dim, n_mels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, dim, T_frames) -> mel (B, n_mels, T_frames)."""
        x = F.gelu(self.inp(x))
        for block in self.blocks:
            x = block(x)
        return self.out(x)


class MicroTTS(nn.Module):
    """Text -> mel acoustic model with explicit duration prediction."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_mels: int = 80,
        mel_layers: int = 4,
        min_char_sec: float = 0.03,
        max_char_sec: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.min_char_sec = min_char_sec
        self.max_char_sec = max_char_sec
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            ConvBlock(d_model, d_model, dropout=dropout),
            ConvBlock(d_model, d_model, dropout=dropout),
        )
        self.duration = DurationPredictor(d_model)
        self.decoder = MelDecoder(d_model, n_mels, mel_layers, dropout=dropout)

    def encode(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        """(B, T) -> (B, d_model, T) hidden states."""
        x = self.embedding(text_ids).transpose(1, 2)
        x = x * text_mask.unsqueeze(1).float()
        return self.encoder(x)

    def predict_log_durations(self, hidden: torch.Tensor) -> torch.Tensor:
        """(B, d, T) -> (B, T) log seconds per char."""
        return self.duration(hidden)

    def lengths_regulate(
        self, hidden: torch.Tensor, durations_sec: torch.Tensor, fps: float
    ) -> torch.Tensor:
        """Repeat hidden states by predicted frame counts -> (B, d, T_frames)."""
        # durations_sec (B, T) in seconds -> frames
        frames = (durations_sec.clamp(min=0.0) * fps).round().long()
        frames = frames.clamp(min=1)
        b, t, d = hidden.shape[0], hidden.shape[1], hidden.shape[2]
        # build per-sample then pad-free concat is awkward in batch; do loop
        pieces = []
        for i in range(b):
            idx = torch.repeat_interleave(
                torch.arange(t, device=hidden.device), frames[i]
            )
            pieces.append(hidden[i][idx])  # (T_frames_i, d)
        # pad pieces to max length
        max_len = max(p.shape[0] for p in pieces)
        padded = hidden.new_zeros(b, max_len, d)
        for i, p in enumerate(pieces):
            padded[i, : p.shape[0]] = p
        return padded.transpose(1, 2)

    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        fps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mel (B, n_mels, T_frames), log_durations (B, T_chars))."""
        hidden = self.encode(text_ids, text_mask)
        log_dur = self.predict_log_durations(hidden)
        dur_sec = log_dur.exp().clamp(self.min_char_sec, self.max_char_sec)
        regulated = self.lengths_regulate(hidden.transpose(1, 2), dur_sec, fps)
        # regulated is (B, d, T); decoder expects (B, d, T)
        mel = self.decoder(regulated)
        return mel, log_dur

    def forward_teacher_forced(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        target_durations: torch.Tensor,
        fps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Training path: use ground-truth durations for length regulation."""
        hidden = self.encode(text_ids, text_mask)
        log_dur = self.predict_log_durations(hidden)
        regulated = self.lengths_regulate(hidden.transpose(1, 2), target_durations, fps)
        return self.decoder(regulated), log_dur
