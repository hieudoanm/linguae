"""Evaluation: mel reconstruction, duration error, output audio validity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .dataset import load_samples, split_samples
from .mel import griffin_lim
from .model import MicroTTS
from .text import CharVocab
from .train import _mel_fn, set_seed


def load_checkpoint(
    path: str, device: torch.device
) -> tuple[MicroTTS, CharVocab, dict]:
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = state["config"]
    vocab = CharVocab.load(Path(path).parent / "vocab.json")
    model = MicroTTS(
        vocab_size=vocab.size,
        d_model=cfg["model"]["d_model"],
        n_mels=cfg["features"]["n_mels"],
        mel_layers=cfg["model"].get("mel_layers", 4),
        dropout=cfg["model"].get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, vocab, cfg


def evaluate(
    cfg: dict,
    checkpoint: str,
    data_dir: str | Path | None = None,
    out_dir: str = "outputs/eval",
) -> dict:
    set_seed(cfg["training"].get("seed", 42))
    device = torch.device("cpu")
    model, vocab, model_cfg = load_checkpoint(checkpoint, device)

    samples, _ = load_samples(
        Path(data_dir or cfg["data"]["parquet"]),
        target_sr=model_cfg["audio"]["sample_rate"],
        min_duration=cfg["data"].get("min_duration", 0.4),
        max_duration=cfg["data"].get("max_duration", 15.0),
        max_samples=cfg["data"].get("max_samples"),
    )
    _, val = split_samples(
        samples, cfg["data"].get("val_fraction", 0.05), cfg["training"].get("seed", 42)
    )
    val = val[: cfg["evaluation"].get("max_samples", 32)]

    sr = model_cfg["audio"]["sample_rate"]
    hop = model_cfg["features"]["hop_length"]
    fps = sr / hop
    mel_cfg = model_cfg["features"]

    rows = []
    mel_losses, dur_maes = [], []
    with torch.no_grad():
        for s in val:
            text_ids = torch.tensor([vocab.encode(s.text)])
            mask = torch.ones_like(text_ids, dtype=torch.bool)
            mel_pred, log_dur = model(text_ids.to(device), mask.to(device), fps)
            target = _mel_fn(torch.from_numpy(s.audio), sr, model_cfg)
            t = min(mel_pred.shape[2], target.shape[1])
            mel_loss = float((mel_pred[0, :, :t] - target[:, :t]).abs().mean())
            pred_dur = log_dur.exp().sum().item()
            dur_mae = abs(pred_dur - s.duration_s)
            mel_losses.append(mel_loss)
            dur_maes.append(dur_mae)

            wav = griffin_lim(
                mel_pred[0].cpu(),
                sr,
                n_fft=mel_cfg["n_fft"],
                hop_length=hop,
                n_mels=mel_cfg["n_mels"],
                n_iter=cfg["evaluation"].get("gl_iterations", 64),
                fmin=mel_cfg.get("fmin", 0.0),
                fmax=mel_cfg.get("fmax"),
            ).numpy()
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            rms = float(np.sqrt(np.mean(wav**2))) if wav.size else 0.0
            rows.append(
                {
                    "text": s.text[:60],
                    "target_duration_s": round(s.duration_s, 3),
                    "pred_duration_s": round(pred_dur, 3),
                    "duration_mae_s": round(dur_mae, 3),
                    "mel_l1": round(mel_loss, 4),
                    "output_peak": round(peak, 4),
                    "output_rms": round(rms, 5),
                    "valid_audio": bool(wav.size and peak > 1e-4 and rms > 1e-4),
                }
            )

    report = {
        "samples": len(rows),
        "mean_mel_l1": float(np.mean(mel_losses)) if mel_losses else None,
        "mean_duration_mae_s": float(np.mean(dur_maes)) if dur_maes else None,
        "valid_audio_rate": float(np.mean([r["valid_audio"] for r in rows]))
        if rows
        else None,
        "checkpoint": checkpoint,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    with open(out / "report.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys()) if rows else ["text"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return report
