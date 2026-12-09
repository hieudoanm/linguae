"""Training loop: teacher-forced mel + duration losses, checkpointing."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import collate, load_samples, split_samples
from .mel import log_mel
from .model import MicroTTS
from .text import CharVocab


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainResult:
    best_val_loss: float
    steps: int
    checkpoint_dir: str


def _mel_fn(wav: torch.Tensor, sr: int, cfg: dict) -> torch.Tensor:
    m = cfg["features"]
    return log_mel(
        wav,
        sr,
        n_fft=m["n_fft"],
        hop_length=m["hop_length"],
        n_mels=m["n_mels"],
        fmin=m.get("fmin", 0.0),
        fmax=m.get("fmax"),
    )


def evaluate_loss(
    model, samples, vocab, cfg, device, batch_size, max_batches=8
) -> float:
    model.eval()
    losses = []
    sr = cfg["audio"]["sample_rate"]
    fps = sr / cfg["features"]["hop_length"]
    with torch.no_grad():
        for i in range(0, min(len(samples), batch_size * max_batches), batch_size):
            batch = collate(
                samples[i : i + batch_size],
                vocab,
                lambda w, s: _mel_fn(w, s, cfg),
                sr,
                cfg["features"]["hop_length"],
                device,
            )
            mel, log_dur = model.forward_teacher_forced(
                batch["text_ids"], batch["text_mask"], batch["durations"], fps
            )
            losses.append(
                _losses(
                    mel,
                    log_dur,
                    batch,
                    float(cfg["training"].get("duration_weight", 0.1)),
                ).item()
            )
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def _losses(
    mel: torch.Tensor, log_dur: torch.Tensor, batch: dict, dur_weight: float
) -> torch.Tensor:
    pred = mel  # (B, n_mels, T_pred)
    tgt = batch["mel"]  # (B, n_mels, T_true), padded with -12
    mask = batch["frame_mask"]  # (B, T_true)
    t_max = min(pred.shape[2], tgt.shape[2])
    m = mask[:, :t_max].unsqueeze(1).expand_as(pred[:, :, :t_max])
    mel_loss = F.smooth_l1_loss(pred[:, :, :t_max][m], tgt[:, :, :t_max][m])
    dmask = batch["dur_mask"]
    dur_loss = F.mse_loss(
        log_dur[dmask], torch.log(batch["durations"].clamp(min=1e-3))[dmask]
    )
    return mel_loss + dur_weight * dur_loss


def train(
    cfg: dict, data_dir: str | Path | None = None, resume: str | None = None
) -> TrainResult:
    set_seed(cfg["training"].get("seed", 42))
    device = torch.device(cfg["training"].get("device", "cpu"))
    torch.set_num_threads(cfg["training"].get("threads", 0) or torch.get_num_threads())

    data_cfg = cfg["data"]
    parquet = Path(data_dir or data_cfg["parquet"])
    samples, warnings = load_samples(
        parquet,
        target_sr=cfg["audio"]["sample_rate"],
        min_duration=data_cfg.get("min_duration", 0.4),
        max_duration=data_cfg.get("max_duration", 15.0),
        max_samples=data_cfg.get("max_samples"),
    )
    if warnings:
        print(f"data: {len(warnings)} warnings, {len(samples)} samples kept")
    train_samples, val_samples = split_samples(
        samples, data_cfg.get("val_fraction", 0.05), cfg["training"].get("seed", 42)
    )

    vocab = CharVocab.from_texts([s.text for s in samples])
    model = MicroTTS(
        vocab_size=vocab.size,
        d_model=cfg["model"]["d_model"],
        n_mels=cfg["features"]["n_mels"],
        mel_layers=cfg["model"].get("mel_layers", 4),
        dropout=cfg["model"].get("dropout", 0.0),
    ).to(device)

    opt_cfg = cfg["training"]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg.get("lr", 1e-3),
        weight_decay=opt_cfg.get("weight_decay", 0.01),
    )
    total_steps = opt_cfg.get("steps", 500)
    warmup = opt_cfg.get("warmup_steps", 20)

    def lr_at(step: int) -> float:
        if step < warmup:
            return opt_cfg.get("lr", 1e-3) * (step + 1) / warmup
        p = (step - warmup) / max(total_steps - warmup, 1)
        return opt_cfg.get("lr", 1e-3) * (0.5 * (1 + math.cos(math.pi * p)))

    ckpt_dir = Path(opt_cfg.get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(ckpt_dir / "vocab.json")

    start_step = 0
    best_val = float("inf")
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = state.get("step", 0)
        best_val = state.get("best_val", best_val)
        print(f"resumed from {resume} at step {start_step}")

    sr = cfg["audio"]["sample_rate"]
    hop = cfg["features"]["hop_length"]
    batch_size = opt_cfg.get("batch_size", 8)
    grad_accum = opt_cfg.get("grad_accum", 1)
    log_every = opt_cfg.get("log_every", 20)
    eval_every = opt_cfg.get("eval_every", 100)
    rng = random.Random(cfg["training"].get("seed", 42))

    history = []
    model.train()
    t0 = time.time()
    step = start_step
    mel_fn = lambda w, s: _mel_fn(w, s, cfg)

    while step < total_steps:
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            if step >= total_steps:
                break
            batch_samples = [train_samples[j] for j in order[i : i + batch_size]]
            batch = collate(
                batch_samples,
                vocab,
                mel_fn,
                sr,
                hop,
                device,
                augment=opt_cfg.get("augment", True),
                seed=step,
            )
            fps = sr / hop
            mel_pred, log_dur = model.forward_teacher_forced(
                batch["text_ids"], batch["text_mask"], batch["durations"], fps
            )
            loss = (
                _losses(
                    mel_pred, log_dur, batch, float(opt_cfg.get("duration_weight", 0.1))
                )
                / grad_accum
            )
            loss.backward()
            if (step + 1) % grad_accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), opt_cfg.get("grad_clip", 1.0)
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1

            if step % log_every == 0:
                print(
                    f"step {step}/{total_steps} loss={loss.item() * grad_accum:.4f} lr={lr_at(step):.2e} elapsed={time.time() - t0:.0f}s"
                )
                history.append({"step": step, "loss": loss.item() * grad_accum})

            if step % eval_every == 0 or step == total_steps:
                val = evaluate_loss(model, val_samples, vocab, cfg, device, batch_size)
                print(f"step {step}: val_loss={val:.4f}")
                history.append({"step": step, "val_loss": val})
                state = {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "best_val": best_val,
                    "config": cfg,
                }
                torch.save(state, ckpt_dir / "latest.pt")
                if val < best_val:
                    best_val = val
                    state["best_val"] = best_val
                    torch.save(state, ckpt_dir / "best.pt")
                    print(f"  new best val_loss={val:.4f}")

    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
    return TrainResult(best_val_loss=best_val, steps=step, checkpoint_dir=str(ckpt_dir))
