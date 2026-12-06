"""Training loop: length-bucketed batching, AdamW, grad clipping,
early stopping, checkpointing and evaluation.

Mirrors ``packages/pipelines/rust/written/src/train.rs``.
"""

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .data import EncodedSplit, collate
from .metrics import TestPrediction
from .model import CharCnn
from .rng import Rng

log = logging.getLogger(__name__)


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    seconds: float
    improved: bool
    samples_per_second: float
    characters_per_second: float
    padding_ratio: float


@dataclass
class TrainResult:
    history: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_accuracy: float = 0.0
    training_seconds: float = 0.0


def select_device(preference: str) -> torch.device:
    """Map auto/cpu/cuda/metal onto torch devices (metal -> mps)."""
    lowered = preference.lower()
    if lowered == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if lowered in {"cuda", "gpu"}:
        return torch.device("cuda")
    if lowered in {"metal", "mps"}:
        return torch.device("mps")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return "cuda"
    if device.type == "mps":
        return "metal"
    return "cpu"


def train(
    model: CharCnn,
    train_data: EncodedSplit,
    validation_data: EncodedSplit,
    config: Config,
    checkpoint_path: Path,
) -> TrainResult:
    if train_data.is_empty():
        raise RuntimeError("training split is empty")
    if validation_data.is_empty():
        raise RuntimeError("validation split is empty")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=config.weight_decay,
    )

    rng = Rng(config.seed)
    indices = list(range(len(train_data)))
    history: list[EpochRecord] = []
    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0
    training_started = time.perf_counter()

    log.info(
        "training plan: epochs=%d, batch_size=%d, lr=%g, weight_decay=%g, patience=%d",
        config.epochs,
        config.batch_size,
        config.learning_rate,
        config.weight_decay,
        config.early_stopping_patience,
    )

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        batches = training_batches(train_data, indices, config, rng)

        total_loss = 0.0
        correct = 0
        total = 0
        valid_characters = 0
        allocated_positions = 0
        total_characters = 0
        batch_count = len(batches)

        for batch_index, chunk in enumerate(batches):
            sequences = [train_data.sequences[i] for i in chunk]
            targets = [train_data.labels[i] for i in chunk]
            batch = collate(sequences, targets, next(model.parameters()).device)
            batch_length = batch.input_ids.shape[1]
            allocated_positions += batch.size * batch_length
            lengths = [len(s) for s in sequences]
            valid_characters += sum(lengths)
            total_characters += sum(lengths)

            logits = model(batch.input_ids, batch.mask)
            loss = F.cross_entropy(logits, batch.targets)
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise RuntimeError(
                    f"non-finite training loss at epoch {epoch}, batch {batch_index + 1}"
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            _clip_gradients(model, config.grad_clip_norm)
            optimizer.step()

            predicted = logits.argmax(dim=1)
            correct += int((predicted == batch.targets).sum().item())
            total += batch.size
            total_loss += loss_value * batch.size

            if (
                batch_index + 1
            ) % config.progress_every == 0 or batch_index + 1 == batch_count:
                elapsed = max(time.perf_counter() - started, 1e-9)
                log.info(
                    "  batch %d/%d (%.1f%%) | loss %.4f | accuracy %.4f | %.0f samples/s",
                    batch_index + 1,
                    batch_count,
                    100.0 * (batch_index + 1) / batch_count,
                    total_loss / total,
                    correct / total,
                    total / elapsed,
                )

        train_loss = total_loss / total
        train_accuracy = correct / total
        model.eval()
        val_loss, val_accuracy = evaluate(model, validation_data, config.batch_size)
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            _save_checkpoint(model, checkpoint_path)

        seconds = time.perf_counter() - started
        history.append(
            EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                seconds=seconds,
                improved=improved,
                samples_per_second=total / max(seconds, 1e-9),
                characters_per_second=total_characters / max(seconds, 1e-9),
                padding_ratio=1.0 - valid_characters / max(allocated_positions, 1),
            )
        )
        log.info(
            "epoch %2d/%d | train loss %.4f acc %.4f | val loss %.4f acc %.4f | %.1fs %s",
            epoch,
            config.epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            seconds,
            "*" if improved else "",
        )

        if epoch - best_epoch >= config.early_stopping_patience:
            log.info(
                "early stopping at epoch %d: validation loss has not improved for %d epoch(s)",
                epoch,
                config.early_stopping_patience,
            )
            break

    if best_epoch == 0:
        raise RuntimeError("training finished without a checkpoint")

    _load_checkpoint(model, checkpoint_path)
    log.info("restored best checkpoint from epoch %d", best_epoch)

    return TrainResult(
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_accuracy=best_val_accuracy,
        training_seconds=time.perf_counter() - training_started,
    )


def evaluate(
    model: CharCnn, data: EncodedSplit, batch_size: int
) -> tuple[float, float]:
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    correct = 0
    total = 0

    for start in range(0, len(data), batch_size):
        end = min(start + batch_size, len(data))
        sequences = data.sequences[start:end]
        targets = data.labels[start:end]
        batch = collate(sequences, targets, device)
        with torch.no_grad():
            logits = model(batch.input_ids, batch.mask)
            loss = F.cross_entropy(logits, batch.targets)
        total_loss += float(loss.item()) * batch.size
        correct += int((logits.argmax(dim=1) == batch.targets).sum().item())
        total += batch.size

    if total == 0:
        raise RuntimeError("evaluation split is empty")
    return total_loss / total, correct / total


def training_batches(
    data: EncodedSplit, indices: list[int], config: Config, rng: Rng
) -> list[list[int]]:
    groups: list[list[int]] = [
        [] for _ in range(len(config.length_bucket_boundaries) + 1)
    ]
    for index in indices:
        length = len(data.sequences[index])
        bucket = next(
            (
                i
                for i, bound in enumerate(config.length_bucket_boundaries)
                if length <= bound
            ),
            len(groups) - 1,
        )
        groups[bucket].append(index)

    pools: list[list[int]] = []
    for group in groups:
        rng.shuffle(group)
        for start in range(0, len(group), config.batch_size):
            pools.append(group[start : start + config.batch_size])
    rng.shuffle(pools)

    if not config.length_bucketing:
        all_indices = list(indices)
        rng.shuffle(all_indices)
        return [
            all_indices[start : start + config.batch_size]
            for start in range(0, len(all_indices), config.batch_size)
        ]
    return pools


def predict(
    model: CharCnn, data: EncodedSplit, batch_size: int
) -> list[TestPrediction]:
    device = next(model.parameters()).device
    model.eval()
    predictions: list[TestPrediction] = []

    for start in range(0, len(data), batch_size):
        end = min(start + batch_size, len(data))
        sequences = data.sequences[start:end]
        targets = data.labels[start:end]
        batch = collate(sequences, targets, device)
        with torch.no_grad():
            logits = model(batch.input_ids, batch.mask)
            probabilities = F.softmax(logits, dim=1).cpu()

        for row, expected in zip(probabilities.tolist(), targets):
            # (value, index) key picks the last maximum, matching Rust's
            # Iterator::max_by(total_cmp) tie-breaking.
            predicted = max(range(len(row)), key=lambda i: (row[i], i))
            predictions.append(
                TestPrediction(
                    expected=expected,
                    predicted=predicted,
                    confidence=row[predicted],
                )
            )
    return predictions


def predict_probabilities(
    model: CharCnn, sequences: list[list[int]], batch_size: int
) -> list[list[float]]:
    device = next(model.parameters()).device
    model.eval()
    result: list[list[float]] = []
    dummy_targets = [0] * len(sequences)

    for start in range(0, len(sequences), batch_size):
        end = min(start + batch_size, len(sequences))
        batch = collate(sequences[start:end], dummy_targets[start:end], device)
        with torch.no_grad():
            logits = model(batch.input_ids, batch.mask)
            result.extend(F.softmax(logits, dim=1).cpu().tolist())
    return result


def _clip_gradients(model: CharCnn, clip: float) -> None:
    if clip <= 0.0:
        return
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        return
    total = torch.nn.utils.clip_grad_norm_(parameters, clip)
    if float(total) > clip:
        log.warning("clipped gradients: norm %.3f -> %.3f", float(total), clip)


def _save_checkpoint(model: CharCnn, path: Path) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        str(path),
    )


def _load_checkpoint(model: CharCnn, path: Path) -> None:
    from safetensors.torch import load_file

    state = load_file(str(path))
    model.load_state_dict(state, strict=True)


__all__ = [
    "EpochRecord",
    "TrainResult",
    "device_label",
    "evaluate",
    "predict",
    "predict_probabilities",
    "select_device",
    "train",
    "training_batches",
]
