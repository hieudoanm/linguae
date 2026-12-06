"""Diagnostic SVG plots generated after training.

Mirrors ``packages/pipelines/rust/written/src/plots.rs``: dataset_quality,
training_curves, confusion_matrix and accuracy_by_length, written as SVG
via matplotlib.
"""

import logging
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .config import Config
from .export import Evaluation
from .metrics import LENGTH_BUCKETS
from .source import Record
from .train import EpochRecord

log = logging.getLogger(__name__)

PALETTE = [
    "#264653",
    "#2a9d8f",
    "#e9c46a",
    "#f4a261",
    "#e76f51",
    "#457b9d",
    "#a8dadc",
    "#8d99ae",
]


def write_all(
    config: Config,
    records: list[Record],
    history: list[EpochRecord],
    evaluation: Evaluation,
    best_epoch: int,
    labels: list[str],
) -> None:
    if not config.plots:
        return
    config.plots_dir.mkdir(parents=True, exist_ok=True)
    dataset_quality(config.plots_dir / "dataset_quality.svg", records)
    training_curves(config.plots_dir / "training_curves.svg", history, best_epoch)
    confusion_matrix_plot(
        config.plots_dir / "confusion_matrix.svg",
        evaluation.confusion,
        labels,
    )
    accuracy_by_length(
        config.plots_dir / "accuracy_by_length.svg",
        evaluation.length_buckets_by_source,
    )


def _save(fig, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def dataset_quality(path: Path, records: list[Record]) -> None:
    lengths_by_source: dict[str, list[int]] = defaultdict(list)
    label_counts: Counter = Counter()
    source_counts: Counter = Counter()
    for record in records:
        lengths_by_source[record.source].append(min(len(record.text), 1500))
        label_counts[record.language] += 1
        source_counts[record.source] += 1

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Character length histogram by source (clipped at 1500 characters).
    bins = 60
    ax = axes[0]
    max_count = 1
    histograms = {}
    for source, values in sorted(lengths_by_source.items()):
        counts, _ = np.histogram(values, bins=bins, range=(0, 1500))
        histograms[source] = counts
        max_count = max(max_count, int(counts.max(initial=0)))
    centers = (np.arange(bins) + 0.5) * (1500.0 / bins)
    for index, (source, counts) in enumerate(histograms.items()):
        ax.plot(
            centers, counts, color=PALETTE[index % len(PALETTE)], lw=2, label=source
        )
    ax.set_title("Character length by source (clipped at 1500)")
    ax.set_xlabel("characters")
    ax.set_ylabel("examples")
    ax.legend(fontsize=7)

    # Examples per language, sorted descending.
    ax = axes[1]
    counts = sorted(label_counts.values(), reverse=True)
    ax.bar(range(len(counts)), counts, color="#ff8c00")
    ax.set_title("Examples per language (sorted)")
    ax.set_xlabel("language rank")
    ax.set_ylabel("examples")

    # Rows by dataset source.
    ax = axes[2]
    sources = sorted(source_counts.items(), key=lambda item: -item[1])
    ax.bar(
        [name for name, _ in sources],
        [count for _, count in sources],
        color="#2e8b57",
    )
    ax.set_title("Rows by dataset source")
    ax.set_xlabel("source")
    ax.set_ylabel("examples")
    ax.tick_params(axis="x", rotation=45, labelsize=8)

    fig.tight_layout()
    _save(fig, path)


def training_curves(path: Path, history: list[EpochRecord], best_epoch: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    epochs = [row.epoch for row in history]

    ax = axes[0]
    ax.plot(
        epochs,
        [row.train_loss for row in history],
        color=PALETTE[1],
        lw=2,
        label="train",
    )
    ax.plot(
        epochs,
        [row.val_loss for row in history],
        color=PALETTE[4],
        lw=2,
        label="validation",
    )
    ax.axvline(best_epoch, color="#808080", lw=1)
    ax.set_title("Cross-entropy loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()

    ax = axes[1]
    ax.plot(
        epochs,
        [row.train_accuracy for row in history],
        color=PALETTE[1],
        lw=2,
        label="train",
    )
    ax.plot(
        epochs,
        [row.val_accuracy for row in history],
        color=PALETTE[4],
        lw=2,
        label="validation",
    )
    ax.axvline(best_epoch, color="#808080", lw=1)
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.legend()

    fig.tight_layout()
    _save(fig, path)


def confusion_matrix_plot(path: Path, matrix, labels: list[str]) -> None:
    size = max(matrix.size, 1)
    max_value = max(matrix.max(), 1)

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.set_title(
        "Confusion matrix — test set (row = expected, column = predicted)",
        fontsize=12,
    )
    label_step = max(size // 24, 1)

    for expected in range(size):
        for predicted in range(size):
            count = matrix.get(expected, predicted)
            if count == 0:
                continue
            intensity = math.log(1.0 + count) / math.log(1.0 + max_value)
            blue = 40.0 + 215.0 * intensity
            red = 255.0 * (1.0 - intensity)
            green = 255.0 * (1.0 - intensity)
            ax.add_patch(
                Rectangle(
                    (predicted, expected),
                    1,
                    1,
                    facecolor=(red / 255, green / 255, blue / 255),
                )
            )

    tick_indices = list(range(0, size, label_step))
    ax.set_xticks([i + 0.5 for i in tick_indices])
    ax.set_xticklabels([labels[i] for i in tick_indices], rotation=90, fontsize=7)
    ax.set_yticks([i + 0.5 for i in tick_indices])
    ax.set_yticklabels([labels[i] for i in tick_indices], fontsize=7)
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.set_xlabel("predicted language")
    ax.set_ylabel("expected language")
    fig.tight_layout()
    _save(fig, path)


def accuracy_by_length(path: Path, rows) -> None:
    sources = sorted({row.source for row in rows})
    fig, ax = plt.subplots(figsize=(10, 4.8))

    width = 0.8 / max(len(sources), 1)
    for offset, source in enumerate(sources):
        color = PALETTE[offset % len(PALETTE)]
        xs, ys = [], []
        for row in rows:
            if row.source != source:
                continue
            if row.bucket not in LENGTH_BUCKETS:
                continue
            index = LENGTH_BUCKETS.index(row.bucket)
            x = index + (offset - (len(sources) - 1) / 2.0) * width
            xs.append(x)
            ys.append(row.accuracy)
        ax.bar(xs, ys, width=width, color=color, label=source)

    ax.set_title("Test accuracy by input length and source")
    ax.set_xlabel("characters")
    ax.set_ylabel("accuracy")
    ax.set_xticks(range(len(LENGTH_BUCKETS)))
    ax.set_xticklabels(LENGTH_BUCKETS)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path)
