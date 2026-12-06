"""Evaluation outputs and artifact export.

Mirrors ``packages/pipelines/rust/written/src/export.rs`` — writes config.json,
vocabulary.json, labels.json, model.safetensors, metrics.json,
confusion_matrix.csv, misclassified_examples.csv, training_history.csv and
manifest.json in the exact schema ``linguae-core`` consumes.
"""

import hashlib
import json
import logging
import os
import platform
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .config import Config
from .metrics import (
    ClassificationMetrics,
    ConfidenceSummary,
    ConfusionMatrix,
    PerLanguageMetrics,
    TestPrediction,
    classification_by_length,
    classification_metrics,
    confidence_summary,
    confusion_matrix,
    length_summary,
    length_summary_by_source,
    pearson,
)
from .model import CharCnn
from .source import Record, ValidationReport
from .text import PAD_ID, UNK_ID
from .train import EpochRecord, TrainResult
from .vocab import Vocabulary

log = logging.getLogger(__name__)

PACKAGE_VERSION = "0.1.0"


@dataclass
class SourceMetrics:
    accuracy: float = 0.0
    examples: int = 0
    languages: int = 0
    predictions: Counter = field(default_factory=Counter)


@dataclass
class MisclassifiedRow:
    text: str
    expected: str
    predicted: str
    source: str
    role: str
    confidence: float
    expected_idx: int
    predicted_idx: int
    char_length: int


@dataclass
class LeakageChecks:
    duplicate_texts_train_vs_validation: int = 0
    duplicate_texts_train_vs_test: int = 0
    duplicate_texts_validation_vs_test: int = 0
    evaluation_languages_missing_from_train: int = 0
    test_examples_per_language_min: int = 0
    test_examples_per_language_max: int = 0
    class_imbalance_ratio: float | None = None
    suspiciously_high_accuracy: bool = False

    def leaked(self) -> int:
        return max(
            self.duplicate_texts_train_vs_validation,
            self.duplicate_texts_train_vs_test,
            self.duplicate_texts_validation_vs_test,
        )


@dataclass
class Evaluation:
    metrics: ClassificationMetrics
    per_language: list[PerLanguageMetrics]
    confusion: ConfusionMatrix
    by_source: dict
    length_buckets: list
    length_classification: list
    length_buckets_by_source: list
    confidence: ConfidenceSummary
    length_correlation: float | None
    misclassified: list[MisclassifiedRow]
    leakage: LeakageChecks


def evaluate(
    test_records: list[Record],
    all_records: list[Record],
    predictions: list[TestPrediction],
    labels: list[str],
) -> Evaluation:
    if len(test_records) != len(predictions):
        raise RuntimeError(
            f"prediction/truth length mismatch: {len(predictions)} != {len(test_records)}"
        )

    expected = [p.expected for p in predictions]
    predicted = [p.predicted for p in predictions]
    confusion = confusion_matrix(expected, predicted, len(labels))
    metrics, per_language = classification_metrics(confusion, labels)

    by_source: dict[str, SourceMetrics] = {}
    for record, prediction in zip(test_records, predictions):
        entry = by_source.setdefault(record.source, SourceMetrics())
        entry.examples += 1
        if prediction.expected == prediction.predicted:
            entry.accuracy += 1.0
        label = (
            labels[prediction.predicted] if prediction.predicted < len(labels) else ""
        )
        entry.predictions[label] += 1
    for source, entry in by_source.items():
        entry.accuracy /= max(entry.examples, 1)
        entry.languages = len({r.language for r in test_records if r.source == source})

    length_buckets = length_summary(test_records, predictions)
    length_classification = classification_by_length(test_records, predictions, labels)
    length_buckets_by_source = length_summary_by_source(test_records, predictions)
    confidence = confidence_summary(predictions)

    correctness = [float(p.expected == p.predicted) for p in predictions]
    lengths = [float(len(r.text)) for r in test_records]
    length_correlation = pearson(lengths, correctness)

    misclassified = [
        MisclassifiedRow(
            text=record.text,
            expected=labels[prediction.expected]
            if prediction.expected < len(labels)
            else "",
            predicted=labels[prediction.predicted]
            if prediction.predicted < len(labels)
            else "",
            source=record.source,
            role=record.role,
            confidence=prediction.confidence,
            expected_idx=prediction.expected,
            predicted_idx=prediction.predicted,
            char_length=len(record.text),
        )
        for record, prediction in zip(test_records, predictions)
        if prediction.expected != prediction.predicted
    ]
    # Sort by descending confidence, then ascending text (stable, deterministic).
    misclassified.sort(key=lambda row: (-row.confidence, row.text))

    leakage = _leakage_checks(all_records, test_records, metrics)

    return Evaluation(
        metrics=metrics,
        per_language=per_language,
        confusion=confusion,
        by_source=by_source,
        length_buckets=length_buckets,
        length_classification=length_classification,
        length_buckets_by_source=length_buckets_by_source,
        confidence=confidence,
        length_correlation=length_correlation,
        misclassified=misclassified,
        leakage=leakage,
    )


def _leakage_checks(
    records: list[Record], test_records: list[Record], metrics: ClassificationMetrics
) -> LeakageChecks:
    texts = {
        split: {r.text for r in records if r.split == split}
        for split in ("train", "validation", "test")
    }
    train = texts["train"]
    validation = texts["validation"]
    test = texts["test"]

    per_language: Counter = Counter(r.language for r in test_records)
    values = list(per_language.values())
    min_examples = min(values, default=0)
    max_examples = max(values, default=0)

    train_languages = {r.language for r in records if r.split == "train"}
    evaluation_languages = {r.language for r in records if r.split != "train"}

    return LeakageChecks(
        duplicate_texts_train_vs_validation=len(train & validation),
        duplicate_texts_train_vs_test=len(train & test),
        duplicate_texts_validation_vs_test=len(validation & test),
        evaluation_languages_missing_from_train=len(
            evaluation_languages - train_languages
        ),
        test_examples_per_language_min=min_examples,
        test_examples_per_language_max=max_examples,
        class_imbalance_ratio=(
            max_examples / min_examples if min_examples > 0 else None
        ),
        suspiciously_high_accuracy=metrics.accuracy > 0.999,
    )


def prepare_artifact_dir(config: Config) -> Path:
    """Recreate the artifact directory so every run exports a clean artifact."""
    directory = config.artifact_dir
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_label_mapping(processed_dir: Path, labels: list[str]) -> None:
    path = processed_dir / "labels.json"
    write_json(
        path,
        {
            "label2idx": {label: i for i, label in enumerate(labels)},
            "idx2label": {str(i): label for i, label in enumerate(labels)},
        },
    )
    log.info("label mapping written to %s", path)


@dataclass
class ArtifactReport:
    config: Config
    model_config: dict
    model: CharCnn
    vocabulary: Vocabulary
    labels: list[str]
    records: list[Record]
    validation_report: ValidationReport
    dataset_stats: dict
    split_details: dict
    history: list[EpochRecord]
    train_result: TrainResult
    evaluation: Evaluation
    device: str
    unknown_character_rate: dict


def write_artifact(report: ArtifactReport) -> None:
    directory = prepare_artifact_dir(report.config)
    created_at = (
        datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    )
    model_config = report.model_config

    export_config = {
        "schema_version": 1,
        "model_type": "character_cnn",
        "framework": "candle",
        "artifact_schema": "linguae.language-detector/2",
        "embedding_dim": model_config["embedding_dim"],
        "num_filters": model_config["num_filters"],
        "kernel_sizes": model_config["kernel_sizes"],
        "dropout": model_config["dropout"],
        "vocab_size": model_config["vocab_size"],
        "num_classes": model_config["num_classes"],
        "max_length": report.config.max_length,
        "padding_idx": PAD_ID,
        "unknown_idx": UNK_ID,
        "special_tokens": ["<pad>", "<unk>"],
        "padding_side": "right",
        "pooling": (
            "masked_max+masked_mean" if model_config["mean_pooling"] else "masked_max"
        ),
        "mean_pooling": model_config["mean_pooling"],
        "length_embedding": model_config["length_embedding"],
        "length_embedding_dim": model_config["length_embedding_dim"],
        "length_bucket_boundaries": report.config.length_bucket_boundaries,
        "normalisation": "NFC + whitespace collapse",
        "lowercase": False,
        "prediction_scope": "single-label-per-string",
        "weights": "model.safetensors",
    }
    write_json(directory / "config.json", export_config)

    # BTreeMap ordering -> sorted keys, matching serde_json's Value output.
    write_json(
        directory / "vocabulary.json",
        {
            token: report.vocabulary.token_to_id[token]
            for token in sorted(report.vocabulary.token_to_id)
        },
    )
    write_json(
        directory / "labels.json",
        {
            "label2idx": {label: i for i, label in enumerate(report.labels)},
            "idx2label": {str(i): label for i, label in enumerate(report.labels)},
        },
    )

    from safetensors.torch import save_file

    save_file(
        {key: value.detach().cpu() for key, value in report.model.state_dict().items()},
        str(directory / "model.safetensors"),
    )

    _write_training_history(directory / "training_history.csv", report.history)
    _write_confusion_matrix(
        directory / "confusion_matrix.csv", report.evaluation.confusion, report.labels
    )
    _write_misclassified(
        directory / "misclassified_examples.csv",
        report.evaluation.misclassified,
        report.config.max_misclassified_examples,
    )

    metrics = _metrics_payload(report, created_at)
    write_json(directory / "metrics.json", metrics)

    files = {}
    for name in [
        "config.json",
        "vocabulary.json",
        "labels.json",
        "model.safetensors",
        "metrics.json",
        "confusion_matrix.csv",
        "misclassified_examples.csv",
        "training_history.csv",
    ]:
        files[name] = sha256_file(directory / name)

    datasets = []
    for source in report.config.sources:
        if not source.path.is_file():
            continue
        datasets.append(
            {
                "name": source.name,
                "path": str(source.path),
                "sha256": _sha256_file_or_empty(source.path),
                "format": source.format,
                "role": source.role,
                "text_column": source.text_column,
                "label_column": source.label_column,
                "rows_used": sum(1 for r in report.records if r.source == source.name),
            }
        )

    manifest = {
        "schema_version": 2,
        "artifact_schema": "linguae.language-detector/2",
        "model_version": report.config.model_version,
        "created_at": created_at,
        "datasets": datasets,
        "dataset_rows": len(report.records),
        "training": {
            "seed": report.config.seed,
            "train_fraction": report.config.train_fraction,
            "val_fraction": report.config.val_fraction,
            "test_fraction": report.config.test_fraction,
            "max_length": report.config.max_length,
            "embedding_dim": model_config["embedding_dim"],
            "num_filters": model_config["num_filters"],
            "kernel_sizes": model_config["kernel_sizes"],
            "dropout": model_config["dropout"],
            "batch_size": report.config.batch_size,
            "epochs_configured": report.config.epochs,
            "epochs_run": len(report.history),
            "training_seconds": report.train_result.training_seconds,
            "best_epoch": report.train_result.best_epoch,
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "learning_rate": report.config.learning_rate,
            "weight_decay": report.config.weight_decay,
            "grad_clip_norm": report.config.grad_clip_norm,
            "early_stopping_patience": report.config.early_stopping_patience,
            "device": report.device,
            "min_examples_per_language": report.config.min_examples_per_language,
            "max_rows_per_language_per_source": report.config.max_rows_per_language_per_source,
            "max_words_per_language": report.config.max_words_per_language,
            "max_rows_per_language": report.config.max_rows_per_language,
        },
        "environment": {
            "linguae_train": PACKAGE_VERSION,
            "candle": "0.11.1",
            "platform": platform.system().lower(),
        },
        "files": files,
        "prediction_scope": "single-language classification per string; mixed-language span detection is not supported",
    }
    write_json(directory / "manifest.json", manifest)

    log.info("artifact directory: %s", directory)
    for name, digest in files.items():
        log.info("  sha256 %s  %s", digest, name)


def _metrics_payload(report: ArtifactReport, created_at: str) -> dict:
    evaluation = report.evaluation
    metrics = evaluation.metrics
    test = {
        "accuracy": metrics.accuracy,
        "macro_precision": metrics.macro_precision,
        "macro_recall": metrics.macro_recall,
        "macro_f1": metrics.macro_f1,
        "weighted_f1": metrics.weighted_f1,
        "examples": metrics.examples,
        "languages": metrics.languages,
        "by_text_length": [
            {
                "bucket": b.bucket,
                "examples": b.examples,
                "accuracy": b.accuracy,
                "precision": b.precision,
                "recall": b.recall,
                "macro_f1": b.macro_f1,
                "average_confidence": b.average_confidence,
            }
            for b in evaluation.length_classification
        ],
    }

    by_source = {
        source: {
            "accuracy": summary.accuracy,
            "examples": summary.examples,
            "languages": summary.languages,
            "predictions": dict(summary.predictions),
        }
        for source, summary in evaluation.by_source.items()
    }

    per_language = {
        item.language: {
            "precision": item.precision,
            "recall": item.recall,
            "f1": item.f1,
            "support": item.support,
        }
        for item in evaluation.per_language
    }

    length_buckets = [
        {
            "length_bucket": bucket.bucket,
            "examples": bucket.examples,
            "accuracy": bucket.accuracy,
            "share": bucket.share,
        }
        for bucket in evaluation.length_buckets
    ]
    length_buckets_by_source = [
        {
            "source": bucket.source,
            "length_bucket": bucket.bucket,
            "examples": bucket.examples,
            "accuracy": bucket.accuracy,
        }
        for bucket in evaluation.length_buckets_by_source
    ]

    confidence = evaluation.confidence
    confidence_payload = {
        "mean_confidence": confidence.mean_confidence,
        "median_confidence": confidence.median_confidence,
        "share_confidence_at_least_0_9": confidence.share_confidence_at_least_0_9,
        "accuracy_when_confidence_at_least_0_9": confidence.accuracy_when_confidence_at_least_0_9,
        "accuracy_when_confidence_below_0_5": confidence.accuracy_when_confidence_below_0_5,
        "mean_confidence_correct": confidence.mean_confidence_correct,
        "mean_confidence_incorrect": confidence.mean_confidence_incorrect,
    }

    leakage = evaluation.leakage
    leakage_checks = {
        "duplicate_texts_train_vs_validation": leakage.duplicate_texts_train_vs_validation,
        "duplicate_texts_train_vs_test": leakage.duplicate_texts_train_vs_test,
        "duplicate_texts_validation_vs_test": leakage.duplicate_texts_validation_vs_test,
        "evaluation_languages_missing_from_train": leakage.evaluation_languages_missing_from_train,
        "test_examples_per_language_min": leakage.test_examples_per_language_min,
        "test_examples_per_language_max": leakage.test_examples_per_language_max,
        "class_imbalance_ratio": leakage.class_imbalance_ratio,
        "suspiciously_high_accuracy": leakage.suspiciously_high_accuracy,
    }

    dataset_stats = report.dataset_stats
    label_counts = dataset_stats["label_counts"]
    source_summary = [
        {
            "source": source,
            "rows": rows,
            "languages": len(
                {r.language for r in report.records if r.source == source}
            ),
        }
        for source, rows in dataset_stats["source_counts"].items()
    ]

    return {
        "model_version": report.config.model_version,
        "created_at": created_at,
        "datasets": [
            {
                "name": source.name,
                "path": str(source.path),
                "format": source.format,
                "role": source.role,
                "rows_used": sum(1 for r in report.records if r.source == source.name),
            }
            for source in report.config.sources
        ],
        "dataset_rows": len(report.records),
        "split_rows": report.split_details["rows_per_split"],
        "split_rows_by_source": {
            split: dict(counts)
            for split, counts in report.split_details["rows_per_source_split"].items()
        },
        "max_length": report.config.max_length,
        "vocabulary_size": len(report.vocabulary),
        "num_classes": len(report.labels),
        "best_epoch": report.train_result.best_epoch,
        "best_val_loss": report.train_result.best_val_loss,
        "best_val_accuracy": report.train_result.best_val_accuracy,
        "test": test,
        "test_by_source": by_source,
        "per_language": per_language,
        "length_buckets": length_buckets,
        "length_buckets_by_source": length_buckets_by_source,
        "source_summary": source_summary,
        "confidence": confidence_payload,
        "leakage_checks": leakage_checks,
        "length_correlation": evaluation.length_correlation,
        "device": report.device,
        "unknown_character_rate": report.unknown_character_rate,
        "validation": report.validation_report.to_dict(),
        "dataset_stats": {
            "min_examples_per_language": min(label_counts.values(), default=0),
            "max_examples_per_language": max(label_counts.values(), default=0),
            "median_length": dataset_stats["lengths"]["median"],
            "p90_length": dataset_stats["lengths"]["p90"],
            "p99_length": dataset_stats["lengths"]["p99"],
        },
    }


def _write_training_history(path: Path, history: list[EpochRecord]) -> None:
    lines = [
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,seconds,improved,samples_per_second,characters_per_second,padding_ratio"
    ]
    for epoch in history:
        lines.append(
            f"{epoch.epoch},{epoch.train_loss:.6f},{epoch.train_accuracy:.6f},"
            f"{epoch.val_loss:.6f},{epoch.val_accuracy:.6f},{epoch.seconds:.1f},"
            f"{epoch.improved},{epoch.samples_per_second:.2f},"
            f"{epoch.characters_per_second:.2f},{epoch.padding_ratio:.6f}"
        )
    write_text(path, "\n".join(lines) + "\n")


def _write_confusion_matrix(
    path: Path, matrix: ConfusionMatrix, labels: list[str]
) -> None:
    output = ["," + ",".join(labels)]
    for row, label in enumerate(labels):
        output.append(
            label
            + ","
            + ",".join(str(matrix.get(row, column)) for column in range(matrix.size))
        )
    write_text(path, "\n".join(output) + "\n")


def _write_misclassified(path: Path, rows: list[MisclassifiedRow], limit: int) -> None:
    lines = [
        "text,expected,source,dataset_role,predicted,confidence,expected_idx,predicted_idx,char_length"
    ]
    for row in rows[:limit]:
        lines.append(
            f"{_csv_escape(row.text)},{_csv_escape(row.expected)},"
            f"{_csv_escape(row.source)},{_csv_escape(row.role)},"
            f"{_csv_escape(row.predicted)},{row.confidence:.6f},"
            f"{row.expected_idx},{row.predicted_idx},{row.char_length}"
        )
    write_text(path, "\n".join(lines) + "\n")


def _csv_escape(value: str) -> str:
    if any(c in value for c in [",", '"', "\n", "\r"]):
        return '"' + value.replace('"', '""') + '"'
    return value


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_file_or_empty(path: Path) -> str:
    try:
        return sha256_file(path)
    except OSError:
        return ""


__all__ = [
    "ArtifactReport",
    "Evaluation",
    "LeakageChecks",
    "MisclassifiedRow",
    "SourceMetrics",
    "evaluate",
    "prepare_artifact_dir",
    "sha256_file",
    "write_artifact",
    "write_json",
    "write_label_mapping",
    "write_text",
]
