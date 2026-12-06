"""Classification metrics: confusion matrix, per-language scores, length
buckets, confidence summaries.

Mirrors ``packages/pipelines/rust/written/src/metrics.rs``.
"""

from dataclasses import dataclass

from .source import Record


@dataclass
class TestPrediction:
    expected: int
    predicted: int
    confidence: float


@dataclass
class ClassificationMetrics:
    accuracy: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    examples: int = 0
    languages: int = 0


@dataclass
class PerLanguageMetrics:
    language: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class ConfusionMatrix:
    size: int
    counts: list[int]

    def get(self, expected: int, predicted: int) -> int:
        return self.counts[expected * self.size + predicted]

    def max(self) -> int:
        return max(self.counts, default=0)


@dataclass
class LengthBucket:
    bucket: str
    examples: int
    accuracy: float
    share: float


@dataclass
class LengthBucketBySource:
    source: str
    bucket: str
    examples: int
    accuracy: float


@dataclass
class LengthClassificationMetrics:
    bucket: str
    examples: int
    accuracy: float
    precision: float
    recall: float
    macro_f1: float
    average_confidence: float


@dataclass
class ConfidenceSummary:
    mean_confidence: float = 0.0
    median_confidence: float = 0.0
    share_confidence_at_least_0_9: float = 0.0
    accuracy_when_confidence_at_least_0_9: float | None = None
    accuracy_when_confidence_below_0_5: float | None = None
    mean_confidence_correct: float | None = None
    mean_confidence_incorrect: float | None = None


LENGTH_BUCKETS = ["<100", "100-199", "200-399", "400-799", "800-1599", ">=1600"]


def length_bucket(length: int) -> str:
    if length <= 99:
        return "<100"
    if length <= 199:
        return "100-199"
    if length <= 399:
        return "200-399"
    if length <= 799:
        return "400-799"
    if length <= 1599:
        return "800-1599"
    return ">=1600"


def confusion_matrix(
    expected: list[int], predicted: list[int], num_classes: int
) -> ConfusionMatrix:
    counts = [0] * (num_classes * num_classes)
    for e, p in zip(expected, predicted):
        if e < num_classes and p < num_classes:
            counts[e * num_classes + p] += 1
    return ConfusionMatrix(size=num_classes, counts=counts)


def classification_metrics(
    matrix: ConfusionMatrix, labels: list[str]
) -> tuple[ClassificationMetrics, list[PerLanguageMetrics]]:
    size = matrix.size
    per_language = []
    present = 0
    macro_precision = macro_recall = macro_f1 = weighted_f1 = 0.0
    total_support = 0
    correct = 0

    for index in range(size):
        true_positive = matrix.get(index, index)
        support = sum(matrix.get(index, p) for p in range(size))
        predicted = sum(matrix.get(e, index) for e in range(size))
        precision = true_positive / predicted if predicted > 0 else 0.0
        recall = true_positive / support if support > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0
            else 0.0
        )

        correct += true_positive
        total_support += support
        if support > 0:
            present += 1
            macro_precision += precision
            macro_recall += recall
            macro_f1 += f1
            weighted_f1 += f1 * support

        per_language.append(
            PerLanguageMetrics(
                language=labels[index] if index < len(labels) else str(index),
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
            )
        )

    accuracy = correct / total_support if total_support > 0 else 0.0
    divisor = max(present, 1)
    metrics = ClassificationMetrics(
        accuracy=accuracy,
        macro_precision=macro_precision / divisor,
        macro_recall=macro_recall / divisor,
        macro_f1=macro_f1 / divisor,
        weighted_f1=weighted_f1 / total_support if total_support > 0 else 0.0,
        examples=total_support,
        languages=present,
    )
    return metrics, per_language


def confidence_summary(predictions: list[TestPrediction]) -> ConfidenceSummary:
    if not predictions:
        return ConfidenceSummary()
    confidences = [p.confidence for p in predictions]
    high = [p for p in predictions if p.confidence >= 0.9]
    low = [p for p in predictions if p.confidence < 0.5]
    correct = [p for p in predictions if p.expected == p.predicted]
    incorrect = [p for p in predictions if p.expected != p.predicted]
    return ConfidenceSummary(
        mean_confidence=sum(confidences) / len(confidences),
        median_confidence=median(confidences),
        share_confidence_at_least_0_9=len(high) / len(predictions),
        accuracy_when_confidence_at_least_0_9=_accuracy_of(high),
        accuracy_when_confidence_below_0_5=_accuracy_of(low),
        mean_confidence_correct=_mean_confidence_of(correct),
        mean_confidence_incorrect=_mean_confidence_of(incorrect),
    )


def _accuracy_of(predictions: list[TestPrediction]) -> float | None:
    if not predictions:
        return None
    correct = sum(1 for p in predictions if p.expected == p.predicted)
    return correct / len(predictions)


def _mean_confidence_of(predictions: list[TestPrediction]) -> float | None:
    if not predictions:
        return None
    return sum(p.confidence for p in predictions) / len(predictions)


def length_summary(
    records: list[Record], predictions: list[TestPrediction]
) -> list[LengthBucket]:
    total = max(len(records), 1)
    buckets: dict[str, list[int]] = {}
    for record, prediction in zip(records, predictions):
        bucket = length_bucket(len(record.text))
        entry = buckets.setdefault(bucket, [0, 0])
        entry[0] += 1
        if prediction.expected == prediction.predicted:
            entry[1] += 1
    return [
        LengthBucket(
            bucket=bucket,
            examples=(entry := buckets[bucket])[0],
            accuracy=entry[1] / entry[0],
            share=entry[0] / total,
        )
        for bucket in LENGTH_BUCKETS
        if bucket in buckets
    ]


def length_summary_by_source(
    records: list[Record], predictions: list[TestPrediction]
) -> list[LengthBucketBySource]:
    buckets: dict[tuple[str, str], list[int]] = {}
    for record, prediction in zip(records, predictions):
        key = (record.source, length_bucket(len(record.text)))
        entry = buckets.setdefault(key, [0, 0])
        entry[0] += 1
        if prediction.expected == prediction.predicted:
            entry[1] += 1
    return [
        LengthBucketBySource(
            source=source,
            bucket=bucket,
            examples=(entry := buckets[(source, bucket)])[0],
            accuracy=entry[1] / entry[0],
        )
        for source, bucket in sorted(buckets)
    ]


def classification_by_length(
    records: list[Record], predictions: list[TestPrediction], labels: list[str]
) -> list[LengthClassificationMetrics]:
    ranges = [
        ("Single words", 1, 10),
        ("Short text", 11, 25),
        ("Medium text", 26, 50),
        ("Long text", 51, 100),
        ("Paragraphs", 101, 256),
    ]
    result = []
    for name, low, high in ranges:
        selected = [
            (record, prediction)
            for record, prediction in zip(records, predictions)
            if low <= len(record.text) <= high
        ]
        subset = [prediction for _, prediction in selected]
        matrix = confusion_matrix(
            [p.expected for p in subset],
            [p.predicted for p in subset],
            len(labels),
        )
        metrics, _ = classification_metrics(matrix, labels)
        result.append(
            LengthClassificationMetrics(
                bucket=name,
                examples=len(subset),
                accuracy=metrics.accuracy,
                precision=metrics.macro_precision,
                recall=metrics.macro_recall,
                macro_f1=metrics.macro_f1,
                average_confidence=(
                    sum(p.confidence for p in subset) / len(subset) if subset else 0.0
                ),
            )
        )
    return result


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    n = len(left)
    left_mean = sum(left) / n
    right_mean = sum(right) / n
    covariance = left_variance = right_variance = 0.0
    for l, r in zip(left, right):
        ld = l - left_mean
        rd = r - right_mean
        covariance += ld * rd
        left_variance += ld * ld
        right_variance += rd * rd
    denominator = (left_variance * right_variance) ** 0.5
    if denominator == 0.0:
        return None
    return covariance / denominator


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2 == 0:
        return (sorted_values[middle - 1] + sorted_values[middle]) / 2.0
    return sorted_values[middle]


__all__ = [
    "LENGTH_BUCKETS",
    "ClassificationMetrics",
    "ConfidenceSummary",
    "ConfusionMatrix",
    "LengthBucket",
    "LengthBucketBySource",
    "LengthClassificationMetrics",
    "PerLanguageMetrics",
    "TestPrediction",
    "classification_by_length",
    "classification_metrics",
    "confidence_summary",
    "confusion_matrix",
    "length_bucket",
    "length_summary",
    "length_summary_by_source",
    "median",
    "pearson",
]
