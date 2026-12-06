"""CSV loading for the landmark dataset.

The extraction stage writes one row per image: ``FEATURE_COUNT`` feature
columns followed by the label column (matching the original pipeline's
``df.iloc[:, :-1]`` / ``df.iloc[:, -1]`` split). This loader uses only the
standard library so the contract package stays dependency-free.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from signers_pipeline.data.labels import LABELS
from signers_pipeline.data.schema import FEATURE_COUNT

_KNOWN_LABELS = frozenset(LABELS)


@dataclass(frozen=True)
class LandmarkSample:
    """One extracted sign sample."""

    features: tuple[float, ...]
    label: str


def load_csv(path: str | Path) -> list[LandmarkSample]:
    """Load a ``landmarks.csv`` file into ``LandmarkSample`` rows.

    Raises ``ValueError`` on rows whose feature count or label is invalid.
    """
    samples: list[LandmarkSample] = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        for row_no, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != FEATURE_COUNT + 1:
                raise ValueError(
                    f"{path}:{row_no}: expected {FEATURE_COUNT + 1} columns "
                    f"(features + label), got {len(row)}"
                )
            try:
                features = tuple(float(v) for v in row[:FEATURE_COUNT])
            except ValueError:
                if not samples:
                    continue  # header row ("f0,...,label")
                raise ValueError(f"{path}:{row_no}: non-numeric feature") from None
            label = row[FEATURE_COUNT].strip()
            if label not in _KNOWN_LABELS:
                if not samples:
                    continue  # header row ("0,…,126" or "f0,…,label")
                raise ValueError(f"{path}:{row_no}: unknown label {label!r}")
            samples.append(LandmarkSample(features=features, label=label))
    return samples
