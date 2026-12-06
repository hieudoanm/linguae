"""Shared ASL landmark dataset contract.

Single source of truth for the feature layout produced by the extraction
stage (MediaPipe Hands → ``landmarks.csv``) and consumed by training and
inference. The Rust twin lives in ``packages/pipelines/rust/sign/src/data`` —
keep the two implementations in sync.
"""

from signers_pipeline.data.dataset import LandmarkSample, load_csv
from signers_pipeline.data.labels import LABELS
from signers_pipeline.data.schema import (
    FEATURE_COUNT,
    LABEL_COUNT,
    N_CONNECTIONS,
    N_LANDMARKS,
)

__all__ = [
    "FEATURE_COUNT",
    "LABELS",
    "LABEL_COUNT",
    "N_CONNECTIONS",
    "N_LANDMARKS",
    "LandmarkSample",
    "load_csv",
]
