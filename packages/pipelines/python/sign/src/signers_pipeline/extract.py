"""Stage 1 — extract: dataset images → ``landmarks.csv``.

Iterates ``<dataset>/<LABEL>/*.jpg``, runs MediaPipe HandLandmarker (tasks
API, mediapipe >= 1.0) on each image, and writes one CSV row per detected
hand: ``FEATURE_COUNT`` feature columns followed by the label (the
`signers_pipeline.data` contract).

Requires a hand-landmarker model file (``hand_landmarker.task``); download
from <https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task>
or pass ``--landmarker``.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from tqdm import tqdm

from signers_pipeline.data import FEATURE_COUNT, LABELS
from signers_pipeline.features import extract_features

DEFAULT_LANDMARKER = "models/hand_landmarker.task"


def _make_landmarker(model_path: str | Path, min_confidence: float):
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def _detect(landmarker, img_bgr) -> list | None:
    """Return the landmark list for the first detected hand, or None."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None
    return result.hand_landmarks[0]


def run(
    dataset_dir: str | Path,
    output_csv: str | Path,
    model_path: str | Path = DEFAULT_LANDMARKER,
) -> int:
    dataset_dir = Path(dataset_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"hand landmarker model not found: {model_path}\n"
            "download hand_landmarker.task (see module docstring) or pass --landmarker"
        )
    landmarker = _make_landmarker(model_path, min_confidence=0.5)

    labels = sorted(
        d
        for d in os.listdir(dataset_dir)
        if (dataset_dir / d).is_dir() and d in LABELS
    )
    print(f"Found {len(labels)} labels: {labels}")

    rows: list[list[object]] = []
    try:
        for label in labels:
            files = sorted(os.listdir(dataset_dir / label))
            print(f"Processing '{label}' ({len(files)} images)")
            for file in tqdm(files, leave=False):
                img = cv2.imread(str(dataset_dir / label / file))
                if img is None:
                    continue
                landmarks = _detect(landmarker, img)
                if landmarks is None:
                    continue
                features = extract_features(landmarks)
                rows.append([*features, label])
    finally:
        landmarker.close()

    with open(output_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([f"f{i}" for i in range(FEATURE_COUNT)] + ["label"])
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows -> {output_csv}")
    return len(rows)
