"""Stage 2 — train: ``landmarks.csv`` → ``sign_model.pkl``.

RandomForestClassifier on the 126-feature vectors, stratified train/test
split, accuracy + classification report, model persisted with joblib.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from signers_pipeline.data import load_csv


def run(
    csv_path: str | Path,
    output_pkl: str | Path = "models/sign_model.pkl",
    test_size: float = 0.2,
    seed: int = 42,
    n_estimators: int = 200,
) -> dict[str, float | str]:
    output_pkl = Path(output_pkl)
    output_pkl.parent.mkdir(parents=True, exist_ok=True)

    samples = load_csv(csv_path)
    X = np.asarray([s.features for s in samples], dtype=np.float32)
    y = np.asarray([s.label for s in samples])
    print(f"Dataset: {X.shape[0]} rows x {X.shape[1]} features, {len(set(y))} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    model = RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=-1, random_state=seed, verbose=1
    )
    start = time.time()
    model.fit(X_train, y_train)
    print(f"Trained in {time.time() - start:.2f}s")

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds))

    joblib.dump(model, output_pkl)
    print(f"Model saved -> {output_pkl}")
    return {"accuracy": float(acc), "model": str(output_pkl)}
