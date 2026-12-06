"""Stage 4 — convert: ``sign_model.pkl`` → ``model.onnx``.

Uses skl2onnx with opset 12 (same as the original pipeline) so the model
runs in any ONNX runtime — browser, desktop, edge.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
from skl2onnx import to_onnx

from signers_pipeline.data import FEATURE_COUNT


def run(
    model_path: str | Path = "models/sign_model.pkl",
    output_onnx: str | Path = "models/sign_model.onnx",
    opset: int = 12,
) -> Path:
    model = joblib.load(model_path)
    n_features = int(getattr(model, "n_features_in_", FEATURE_COUNT))
    X_sample = np.zeros((1, n_features), dtype=np.float32)

    onnx_model = to_onnx(model, X_sample, target_opset=opset)

    output_onnx = Path(output_onnx)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    output_onnx.write_bytes(onnx_model.SerializeToString())

    size_mb = os.path.getsize(output_onnx) / (1024 * 1024)
    print(f"Saved {output_onnx} ({size_mb:.2f} MB, opset {opset})")
    return output_onnx
