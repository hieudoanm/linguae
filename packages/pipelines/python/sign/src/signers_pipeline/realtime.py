"""Stage 3 — test: realtime webcam inference.

Loads the trained ``sign_model.pkl``, streams webcam frames through
MediaPipe HandLandmarker (tasks API, mediapipe >= 1.0), extracts the same
126-feature vector used in training (the original script fed raw 63
landmarks — a latent bug fixed here), and overlays the predicted letter.
ESC quits.

Requires ``hand_landmarker.task`` (see ``extract.py`` docstring) or pass
``--landmarker``.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from signers_pipeline.extract import DEFAULT_LANDMARKER
from signers_pipeline.features import extract_features


def run(
    model_path: str | Path = "models/sign_model.pkl",
    camera: int = 0,
    landmarker_path: str | Path = DEFAULT_LANDMARKER,
) -> None:
    if not Path(landmarker_path).is_file():
        raise FileNotFoundError(
            f"hand landmarker model not found: {landmarker_path}\n"
            "download hand_landmarker.task (see extract.py docstring) or pass --landmarker"
        )
    model = joblib.load(model_path)
    print(f"Loaded model <- {model_path}")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(landmarker_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        landmarker.close()
        raise RuntimeError("failed to access webcam")

    print("Webcam started — ESC to exit")
    last_pred_time = 0.0
    start_ts = time.monotonic()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame")
                break

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            timestamp_ms = int((time.monotonic() - start_ts) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                features = extract_features(result.hand_landmarks[0])
                pred = model.predict([features])[0]

                now = time.time()
                if now - last_pred_time > 1:
                    print(f"Prediction: {pred}")
                    last_pred_time = now

                cv2.putText(
                    frame,
                    f"Sign: {pred}",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("Sign Language Detection", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("Done")
