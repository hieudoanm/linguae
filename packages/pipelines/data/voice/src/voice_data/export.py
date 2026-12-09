"""Export parquet-embedded audio to ``audio/*.wav`` + ``metadata.csv``."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf


def export_wavs(parquet_path: Path, out_dir: Path) -> tuple[int, Path]:
    """Write each row's audio bytes as ``audio/NNNN.wav`` and a metadata.csv.

    Preserves the original sample rate/channels; resampling is the
    training pipeline's job.
    """
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(str(parquet_path))
    names = table.column_names
    meta_path = out_dir / "metadata.csv"
    written = 0
    with open(meta_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_path", "text", "speaker_id"])
        for i in range(table.num_rows):
            row = {c: table.column(c)[i].as_py() for c in names}
            blob = (row.get("audio") or {}).get("bytes")
            if not blob:
                continue
            name = f"{i:04d}.wav"
            data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            sf.write(audio_dir / name, data, sr, format="WAV", subtype="FLOAT")
            writer.writerow(
                [
                    f"audio/{name}",
                    row.get("text", ""),
                    row.get("speaker_id") or row.get("speaker") or "speaker_0",
                ]
            )
            written += 1
    return written, meta_path
