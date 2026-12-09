import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from voice_tts.dataset import collate, load_samples, split_samples
from voice_tts.mel import log_mel
from voice_tts.text import CharVocab

SR = 16000


def _wav_bytes(seconds: float = 0.5, sr: int = SR, freq: float = 220.0) -> bytes:
    import io

    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    audio = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


def _write_parquet(path, rows):
    texts, audios, speakers = zip(*rows)
    table = pa.table(
        {
            "text": list(texts),
            "audio": pa.array(
                [{"bytes": b, "path": None} for b in audios],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "speaker_id": list(speakers),
        }
    )
    pq.write_table(table, str(path))


def test_load_samples_filters(tmp_path):
    rows = [
        ("hello world", _wav_bytes(0.5), "s1"),
        ("", _wav_bytes(0.5), "s1"),  # empty text
        ("silent one", _wav_bytes(0.5)[:44] + b"\x00" * 100, "s1"),  # corrupt-ish
        ("good morning", _wav_bytes(0.6, freq=330), "s2"),
    ]
    pq_path = tmp_path / "data.parquet"
    _write_parquet(pq_path, rows)
    samples, warnings = load_samples(pq_path, target_sr=SR)
    texts = [s.text for s in samples]
    assert "hello world" in texts and "good morning" in texts
    assert all(s.audio.dtype == np.float32 for s in samples)
    assert len(warnings) >= 1


def test_split_and_collate(tmp_path):
    rows = [
        (f"sample number {i}", _wav_bytes(0.4, freq=200 + i), "s1") for i in range(10)
    ]
    pq_path = tmp_path / "d.parquet"
    _write_parquet(pq_path, rows)
    samples, _ = load_samples(pq_path, target_sr=SR)
    train, val = split_samples(samples, 0.2, seed=0)
    assert len(train) == 8 and len(val) == 2

    vocab = CharVocab.from_texts([s.text for s in samples])
    batch = collate(
        train[:2],
        vocab,
        lambda w, s: log_mel(w, s, n_fft=512, hop_length=160, n_mels=40),
        SR,
        160,
        torch.device("cpu"),
    )
    assert batch["text_ids"].shape[0] == 2
    assert batch["mel"].shape[0] == 2
    assert batch["frame_mask"].any()
    assert batch["durations"].shape[0] == 2
