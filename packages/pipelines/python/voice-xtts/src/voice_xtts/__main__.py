"""XTTS-v2 voice cloning pipeline for the Jarvis dataset.

Stages: ``prepare`` (resample exported WAVs to 22.05 kHz mono + coqui
metadata.csv), ``reference`` (pick a clean speaker clip), ``finetune``
(optional, coqui ``TTS.bin.finetune``), ``synthesize`` (zero-shot clone
from the reference clip — works without any fine-tuning).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[3]
DATA_VOICE = REPO_ROOT / "packages/pipelines/data/voice"
SOURCE_DIR = DATA_VOICE / "datasets/jarvis-voice-samples"
XTTS_DIR = DATA_VOICE / "datasets/jarvis-xtts"
TARGET_SR = 22050


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg.get("paths", {}).items():
        if isinstance(value, str) and not Path(value).is_absolute():
            cfg["paths"][key] = str((PROJECT_ROOT / value).resolve())
    return cfg


def resample(audio: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    from math import gcd

    if src_sr == dst_sr:
        return audio.astype(np.float32)
    g = gcd(src_sr, dst_sr)
    return resample_poly(audio, dst_sr // g, src_sr // g).astype(np.float32)


def cmd_prepare(_args: argparse.Namespace) -> int:
    src_meta = SOURCE_DIR / "metadata.csv"
    if not src_meta.exists():
        print(
            f"error: {src_meta} missing — run `make -C packages/pipelines/data/voice export`",
            file=sys.stderr,
        )
        return 1

    out_audio = XTTS_DIR / "audio"
    out_audio.mkdir(parents=True, exist_ok=True)

    with open(src_meta) as f:
        rows = list(csv.DictReader(f))

    meta_path = XTTS_DIR / "metadata.csv"
    written = 0
    with open(meta_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerow(["dataset_name", "audio_file", "text", "speaker_name"])
        for i, row in enumerate(rows):
            src = SOURCE_DIR / row["audio_path"]
            if not src.exists():
                continue
            audio, sr = sf.read(src, dtype="float32", always_2d=True)
            audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
            audio = resample(audio, sr)
            name = f"{i:04d}.wav"
            sf.write(out_audio / name, audio, TARGET_SR, format="WAV", subtype="PCM_16")
            writer.writerow(["jarvis", f"audio/{name}", row["text"], row["speaker_id"]])
            written += 1
    print(f"prepared {written} clips -> {XTTS_DIR} ({TARGET_SR} Hz mono)")
    return 0


def cmd_reference(_args: argparse.Namespace) -> int:
    meta = XTTS_DIR / "metadata.csv"
    audio_dir = XTTS_DIR / "audio"
    if not meta.exists():
        print(
            f"error: {meta} missing — run `voice-xtts prepare` first", file=sys.stderr
        )
        return 1
    best, best_dur = None, 0.0
    with open(meta) as f:
        for row in csv.DictReader(f, delimiter="|"):
            p = audio_dir.parent / row["audio_file"]
            if not p.exists():
                continue
            info = sf.info(p)
            dur = info.frames / info.samplerate
            if 3.0 <= dur <= 10.0 and dur > best_dur:
                best, best_dur = (p, row["text"], dur), dur
    if not best:
        print("error: no suitable reference clip (3-10s) found", file=sys.stderr)
        return 1
    path, text, dur = best
    shutil.copy(path, XTTS_DIR / "reference.wav")
    (XTTS_DIR / "reference.txt").write_text(text + "\n")
    print(f"reference: {path.name} ({dur:.1f}s) -> {XTTS_DIR / 'reference.wav'}")
    print(f"transcript: {text}")
    return 0


def _load_tts(model_name: str):
    # coqui prompts interactively for CPML/non-commercial ToS on first model
    # download; CI/headless runs need this. License note: XTTS weights are
    # CPML (non-commercial) — see README.
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    from TTS.api import TTS

    return TTS(model_name=model_name, progress_bar=False)


def cmd_finetune(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ft = cfg["finetune"]
    dataset = cfg["paths"]["xtts_dir"]
    out = Path(ft["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "TTS.bin.finetune",
        "--model_name",
        ft["base_model"],
        "--dataset_path",
        str(dataset),
        "--output_path",
        str(out),
        "--epochs",
        str(args.epochs if args.epochs is not None else ft["epochs"]),
        "--batch_size",
        str(ft["batch_size"]),
        "--grad_accumulation_steps",
        str(ft.get("grad_accumulation_steps", 1)),
        "--lr",
        str(ft.get("lr", 5e-6)),
        "--num_loader_workers",
        str(ft.get("num_loader_workers", 2)),
        "--eval_fraction",
        str(ft.get("eval_fraction", 0.01)),
    ]
    print(" ".join(cmd))
    if args.dry_run:
        print("dry-run: not executed")
        return 0
    env = dict(os.environ, COQUI_TOS_AGREED="1")
    return subprocess.call(cmd, env=env)


def cmd_synthesize(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    tts_dir = Path(cfg["paths"]["xtts_dir"])
    ref = Path(args.reference) if args.reference else tts_dir / "reference.wav"
    if not ref.exists():
        print(
            f"error: reference audio missing: {ref} (run `voice-xtts reference`)",
            file=sys.stderr,
        )
        return 1
    model_name = args.model or cfg["model"]["name"]
    tts = _load_tts(model_name)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tts.tts_to_file(
        args.text,
        speaker_wav=str(ref),
        language=cfg["model"]["language"],
        file_path=str(out),
    )
    print(f"wrote {out}")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    import torch

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "source_dir": str(SOURCE_DIR),
        "source_ready": (SOURCE_DIR / "metadata.csv").exists(),
        "xtts_dir": str(XTTS_DIR),
        "prepared": (XTTS_DIR / "metadata.csv").exists(),
        "reference": (XTTS_DIR / "reference.wav").exists(),
    }
    try:
        import TTS

        info["coqui_tts"] = getattr(TTS, "__version__", "installed")
    except ImportError:
        info["coqui_tts"] = None
    print(json.dumps(info, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="voice-xtts")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    sub.add_parser("reference").set_defaults(fn=cmd_reference)

    p = sub.add_parser("finetune")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--epochs", type=int, default=None, help="override config epochs")
    p.set_defaults(fn=cmd_finetune)

    p = sub.add_parser("synthesize")
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--reference", default=None)
    p.add_argument("--model", default=None, help="override model name/path")
    p.set_defaults(fn=cmd_synthesize)

    args = parser.parse_args()
    try:
        return args.fn(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
