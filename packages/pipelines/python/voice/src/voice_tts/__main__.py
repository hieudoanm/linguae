"""voice-tts CLI: diagnose / data / train / evaluate / export / synthesize."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _cfg_path(name: str) -> Path:
    return CONFIG_DIR / f"{name}.yaml"


def cmd_diagnose(_args: argparse.Namespace) -> int:
    import torch

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
    }
    for mod in ("soundfile", "pyarrow", "scipy", "safetensors", "onnx"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "yes")
        except ImportError:
            info[mod] = None
    print(json.dumps(info, indent=2))
    return 0


def cmd_data_validate(args: argparse.Namespace) -> int:
    from .config import load_config
    from .dataset import load_samples

    cfg = load_config(_cfg_path(args.config))
    parquet = args.parquet or cfg["data"]["parquet"]
    samples, warnings = load_samples(
        parquet,
        target_sr=cfg["audio"]["sample_rate"],
        min_duration=cfg["data"].get("min_duration", 0.4),
        max_duration=cfg["data"].get("max_duration", 15.0),
        max_samples=cfg["data"].get("max_samples"),
    )
    total_audio = sum(s.duration_s for s in samples)
    speakers = sorted({s.speaker_id for s in samples})
    report = {
        "parquet": str(parquet),
        "samples": len(samples),
        "warnings": len(warnings),
        "total_audio_hours": round(total_audio / 3600, 3),
        "speakers": speakers,
        "sample_rate": cfg["audio"]["sample_rate"],
    }
    out = Path(args.out or "outputs/data_validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"report": report, "warnings": warnings[:200]}, indent=2))
    print(json.dumps(report, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .config import load_config
    from .train import train

    cfg = load_config(_cfg_path(args.config))
    if args.data_dir:
        cfg["data"]["parquet"] = args.data_dir
    if args.steps:
        cfg["training"]["steps"] = args.steps
    result = train(cfg, data_dir=args.data_dir, resume=args.resume)
    print(
        json.dumps(
            {
                "best_val_loss": result.best_val_loss,
                "steps": result.steps,
                "checkpoint_dir": result.checkpoint_dir,
            },
            indent=2,
        )
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .config import load_config
    from .evaluate import evaluate

    cfg = load_config(_cfg_path(args.config or "training"))
    report = evaluate(cfg, args.checkpoint, data_dir=args.data_dir, out_dir=args.out)
    print(json.dumps(report, indent=2))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .export import export

    result = export(args.checkpoint, out_dir=args.out)
    print(json.dumps(result, indent=2))
    return 0


def cmd_synthesize(args: argparse.Namespace) -> int:
    from .synthesize import synthesize

    out = synthesize(
        args.checkpoint, args.text, args.output, gl_iterations=args.gl_iterations
    )
    print(f"wrote {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="voice-tts")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("diagnose").set_defaults(fn=cmd_diagnose)

    p = sub.add_parser("data")
    p.add_argument("action", choices=["validate"])
    p.add_argument("--config", default="data")
    p.add_argument("--parquet", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=lambda a: cmd_data_validate(a))

    p = sub.add_parser("train")
    p.add_argument("--config", default="training")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--resume", default=None)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("evaluate")
    p.add_argument("--config", default="training")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default="outputs/eval")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="exports")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("synthesize")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--gl-iterations", type=int, default=64)
    p.set_defaults(fn=cmd_synthesize)

    args = parser.parse_args()
    try:
        return args.fn(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
