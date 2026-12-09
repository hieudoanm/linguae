"""YAML config loading with env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(
    path: str | Path, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = _merge(cfg, overrides or {})
    _apply_env(cfg)
    parquet = cfg.get("data", {}).get("parquet")
    if parquet and not Path(parquet).is_absolute():
        cfg["data"]["parquet"] = str((PROJECT_ROOT / parquet).resolve())
    return cfg


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _apply_env(cfg: dict) -> None:
    """VOICE_TTS_* env vars override dotted keys, e.g. VOICE_TTS_TRAIN__LR."""
    for key, value in os.environ.items():
        if not key.startswith("VOICE_TTS_"):
            continue
        parts = [p.lower() for p in key[len("VOICE_TTS_") :].split("__")]
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(value)


def _coerce(value: str) -> Any:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    return value
