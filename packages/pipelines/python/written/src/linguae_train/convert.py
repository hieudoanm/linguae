"""Convert a legacy PyTorch ``model.pt`` artifact to safetensors.

Mirrors ``packages/pipelines/rust/written/src/convert.rs``.
"""

import hashlib
import json
import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

SKIP_FILES = ["model.pt", "linguae_inference.py", "example_inference.py", "__pycache__"]

PACKAGE_VERSION = "0.1.0"


def convert_artifact(source: Path, destination: Path, overwrite: bool = False) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"artifact directory {source}")
    legacy_model = source / "model.pt"
    if not legacy_model.is_file():
        raise FileNotFoundError(f"legacy weights {legacy_model}")
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise RuntimeError(
            f"{destination} already contains files; pass --overwrite to replace it"
        )
    destination.mkdir(parents=True, exist_ok=True)

    for entry in source.iterdir():
        if entry.name in SKIP_FILES:
            continue
        if entry.is_file():
            shutil.copy2(entry, destination / entry.name)

    tensors = _load_legacy_tensors(legacy_model)
    from safetensors.torch import save_file

    save_file(tensors, str(destination / "model.safetensors"))
    log.info(
        "converted %d tensors to %s",
        len(tensors),
        destination / "model.safetensors",
    )

    _rewrite_config(destination)
    _rewrite_manifest(destination)


def _load_legacy_tensors(path: Path) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    return {
        key: value.detach().cpu()
        for key, value in state.items()
        if torch.is_tensor(value)
    }


def _rewrite_config(destination: Path) -> None:
    path = destination / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["framework"] = "candle"
    config["artifact_schema"] = "linguae.language-detector/2"
    config["weights"] = "model.safetensors"
    config.pop("torch_version", None)
    _write_json(path, config)


def _rewrite_manifest(destination: Path) -> None:
    path = destination / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    files = {}
    for entry in destination.iterdir():
        if not entry.is_file() or entry.name == "manifest.json":
            continue
        files[entry.name] = _sha256_file(entry)

    manifest["schema_version"] = 2
    manifest["artifact_schema"] = "linguae.language-detector/2"
    manifest["files"] = files
    manifest["environment"] = {
        "linguae_train": PACKAGE_VERSION,
        "candle": "0.11.1",
        "platform": __import__("platform").system().lower(),
    }
    for dataset in manifest.get("datasets", []):
        dataset.pop("sha256", None)
        dataset_path = Path(dataset.get("path", ""))
        if dataset_path.is_file():
            dataset["sha256"] = _sha256_file(dataset_path)
    manifest.pop("source_artifact", None)
    _write_json(path, manifest)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
