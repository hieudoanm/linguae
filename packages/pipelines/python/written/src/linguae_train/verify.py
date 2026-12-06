"""Load an exported artifact and print sample predictions.

Mirrors ``packages/pipelines/rust/written/src/verify.rs`` + the ``linguae-core``
``Artifact`` loader: reads config.json, vocabulary.json, labels.json and
model.safetensors, then predicts with the same preprocessing and softmax
top-k ordering as the Rust CLI.
"""

import json
import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import expand as _expand
from .data import collate
from .model import CharCnn, load_state_dict
from .text import encode_text

log = logging.getLogger(__name__)

REQUIRED_FILES = ["config.json", "vocabulary.json", "labels.json"]
WEIGHT_FILES = ["model.safetensors", "model.pt"]
DEFAULT_ARTIFACT = "packages/pipelines/rust/written/artifacts/linguae"

DEFAULT_SAMPLES = [
    "Bonjour tout le monde, comment allez-vous ?",
    "Hello world",
    "Привет, мир",
    "こんにちは世界",
]


class Artifact:
    """A loaded Linguae artifact, equivalent to ``linguae_core::Artifact``."""

    def __init__(self, directory: Path, device: torch.device):
        self.directory = directory
        with open(directory / "config.json", encoding="utf-8") as handle:
            self.config = json.load(handle)
        with open(directory / "vocabulary.json", encoding="utf-8") as handle:
            raw_vocabulary = json.load(handle)
        # Multi-character keys are the <pad>/<unk> special tokens; only
        # single characters participate in encoding (same as linguae-core).
        self.vocabulary = {
            token: index for token, index in raw_vocabulary.items() if len(token) == 1
        }
        with open(directory / "labels.json", encoding="utf-8") as handle:
            labels_file = json.load(handle)
        num_classes = self.config["num_classes"]
        self.labels = [""] * num_classes
        for index, label in labels_file["idx2label"].items():
            self.labels[int(index)] = label
        if any(not label for label in self.labels):
            raise ValueError("labels.json is missing one or more label indices")

        self.device = device
        weights = next(
            (directory / name for name in WEIGHT_FILES if (directory / name).is_file()),
            None,
        )
        if weights is None:
            raise FileNotFoundError(
                f"{directory}: model.safetensors or model.pt not found"
            )
        if weights.suffix == ".safetensors":
            self.model = load_state_dict(
                weights,
                vocab_size=self.config["vocab_size"],
                num_classes=num_classes,
                embedding_dim=self.config["embedding_dim"],
                num_filters=self.config["num_filters"],
                kernel_sizes=self.config["kernel_sizes"],
                dropout=self.config.get("dropout", 0.0),
                length_embedding=self.config.get("length_embedding", False),
                mean_pooling=self.config.get("mean_pooling", True),
                length_embedding_dim=self.config.get("length_embedding_dim", 8),
                device=device,
            )
        else:
            self.model = _load_legacy_pt(weights, self.config, device)

    def predict_text(self, text: str, top_k: int = 3) -> dict:
        encoded = encode_text(text, self.vocabulary, self.config["max_length"])
        probabilities = self._forward([encoded])[0]

        # Sort by descending score, ties broken by ascending index — same as
        # linguae-core's sort_by(total_cmp(score)).then(index).
        indices = sorted(
            range(len(probabilities)),
            key=lambda i: (-probabilities[i], i),
        )
        k = max(1, min(top_k, len(probabilities)))
        alternatives = [
            {"language": self.labels[i], "score": probabilities[i]} for i in indices[:k]
        ]
        best = alternatives[0]
        return {
            "text": text,
            "language": best["language"],
            "confidence": best["score"],
            "top_k": alternatives,
        }

    def _forward(self, sequences: list[list[int]]) -> list[list[float]]:
        targets = [0] * len(sequences)
        batch = collate(sequences, targets, self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(batch.input_ids, batch.mask)
            return F.softmax(logits, dim=1).cpu().tolist()


def _load_legacy_pt(path: Path, config: dict, device: torch.device) -> CharCnn:
    """Load a legacy PyTorch ``model.pt`` checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    model = CharCnn(
        vocab_size=config["vocab_size"],
        num_classes=config["num_classes"],
        embedding_dim=config["embedding_dim"],
        num_filters=config["num_filters"],
        kernel_sizes=config["kernel_sizes"],
        dropout=config.get("dropout", 0.0),
        length_embedding=config.get("length_embedding", False),
        length_embedding_dim=config.get("length_embedding_dim", 8),
        mean_pooling=config.get("mean_pooling", True),
    )
    model.load_state_dict({k: v for k, v in state.items()}, strict=False)
    model.to(device)
    return model


def _missing_files(directory: Path) -> list[str]:
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if not any((directory / name).is_file() for name in WEIGHT_FILES):
        missing.append("model.safetensors or model.pt")
    return missing


def _candidates() -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.resolve() if path.exists() else path
        if resolved not in seen:
            seen.add(resolved)
            candidates.append(path)

    start = Path.cwd()
    for ancestor in [start, *start.parents]:
        add(ancestor / DEFAULT_ARTIFACT)
        add(ancestor / "artifacts" / "linguae")
        models = ancestor / "packages" / "pipelines" / "python" / "models"
        add(models)
        if models.is_dir():
            for child in sorted(models.iterdir(), reverse=True):
                add(child)
    return candidates


def resolve(explicit: Path | None = None) -> Path:
    """Resolve the artifact directory: explicit arg, env var, or search."""
    if explicit is not None:
        directory = _expand(explicit)
        if not directory.is_dir():
            raise FileNotFoundError(f"artifact directory {directory}")
        missing = _missing_files(directory)
        if missing:
            raise FileNotFoundError(f"{directory} is missing: {', '.join(missing)}")
        return directory

    env_value = os.environ.get("LINGUAE_ARTIFACT_DIR", "")
    if env_value:
        directory = _expand(Path(env_value))
        missing = _missing_files(directory)
        if missing:
            raise FileNotFoundError(f"{directory} is missing: {', '.join(missing)}")
        return directory

    for candidate in _candidates():
        if candidate.is_dir() and not _missing_files(candidate):
            return candidate
    raise FileNotFoundError(
        "no Linguae artifact found; pass --artifact or set LINGUAE_ARTIFACT_DIR"
    )


def verify_artifact(directory: Path, device_name: str, texts: list[str]) -> None:
    from .train import device_label, select_device

    device = select_device(device_name)
    artifact = Artifact(directory, device)
    log.info(
        "loaded artifact %s (%d labels, vocabulary %d, device %s)",
        directory,
        len(artifact.labels),
        len(artifact.vocabulary),
        device_label(device),
    )

    samples = texts if texts else DEFAULT_SAMPLES
    for text in samples:
        prediction = artifact.predict_text(text, 3)
        top = ", ".join(
            f"{item['language']}={item['score']:.3f}" for item in prediction["top_k"]
        )
        print(
            f"{prediction['language']} ({prediction['confidence']:.3f})"
            f" <- {text!r} | {top}"
        )
