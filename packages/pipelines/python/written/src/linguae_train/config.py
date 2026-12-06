"""Single configuration object for data, model, training and export.

Mirrors ``packages/pipelines/rust/written/src/config.rs`` — same ``LINGUAE_*`` env vars.
"""

import itertools
import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(Exception):
    pass


class NotFoundError(Exception):
    pass


@dataclass
class SourceConfig:
    name: str
    path: Path
    text_column: str
    label_column: str
    format: str  # "csv" | "tsv"
    columns: list[str] | None = None
    role: str = "mixed"


@dataclass
class Config:
    sources: list[SourceConfig]
    min_examples_per_language: int
    max_rows_per_language_per_source: int
    max_words_per_language: int
    max_rows_per_language: int
    max_rows: int | None
    processed_dir: Path
    plots_dir: Path
    artifact_dir: Path
    train_fraction: float
    val_fraction: float
    test_fraction: float
    max_length: int
    embedding_dim: int
    num_filters: list[int]
    kernel_sizes: list[int]
    dropout: float
    batch_size: int
    length_bucketing: bool
    dynamic_padding: bool
    length_embedding: bool
    mean_pooling: bool
    length_bucket_boundaries: list[int]
    epochs: int
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    early_stopping_patience: int
    max_misclassified_examples: int
    model_version: str
    seed: int
    device: str
    progress_every: int
    plots: bool

    # -- construction ------------------------------------------------------

    @classmethod
    def from_env(cls) -> Config:
        train_root = (
            env_path("LINGUAE_TRAIN_ROOT")
            or env_path("LINGUAE_PACKAGE_ROOT")
            or discover_train_root()
        )
        data_root = discover_data_root(env_path("LINGUAE_DATA_DIR"))
        dataset_path = env_path("LINGUAE_DATASET_PATH")
        sources = build_sources(data_root, dataset_path)

        config = cls(
            sources=sources,
            min_examples_per_language=env_usize(
                "LINGUAE_MIN_EXAMPLES_PER_LANGUAGE", 100
            ),
            max_rows_per_language_per_source=env_usize(
                "LINGUAE_MAX_ROWS_PER_LANGUAGE_PER_SOURCE", 1000
            ),
            max_words_per_language=env_usize("LINGUAE_MAX_WORDS_PER_LANGUAGE", 100_000),
            max_rows_per_language=env_usize("LINGUAE_MAX_ROWS_PER_LANGUAGE", 0),
            max_rows=env_usize_opt("LINGUAE_MAX_ROWS"),
            processed_dir=env_path("LINGUAE_PROCESSED_DIR") or data_root / "processed",
            plots_dir=env_path("LINGUAE_PLOTS_DIR") or train_root / "plots",
            artifact_dir=env_path("LINGUAE_ARTIFACT_DIR") or train_root / "models",
            train_fraction=env_f64("LINGUAE_TRAIN_FRACTION", 0.8),
            val_fraction=env_f64("LINGUAE_VAL_FRACTION", 0.1),
            test_fraction=env_f64("LINGUAE_TEST_FRACTION", 0.1),
            max_length=env_usize(
                "LINGUAE_MAX_SEQUENCE_LENGTH",
                env_usize("LINGUAE_MAX_LENGTH", 256),
            ),
            embedding_dim=env_usize("LINGUAE_EMBEDDING_DIM", 32),
            num_filters=env_usize_list("LINGUAE_NUM_FILTERS", [128, 128, 128]),
            kernel_sizes=env_usize_list("LINGUAE_KERNEL_SIZES", [3, 5, 7]),
            dropout=env_f64("LINGUAE_DROPOUT", 0.3),
            batch_size=env_usize("LINGUAE_BATCH_SIZE", 256),
            length_bucketing=env_bool("LINGUAE_LENGTH_BUCKETING", True),
            dynamic_padding=env_bool("LINGUAE_DYNAMIC_PADDING", True),
            length_embedding=env_bool("LINGUAE_LENGTH_EMBEDDING", True),
            mean_pooling=env_bool("LINGUAE_MEAN_POOLING", True),
            length_bucket_boundaries=env_usize_list(
                "LINGUAE_LENGTH_BUCKET_BOUNDARIES", [16, 32, 64, 128, 256]
            ),
            epochs=env_usize("LINGUAE_EPOCHS", 10),
            learning_rate=env_f64("LINGUAE_LEARNING_RATE", 1e-3),
            weight_decay=env_f64("LINGUAE_WEIGHT_DECAY", 1e-4),
            grad_clip_norm=env_f64("LINGUAE_GRAD_CLIP_NORM", 5.0),
            early_stopping_patience=env_usize("LINGUAE_EARLY_STOPPING_PATIENCE", 2),
            max_misclassified_examples=env_usize(
                "LINGUAE_MAX_MISCLASSIFIED_EXAMPLES", 2000
            ),
            model_version=env_string("LINGUAE_MODEL_VERSION", "1.0.0"),
            seed=env_u64("LINGUAE_SEED", 42),
            device=env_string("LINGUAE_DEVICE", "auto"),
            progress_every=max(1, env_usize("LINGUAE_PROGRESS_EVERY", 200)),
            plots=not env_bool("LINGUAE_NO_PLOTS", False),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.sources:
            raise ConfigError("no dataset sources configured")
        if self.max_length == 0:
            raise ConfigError("max_length must be greater than zero")
        if self.batch_size == 0:
            raise ConfigError("batch_size must be greater than zero")
        boundaries = self.length_bucket_boundaries
        if not boundaries or any(a >= b for a, b in itertools.pairwise(boundaries)):
            raise ConfigError(
                "length bucket boundaries must be non-empty and strictly increasing"
            )
        if self.epochs == 0:
            raise ConfigError("epochs must be greater than zero")
        if self.embedding_dim == 0:
            raise ConfigError("embedding_dim must be greater than zero")
        if len(self.num_filters) != len(self.kernel_sizes):
            raise ConfigError("num_filters and kernel_sizes must have the same length")
        if not self.num_filters:
            raise ConfigError("num_filters must not be empty")
        if any(size % 2 == 0 for size in self.kernel_sizes):
            raise ConfigError(
                "kernel_sizes must be odd so padding preserves the length"
            )
        fractions = [self.train_fraction, self.val_fraction, self.test_fraction]
        if any(v <= 0.0 for v in fractions) or abs(sum(fractions) - 1.0) > 1e-6:
            raise ConfigError(
                "train/validation/test fractions must be positive and sum to 1.0, "
                f"got {fractions}"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ConfigError("dropout must be in [0, 1)")

    def set_sources(
        self,
        data_root: Path | None = None,
        dataset_path: Path | None = None,
    ) -> None:
        if dataset_path is not None:
            path = expand(dataset_path)
            if not path.is_file():
                raise NotFoundError(f"dataset file {path}")
            self.sources = [
                SourceConfig(
                    name="custom",
                    path=path,
                    text_column="text",
                    label_column="language",
                    format="csv",
                    columns=None,
                    role="mixed",
                )
            ]
            return
        if data_root is not None:
            root = discover_data_root(data_root)
            self.sources = build_sources(root, None)


# -- path / env helpers -----------------------------------------------------


def expand(path: Path) -> Path:
    raw = str(path)
    if raw == "~":
        return Path.home()
    if raw.startswith("~/"):
        return Path.home() / raw[2:]
    return path


def env_string(name: str, default: str) -> str:
    value = os.environ.get(name, "")
    return value if value else default


def env_path(name: str) -> Path | None:
    value = os.environ.get(name, "")
    return Path(value) if value else None


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_usize(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip())
    except ValueError:
        return default


def env_usize_opt(name: str) -> int | None:
    try:
        return int(os.environ.get(name, "").strip())
    except ValueError:
        return None


def env_u64(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip())
    except ValueError:
        return default


def env_f64(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip())
    except ValueError:
        return default


def env_usize_list(name: str, default: list[int]) -> list[int]:
    value = os.environ.get(name, "")
    if value:
        parsed = [int(item) for item in value.split(",") if item.strip()]
        if parsed:
            return parsed
    return list(default)


# -- discovery ---------------------------------------------------------------


def _ancestors(start: Path):
    current = start.resolve()
    while True:
        yield current
        if current.parent == current:
            return
        current = current.parent


def discover_train_root() -> Path:
    """Locate the Python package root so artifacts land in
    ``packages/pipelines/python/written/models``."""
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "pyproject.toml").is_file():
        return package_root
    return Path.cwd()


def is_data_root(path: Path) -> bool:
    return path.is_dir() and ((path / "csv").is_dir() or (path / "txt").is_dir())


def discover_data_root(explicit: Path | None = None) -> Path:
    """Locate ``packages/pipelines/data/written/datasets`` walking up from cwd and this file."""
    if explicit is not None:
        path = expand(explicit)
        if is_data_root(path):
            return path
        raise ConfigError(f"LINGUAE_DATA_DIR={path} is not a Linguae data directory")

    starts = [Path.cwd(), Path(__file__).resolve()]
    for start in starts:
        for ancestor in _ancestors(start):
            for option in (
                ancestor / "packages" / "pipelines" / "data" / "written" / "datasets",
                ancestor / "packages" / "pipelines" / "data" / "datasets",
                ancestor / "crates" / "linguae-data" / "data",
                ancestor / "data",
                ancestor,
            ):
                if is_data_root(option):
                    return option
    raise NotFoundError(
        "packages/pipelines/data/written/datasets; set LINGUAE_DATA_DIR to override"
    )


def build_sources(data_root: Path, dataset_path: Path | None) -> list[SourceConfig]:
    if dataset_path is not None:
        return [
            SourceConfig(
                name="custom",
                path=expand(dataset_path),
                text_column="text",
                label_column="language",
                format="csv",
                columns=None,
                role="mixed",
            )
        ]

    sources: list[SourceConfig] = []
    if not env_bool("LINGUAE_DISABLE_WILI", False):
        sources.append(
            SourceConfig(
                name="wili-2018",
                path=env_path("LINGUAE_WILI_CSV")
                or data_root / "csv" / "wili-2018.csv",
                text_column="text",
                label_column="language",
                format="csv",
                columns=None,
                role="long",
            )
        )
    if not env_bool("LINGUAE_DISABLE_TATOEBA", False):
        sources.append(
            SourceConfig(
                name="tatoeba",
                path=env_path("LINGUAE_TATOEBA_TSV")
                or data_root / "csv" / "tatoeba.tsv",
                text_column="text",
                label_column="language",
                format="tsv",
                columns=["id", "language", "text"],
                role="short",
            )
        )
    if not env_bool("LINGUAE_DISABLE_WILI_WORDS", False):
        path = (
            env_path("LINGUAE_WILI_WORDS_CSV")
            or data_root / "csv" / "wili-2018-words.csv"
        )
        if path.is_file():
            sources.append(
                SourceConfig(
                    name="wili-words",
                    path=path,
                    text_column="text",
                    label_column="language",
                    format="csv",
                    columns=None,
                    role="words",
                )
            )
    return sources


__all__ = [
    "Config",
    "ConfigError",
    "NotFoundError",
    "SourceConfig",
]
