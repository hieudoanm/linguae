"""Command line interface: ``linguae-train-py train|convert|verify``.

Mirrors ``packages/pipelines/rust/written/src/main.rs``.
"""

import argparse
import logging
import sys
from datetime import UTC
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="linguae-train-py",
        description="Train, evaluate and export the Linguae language detector",
    )
    subparsers = parser.add_subparsers(dest="command")

    train = subparsers.add_parser("train", help="Train a model and export the artifact")
    train.add_argument(
        "--data-dir",
        type=Path,
        help="Data root containing csv/wili-2018.csv and csv/tatoeba.tsv",
    )
    train.add_argument(
        "--artifact-dir",
        type=Path,
        help="Directory for the exported artifact",
    )
    train.add_argument("--plots-dir", type=Path, help="Directory for SVG plots")
    train.add_argument(
        "--device",
        help="Device preference: auto, cpu, cuda or metal",
    )
    train.add_argument("--epochs", type=int, help="Maximum number of epochs")
    train.add_argument("--batch-size", type=int, help="Mini-batch size")
    train.add_argument("--max-length", type=int, help="Maximum characters per example")
    train.add_argument("--seed", type=int, help="Random seed")
    train.add_argument("--no-plots", action="store_true", help="Skip plot generation")

    convert = subparsers.add_parser(
        "convert", help="Convert a legacy PyTorch artifact to safetensors"
    )
    convert.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Legacy artifact directory containing model.pt",
    )
    convert.add_argument(
        "--destination",
        type=Path,
        required=True,
        help="Destination directory for the safetensors artifact",
    )
    convert.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace a non-empty destination directory",
    )

    verify = subparsers.add_parser(
        "verify", help="Load an artifact and print sample predictions"
    )
    verify.add_argument(
        "--artifact",
        type=Path,
        help="Artifact directory. Defaults to repository discovery.",
    )
    verify.add_argument(
        "--device",
        default="cpu",
        help="Device preference: cpu, cuda or metal",
    )
    verify.add_argument(
        "texts",
        nargs="*",
        help="Strings to classify. Defaults to a small multilingual sample.",
    )
    return parser


_LEVEL_COLORS = {
    logging.DEBUG: "\x1b[90m",  # bright black
    logging.INFO: "\x1b[36m",  # cyan
    logging.WARNING: "\x1b[33m",  # yellow
    logging.ERROR: "\x1b[31m",  # red
    logging.CRITICAL: "\x1b[1;31m",  # bold red
}
_RESET = "\x1b[0m"


class _ColorFormatter(logging.Formatter):
    """Colorizes the level name; honors NO_COLOR and non-TTY streams."""

    def __init__(self, use_color: bool):
        super().__init__(
            "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if not self.use_color:
            return message
        color = _LEVEL_COLORS.get(record.levelno, "")
        if not color:
            return message
        # Color only the level-name field, keep timestamp/message plain.
        return message.replace(
            f" {record.levelname} ", f" {color}{record.levelname}{_RESET} ", 1
        )


def _configure_logging() -> None:
    import os

    use_color = (
        sys.stderr.isatty()
        and os.environ.get("NO_COLOR") is None
        and os.environ.get("LINGUAE_NO_COLOR") is None
    )
    handler = logging.StreamHandler()
    handler.setFormatter(_ColorFormatter(use_color))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [handler]


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    if argv is None and len(sys.argv) == 1:
        argv = ["train"]
    args = _build_parser().parse_args(argv)
    command = args.command or "train"
    try:
        if command == "train":
            _run_train(args)
        elif command == "convert":
            from .convert import convert_artifact

            convert_artifact(args.source, args.destination, args.overwrite)
            logging.getLogger(__name__).info(
                "conversion complete: %s", args.destination
            )
        elif command == "verify":
            from . import verify as verify_module

            directory = verify_module.resolve(args.artifact)
            verify_module.verify_artifact(directory, args.device, args.texts)
        return 0
    except Exception as error:  # noqa: BLE001 - CLI boundary
        print(f"error: {error}", file=sys.stderr)
        return 1


def _run_train(args) -> None:
    from .config import Config
    from .data import EncodedSplit
    from .dataset import clean_records, dataset_stats, split_records
    from .export import (
        ArtifactReport,
        evaluate,
        prepare_artifact_dir,
        write_artifact,
        write_label_mapping,
    )
    from .model import CharCnn
    from .plots import write_all as write_plots
    from .source import load_sources
    from .train import (
        device_label,
        predict,
        select_device,
        train,
    )
    from .vocab import Vocabulary

    config = Config.from_env()
    if args.data_dir is not None:
        config.set_sources(data_root=args.data_dir)
    artifact_dir_explicit = args.artifact_dir is not None or bool(
        __import__("os").environ.get("LINGUAE_ARTIFACT_DIR")
    )
    if args.artifact_dir is not None:
        config.artifact_dir = args.artifact_dir
    if args.plots_dir is not None:
        config.plots_dir = args.plots_dir
    if args.device is not None:
        config.device = args.device
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.max_length is not None:
        config.max_length = args.max_length
    if args.seed is not None:
        config.seed = args.seed
    if args.no_plots:
        config.plots = False
    config.validate()

    log = logging.getLogger(__name__)
    log.info("configuration:\n%s", config)

    records, invalid, validation_report = load_sources(config.sources)
    log.info("loaded %d valid rows and %d invalid rows", len(records), len(invalid))
    records = clean_records(records, config)
    stats = dataset_stats(records)
    records, split_details = split_records(records, config)

    train_records = [r for r in records if r.split == "train"]
    validation_records = [r for r in records if r.split == "validation"]
    test_records = [r for r in records if r.split == "test"]

    vocabulary = Vocabulary.from_texts(r.text for r in train_records)
    log.info(
        "vocabulary: %d ids (%d characters)",
        len(vocabulary),
        len(vocabulary) - 2,
    )

    unknown_character_rate = {
        name: vocabulary.unknown_character_rate(split)
        for name, split in (
            ("train", train_records),
            ("validation", validation_records),
            ("test", test_records),
        )
    }
    log.info("unknown character rate: %s", unknown_character_rate)

    labels = sorted({r.language for r in records})
    label_to_idx = {label: i for i, label in enumerate(labels)}
    write_label_mapping(config.processed_dir, labels)

    train_data = EncodedSplit.from_records(
        train_records, vocabulary, label_to_idx, config.max_length
    )
    validation_data = EncodedSplit.from_records(
        validation_records, vocabulary, label_to_idx, config.max_length
    )
    test_data = EncodedSplit.from_records(
        test_records, vocabulary, label_to_idx, config.max_length
    )
    for name, split in (
        ("train", train_data),
        ("validation", validation_data),
        ("test", test_data),
    ):
        truncated = sum(
            1 for length in split.char_lengths if length > config.max_length
        )
        if truncated:
            log.info(
                "%s split: %d sequences exceed max length %d; they are truncated",
                name,
                truncated,
                config.max_length,
            )

    model_config = {
        "vocab_size": len(vocabulary),
        "num_classes": len(labels),
        "embedding_dim": config.embedding_dim,
        "num_filters": config.num_filters,
        "kernel_sizes": config.kernel_sizes,
        "dropout": config.dropout,
        "length_embedding": config.length_embedding,
        "length_embedding_dim": 8,
        "mean_pooling": config.mean_pooling,
    }

    device = select_device(config.device)
    label = device_label(device)
    log.info("device: %s", label)
    import torch

    torch.manual_seed(config.seed)
    model = CharCnn(
        vocab_size=model_config["vocab_size"],
        num_classes=model_config["num_classes"],
        embedding_dim=model_config["embedding_dim"],
        num_filters=model_config["num_filters"],
        kernel_sizes=model_config["kernel_sizes"],
        dropout=model_config["dropout"],
        length_embedding=model_config["length_embedding"],
        length_embedding_dim=model_config["length_embedding_dim"],
        mean_pooling=model_config["mean_pooling"],
    ).to(device)

    # Default: a fresh timestamped directory under models/ so runs never
    # overwrite each other or any pre-existing files.
    if not artifact_dir_explicit:
        from datetime import datetime

        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        config.artifact_dir = config.artifact_dir / f"linguae-{stamp}"
    artifact_dir = prepare_artifact_dir(config)
    checkpoint = artifact_dir / "checkpoint.safetensors"
    train_result = train(model, train_data, validation_data, config, checkpoint)

    predictions = predict(model, test_data, config.batch_size)
    evaluation = evaluate(test_records, records, predictions, labels)
    if evaluation.leakage.leaked() > 0:
        raise RuntimeError(
            f"text leakage detected between splits: {evaluation.leakage}"
        )
    if evaluation.leakage.evaluation_languages_missing_from_train > 0:
        raise RuntimeError("some evaluation languages never appear in training")
    if evaluation.leakage.suspiciously_high_accuracy:
        log.warning(
            "near-perfect accuracy is unusual; check for duplicated documents or label leakage"
        )

    report = ArtifactReport(
        config=config,
        model_config=model_config,
        model=model,
        vocabulary=vocabulary,
        labels=labels,
        records=records,
        validation_report=validation_report,
        dataset_stats=stats,
        split_details=split_details,
        history=train_result.history,
        train_result=train_result,
        evaluation=evaluation,
        device=label,
        unknown_character_rate=unknown_character_rate,
    )

    write_plots(
        config,
        records,
        train_result.history,
        evaluation,
        train_result.best_epoch,
        labels,
    )
    write_artifact(report)
    _verify_export(model, model_config, device, test_records, vocabulary, config)

    checkpoint.unlink(missing_ok=True)
    log.info(
        "training complete: best epoch %d, test accuracy %.4f, artifact %s",
        train_result.best_epoch,
        evaluation.metrics.accuracy,
        artifact_dir,
    )


def _verify_export(
    model, model_config, device, test_records, vocabulary, config
) -> None:
    from safetensors.torch import load_file

    from .model import CharCnn
    from .train import predict_probabilities

    path = config.artifact_dir / "model.safetensors"
    reloaded = CharCnn(
        vocab_size=model_config["vocab_size"],
        num_classes=model_config["num_classes"],
        embedding_dim=model_config["embedding_dim"],
        num_filters=model_config["num_filters"],
        kernel_sizes=model_config["kernel_sizes"],
        dropout=model_config["dropout"],
        length_embedding=model_config["length_embedding"],
        length_embedding_dim=model_config["length_embedding_dim"],
        mean_pooling=model_config["mean_pooling"],
    ).to(device)
    reloaded.load_state_dict(load_file(str(path)), strict=True)

    texts = [r.text for r in test_records[:3]]
    texts.append("Bonjour tout le monde")
    texts.append("The quick brown fox jumps over the lazy dog.")
    sequences = [vocabulary.encode(text, config.max_length) for text in texts]

    reference = predict_probabilities(model, sequences, config.batch_size)
    reloaded_probabilities = predict_probabilities(
        reloaded, sequences, config.batch_size
    )

    maximum_difference = 0.0
    for left, right in zip(reference, reloaded_probabilities):
        for l, r in zip(left, right):
            maximum_difference = max(maximum_difference, abs(l - r))
        left_index = _argmax(left)
        right_index = _argmax(right)
        if left_index != right_index:
            raise RuntimeError("artifact predictions differ from the trained model")
    if maximum_difference > 1e-5:
        raise RuntimeError(f"artifact probabilities differ by {maximum_difference:.2e}")
    logging.getLogger(__name__).info(
        "verification: %d fixed strings, max probability difference %.2e",
        len(texts),
        maximum_difference,
    )


def _argmax(values: list[float]) -> int:
    best = 0
    for index, value in enumerate(values):
        if (value, index) > (values[best], best):
            best = index
    return best


if __name__ == "__main__":
    sys.exit(main())
