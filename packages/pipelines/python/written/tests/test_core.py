"""Unit tests ported from the Rust crate's #[cfg(test)] modules."""

import itertools
import math

import pytest

from linguae_train.config import Config
from linguae_train.dataset import _round_half_even, length_stats, percentile
from linguae_train.metrics import (
    classification_metrics,
    confusion_matrix,
    length_bucket,
)
from linguae_train.rng import Rng
from linguae_train.source import alias_label
from linguae_train.text import encode_text, normalize_text
from linguae_train.vocab import PAD_ID, UNK_ID, Vocabulary


def test_shuffle_is_deterministic():
    left = [0, 1, 2, 3, 4, 5]
    right = list(left)
    Rng(42).shuffle(left)
    Rng(42).shuffle(right)
    assert left == right
    assert left != [0, 1, 2, 3, 4, 5]


def test_choose_indices_returns_sorted_unique_values():
    rng = Rng(7)
    chosen = rng.choose_indices(10, 4)
    assert len(chosen) == 4
    assert all(a < b for a, b in itertools.pairwise(chosen))
    assert all(index < 10 for index in chosen)


def test_aliases_known_tatoeba_codes():
    assert alias_label("cmn") == "zho"
    assert alias_label("swh") == "swa"
    assert alias_label("eng") == "eng"


def test_normalizes_nfc_and_collapses_whitespace():
    assert normalize_text("  a\t\tb\n e\u0301  ") == "a b é"


def test_treats_python_control_whitespace_as_whitespace():
    assert normalize_text("a\x1c\x1db") == "a b"


def test_keeps_internal_punctuation_and_case():
    assert normalize_text("Hello,  World!") == "Hello, World!"


def test_encodes_unknown_characters_as_unk():
    vocabulary = {"a": 2, "b": 3, "é": 4}
    assert encode_text("abz", vocabulary, 256) == [2, 3, UNK_ID]


def test_encodes_empty_text_as_a_single_unk():
    assert encode_text("   ", {"a": 2}, 256) == [UNK_ID]


def test_truncates_by_unicode_code_point():
    assert encode_text("aéé", {"a": 2, "é": 4}, 2) == [2, 4]


def test_vocabulary_reserves_special_ids_and_sorts_characters():
    vocab = Vocabulary.from_texts(["cab", "ba"])
    assert vocab.token_to_id["<pad>"] == PAD_ID
    assert vocab.token_to_id["<unk>"] == UNK_ID
    assert vocab.char_to_id["a"] == 2
    assert vocab.char_to_id["b"] == 3
    assert vocab.char_to_id["c"] == 4
    assert len(vocab) == 5


def test_computes_perfect_metrics():
    matrix = confusion_matrix([0, 1, 1], [0, 1, 1], 2)
    metrics, per_language = classification_metrics(matrix, ["a", "b"])
    assert math.isclose(metrics.accuracy, 1.0)
    assert math.isclose(metrics.macro_f1, 1.0)
    assert per_language[1].support == 2


def test_buckets_lengths():
    assert length_bucket(99) == "<100"
    assert length_bucket(100) == "100-199"
    assert length_bucket(1600) == ">=1600"


def test_rounds_like_python():
    assert _round_half_even(2.5) == 2
    assert _round_half_even(3.5) == 4
    assert _round_half_even(2.4) == 2
    assert _round_half_even(2.6) == 3


def test_percentile_uses_linear_interpolation():
    assert percentile([0, 10], 0.5) == 5.0
    assert percentile([0, 10, 20], 0.9) == 18.0


def test_length_stats_sorted_input():
    stats = length_stats([1, 2, 3, 4])
    assert stats["min"] == 1
    assert stats["max"] == 4
    assert stats["median"] == 2.5


def test_config_rejects_even_kernels():
    config = _minimal_config()
    config.kernel_sizes = [2, 4]
    with pytest.raises(Exception, match="kernel_sizes"):
        config.validate()


def _minimal_config() -> Config:
    """A valid Config built directly (no env/discovery)."""
    from pathlib import Path

    from linguae_train.config import SourceConfig

    return Config(
        sources=[
            SourceConfig(
                name="test",
                path=Path("data.csv"),
                text_column="text",
                label_column="language",
                format="csv",
            )
        ],
        min_examples_per_language=1,
        max_rows_per_language_per_source=0,
        max_words_per_language=0,
        max_rows_per_language=0,
        max_rows=None,
        processed_dir=Path("processed"),
        plots_dir=Path("plots"),
        artifact_dir=Path("models"),
        train_fraction=0.8,
        val_fraction=0.1,
        test_fraction=0.1,
        max_length=256,
        embedding_dim=8,
        num_filters=[4],
        kernel_sizes=[3],
        dropout=0.1,
        batch_size=8,
        length_bucketing=True,
        dynamic_padding=True,
        length_embedding=True,
        mean_pooling=True,
        length_bucket_boundaries=[16, 32, 64, 128, 256],
        epochs=1,
        learning_rate=1e-3,
        weight_decay=1e-4,
        grad_clip_norm=5.0,
        early_stopping_patience=2,
        max_misclassified_examples=100,
        model_version="test",
        seed=42,
        device="cpu",
        progress_every=10,
        plots=False,
    )
