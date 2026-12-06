"""Dataset cleaning, deterministic splitting and statistics.

Mirrors ``packages/pipelines/rust/written/src/dataset.rs``.
"""

import logging
import math
from collections import Counter, defaultdict

from .config import Config
from .rng import Rng
from .source import Record

log = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")


def clean_records(records: list[Record], config: Config) -> list[Record]:
    """Drop contradictory labels, exact duplicates, rare labels, oversized groups."""
    records = _drop_conflicting_texts(records)
    records = _drop_duplicate_pairs(records)
    records = _drop_rare_languages(records, config.min_examples_per_language)

    word_sources = {source.name for source in config.sources if source.role == "words"}
    sentence_indices = [
        i for i, r in enumerate(records) if r.source not in word_sources
    ]
    word_indices = [i for i, r in enumerate(records) if r.source in word_sources]

    keep = [True] * len(records)
    _apply_group_cap(
        keep,
        records,
        sentence_indices,
        config.max_rows_per_language_per_source,
        config.seed,
        "per-source cap",
    )
    _apply_group_cap(
        keep,
        records,
        word_indices,
        config.max_words_per_language,
        config.seed,
        "word cap",
    )
    if config.max_rows_per_language > 0:
        _apply_language_cap(
            keep,
            records,
            list(range(len(records))),
            config.max_rows_per_language,
            config.seed,
            "combined cap",
        )
    if config.max_rows is not None:
        _apply_global_cap(keep, list(range(len(records))), config.max_rows, config.seed)

    before = len(records)
    records = [r for r, k in zip(records, keep) if k]
    log.info("dataset: %d -> %d rows after capping", before, len(records))
    return records


def _drop_conflicting_texts(records: list[Record]) -> list[Record]:
    text_language: dict[str, str] = {}
    conflicting: set[str] = set()
    for record in records:
        existing = text_language.get(record.text)
        if existing is not None and existing != record.language:
            conflicting.add(record.text)
        elif existing is None:
            text_language[record.text] = record.language
    if not conflicting:
        return records
    before = len(records)
    kept = [r for r in records if r.text not in conflicting]
    log.warning(
        "dropped %d row(s) with contradictory labels across %d text(s)",
        before - len(kept),
        len(conflicting),
    )
    return kept


def _drop_duplicate_pairs(records: list[Record]) -> list[Record]:
    text_ids: dict[str, int] = {}
    label_ids: dict[str, int] = {}
    seen: set[tuple[int, int]] = set()
    keep = []
    for record in records:
        text_id = text_ids.setdefault(record.text, len(text_ids))
        label_id = label_ids.setdefault(record.language, len(label_ids))
        pair = (text_id, label_id)
        keep.append(pair not in seen)
        seen.add(pair)
    before = len(records)
    kept = [r for r, k in zip(records, keep) if k]
    if before != len(kept):
        log.info(
            "dropped %d exact duplicate (text, language) row(s)", before - len(kept)
        )
    return kept


def _drop_rare_languages(records: list[Record], minimum: int) -> list[Record]:
    if minimum == 0:
        return records
    counts = Counter(r.language for r in records)
    rare = {lang for lang, count in counts.items() if count < minimum}
    if not rare:
        log.info("all %d languages have at least %d examples", len(counts), minimum)
        return records
    before = len(records)
    kept = [r for r in records if r.language not in rare]
    log.info(
        "dropping %d language(s) with fewer than %d examples; %d -> %d rows",
        len(rare),
        minimum,
        before,
        len(kept),
    )
    return kept


def _apply_group_cap(
    keep: list[bool],
    records: list[Record],
    indices: list[int],
    limit: int,
    seed: int,
    label: str,
) -> None:
    if limit == 0 or not indices:
        if limit == 0:
            log.info("%s: keeping every row (limit=0)", label)
        return
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in indices:
        record = records[index]
        groups[(record.language, record.source)].append(index)
    before = len(indices)
    rng = Rng(seed)
    # Rust iterates a BTreeMap — sorted key order — so the RNG stream matches.
    for group in (groups[key] for key in sorted(groups)):
        if len(group) <= limit:
            continue
        for index in group:
            keep[index] = False
        for position in rng.choose_indices(len(group), limit):
            keep[group[position]] = True
    after = sum(keep)
    log.info("%s: %d -> %d rows (limit=%d per group)", label, before, after, limit)


def _apply_language_cap(
    keep: list[bool],
    records: list[Record],
    indices: list[int],
    limit: int,
    seed: int,
    label: str,
) -> None:
    if limit == 0:
        log.info("%s: keeping every row (limit=0)", label)
        return
    groups: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        groups[records[index].language].append(index)
    before = len(indices)
    rng = Rng(seed)
    for group in (groups[key] for key in sorted(groups)):
        if len(group) <= limit:
            continue
        for index in group:
            keep[index] = False
        for position in rng.choose_indices(len(group), limit):
            keep[group[position]] = True
    after = sum(keep)
    log.info("%s: %d -> %d rows (limit=%d per language)", label, before, after, limit)


def _apply_global_cap(
    keep: list[bool], indices: list[int], limit: int, seed: int
) -> None:
    if len(indices) <= limit:
        return
    rng = Rng(seed)
    chosen = set(rng.choose_indices(len(indices), limit))
    for position, index in enumerate(indices):
        keep[index] = position in chosen
    log.info("global cap: %d -> %d rows", len(indices), limit)


def split_records(records: list[Record], config: Config):
    """Deterministically split each language into train/validation/test."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[record.language].append(index)

    rng = Rng(config.seed)
    for language in sorted(groups):
        group = list(groups[language])
        rng.shuffle(group)
        count = len(group)
        n_val = max(1, _round_half_even(count * config.val_fraction))
        n_test = max(1, _round_half_even(count * config.test_fraction))
        if count <= n_val + n_test:
            raise ValueError(
                f"language {language!r} has only {count} unique text(s); "
                "at least 3 are needed"
            )
        n_train = count - n_val - n_test
        for position, index in enumerate(group):
            if position < n_train:
                records[index].split = "train"
            elif position < n_train + n_val:
                records[index].split = "validation"
            else:
                records[index].split = "test"

    train_languages = {r.language for r in records if r.split == "train"}
    eval_languages = {r.language for r in records if r.split != "train"}
    missing = eval_languages - train_languages
    if missing:
        raise ValueError(
            f"evaluation languages missing from training: {sorted(missing)}"
        )

    details = _split_details(records, groups)
    log.info(
        "split: train=%d validation=%d test=%d",
        details["rows_per_split"].get("train", 0),
        details["rows_per_split"].get("validation", 0),
        details["rows_per_split"].get("test", 0),
    )
    return records, details


def _split_details(records, groups) -> dict:
    details = {
        "rows_per_split": {s: 0 for s in SPLITS},
        "languages_per_split": {s: 0 for s in SPLITS},
        "rows_per_source": Counter(),
        "rows_per_source_split": {s: Counter() for s in SPLITS},
        "text_overlap": {},
        "examples_per_language_by_split": {},
    }
    per_language_split: dict[str, Counter] = {lang: Counter() for lang in groups}
    languages_per_split: dict[str, set] = {s: set() for s in SPLITS}
    texts = {s: set() for s in SPLITS}

    for record in records:
        split = record.split
        details["rows_per_split"][split] += 1
        details["rows_per_source"][record.source] += 1
        details["rows_per_source_split"][split][record.source] += 1
        languages_per_split[split].add(record.language)
        texts[split].add(record.text)
        per_language_split[record.language][split] += 1

    for split in SPLITS:
        details["languages_per_split"][split] = len(languages_per_split[split])
    for language, counts in per_language_split.items():
        details["examples_per_language_by_split"][language] = {
            s: counts.get(s, 0) for s in SPLITS
        }
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        details["text_overlap"][f"{left}|{right}"] = len(texts[left] & texts[right])
    return details


def dataset_stats(records: list[Record]) -> dict:
    label_counts = Counter(r.language for r in records)
    source_counts = Counter(r.source for r in records)
    lengths = [len(r.text) for r in records]
    lengths_by_source: dict[str, list[int]] = defaultdict(list)
    for record in records:
        lengths_by_source[record.source].append(len(record.text))

    unique_texts = len({r.text for r in records})
    return {
        "label_counts": dict(sorted(label_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "lengths": length_stats(lengths),
        "lengths_by_source": {
            source: length_stats(values)
            for source, values in sorted(lengths_by_source.items())
        },
        "duplicate_text_rows": len(records) - unique_texts,
    }


def length_stats(lengths: list[int]) -> dict:
    if not lengths:
        return {"min": 0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0, "mean": 0.0}
    values = sorted(lengths)
    return {
        "min": values[0],
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "p99": percentile(values, 0.99),
        "max": values[-1],
        "mean": sum(values) / len(values),
    }


def percentile(sorted_values: list[int], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _round_half_even(value: float) -> int:
    # Python's round() is already banker's rounding (half to even).
    return round(value)


__all__ = [
    "SPLITS",
    "clean_records",
    "dataset_stats",
    "length_stats",
    "percentile",
    "split_records",
]
