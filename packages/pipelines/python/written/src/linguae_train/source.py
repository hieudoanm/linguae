"""Raw dataset loading, label aliasing and row validation.

Mirrors ``packages/pipelines/rust/written/src/source.rs``.
"""

import csv
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import SourceConfig
from .text import normalize_text

log = logging.getLogger(__name__)

# WiLI-2018 contains fields larger than the csv module's 128 KiB default;
# the Rust csv crate has no such limit.
csv.field_size_limit(sys.maxsize)

# Tatoeba ISO 639-3 codes merged into WiLI-2018 macro/legacy codes.
LABEL_ALIASES = {
    "cmn": "zho",
    "yue": "zh-yue",
    "pes": "fas",
    "lvs": "lav",
    "npi": "nep",
    "zsm": "msa",
    "zlm": "msa",
    "kmr": "kur",
    "swh": "swa",
    "swc": "swa",
    "gsw": "als",
    "bua": "bxr",
    "gom": "kok",
    "kpv": "kom",
}


def alias_label(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


@dataclass
class Record:
    text: str
    language: str
    source: str
    role: str
    split: str = "train"  # train | validation | test


@dataclass
class InvalidRecord:
    text: str
    language: str
    source: str
    reason: str


@dataclass
class ValidationReport:
    input_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    rows_by_source: dict = field(default_factory=dict)
    empty_text_rows: int = 0
    empty_label_rows: int = 0
    empty_after_normalisation_rows: int = 0
    rows_changed_by_normalisation: int = 0
    unique_languages: int = 0
    duplicate_text_rows: int = 0
    duplicate_text_label_rows: int = 0
    texts_with_conflicting_labels: int = 0
    min_examples_per_language: int = 0
    max_examples_per_language: int = 0

    def to_dict(self) -> dict:
        return {
            "input_rows": self.input_rows,
            "valid_rows": self.valid_rows,
            "invalid_rows": self.invalid_rows,
            "rows_by_source": self.rows_by_source,
            "empty_text_rows": self.empty_text_rows,
            "empty_label_rows": self.empty_label_rows,
            "empty_after_normalisation_rows": self.empty_after_normalisation_rows,
            "rows_changed_by_normalisation": self.rows_changed_by_normalisation,
            "unique_languages": self.unique_languages,
            "duplicate_text_rows": self.duplicate_text_rows,
            "duplicate_text_label_rows": self.duplicate_text_label_rows,
            "texts_with_conflicting_labels": self.texts_with_conflicting_labels,
            "min_examples_per_language": self.min_examples_per_language,
            "max_examples_per_language": self.max_examples_per_language,
        }


@dataclass
class RawRecord:
    text: str
    language: str
    source: str
    role: str


def load_sources(
    sources: list[SourceConfig],
) -> tuple[list[Record], list[InvalidRecord], ValidationReport]:
    raw: list[RawRecord] = []
    loaded = 0
    for source in sources:
        if not source.path.is_file():
            log.warning(
                "dataset source %r not found at %s; skipping it",
                source.name,
                source.path,
            )
            continue
        rows = _read_source(source)
        log.info("loaded %-10s %9d rows from %s", source.name, len(rows), source.path)
        raw.extend(rows)
        loaded += 1

    if loaded == 0:
        raise RuntimeError(
            "no dataset sources found; run linguae-data first or set LINGUAE_DATA_DIR"
        )
    return _validate_and_normalise(raw)


def _read_source(source: SourceConfig) -> list[RawRecord]:
    if source.format == "csv":
        return _read_csv(source)
    return _read_tsv(source)


def _read_csv(source: SourceConfig) -> list[RawRecord]:
    with source.path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        headers = next(reader, [])
        text_index = _column_index(headers, source.text_column, source.path)
        label_index = _column_index(headers, source.label_column, source.path)
        return [
            RawRecord(
                text=record[text_index] if text_index < len(record) else "",
                language=record[label_index] if label_index < len(record) else "",
                source=source.name,
                role=source.role,
            )
            for record in reader
        ]


def _read_tsv(source: SourceConfig) -> list[RawRecord]:
    if source.columns is None:
        raise ValueError(f"TSV source {source.name!r} needs explicit column names")
    try:
        text_index = source.columns.index(source.text_column)
        label_index = source.columns.index(source.label_column)
    except ValueError as error:
        raise ValueError(
            f"TSV source {source.name!r} is missing a required column"
        ) from error

    records = []
    with source.path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(
            handle, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"
        )
        for record in reader:
            records.append(
                RawRecord(
                    text=record[text_index] if text_index < len(record) else "",
                    language=record[label_index] if label_index < len(record) else "",
                    source=source.name,
                    role=source.role,
                )
            )
    return records


def _column_index(headers: list[str], name: str, path: Path) -> int:
    for index, header in enumerate(headers):
        if header.lstrip("\ufeff") == name:
            return index
    raise ValueError(f"missing required column {name!r} in {path}; found {headers}")


def _validate_and_normalise(
    raw: list[RawRecord],
) -> tuple[list[Record], list[InvalidRecord], ValidationReport]:
    report = ValidationReport(input_rows=len(raw))
    records: list[Record] = []
    invalid: list[InvalidRecord] = []

    for row in raw:
        raw_text = row.text
        raw_language = row.language
        language = alias_label(raw_language.strip().replace("\\N", "").strip())
        text = normalize_text(raw_text)

        if raw_text.strip() == "":
            report.empty_text_rows += 1
        if language == "":
            report.empty_label_rows += 1
        if text == "":
            report.empty_after_normalisation_rows += 1
        if text != raw_text:
            report.rows_changed_by_normalisation += 1

        reason = None
        if raw_text.strip() == "":
            reason = "empty text after strip"
        elif language == "":
            reason = "empty language label"
        elif text == "":
            reason = "empty text after normalisation"

        if reason is not None:
            report.invalid_rows += 1
            invalid.append(
                InvalidRecord(
                    text=raw_text,
                    language=raw_language,
                    source=row.source,
                    reason=reason,
                )
            )
            continue

        report.rows_by_source[row.source] = report.rows_by_source.get(row.source, 0) + 1
        records.append(
            Record(
                text=text,
                language=language,
                source=row.source,
                role=row.role,
            )
        )

    report.valid_rows = len(records)
    if not records:
        raise RuntimeError("no valid rows remain after validation; check the dataset")

    language_counts = Counter(r.language for r in records)
    text_language: dict[str, str] = {}
    conflicting: set[str] = set()
    for record in records:
        existing = text_language.get(record.text)
        if existing is not None and existing != record.language:
            conflicting.add(record.text)
        elif existing is None:
            text_language[record.text] = record.language

    seen_pairs: set[tuple[str, str]] = set()
    duplicate_text_label = 0
    for record in records:
        pair = (record.text, record.language)
        if pair in seen_pairs:
            duplicate_text_label += 1
        seen_pairs.add(pair)

    report.unique_languages = len(language_counts)
    report.min_examples_per_language = min(language_counts.values())
    report.max_examples_per_language = max(language_counts.values())
    report.texts_with_conflicting_labels = len(conflicting)
    report.duplicate_text_label_rows = duplicate_text_label
    report.duplicate_text_rows = len(records) - len(text_language)

    if report.empty_label_rows:
        log.warning(
            "%d row(s) have an empty language label and were excluded",
            report.empty_label_rows,
        )
    if report.texts_with_conflicting_labels:
        log.warning(
            "%d text(s) have contradictory labels and will be dropped",
            report.texts_with_conflicting_labels,
        )
    log.info(
        "validation: %d input rows, %d valid rows, %d invalid rows, %d languages",
        report.input_rows,
        report.valid_rows,
        report.invalid_rows,
        report.unique_languages,
    )
    return records, invalid, report


__all__ = [
    "InvalidRecord",
    "Record",
    "ValidationReport",
    "alias_label",
    "load_sources",
]
