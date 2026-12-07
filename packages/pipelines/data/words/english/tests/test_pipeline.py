"""Contract tests for the words pipeline helpers.

Filenames contain hyphens, so modules load via importlib — importing is
side-effect free (network/file work happens inside main()/fetch_*).
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


docs = load_module("pipeline_02_docslite", "02-docslite.py")


def test_cache_path_is_deterministic_and_unique():
    a = docs.cache_path("hello")
    b = docs.cache_path("hello")
    c = docs.cache_path("world")
    assert a == b
    assert a != c
    assert a.suffix == ".json"


def test_word_to_doc_sets_id_and_preserves_payload():
    payload = {"word": "hello", "results": [{"definition": "a greeting"}]}
    doc = docs.word_to_doc("hello", payload)
    assert doc["_id"] == "hello"
    assert doc["word"] == "hello"
    assert doc["results"] == payload["results"]


def test_word_to_doc_fills_missing_word_field():
    doc = docs.word_to_doc("hi", {"results": []})
    assert doc["_id"] == "hi"
    assert doc["word"] == "hi"


def test_build_db_writes_docslite_format(tmp_path, monkeypatch):
    # Skip the binary compact step — this test covers the JSON payload shape.
    monkeypatch.setattr(docs, "finalize_db", lambda p: None)
    db = tmp_path / "test.docslite"
    n = docs.build_db({"a": {"word": "a"}, "b": None, "c": {"word": "c"}}, db)
    assert n == 2
    data = json.loads(db.read_text())
    assert list(data) == ["words"]
    assert [d["_id"] for d in data["words"]] == ["a", "c"]
