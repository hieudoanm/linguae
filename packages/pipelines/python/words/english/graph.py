#!/usr/bin/env python3
"""Build a word-relationship graph for the top-1000 words (stopwords included).

Nodes: the 1000 most frequent single-token words from words.docslite
(`frequency` field, see analysis.ipynb). Edges: semantic links — a word's
`typeOf`/`usageOf` terms that are themselves in the top-1000 set, weighted by
how many entries assert the link. Same output shape as macron's 07-graph.py:

    out/graph.json       {"nodes": [{id, frequency, isolated}], "links": [{source, target, weight}]}
    out/graph.min.json   {"nodes": [[word, freq], ...], "links": [[src, dst, weight], ...]}

Run:  uv run python graph.py
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
DB = ROOT / "words.docslite"
TOP_FILE = ROOT / "out" / "top-1000.txt"
OUT_DIR = ROOT / "out"
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_top1000() -> list[str]:
    words = [w.strip() for w in TOP_FILE.read_text().splitlines() if w.strip()]
    assert len(words) == 1000, f"expected 1000 words in {TOP_FILE}, got {len(words)}"
    return words


def export_docs() -> list[dict]:
    # Snapshot-copy first: `docslite studio` may hold the file lock.
    snap = Path(tempfile.gettempdir()) / "words-graph-snapshot.docslite"
    shutil.copyfile(DB, snap)
    proc = subprocess.run(
        ["docslite", "--db", str(snap), "export", "--jsonl"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines()]


def main() -> None:
    top = set(load_top1000())
    docs = {d["word"]: d for d in export_docs()}

    links: Counter[tuple[str, str]] = Counter()
    for word in top:
        doc = docs.get(word)
        if not doc:
            continue
        targets = set()
        for r in doc.get("results") or []:
            for field in ("typeOf", "usageOf"):
                for term in r.get(field) or []:
                    for tok in TOKEN.findall(str(term).lower()):
                        if tok in top and tok != word:
                            targets.add(tok)
        for dst in targets:
            links[(word, dst)] += 1

    degree: Counter[str] = Counter()
    for src, dst in links:
        degree[src] += 1
        degree[dst] += 1

    nodes = [
        {
            "id": w,
            "frequency": docs.get(w, {}).get("frequency"),
            "isolated": degree[w] == 0,
        }
        for w in sorted(top)
    ]
    edges = [
        {"source": s, "target": d, "weight": wt}
        for (s, d), wt in sorted(links.items())
    ]
    graph = {"nodes": nodes, "links": edges}
    minified = {
        "nodes": [[n["id"], n["frequency"] or 0] for n in nodes],
        "links": [[e["source"], e["target"], e["weight"]] for e in edges],
    }

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "graph.json").write_text(json.dumps(graph, ensure_ascii=False) + "\n")
    (OUT_DIR / "graph.min.json").write_text(
        json.dumps(minified, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    isolated = sum(1 for n in nodes if n["isolated"])
    print(f"{len(nodes)} nodes ({isolated} isolated), {len(edges)} links")
    for p in (OUT_DIR / "graph.json", OUT_DIR / "graph.min.json"):
        print(f"  {p}: {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    sys.exit(main())
