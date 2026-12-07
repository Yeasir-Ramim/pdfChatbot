"""Tests for PDF inventory, table/figure completeness, and structure-preserving chunking."""

import json
from pathlib import Path

from ingest.build_index import load_chunks

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_inventory_matches_book_counts():
    inv = json.loads((ROOT_DIR / "data" / "inventory.json").read_text(encoding="utf-8"))
    assert inv["num_pages"] == 48
    assert len(inv["tables"]) == 15
    assert len(inv["figures"]) == 18
    assert len(inv["examples"]) == 10


def test_chunks_preserve_atomic_units_and_schema():
    chunks = load_chunks(ROOT_DIR / "data" / "chunks.jsonl")
    assert len(chunks) >= 120

    by_type = {"text": 0, "table": 0, "figure": 0, "formula": 0}
    for ch in chunks:
        assert set(ch.keys()) >= {"id", "type", "label", "section", "page", "text", "embed_text"}
        assert ch["type"] in by_type
        by_type[ch["type"]] += 1
        assert 1 <= int(ch["page"]) <= 48
        assert ch["text"].strip()
        assert ch["section"].strip()

    # All 15 tables and 18 figures are stored as single intact chunks
    assert by_type["table"] == 15
    assert by_type["figure"] == 18
    assert by_type["formula"] >= 6

    # Check Mr. X's critical table and figure exist with exact citations
    tbl_a11 = next(c for c in chunks if c["label"] == "Table A.1.1")
    assert tbl_a11["page"] == 47
    assert "k-nearest neighbours" in tbl_a11["text"]
    assert "Kernel SVM" in tbl_a11["text"]
    assert "| Algorithm |" in tbl_a11["text"]

    fig_711 = next(c for c in chunks if c["label"] == "Figure 7.1.1")
    assert fig_711["page"] == 33
    assert fig_711["section"] == "7.1 Decision Trees"
    assert "Debt ratio above 0.45?" in fig_711["text"]

    # Worked examples are never split across chunks
    worked = [c for c in chunks if c["type"] == "text" and c["label"].startswith("Worked Example:")]
    assert len(worked) == 10
    house_ex = next(c for c in worked if "Reading a fitted model" in c["label"])
    assert house_ex["page"] == 16
    assert "2.1" in house_ex["text"] and "−1.5" in house_ex["text"]
