"""Structure-preserving chunker for Machine_Learning_Essentials.pdf (design doc §5.6).

Unit-first, size-second chunking rules:
- Tables: one atomic chunk per table (caption + Markdown + row sentences).
- Figures: one atomic chunk per figure (caption + verified description).
- Formulas: one atomic chunk per formula (formula + variables + worked context).
- Worked examples: one atomic chunk per worked example (never split).
- Chapter summaries & exercises: kept intact within their section when <= ~400 words.
- Prose & definitions: merged sequentially within the same section up to
  ``MAX_PROSE_WORDS`` (~280 words ≈ ~350 tokens) with 1-paragraph overlap
  (up to ``OVERLAP_WORDS`` ~45 words). Never crosses a section heading.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
TEXT_PATH = ROOT_DIR / "data" / "extracted_text.json"
TABLES_PATH = ROOT_DIR / "data" / "extracted_tables.json"
FIGURES_PATH = ROOT_DIR / "data" / "figure_descriptions.json"
FORMULAS_PATH = ROOT_DIR / "data" / "extracted_formulas.json"
CHUNKS_PATH = ROOT_DIR / "data" / "chunks.jsonl"

MAX_PROSE_WORDS = 280
OVERLAP_WORDS = 45


def _word_count(text: str) -> int:
    return len(text.split())


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _make_embed_text(section: str, label: str, content: str) -> str:
    prefix_parts = [p for p in (section, label) if p]
    prefix = " | ".join(prefix_parts)
    return f"{prefix}\n{content}".strip() if prefix else content.strip()


def build_chunks(
    text_path: Path = TEXT_PATH,
    tables_path: Path = TABLES_PATH,
    figures_path: Path = FIGURES_PATH,
    formulas_path: Path = FORMULAS_PATH,
    output_path: Path = CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """Build structure-preserving chunks and write ``data/chunks.jsonl``."""
    text_blocks = json.loads(text_path.read_text(encoding="utf-8"))
    tables = json.loads(tables_path.read_text(encoding="utf-8"))
    figures = json.loads(figures_path.read_text(encoding="utf-8"))
    formulas = json.loads(formulas_path.read_text(encoding="utf-8"))

    chunks: list[dict[str, Any]] = []

    # 1. Tables (atomic)
    for tbl in tables:
        row_block = "\n".join(tbl["row_sentences"])
        body = f"{tbl['caption']}\n\n{tbl['markdown']}\n\nRow summary:\n{row_block}"
        chunks.append(
            {
                "id": tbl["id"],
                "type": "table",
                "label": tbl["label"],
                "section": tbl["section"],
                "page": int(tbl["page"]),
                "text": body,
                "embed_text": _make_embed_text(tbl["section"], tbl["label"], body),
            }
        )

    # 2. Figures (atomic)
    for fig in figures:
        body = f"{fig['caption']}\n\n{fig['description']}"
        chunks.append(
            {
                "id": fig["id"],
                "type": "figure",
                "label": fig["label"],
                "section": fig["section"],
                "page": int(fig["page"]),
                "text": body,
                "embed_text": _make_embed_text(fig["section"], fig["label"], body),
            }
        )

    # 3. Formulas (atomic)
    for form in formulas:
        chunks.append(
            {
                "id": form["id"],
                "type": "formula",
                "label": form["label"],
                "section": form["section"],
                "page": int(form["page"]),
                "text": form["text"],
                "embed_text": _make_embed_text(form["section"], form["label"], form["text"]),
            }
        )

    # 4. Worked examples (atomic) and section-scoped prose/definition/summary/exercise chunks
    # Group text blocks by section in document order
    prose_buffer: list[dict[str, Any]] = []
    prose_counter = 0

    def flush_prose() -> None:
        nonlocal prose_buffer, prose_counter
        if not prose_buffer:
            return
        prose_counter += 1
        sec = prose_buffer[0]["section"]
        page = int(prose_buffer[0]["page"])
        combined = "\n\n".join(b["text"] for b in prose_buffer)
        chunks.append(
            {
                "id": f"txt_{prose_counter:03d}_{_slug(sec)[:28]}",
                "type": "text",
                "label": "",
                "section": sec,
                "page": page,
                "text": combined,
                "embed_text": _make_embed_text(sec, "", combined),
            }
        )
        prose_buffer = []

    for idx, blk in enumerate(text_blocks):
        kind = blk["kind"]
        sec = blk["section"]

        if kind == "worked_example":
            flush_prose()
            chunks.append(
                {
                    "id": f"ex_{blk['page']:02d}_{_slug(blk['label'])[:32]}",
                    "type": "text",
                    "label": blk["label"],
                    "section": sec,
                    "page": int(blk["page"]),
                    "text": blk["text"],
                    "embed_text": _make_embed_text(sec, blk["label"], blk["text"]),
                }
            )
            continue

        # Merge "Chapter Summary" heading with its bullet list block right after it
        if kind == "summary":
            flush_prose()
            prose_buffer = [blk]
            continue

        # If buffer changes section or PDF page, flush without overlap so citations match exact page
        if prose_buffer and (
            prose_buffer[0]["section"] != sec or int(prose_buffer[0]["page"]) != int(blk["page"])
        ):
            flush_prose()

        # Check size budget (~350 tokens)
        candidate_words = sum(_word_count(b["text"]) for b in prose_buffer) + _word_count(blk["text"])
        if prose_buffer and candidate_words > MAX_PROSE_WORDS:
            last_blk = prose_buffer[-1]
            flush_prose()
            # Keep 1-paragraph overlap within the same section if not a summary/exercise header
            if (
                last_blk["kind"] in ("prose", "definition")
                and _word_count(last_blk["text"]) <= OVERLAP_WORDS * 2
                and _word_count(last_blk["text"]) + _word_count(blk["text"]) <= MAX_PROSE_WORDS
            ):
                prose_buffer = [last_blk, blk]
            else:
                prose_buffer = [blk]
        else:
            prose_buffer.append(blk)

    flush_prose()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return chunks


if __name__ == "__main__":
    all_chunks = build_chunks()
    counts: dict[str, int] = {}
    for ch in all_chunks:
        counts[ch["type"]] = counts.get(ch["type"], 0) + 1
    print(f"Built {len(all_chunks)} chunks -> {CHUNKS_PATH}")
    print("Counts by type:", counts)
    max_words = max(_word_count(ch["text"]) for ch in all_chunks)
    prose_max = max((_word_count(ch["text"]) for ch in all_chunks if ch["type"] == "text" and not ch["label"]), default=0)
    print(f"Max chunk words (overall): {max_words}, max prose chunk words: {prose_max}")
