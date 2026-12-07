"""Structure-aware text and worked-example extraction for Machine_Learning_Essentials.pdf (design doc §5.2).

Uses PyMuPDF ``get_text("dict")`` to:
- Skip running headers and page numbers.
- Exclude regions already extracted as tables (via ``extracted_tables.json`` bboxes)
  and figure drawing/label areas (text inside vector plots/diagrams).
- Track chapter/section hierarchy accurately.
- Preserve boxed Worked Examples and Chapter Summaries as atomic blocks so
  downstream chunking never splits them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "data" / "Machine_Learning_Essentials.pdf"
TABLES_PATH = ROOT_DIR / "data" / "extracted_tables.json"
INVENTORY_PATH = ROOT_DIR / "data" / "inventory.json"
TEXT_OUTPUT_PATH = ROOT_DIR / "data" / "extracted_text.json"

SECTION_NUM_RE = re.compile(r"^((?:\d+\.\d+|[A-Z]\.\d+))\s+.+$")
CAPTION_START_RE = re.compile(r"^(?:Table|Figure)\s+[A-Z0-9]+\.\d+\.\d+\.")
EQUATION_NUM_RE = re.compile(r"^\(\d+\.\d+\.\d+\)$")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _bbox_overlaps(a: list[float], b: list[float], pad: float = 2.0) -> bool:
    return not (
        a[2] < b[0] - pad
        or a[0] > b[2] + pad
        or a[3] < b[1] - pad
        or a[1] > b[3] + pad
    )


def _get_boxed_regions(page: pymupdf.Page) -> list[list[float]]:
    """Find outer rectangles of Definition, Worked Example, and Chapter Summary boxes."""
    rects: list[list[float]] = []
    for d in page.get_drawings():
        r = d.get("rect")
        if not r:
            continue
        # Boxed callouts span almost full text width (~350..420pt) and height > 25pt
        if r.width > 340 and r.height > 25:
            # Exclude figure frames (which usually have fill=None and narrower width <=370 or contain plots)
            cand = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
            if not any(_bbox_overlaps(cand, existing, pad=-2.0) and abs(cand[1] - existing[1]) < 20 for existing in rects):
                rects.append(cand)
    return rects


def _get_figure_drawing_regions(page: pymupdf.Page, page_figs: list[dict[str, Any]]) -> list[list[float]]:
    """Estimate vertical regions containing figure graphics above each Figure caption."""
    if not page_figs:
        return []
    regions: list[list[float]] = []
    drawings = page.get_drawings()
    for fig in sorted(page_figs, key=lambda f: f["y0"]):
        cap_y = float(fig["y0"])
        # Look for non-callout drawings above caption (within 320pt above cap_y)
        fig_draw_ys: list[tuple[float, float]] = []
        for d in drawings:
            r = d.get("rect")
            if not r:
                continue
            if r.height < 2.0 and r.width > 300:
                continue  # skip horizontal page header rule
            if r.width > 380 and r.height > 25:
                continue  # skip full-width callout boxes
            if cap_y - 340 <= r.y0 <= cap_y + 2 and r.y1 <= cap_y + 5:
                fig_draw_ys.append((float(r.y0), float(r.y1)))
        if fig_draw_ys:
            top_y = min(y0 for y0, _ in fig_draw_ys) - 18.0
            regions.append([40.0, max(45.0, top_y), float(page.rect.width) - 40.0, cap_y + 26.0])
    return regions


def _join_block_lines(lines: list[dict[str, Any]]) -> str:
    """Join lines inside a text block cleanly, healing end-of-line hyphenation."""
    parts: list[str] = []
    for line in lines:
        txt = _clean("".join(s.get("text", "") for s in line.get("spans", [])))
        if not txt:
            continue
        if not parts:
            parts.append(txt)
        elif parts[-1].endswith("-") and not parts[-1].endswith(" -") and txt[0].islower():
            parts[-1] = parts[-1][:-1] + txt
        else:
            parts.append(txt)
    return _clean(" ".join(parts))


def extract_all_text(
    pdf_path: Path = PDF_PATH,
    tables_path: Path = TABLES_PATH,
    inventory_path: Path = INVENTORY_PATH,
    output_path: Path = TEXT_OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Extract ordered prose, definitions, worked examples, and exercises by section/page."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    tables = json.loads(tables_path.read_text(encoding="utf-8"))
    inv = json.loads(inventory_path.read_text(encoding="utf-8"))

    tables_by_page: dict[int, list[list[float]]] = {}
    for t in tables:
        tables_by_page.setdefault(t["page"], []).append(t["bbox"])

    figs_by_page: dict[int, list[dict[str, Any]]] = {}
    for f in inv["figures"]:
        figs_by_page.setdefault(f["page"], []).append(f)

    doc = pymupdf.open(pdf_path)
    blocks_out: list[dict[str, Any]] = []

    current_chapter = "Front Matter"
    current_section = "Front Matter"
    pending_chapter_num: str | None = None

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        # Skip title page (1) and TOC (3-4); keep Preface (2) and main content (5-48)
        if page_num in (1, 3, 4):
            continue

        page = doc[page_idx]
        table_boxes = tables_by_page.get(page_num, [])
        fig_boxes = _get_figure_drawing_regions(page, figs_by_page.get(page_num, []))
        page_dict = page.get_text("dict")

        # Pre-collect same-y 14.3pt lines into logical blocks where PyMuPDF splits section numbers
        raw_blocks = page_dict.get("blocks", [])
        pending_sec_prefix: tuple[float, str] | None = None

        # Group worked example boxes by y-range so multi-paragraph boxes stay atomic
        worked_example_buffer: list[str] = []
        in_worked_example = False
        worked_example_title = ""

        for block in raw_blocks:
            if "lines" not in block:
                continue
            b_lines = block["lines"]
            if not b_lines:
                continue

            bbox = [float(v) for v in block["bbox"]]
            text = _join_block_lines(b_lines)
            if not text:
                continue

            spans = [s for l in b_lines for s in l.get("spans", [])]
            dom = max(spans, key=lambda s: len(s.get("text", "").strip()))
            sz = float(dom.get("size", 10.0))
            font = str(dom.get("font", ""))
            first_font = str(b_lines[0]["spans"][0].get("font", ""))
            first_size = float(b_lines[0]["spans"][0].get("size", 10.0))

            # Skip running headers and page numbers
            if bbox[1] < 42.0 and sz < 9.5 and "Bold" not in font:
                continue

            # Skip standalone equation numbers like "(2.2.1)"
            if EQUATION_NUM_RE.match(text):
                continue

            # Skip table regions and figure graphics/captions (handled by dedicated extractors)
            if any(_bbox_overlaps(bbox, tb, pad=3.0) for tb in table_boxes):
                continue
            if CAPTION_START_RE.match(text) and "Bold" in first_font and first_size < 9.6:
                continue
            if any(_bbox_overlaps(bbox, fb, pad=0.0) for fb in fig_boxes) and sz < 9.5:
                continue

            # Handle chapter / appendix opener
            if sz > 50.0 and re.fullmatch(r"\d+|[A-Z]", text):
                pending_chapter_num = text
                continue

            if 20.0 <= sz <= 30.0 and "Bold" in font:
                if pending_chapter_num is not None:
                    prefix = "Appendix" if pending_chapter_num == "A" else "Chapter"
                    current_chapter = f"{prefix} {pending_chapter_num}: {text}"
                    current_section = current_chapter
                    pending_chapter_num = None
                else:
                    current_chapter = text
                    current_section = text
                continue

            # Handle split section numbers (e.g. "6.1" then "k-Nearest Neighbours")
            if 13.0 <= sz <= 16.5 and re.fullmatch(r"\d+\.\d+|[A-Z]\.\d+", text):
                pending_sec_prefix = (bbox[1], text)
                continue

            if 13.0 <= sz <= 16.5 and ("Bold" in font or pending_sec_prefix is not None):
                if pending_sec_prefix and abs(bbox[1] - pending_sec_prefix[0]) < 5.0:
                    text = f"{pending_sec_prefix[1]} {text}"
                pending_sec_prefix = None

                if SECTION_NUM_RE.match(text):
                    current_section = text
                elif text == "Exercises":
                    current_section = f"{current_chapter} - Exercises"
                else:
                    current_section = text
                continue

            # Detect Worked Example header/body
            if text.startswith("Worked Example:") and "Bold" in first_font:
                if in_worked_example and worked_example_buffer:
                    blocks_out.append(
                        {
                            "page": page_num,
                            "section": current_section,
                            "kind": "worked_example",
                            "label": worked_example_title,
                            "text": "\n".join(worked_example_buffer),
                        }
                    )
                    worked_example_buffer = []
                in_worked_example = True
                worked_example_title = text
                worked_example_buffer.append(text)
                continue

            if in_worked_example:
                # Worked example body typically stays inside the box; next bold lead-in ends it
                if "Bold" in first_font and not text.startswith("Worked Example:"):
                    blocks_out.append(
                        {
                            "page": page_num,
                            "section": current_section,
                            "kind": "worked_example",
                            "label": worked_example_title,
                            "text": "\n".join(worked_example_buffer),
                        }
                    )
                    worked_example_buffer = []
                    in_worked_example = False
                else:
                    worked_example_buffer.append(text)
                    blocks_out.append(
                        {
                            "page": page_num,
                            "section": current_section,
                            "kind": "worked_example",
                            "label": worked_example_title,
                            "text": "\n".join(worked_example_buffer),
                        }
                    )
                    worked_example_buffer = []
                    in_worked_example = False
                    continue

            kind = "prose"
            if text.startswith("Definition "):
                kind = "definition"
            elif text == "Chapter Summary":
                kind = "summary"
            elif current_section.endswith("Exercises"):
                kind = "exercise"

            blocks_out.append(
                {
                    "page": page_num,
                    "section": current_section,
                    "kind": kind,
                    "label": "",
                    "text": text,
                }
            )

        if in_worked_example and worked_example_buffer:
            blocks_out.append(
                {
                    "page": page_num,
                    "section": current_section,
                    "kind": "worked_example",
                    "label": worked_example_title,
                    "text": "\n".join(worked_example_buffer),
                }
            )

    output_path.write_text(json.dumps(blocks_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return blocks_out


if __name__ == "__main__":
    blocks = extract_all_text()
    print(f"Extracted {len(blocks)} text blocks -> {TEXT_OUTPUT_PATH}")
    kinds: dict[str, int] = {}
    for b in blocks:
        kinds[b["kind"]] = kinds.get(b["kind"], 0) + 1
    print("Kinds:", kinds)
    for b in blocks:
        if b["kind"] == "worked_example":
            print(f"  EX p.{b['page']:02d} ({b['section']}): {b['text'][:100]}...")
