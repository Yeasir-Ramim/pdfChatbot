"""Page-by-page PDF inspection and inventory generator (design doc §5.1).

Uses PyMuPDF font/bbox metadata to accurately skip running headers, track
chapters and sections, locate all 15 tables and 18 figures, and render
page PNGs into ``data/page_images/`` alongside ``data/inventory.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "data" / "Machine_Learning_Essentials.pdf"
PAGE_IMAGES_DIR = ROOT_DIR / "data" / "page_images"
INVENTORY_PATH = ROOT_DIR / "data" / "inventory.json"
DUMP_PATH = ROOT_DIR / "data" / "inspection_dump.txt"

TABLE_CAPTION_RE = re.compile(r"^(Table\s+([A-Z0-9]+\.\d+)\.\d+)\.\s*(.*)$")
FIGURE_CAPTION_RE = re.compile(r"^(Figure\s+([A-Z0-9]+\.\d+)\.\d+)\.\s*(.*)$")
SECTION_NUM_RE = re.compile(r"^((?:\d+\.\d+|[A-Z]\.\d+))\s+.+$")
WORKED_EXAMPLE_RE = re.compile(r"^Worked Example:\s*(.+)$")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_running_header(y0: float, font: str, size: float) -> bool:
    return y0 < 42.0 and size < 9.5 and "Bold" not in font


def _collect_page_lines(page_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect lines with font metadata, merging same-y heading fragments."""
    raw_lines: list[dict[str, Any]] = []
    for block in page_dict.get("blocks", []):
        if "lines" not in block:
            continue
        for line in block["lines"]:
            spans = line.get("spans", [])
            if not spans:
                continue
            text = _clean("".join(s.get("text", "") for s in spans))
            if not text:
                continue
            dom = max(spans, key=lambda s: len(s.get("text", "").strip()))
            raw_lines.append(
                {
                    "text": text,
                    "y0": float(line["bbox"][1]),
                    "y1": float(line["bbox"][3]),
                    "x0": float(line["bbox"][0]),
                    "size": float(dom.get("size", 10.0)),
                    "font": str(dom.get("font", "")),
                    "first_font": str(spans[0].get("font", "")),
                    "first_size": float(spans[0].get("size", 10.0)),
                }
            )

    # Merge same-baseline heading fragments (e.g., "6.1" + "k-Nearest Neighbours")
    merged: list[dict[str, Any]] = []
    for lm in raw_lines:
        if (
            merged
            and abs(lm["y0"] - merged[-1]["y0"]) < 3.0
            and 13.0 <= lm["size"] <= 16.5
            and 13.0 <= merged[-1]["size"] <= 16.5
        ):
            merged[-1]["text"] = _clean(f"{merged[-1]['text']} {lm['text']}")
            merged[-1]["y1"] = max(merged[-1]["y1"], lm["y1"])
            if "Bold" in lm["font"]:
                merged[-1]["font"] = lm["font"]
        else:
            merged.append(lm)
    return merged


def inspect_pdf(pdf_path: Path = PDF_PATH, dpi: int = 150) -> dict[str, Any]:
    """Inspect every page of the PDF, render PNGs, and build inventory."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)

    inventory: dict[str, Any] = {
        "pdf_path": str(pdf_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "num_pages": len(doc),
        "sections": [],
        "tables": [],
        "figures": [],
        "examples": [],
        "pages": [],
    }

    section_by_code: dict[str, str] = {}
    dump_lines: list[str] = []
    current_chapter = "Front Matter"
    current_section = "Front Matter"
    pending_chapter_num: str | None = None

    with pdfplumber.open(pdf_path) as plumber_doc:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            fitz_page = doc[page_idx]
            plumber_page = plumber_doc.pages[page_idx]

            pix = fitz_page.get_pixmap(dpi=dpi)
            img_path = PAGE_IMAGES_DIR / f"page_{page_num:02d}.png"
            pix.save(str(img_path))

            lines_meta = _collect_page_lines(fitz_page.get_text("dict"))
            page_tables = plumber_page.extract_tables() or []
            fitz_tables = fitz_page.find_tables()
            drawings = fitz_page.get_drawings()

            page_sections: list[str] = []
            page_table_captions: list[dict[str, Any]] = []
            page_figure_captions: list[dict[str, Any]] = []
            page_examples: list[dict[str, Any]] = []
            body_lines: list[str] = []

            i = 0
            while i < len(lines_meta):
                lm = lines_meta[i]
                text = lm["text"]
                y0 = lm["y0"]
                sz = lm["size"]
                font = lm["font"]

                if _is_running_header(y0, font, sz):
                    i += 1
                    continue

                if sz > 50.0 and re.fullmatch(r"\d+|[A-Z]", text):
                    pending_chapter_num = text
                    i += 1
                    continue

                if 20.0 <= sz <= 30.0 and "Bold" in font and pending_chapter_num is not None:
                    title_parts = [text]
                    j = i + 1
                    while (
                        j < len(lines_meta)
                        and 20.0 <= lines_meta[j]["size"] <= 30.0
                        and "Bold" in lines_meta[j]["font"]
                    ):
                        title_parts.append(lines_meta[j]["text"])
                        j += 1
                    title = " ".join(title_parts)
                    prefix = "Appendix" if pending_chapter_num == "A" else "Chapter"
                    current_chapter = f"{prefix} {pending_chapter_num}: {title}"
                    current_section = current_chapter
                    pending_chapter_num = None
                    page_sections.append(current_section)
                    inventory["sections"].append({"page": page_num, "section": current_section})
                    body_lines.append(f"## {current_section}")
                    i = j
                    continue

                if page_num <= 4 and 20.0 <= sz <= 30.0 and "Bold" in font:
                    current_chapter = text
                    current_section = text
                    page_sections.append(current_section)
                    inventory["sections"].append({"page": page_num, "section": current_section})
                    body_lines.append(f"## {current_section}")
                    i += 1
                    continue

                if 13.0 <= sz <= 16.5 and ("Bold" in font or SECTION_NUM_RE.match(text)):
                    sec_m = SECTION_NUM_RE.match(text)
                    if sec_m:
                        current_section = text
                        section_by_code[sec_m.group(1)] = current_section
                    elif text == "Exercises":
                        current_section = f"{current_chapter} - Exercises"
                    else:
                        current_section = text
                    page_sections.append(current_section)
                    inventory["sections"].append({"page": page_num, "section": current_section})
                    body_lines.append(f"### {current_section}")
                    i += 1
                    continue

                tbl_m = TABLE_CAPTION_RE.match(text)
                if tbl_m and "Bold" in lm["first_font"] and lm["first_size"] < 9.6 and page_num > 4:
                    cap_parts = [text]
                    j = i + 1
                    while (
                        j < len(lines_meta)
                        and lines_meta[j]["first_size"] < 9.5
                        and "Bold" not in lines_meta[j]["first_font"]
                        and abs(lines_meta[j]["y0"] - lines_meta[j - 1]["y1"]) < 6.0
                    ):
                        cap_parts.append(lines_meta[j]["text"])
                        j += 1
                    full_cap = " ".join(cap_parts)
                    sec_code = tbl_m.group(2)
                    entry = {
                        "label": tbl_m.group(1),
                        "caption": full_cap,
                        "page": page_num,
                        "section": section_by_code.get(sec_code, current_section),
                        "y0": round(y0, 1),
                    }
                    page_table_captions.append(entry)
                    inventory["tables"].append(entry)
                    body_lines.append(full_cap)
                    i = j
                    continue

                fig_m = FIGURE_CAPTION_RE.match(text)
                if fig_m and "Bold" in lm["first_font"] and lm["first_size"] < 9.6 and page_num > 4:
                    cap_parts = [text]
                    j = i + 1
                    while (
                        j < len(lines_meta)
                        and lines_meta[j]["first_size"] < 9.5
                        and "Bold" not in lines_meta[j]["first_font"]
                        and abs(lines_meta[j]["y0"] - lines_meta[j - 1]["y1"]) < 6.0
                    ):
                        cap_parts.append(lines_meta[j]["text"])
                        j += 1
                    full_cap = " ".join(cap_parts)
                    sec_code = fig_m.group(2)
                    entry = {
                        "label": fig_m.group(1),
                        "caption": full_cap,
                        "page": page_num,
                        "section": section_by_code.get(sec_code, current_section),
                        "y0": round(y0, 1),
                    }
                    page_figure_captions.append(entry)
                    inventory["figures"].append(entry)
                    body_lines.append(full_cap)
                    i = j
                    continue

                ex_m = WORKED_EXAMPLE_RE.match(text)
                if ex_m and "Bold" in lm["first_font"]:
                    entry = {
                        "label": text,
                        "page": page_num,
                        "section": current_section,
                        "y0": round(y0, 1),
                    }
                    page_examples.append(entry)
                    inventory["examples"].append(entry)

                body_lines.append(text)
                i += 1

            inventory["pages"].append(
                {
                    "page": page_num,
                    "section_at_end": current_section,
                    "sections_started": page_sections,
                    "plumber_table_count": len(page_tables),
                    "fitz_table_count": len(fitz_tables.tables) if fitz_tables else 0,
                    "drawing_count": len(drawings),
                    "table_captions": page_table_captions,
                    "figure_captions": page_figure_captions,
                    "examples": page_examples,
                }
            )

            dump_lines.append(f"=== PAGE {page_num} (section: {current_section}) ===")
            dump_lines.append(
                f"plumber_tables={len(page_tables)}, fitz_tables={len(fitz_tables.tables) if fitz_tables else 0}, drawings={len(drawings)}"
            )
            if page_table_captions:
                dump_lines.append(f"Table captions: {[t['caption'] for t in page_table_captions]}")
            if page_figure_captions:
                dump_lines.append(f"Figure captions: {[f['caption'] for f in page_figure_captions]}")
            dump_lines.append("--- BODY TEXT ---")
            dump_lines.extend(body_lines)
            if page_tables:
                dump_lines.append("--- PLUMBER TABLES ---")
                for tidx, tbl in enumerate(page_tables):
                    dump_lines.append(f"[Table #{tidx + 1}]")
                    for row in tbl:
                        dump_lines.append("  " + repr(row))
            dump_lines.append("")

    INVENTORY_PATH.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    DUMP_PATH.write_text("\n".join(dump_lines), encoding="utf-8")
    return inventory


if __name__ == "__main__":
    inv = inspect_pdf()
    print(f"Pages: {inv['num_pages']}")
    print(f"Sections detected: {len(inv['sections'])}")
    print(f"Tables detected: {len(inv['tables'])}")
    print(f"Figures detected: {len(inv['figures'])}")
    print(f"Worked examples detected: {len(inv['examples'])}")
    for tbl in inv["tables"]:
        print(f"  TBL p.{tbl['page']:02d}: {tbl['label']} | {tbl['section']} | {tbl['caption']}")
    for fig in inv["figures"]:
        print(f"  FIG p.{fig['page']:02d}: {fig['label']} | {fig['section']} | {fig['caption']}")
    for ex in inv["examples"]:
        print(f"  EX  p.{ex['page']:02d}: {ex['label']} | {ex['section']}")
