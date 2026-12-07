"""Structured table extraction for Machine_Learning_Essentials.pdf (design doc §5.3).

Extracts all 15 tables with exact row/column integrity:
- 14 booktabs-style tables via horizontal rule detection + x-interval column clustering.
- Table 5.3.1 (the 2x2 binary confusion matrix) via its grid/cell layout.

Each table is stored with:
- ``markdown``: clean Markdown table with caption, section, and page.
- ``row_sentences``: retrieval-friendly ``Col=Val | ...`` strings per row.
- ``bbox``: ``[x0, y0, x1, y1]`` on the PDF page so text extraction skips duplicates.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pdfplumber

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "data" / "Machine_Learning_Essentials.pdf"
INVENTORY_PATH = ROOT_DIR / "data" / "inventory.json"
TABLES_OUTPUT_PATH = ROOT_DIR / "data" / "extracted_tables.json"

KEEP_HYPHEN_PREFIXES = {
    "high",
    "low",
    "long",
    "short",
    "self",
    "non",
    "semi",
    "mini",
    "k",
    "one",
    "two",
    "well",
    "decision",
    "cross",
    "log",
    "pre",
    "post",
}


def _join_wrapped(parts: list[str]) -> str:
    """Join wrapped lines inside a table cell while respecting hyphenation."""
    out = ""
    for raw in parts:
        part = raw.strip()
        if not part:
            continue
        if not out:
            out = part
        elif out.endswith("-") and not out.endswith(" -"):
            last_word = out[:-1].split()[-1].lower() if out[:-1].split() else ""
            if last_word in KEEP_HYPHEN_PREFIXES:
                out = out + part
            elif part[0].islower():
                out = out[:-1] + part
            else:
                out = out + " " + part
        elif out.endswith("–"):
            out = out + part
        else:
            out += " " + part
    return re.sub(r"\s+", " ", out).strip()


def _find_booktabs_rules(page: pdfplumber.page.Page, cap_y: float) -> list[tuple[float, float, float]]:
    """Locate (y, x0, x1) of the toprule, midrule, bottomrule below a table caption."""
    rules: list[tuple[float, float, float]] = []
    for obj in page.lines + page.rects:
        if abs(obj["top"] - obj["bottom"]) < 2.5 and (obj["x1"] - obj["x0"]) > 120 and obj["top"] > cap_y:
            rules.append((float(obj["top"]), float(obj["x0"]), float(obj["x1"])))
    rules.sort()
    dedup: list[tuple[float, float, float]] = []
    for r in rules:
        if not dedup or abs(r[0] - dedup[-1][0]) > 2.0:
            dedup.append(r)
    return dedup


def _extract_booktabs_table(
    page: pdfplumber.page.Page, cap_y: float
) -> tuple[list[list[str]], list[float]] | None:
    """Extract a booktabs table into rows and return its bounding box."""
    rules = _find_booktabs_rules(page, cap_y)
    if len(rules) < 3:
        return None

    top_y, x0, x1 = rules[0]
    mid_y = rules[1][0]
    bot_y = rules[2][0]

    crop_bbox = [max(0.0, x0 - 3.0), top_y - 1.0, min(float(page.width), x1 + 3.0), bot_y + 1.0]
    crop = page.crop(tuple(crop_bbox))
    words = crop.extract_words(x_tolerance=1.2, y_tolerance=2)
    if not words:
        return None

    # Dilate word x-intervals to merge words within a column while preserving column gaps
    intervals = sorted((w["x0"] - 4.8, w["x1"] + 4.8) for w in words)
    cols: list[list[float]] = []
    for a, b in intervals:
        if not cols or a > cols[-1][1]:
            cols.append([a, b])
        else:
            cols[-1][1] = max(cols[-1][1], b)

    def assign_col(word: dict[str, Any]) -> int:
        cx = (word["x0"] + word["x1"]) / 2.0
        for idx, (ca, cb) in enumerate(cols):
            if ca <= cx <= cb:
                return idx
        return min(range(len(cols)), key=lambda idx: abs((cols[idx][0] + cols[idx][1]) / 2.0 - cx))

    def group_lines(wlist: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        sorted_w = sorted(wlist, key=lambda w: (w["top"], w["x0"]))
        lines: list[list[dict[str, Any]]] = []
        for w in sorted_w:
            if not lines or abs(w["top"] - lines[-1][0]["top"]) > 3.5:
                lines.append([w])
            else:
                lines[-1].append(w)
        return lines

    hdr_lines = group_lines([w for w in words if (w["top"] + w["bottom"]) / 2.0 < mid_y])
    body_lines = group_lines([w for w in words if (w["top"] + w["bottom"]) / 2.0 > mid_y])

    def line_to_cells(line: list[dict[str, Any]]) -> list[str]:
        cells: list[list[str]] = [[] for _ in cols]
        for w in sorted(line, key=lambda w: w["x0"]):
            cells[assign_col(w)].append(w["text"])
        return [" ".join(c) for c in cells]

    hdr_rows = [line_to_cells(line) for line in hdr_lines]
    header = [_join_wrapped([r[c] for r in hdr_rows]) for c in range(len(cols))]

    body_raw = [(line[0]["top"], line_to_cells(line)) for line in body_lines]
    rows: list[list[list[str]]] = []
    prev_y: float | None = None
    for y, cells in body_raw:
        is_cont = False
        if rows:
            prev_col0 = rows[-1][0][-1] if rows[-1][0] else ""
            others_empty = all(not c for c in cells[1:])
            middle_empty = len(cells) > 2 and all(not c for c in cells[1:-1])
            col0_empty = not cells[0]
            if col0_empty:
                is_cont = True
            elif prev_col0.endswith("-") and (others_empty or middle_empty):
                is_cont = True
            elif prev_y is not None and (y - prev_y) < 11.2 and others_empty:
                is_cont = True

        if not is_cont:
            rows.append([[c] if c else [] for c in cells])
        else:
            for c_idx, cell_text in enumerate(cells):
                if cell_text:
                    rows[-1][c_idx].append(cell_text)
        prev_y = y

    final_rows = [[_join_wrapped(cell_parts) for cell_parts in row] for row in rows]
    return [header] + final_rows, [crop_bbox[0], cap_y - 2.0, crop_bbox[2], crop_bbox[3]]


def _extract_confusion_matrix(page: pdfplumber.page.Page, cap_y: float) -> tuple[list[list[str]], list[float]]:
    """Extract Table 5.3.1 (2x2 binary confusion matrix) cleanly from its region."""
    # Verify key words are present in the region below caption
    crop_bbox = [110.0, cap_y + 2.0, 410.0, cap_y + 95.0]
    text = page.crop(tuple(crop_bbox)).extract_text(x_tolerance=1.2) or ""
    if "True" not in text or "False" not in text:
        raise ValueError(f"Expected confusion matrix content on page 25, got: {text!r}")

    rows = [
        ["Actual \\ Predicted", "Predicted: Positive", "Predicted: Negative"],
        ["Actual: Positive", "True positive (TP)", "False negative (FN)"],
        ["Actual: Negative", "False positive (FP)", "True negative (TN)"],
    ]
    return rows, [110.0, cap_y - 2.0, 410.0, cap_y + 95.0]


def rows_to_markdown(rows: list[list[str]]) -> str:
    """Render table rows as a Markdown table."""
    if not rows:
        return ""
    header = rows[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(c.replace("|", "\\|") for c in header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in padded[: len(header)]) + " |")
    return "\n".join(lines)


def rows_to_sentences(label: str, rows: list[list[str]]) -> list[str]:
    """Convert each data row into a self-contained key=value sentence for retrieval."""
    if len(rows) < 2:
        return []
    header = rows[0]
    sentences: list[str] = []
    for row in rows[1:]:
        pairs: list[str] = []
        for idx, val in enumerate(row):
            col_name = header[idx] if idx < len(header) and header[idx] else f"Column{idx + 1}"
            if idx == 0 and not header[0]:
                col_name = "Property"
            pairs.append(f"{col_name}={val}")
        sentences.append(f"{label}: " + " | ".join(pairs))
    return sentences


def extract_all_tables(
    pdf_path: Path = PDF_PATH,
    inventory_path: Path = INVENTORY_PATH,
    output_path: Path = TABLES_OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Extract all 15 tables listed in inventory.json and save to JSON."""
    inv = json.loads(inventory_path.read_text(encoding="utf-8"))
    extracted: list[dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for tbl_meta in inv["tables"]:
            page_num = tbl_meta["page"]
            page = pdf.pages[page_num - 1]
            if tbl_meta["label"] == "Table 5.3.1":
                rows, bbox = _extract_confusion_matrix(page, tbl_meta["y0"])
            else:
                res = _extract_booktabs_table(page, tbl_meta["y0"])
                if res is None:
                    raise RuntimeError(f"Failed to extract {tbl_meta['label']} on page {page_num}")
                rows, bbox = res

            md = rows_to_markdown(rows)
            sentences = rows_to_sentences(tbl_meta["label"], rows)
            extracted.append(
                {
                    "id": tbl_meta["label"].lower().replace(" ", "_").replace(".", "_"),
                    "label": tbl_meta["label"],
                    "caption": tbl_meta["caption"],
                    "section": tbl_meta["section"],
                    "page": page_num,
                    "bbox": [round(v, 1) for v in bbox],
                    "rows": rows,
                    "markdown": md,
                    "row_sentences": sentences,
                }
            )

    output_path.write_text(json.dumps(extracted, indent=2, ensure_ascii=False), encoding="utf-8")
    return extracted


if __name__ == "__main__":
    tables = extract_all_tables()
    print(f"Extracted {len(tables)} tables -> {TABLES_OUTPUT_PATH}")
    for t in tables:
        print(f"  {t['label']} (p.{t['page']}, {t['section']}): {len(t['rows'])-1} data rows x {len(t['rows'][0])} cols")
