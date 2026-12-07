"""Figure cropping and vision-description pipeline (design doc §5.4).

Renders cropped PNGs for each of the 18 figures in ``data/inventory.json`` and
can optionally call a Vision LLM (Gemini or OpenAI-compatible) to generate
descriptions, while defaulting to verifying and preserving the human-checked
``data/figure_descriptions.json`` committed in the repository.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "data" / "Machine_Learning_Essentials.pdf"
INVENTORY_PATH = ROOT_DIR / "data" / "inventory.json"
FIG_CROPS_DIR = ROOT_DIR / "data" / "page_images" / "figures"
FIG_DESC_PATH = ROOT_DIR / "data" / "figure_descriptions.json"

VISION_PROMPT = """Describe this figure from a machine learning textbook accurately.
1. State what type of figure it is (plot, flowchart, decision tree, network diagram, etc.).
2. Transcribe EVERY label, axis title, tick range, legend entry, annotated value, node, edge, threshold, and outcome.
3. For decision trees, list the exact root-to-leaf decision rules.
4. For plots, state the trends, intersections, and key values shown.
Caption: {caption}
"""


def render_figure_crops(
    pdf_path: Path = PDF_PATH,
    inventory_path: Path = INVENTORY_PATH,
    out_dir: Path = FIG_CROPS_DIR,
    dpi: int = 200,
) -> list[dict[str, Any]]:
    """Render high-DPI cropped PNGs around each figure caption."""
    inv = json.loads(inventory_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)

    crops: list[dict[str, Any]] = []
    # Group by page to bound vertical crop between previous figure caption and current caption
    by_page: dict[int, list[dict[str, Any]]] = {}
    for fig in inv["figures"]:
        by_page.setdefault(fig["page"], []).append(fig)

    for page_num, figs in by_page.items():
        page = doc[page_num - 1]
        figs_sorted = sorted(figs, key=lambda f: f["y0"])
        prev_bottom = 42.0
        for fig in figs_sorted:
            cap_y = float(fig["y0"])
            top_y = max(prev_bottom, cap_y - 310.0)
            bot_y = min(float(page.rect.height) - 25.0, cap_y + 42.0)
            clip = pymupdf.Rect(35.0, top_y, float(page.rect.width) - 35.0, bot_y)
            pix = page.get_pixmap(dpi=dpi, clip=clip)
            slug = fig["label"].lower().replace(" ", "_").replace(".", "_")
            crop_path = out_dir / f"{slug}.png"
            pix.save(str(crop_path))
            crops.append({**fig, "crop_path": str(crop_path)})
            prev_bottom = bot_y

    return crops


def describe_with_gemini(image_path: Path, caption: str, api_key: str, model: str = "gemini-2.0-flash") -> str:
    """Call Gemini vision endpoint for a single figure PNG."""
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": VISION_PROMPT.format(caption=caption)},
                    {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }
    resp = httpx.post(url, json=payload, timeout=60.0)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def validate_descriptions(
    inventory_path: Path = INVENTORY_PATH,
    descriptions_path: Path = FIG_DESC_PATH,
) -> list[dict[str, Any]]:
    """Verify all 18 figures in inventory.json have valid descriptions."""
    inv = json.loads(inventory_path.read_text(encoding="utf-8"))
    descs = json.loads(descriptions_path.read_text(encoding="utf-8"))
    expected_labels = {f["label"] for f in inv["figures"]}
    actual_labels = {d["label"] for d in descs}
    missing = expected_labels - actual_labels
    if missing:
        raise AssertionError(f"Missing figure descriptions for: {sorted(missing)}")
    for d in descs:
        if not d.get("description") or len(d["description"].strip()) < 40:
            raise AssertionError(f"Description too short for {d.get('label')}")
    return descs


def main() -> None:
    parser = argparse.ArgumentParser(description="Render figure crops and optionally call vision LLM.")
    parser.add_argument("--use-vision", action="store_true", help="Regenerate descriptions via Gemini Vision API.")
    args = parser.parse_args()

    crops = render_figure_crops()
    print(f"Rendered {len(crops)} figure crops -> {FIG_CROPS_DIR}")

    if args.use_vision:
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("LLM_API_KEY must be set when using --use-vision")
        existing = {d["label"]: d for d in json.loads(FIG_DESC_PATH.read_text(encoding="utf-8"))} if FIG_DESC_PATH.exists() else {}
        updated = []
        for crop in crops:
            desc = describe_with_gemini(Path(crop["crop_path"]), crop["caption"], api_key)
            prev = existing.get(crop["label"], {})
            entry = {
                "id": crop["label"].lower().replace(" ", "_").replace(".", "_"),
                "label": crop["label"],
                "caption": crop["caption"],
                "section": crop["section"],
                "page": crop["page"],
                "figure_type": prev.get("figure_type", "figure"),
                "description": desc,
            }
            if "structured_tree" in prev:
                entry["structured_tree"] = prev["structured_tree"]
            updated.append(entry)
        FIG_DESC_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Updated {len(updated)} figure descriptions via Gemini Vision -> {FIG_DESC_PATH}")
    else:
        descs = validate_descriptions()
        print(f"Validated {len(descs)} committed human-checked figure descriptions in {FIG_DESC_PATH}")


if __name__ == "__main__":
    main()
