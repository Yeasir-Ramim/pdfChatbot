# AI Usage Disclosure

This document records honestly how AI tools were used while building `pdfChatbot`.

---

## 1. AI Tools Used & Purpose

- **Antigravity (Gemini):** Used as the coding, inspection, and verification assistant throughout the project:
  - Implementing the modular ingestion pipeline (`ingest/`), FastAPI service (`app/main.py`), hybrid retriever, router, abstention gates, and Python formula/tree evaluators.
  - Visually inspecting the 16 rendered figure-bearing page PNGs (`data/page_images/page_*.png`) to transcribe and double-check all 18 figure descriptions in `data/figure_descriptions.json`.
  - Writing the `pytest` suite (`tests/`), the 29-question evaluation benchmark (`eval/questions.json`, `eval/run_eval.py`), and project documentation (`README.md`, `ARCHITECTURE.md`, `TEST_REPORT.md`).

---

## 2. Ownership: What AI Wrote vs. What I Controlled / Changed

- **What I defined and drove:**
  - The overall system specification and design constraints in `design_doc.md` (unit-first chunking, two-gate abstention, Python-only arithmetic, committed human-checked figure descriptions, exact API schema, and strict branch-wise PR workflow).
  - Provided the source PDF (`Machine_Learning_Essentials.pdf`) and target GitHub repository workflow.
- **What AI mostly wrote:**
  - The Python source modules across `ingest/`, `app/`, `tests/`, and `eval/`, as well as the documentation drafts, reviewed iteratively against command outputs and `pytest` results.

---

## 3. One AI Idea I Rejected (and Why)

- **Rejected approach:** Using generic fixed-length character/token chunking (e.g., splitting every 500 characters) combined with default `pdfplumber.extract_tables()` and letting the LLM compute arithmetic inline during answer generation.
- **Why rejected:**
  1. Fixed-length chunking splits multi-row comparison tables (like `Table A.1.1`) and worked examples across chunk boundaries, destroying row/column alignment.
  2. Default `pdfplumber` failed completely on booktabs tables without vertical borders.
  3. Letting an LLM do arithmetic inline risks rounding or hallucination errors (the exact failure mode shown in Mr. X's house-price test).
- **What replaced it:** Unit-first structure-preserving chunking (`ingest/chunker.py`), rule-bounded booktabs extraction (`ingest/extract_tables.py`), and an eval-free Python `FORMULA_REGISTRY` (`app/rag/calculator.py`) plus deterministic decision-tree evaluator (`app/rag/tree_evaluator.py`).

---

## 4. Mistakes Caught During Development (and How Found)

1. **Regex section & caption parser bugs in `ingest/inspect_pdf.py`:**
   - *Mistake:* The first version of `inspect_pdf.py` matched running page headers (`1.4 LEARNING AND GENERALISATION`), exercise item `5.4 What AUC...` as section headings, and prose references (`Figure 3.3.1 illustrates...`) as duplicate figure captions. It also dropped `6.1` from `6.1 k-Nearest Neighbours` because italic `k` split the PyMuPDF line.
   - *How caught:* By running `inspect_pdf.py` first (before building downstream RAG components) and inspecting every detected table, figure, and section against the actual PDF pages and span font metadata.
2. **Table hyphenation & column merging in `ingest/extract_tables.py`:**
   - *Mistake:* Initial word x-tolerance (`2.0pt`) glued adjacent words together (`Costperstep`, `Batchgradientdescent`), split `Radial basis function` into an extra column, and failed to merge wrapped row labels in `Table A.1.1` (`Linear / logistic re-` + `gression`).
   - *How caught:* Printed and visually checked all 15 extracted tables cell-by-cell, then tuned `x_tolerance=1.2`, column dilation `4.8pt`, and continuation-row rules.
3. **Worked-example assertion mismatch in `tests/test_ingest_and_chunker.py`:**
   - *Mistake:* Asserted `len(worked) == 10` filtering only by `label.startswith("Worked Example:")`, which unexpectedly returned `11` because `formula_house_price_model` (`type="formula"`) also had a `Worked Example:` label.
   - *How caught:* Running `pytest -v` flagged the exact failure; narrowed the assertion to `c["type"] == "text"` so both the 10 text worked examples and the formula chunk are verified cleanly.
