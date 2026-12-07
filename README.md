# pdfChatbot — Grounded Q&A API for *Machine Learning Essentials*

A FastAPI RAG chatbot that answers questions strictly from `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + appendix) with exact citations (`section`, `page`, `type`, `label`), structured table parsing, visually verified figure descriptions, deterministic Python math/tree evaluation, and two-gate abstention.

---

## Quick Start (Clean Clone)

### 1. Prerequisites
- Python 3.11+ (tested on Python 3.13.1)
- An API key for **Gemini** (`gemini-2.0-flash`), **Groq** (`llama-3.3-70b-versatile`), or any OpenAI-compatible endpoint (e.g. Ollama).
  - Pre-generated `data/figure_descriptions.json`, `data/chunks.jsonl`, and `data/index/` are committed, so **no vision model or ingestion run is needed to run the server**.

### 2. Install & Configure
```bash
git clone https://github.com/Yeasir-Ramim/pdfChatbot.git
cd pdfChatbot

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set your LLM credentials:
```env
LLM_PROVIDER=gemini
LLM_API_KEY=your_actual_api_key
LLM_MODEL=gemini-2.0-flash
```
*(Or set `LLM_PROVIDER=groq` and `LLM_MODEL=llama-3.3-70b-versatile`, or `LLM_BASE_URL=http://localhost:11434/v1` for local Ollama.)*

### 3. Run the API Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Verify health:
```bash
curl http://localhost:8000/health
```

Ask a question:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

Expected response format:
```json
{
  "answer": "According to Table A.1.1, k-nearest neighbours and Kernel SVM are slow to scale to big data.",
  "sources": [
    {
      "section": "A.1 Algorithm Selection Guide",
      "page": 47,
      "type": "table",
      "label": "Table A.1.1"
    }
  ]
}
```

### 4. Run Tests & Evaluation
```bash
# Unit + API tests (mocked LLM, real FAISS+BM25 index)
python -m pytest -v

# Retrieval + Gate #1 + deterministic tree evaluation (no API key needed)
python -m eval.run_eval --mode retrieval

# Full end-to-end API evaluation (requires LLM_API_KEY in .env)
python -m eval.run_eval --mode api
```

### 5. Rebuilding Ingestion / Index (Optional)
```bash
python -m ingest.inspect_pdf
python -m ingest.extract_tables
python -m ingest.extract_formulas
python -m ingest.extract_text
python -m ingest.describe_figures   # add --use-vision to re-query Gemini Vision
python -m ingest.chunker
python -m ingest.build_index
```

---

## Main Design Choices

### 1. Tables (`ingest/extract_tables.py`)
- Default `pdfplumber.extract_tables()` failed on 6 of the 15 tables because the textbook uses **booktabs** horizontal rules without vertical grid lines, and it misclassified bordered Worked Example / Chapter Summary callouts as 1-column tables.
- Solution: locate `\toprule`, `\midrule`, `\bottomrule` coordinates below each `Table X.Y.Z.` caption, crop the exact table bbox, cluster words into columns via dilated x-intervals, and merge hyphenated/wrapped cells. `Table 5.3.1` (the 2×2 confusion matrix) is handled via its grid region.
- Each table is stored as **both intact Markdown** (for LLM reasoning over rows/columns) **and row-level `Col=Val` sentences** (for dense + BM25 retrieval).

### 2. Figures (`ingest/describe_figures.py`, `data/figure_descriptions.json`)
- All 18 figures are vector drawings rather than embedded image files.
- Each figure region was rendered at 200 DPI (`data/page_images/figures/`), visually inspected, and transcribed into `data/figure_descriptions.json` with exact axis ranges, legend values, curves, network layer counts, and decision rules.
- For **Figure 7.1.1** (loan approval decision tree), the exact tree rules are additionally stored in structured form and evaluated deterministically in `app/rag/tree_evaluator.py`, tracing the path from root to leaf (`Income above 40k? -> Debt ratio above 0.45? -> Reject`).

### 3. Maths & Calculations (`app/rag/calculator.py`)
- **The LLM never performs arithmetic** and `eval()` is never used.
- `app/rag/router.py` routes calculation questions to `FORMULA_REGISTRY` (`linear_house_price`, `house_price_residual`, `linear_model`, `least_squares_line_fig_3_2_1`, `sigmoid`, `bayes_theorem`, `gradient_descent_step`, `classification_metrics`).
- The LLM selects the registered formula and extracts numeric parameters as JSON; Python validates parameter types/ranges, computes using `Decimal`/`math`, and formats the step-by-step working.

### 4. Chunking, Hybrid Search & Abstention
- **Unit-first chunking (`ingest/chunker.py`)**: 132 chunks total (`15` tables, `18` figures, `7` formulas, `92` text/worked-example chunks). Tables, figures, formulas, and all 10 worked examples are atomic (never split). Prose blocks are merged within a section up to 280 words (~350 tokens) with 1-paragraph overlap, never crossing section boundaries.
- **Hybrid retrieval (`app/rag/retriever.py`)**: `BAAI/bge-small-en-v1.5` (`FAISS IndexFlatIP` normalized cosine) + `BM25Okapi` fused via Reciprocal Rank Fusion (RRF), plus explicit label force-matching (`Table X.Y.Z`, `Figure X.Y.Z`) and query-type hints.
- **Two-gate abstention (`app/rag/abstain.py`)**: Gate #1 filters low-similarity off-topic queries (`SCORE_THRESHOLD=0.55`); Gate #2 instructs the LLM (`temperature=0`) to return `NOT_IN_BOOK` if context does not support an answer, returning `sources: []`.

---

## Known Limitations
1. **Cross-page prose chunk citations**: When a section's prose chunk begins near the bottom of one PDF page and continues onto the next (e.g., Section `1.5` starting on p. 7 and continuing to `Data drift.` on p. 8), the chunk stores its starting page (`7`) rather than a page list (`[7, 8]`).
2. **Gate #1 semantic threshold vs. CS/ML-adjacent out-of-book queries**: Queries using ML/CS terminology not covered in the book (e.g. Transformers or Dijkstra's algorithm) score `0.64–0.68` in `bge-small-en-v1.5` and pass Gate #1, relying on Gate #2 (the LLM context gate) to abstain.
3. **Calculation parameter extraction requires an LLM key**: Deterministic loan-tree evaluation (`Figure 7.1.1`) and retrieval Gate #1 work without an API key, whereas standard grounded QA and calculation parameter extraction require `LLM_API_KEY`.
4. **Live LLM eval not yet executed locally**: No `LLM_API_KEY` was present in the build environment, so end-to-end tests used a scripted mock LLM; `eval/run_eval.py --mode api` is ready to run as soon as `.env` is populated.
