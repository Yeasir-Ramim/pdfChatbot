# pdfChatbot — Grounded Q&A API for *Machine Learning Essentials*

A FastAPI RAG chatbot that answers questions strictly from `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + appendix) with exact citations (`section`, `page`, `type`, `label`), structured table parsing, visually verified figure descriptions, deterministic Python math/tree evaluation, and two-gate abstention.

---

## Quick Start (Clean Clone)

### 1. Prerequisites
- Python 3.11+ (tested on Python 3.13.1)
- An API key for **Groq** (default; confirmed active free-tier model `openai/gpt-oss-120b`), **Gemini** (`gemini-2.0-flash`), or any OpenAI-compatible endpoint (e.g. Ollama).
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
LLM_PROVIDER=groq
LLM_API_KEY=your_actual_api_key
LLM_MODEL=openai/gpt-oss-120b
```
*(Or set `LLM_PROVIDER=gemini` and `LLM_MODEL=gemini-2.0-flash`, or `LLM_BASE_URL=http://localhost:11434/v1` for local Ollama.)*

### 3. Run the API Server & Web Chat UI
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **Web Chat UI:** Open `http://127.0.0.1:8000/` in your browser for an interactive chat interface with sample prompts and citation badges.
- **API Docs (Swagger UI):** Open `http://127.0.0.1:8000/docs`.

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
- **Unit-first chunking (`ingest/chunker.py`)**: 151 chunks total (`15` tables, `18` figures, `7` formulas, `111` text/worked-example chunks). Tables, figures, formulas, and all 10 worked examples are atomic (never split). Prose blocks are merged within a single section and single PDF page up to 280 words (~350 tokens) with 1-paragraph overlap, never crossing section or page boundaries.
- **Hybrid retrieval (`app/rag/retriever.py`)**: `BAAI/bge-small-en-v1.5` (`FAISS IndexFlatIP` normalized cosine) + `BM25Okapi` fused via Reciprocal Rank Fusion (RRF), plus explicit label force-matching (`Table X.Y.Z`, `Figure X.Y.Z`) and query-type hints.
- **Two-gate abstention (`app/rag/abstain.py`)**: Gate #1 filters low-similarity off-topic queries (`SCORE_THRESHOLD=0.55`); Gate #2 instructs the LLM (`temperature=0`) to return `NOT_IN_BOOK` if context does not support an answer, returning `sources: []`.

---

## Pipeline Architecture & Evaluation Summary

### Architecture
- **Offline Ingestion (`ingest/`):** `inspect_pdf.py` (PyMuPDF layout & inventory) → `extract_tables.py` (booktabs rule clustering + 5.3.1 grid) + `extract_formulas.py` + `extract_text.py` + `describe_figures.py` → `chunker.py` (`data/chunks.jsonl`, 151 chunks) → `build_index.py` (`data/index/faiss.index` + `bm25.pkl`).
- **Online Query (`app/`):** `POST /ask` → Pydantic validation (`AskRequest`) → `router.py` (`decision_tree` / `calculation` / `lookup`) + `retriever.py` (FAISS + BM25 RRF) → `abstain.py` Gate #1 → `tree_evaluator.py` / `calculator.py` / `LLMClient` → Gate #2 → deduplicated `Source[]` (`AskResponse`).

### Verification Results
- **`python -m pytest -v`:** **12 / 12 passed** (API validation, error status codes `422`/`500`/`502`/`503`, calculator & decision tree unit tests, chunker invariants, and mocked-LLM end-to-end checks).
- **`python -m eval.run_eval --mode api --delay 1.5`** (live against Groq `openai/gpt-oss-120b` across 29 questions):
  - **27 / 29 (93.1%)** automated keyword + source match
  - **29 / 29 (100.0%)** exact PDF page & label citations
  - **0 / 3** out-of-book hallucinations (`sources: []`)

---

## Known Limitations
1. **Free-tier Groq model availability & latency:** `llama-3.3-70b-versatile` returned `404 model_not_found` on the current Groq account, so the default Groq model was confirmed against `/v1/models` and set to `openai/gpt-oss-120b` (average live `/ask` latency `~8.5 s` across the 29-question benchmark due to reasoning tokens + rate-limit spacing).
2. **Gate #1 semantic threshold vs. CS/ML-adjacent out-of-book queries:** Queries using ML/CS terminology not covered in the book (e.g. Transformers or Dijkstra's algorithm) score `0.64–0.69` in `bge-small-en-v1.5` and pass Gate #1, relying on Gate #2 (the LLM context gate) to abstain (`3/3` out-of-book abstained end-to-end).
3. **Literal negative phrasing:** On `Does ridge regression set weights to exactly zero?`, `openai/gpt-oss-120b` answered `"No; according to Table 3.5.1, ridge regression does not set weights exactly to zero..."` accurately with the exact citation (`Table 3.5.1`, p. 18), but did not proactively volunteer `"only lasso does"`.
4. **Calculation parameter extraction requires an LLM key:** Deterministic loan-tree evaluation (`Figure 7.1.1`) and retrieval Gate #1 work without an API key, whereas standard grounded QA and calculation parameter extraction require `LLM_API_KEY`.
