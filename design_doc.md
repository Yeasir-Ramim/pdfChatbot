# Design Doc: NidusLab PDF Chatbot (*Machine Learning Essentials*)

**Author:** (your name) **Deadline:** 11 Dec 2026 **Status:** Draft v1

---

## 1. Goal

Build a FastAPI chatbot that answers questions **only** from `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + appendix). It must correctly handle:

| Content type | What the hiring team tests | Mr. X's failure to avoid |
|---|---|---|
| Tables (15) | "Which algorithms are slow to scale?" | Table flattened, answer lost |
| Figures (18) | "Loan tree: income > 40k, debt ratio 0.5. Approve?" | Figure never read |
| Maths | "70 m², 5 years old. Price?" | LLM guessed instead of computing |
| Out-of-book / false premise | "Does ridge set weights to exactly zero?" | LLM answered from general knowledge |

### Non-goals
Multi-document support, auth, fine-tuning, a polished UI. Bonus items are only attempted after the core passes my test set.

### Success criteria
- ≥ 85% on my 25+ question test set, with 100% on the 4 "Mr. X" questions.
- 0 hallucinated answers on the "not in book" set (must return empty `sources`).
- Every answer cites correct `section`, `page`, `type`, `label`.
- Runs from a clean clone with `README` steps only.

---

## 2. Key Design Principles

1. **Extraction quality is the ceiling.** I inspect extracted output for every page before building anything else.
2. **Structure-preserving chunks.** A table, formula, or worked example is never split.
3. **LLM explains; Python calculates.** The LLM picks the formula and parameters, Python does the arithmetic.
4. **Abstain by default.** Two independent gates (retrieval score + LLM judgement) must pass before an answer is returned.
5. **Offline-reproducible.** Figure descriptions are generated once and committed, so graders need no vision model.

---

## 3. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language / API | Python 3.11, FastAPI, Pydantic v2, Uvicorn | Required; Pydantic gives input validation for free |
| PDF text & layout | **PyMuPDF (fitz)** | Fast; gives text blocks with bbox, fonts, and page rendering |
| Table extraction | **pdfplumber** (fallback: PyMuPDF `find_tables()`) | Keeps rows/columns; I can verify against the rendered page |
| Figure reading | Vision LLM (Gemini 2.0 Flash free tier, or Groq vision) on page-crop PNGs | Figures are drawn into the page, so they must be rendered then described |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (local) | Free, no API limit, good quality for ~150 chunks |
| Vector store | **FAISS** (`IndexFlatIP`, normalised vectors) | Tiny corpus, exact search, zero infrastructure |
| Keyword search | `rank_bm25` | Catches exact terms like "lasso", "Table 3.5.1" |
| Answer LLM | Gemini Flash or Groq Llama 3.3 70B (key in env var) | Free tiers allowed |
| Tests | pytest + a JSON eval set + eval script | Honest accuracy numbers |

> Final model names are confirmed at build time and recorded in README.

---

## 4. Repository Layout

```
.
├── app/
│   ├── main.py              # FastAPI app, /ask, /health
│   ├── schemas.py           # AskRequest, AskResponse, Source
│   ├── config.py            # env vars, thresholds
│   ├── rag/
│   │   ├── retriever.py     # hybrid search (FAISS + BM25) + rerank
│   │   ├── router.py        # question classification (calc / lookup / ...)
│   │   ├── generator.py     # grounded prompt + LLM call + response parsing
│   │   ├── calculator.py    # formula registry + safe execution
│   │   └── abstain.py       # score gate, false-premise handling
│   └── llm/client.py        # provider wrapper, retries, timeouts
├── ingest/
│   ├── extract_text.py
│   ├── extract_tables.py
│   ├── describe_figures.py  # vision LLM -> data/figure_descriptions.json
│   ├── extract_formulas.py
│   ├── chunker.py
│   └── build_index.py       # chunks -> embeddings -> FAISS + BM25
├── data/
│   ├── Machine_Learning_Essentials.pdf
│   ├── page_images/         # rendered PNGs (gitignored if large)
│   ├── figure_descriptions.json   # COMMITTED
│   ├── chunks.jsonl               # COMMITTED
│   └── index/               # faiss.index, bm25.pkl (rebuildable)
├── eval/
│   ├── questions.json       # 25+ Q&A with gold answers + gold sources
│   └── run_eval.py
├── tests/                   # unit + API tests
├── .env.example
├── README.md  ARCHITECTURE.md  TEST_REPORT.md  AI_USAGE.md
└── requirements.txt
```

---

## 5. Ingestion Pipeline (offline, run once)

### 5.1 Page inspection (Day 1, before anything else)
Dump per-page text, detected tables, and rendered PNGs side by side. Build a **content inventory** (`data/inventory.json`): every table (15), figure (18), formula, and worked example with its number, caption, section, and PDF page. This is also my ground truth for tests.

> Note: PDF page numbers ≠ printed page numbers. Always store the **PDF page (1–48)**, as the API requires.

### 5.2 Text
- PyMuPDF `get_text("dict")` → blocks with font size/weight.
- Detect headings (e.g. `7.1 Decision Trees`) via font size + numbering regex; maintain a `current_section` stack so every block inherits its section.
- Strip headers/footers/page numbers (repeated blocks near page edges).

### 5.3 Tables
- Extract with pdfplumber into a list of rows; first row = header.
- Store **two representations** of each table:
  1. **Markdown** (kept intact, shown to the LLM so row/column relations survive).
  2. **Row sentences** for retrieval, e.g. `Table A.1.1: Algorithm=k-NN | Scales to big data=Slow | ...`
- Attach caption ("Table 3.5.1 …"), section, page.
- Manually verify all 15 tables against rendered pages; fix by hand-correcting extraction rules if needed (documented in README).

### 5.4 Figures
Figures are vector drawings, so they have no image files to extract.
1. Locate each figure region from its caption ("Figure 7.1.1 …") and nearby drawing bboxes (`page.get_drawings()`), or fall back to a full-page render.
2. Render the crop at ~200 DPI → PNG.
3. Send PNG + caption + surrounding text to a vision LLM with a structured prompt:
   - What type of figure (plot, tree, network…)?
   - Transcribe **every** label, axis, value, node, edge, threshold, and decision outcome.
   - For trees: output the full structure as nested rules (`income > 40k → debt_ratio < 0.5 → Reject`).
   - For plots: state trends, intersections, annotated values.
4. Save to `figure_descriptions.json` (`label`, `caption`, `page`, `section`, `description`) and **commit it**.
5. **Human check:** I open every figure myself and correct the description where the vision model is wrong or vague, since some facts exist only in figures. For the decision tree I additionally hand-encode the tree as rules so the loan question is answered deterministically.

### 5.5 Formulas
- Detect formula blocks (math fonts, `=`, Greek symbols, short centred lines) and keep them with their explanatory sentence and variable definitions.
- Store as `type="formula"` with plain-text/LaTeX-ish form, e.g. `price = 40 + 2.1*area − 1.5*age`.
- Parameterised models used in worked examples (house-price linear model, sigmoid, Bayes, gradient-descent step) are also registered in `calculator.py` (see §7).

### 5.6 Chunking strategy

**Unit-first, size-second.** Split on document structure, not character count.

| Content | Chunk rule |
|---|---|
| Table | One chunk per table (markdown + caption). If very large, split by row groups but **repeat header and caption** in each |
| Figure | One chunk per figure: caption + description |
| Formula | Formula + preceding definition + variable explanation, one chunk |
| Worked example | One chunk, never split |
| Prose | Paragraphs merged within a section up to **~350 tokens**, with ~1 paragraph (~50 token) overlap; never cross a section heading |

**Why ~350 tokens:** big enough to hold a full definition or argument, small enough that the embedding stays focused on one idea and retrieval returns only the relevant bit. Atomic units (tables, examples) override the size limit.

**Chunk schema** (`chunks.jsonl`):
```json
{
  "id": "tbl_3_5_1",
  "type": "table",            // text | table | figure | formula
  "label": "Table 3.5.1",     // "" if none
  "section": "3.5 Regularisation",
  "page": 18,
  "text": "…content shown to LLM…",
  "embed_text": "…section + label + caption + content…"
}
```
Prepending section/label/caption to `embed_text` improves retrieval for queries like "what does Table 3.5.1 say".

---

## 6. Query Pipeline (online)

```
POST /ask
  → validate (Pydantic: non-empty, ≤ 1000 chars, stripped)
  → router: classify question
  → retrieve (hybrid FAISS + BM25, top-k=8 → top 4–5)
  → abstain gate #1 (retrieval score)
  → [calc path?] extract params → Python compute
  → generate grounded answer (LLM)
  → abstain gate #2 (LLM self-judgement / false-premise check)
  → build sources[] from chunks actually used
  → AskResponse
```

### 6.1 Retrieval
- **Hybrid:** FAISS cosine top-8 + BM25 top-8, fused with Reciprocal Rank Fusion.
- **Label boost:** if the query mentions "Table X" / "Figure Y", force-include that chunk.
- **Type hints:** words like "compare", "which algorithms" bias toward tables; "tree", "plot", "diagram" bias toward figures.
- Optional cheap reranker (cross-encoder `ms-marco-MiniLM`) if time allows.

### 6.2 Generation prompt (grounded)
System rules:
- Use **only** the provided context. Never use outside knowledge.
- If the context doesn't contain the answer, reply exactly `NOT_IN_BOOK`.
- If the question contains a false assumption, say what the book actually states.
- Return JSON: `{"answer": "...", "used_chunk_ids": [...], "status": "answered|not_in_book|false_premise"}`.
- Temperature 0.

`sources[]` is built from `used_chunk_ids` (not blindly from all retrieved chunks), so citations match the answer.

### 6.3 Abstention ("I don't know")
Two gates, because either alone is unreliable:
1. **Retrieval gate:** if the best fused/semantic score < threshold (tuned on the eval set, including out-of-book questions), return not-found.
2. **LLM gate:** model returns `NOT_IN_BOOK` when context doesn't support an answer.

Out-of-book response: `answer = "The book does not cover this."` (plus a short note), `sources = []`.

**False premises** (e.g. "Does ridge set weights to exactly zero?"): the generator prompt requires checking the claim against the context and correcting it ("No. According to Table 3.5.1, only lasso …"), and sources cite the relevant table. Test set includes ≥ 3 false-premise questions.

---

## 7. Calculation Engine

**Principle:** the LLM never does arithmetic.

1. **Router** flags a calculation question (numbers + keywords like "price", "compute", "probability", "what is the output", or an LLM classifier).
2. **Formula registry** in `calculator.py`: each entry has a name, the book's formula, parameter schema, and a pure Python function. Populated by reading the book's formulas/worked examples:
   - Linear model (house price: `40 + 2.1·area − 1.5·age`)
   - Sigmoid / logistic regression
   - Bayes' theorem
   - Gradient-descent update step
   - Others found during inventory (e.g. MSE, accuracy/precision/recall if present)
3. The LLM receives retrieved formula chunks + the registry schema and returns JSON: `{"formula": "linear_house_price", "params": {"area": 70, "age": 5}}`.
4. Python validates params (types, ranges), computes with `decimal`/`float`, formats the result.
5. The final answer shows working: formula → substitution → result, e.g. `40 + 2.1×70 − 1.5×5 = 179.5 (×$1000 = $179,500)`.
6. If no matching formula or missing parameters → ask for what's missing or abstain; never improvise.
7. Source is the formula chunk (`type="formula"`) with its page.

Safety: no `eval()` on LLM output. Only registered functions are callable.

---

## 8. Figure Question Handling

- Retrieval over figure descriptions finds the right figure.
- For the decision tree: tree rules are stored in a structured form; a small deterministic evaluator walks the tree with the user's inputs (income, debt ratio) so the answer ("Reject") is traced, not guessed. The answer states the path taken.
- Sources return `type="figure"`, the label (e.g. `Figure 7.1.1`), section, and page.

---

## 9. API Specification

### `POST /ask`
Request: `{"question": "string"}`

Response:
```json
{
  "answer": "string",
  "sources": [
    {"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}
  ]
}
```
- `page`: PDF page 1–48. `type`: `text|table|figure|formula`. `label`: `""` if none.
- Not in book → clear message + `"sources": []`.
- Sources are deduplicated and ordered by relevance.

### Error handling

| Case | Behaviour |
|---|---|
| Empty / whitespace question | 422 with clear message (Pydantic validator) |
| Too long (> 1000 chars) | 422 |
| LLM API error / timeout / rate limit | Retry w/ backoff (2×), then 503 `{"detail": "LLM unavailable"}` |
| LLM returns invalid JSON | One repair retry, else 502 |
| Index / PDF / chunks file missing or unreadable | Startup fails fast with clear log; `/health` reports status; 500 for requests |
| Unexpected exception | 500 generic message, full trace in logs only |

### `GET /health`
Returns index loaded, chunk count, LLM provider configured.

Config via env: `LLM_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `SCORE_THRESHOLD`. `.env.example` committed; `.env` gitignored.

---

## 10. Testing & Evaluation

### Eval set (`eval/questions.json`) — target 28 questions
| Category | Count | Examples |
|---|---|---|
| Text | ≥ 5 | definitions, worked-example explanations |
| Tables | ≥ 5 | "Which algorithms scale poorly?" (expects k-NN, kernel SVM) |
| Figures | ≥ 5 | loan tree → Reject; values read from plots/network diagram |
| Calculations | ≥ 5 | house price = 179,500; sigmoid; Bayes; gradient step |
| Not in book / false premise | ≥ 6 | "Does ridge set weights to exactly zero?" → No, only lasso; totally unrelated topics |

Each entry: `question`, `category`, `gold_answer` (key facts/number), `gold_sources` (page + label).

### Scoring (`run_eval.py`)
- Answer correctness: keyword/number match against gold, then I manually review each result (honest grading).
- Source correctness: page + label match.
- Abstention: answered when it should have refused counts as a failure.
- Reports per-category accuracy and latency.

### Required write-up
`TEST_REPORT.md` includes all questions, per-category results, and **≥ 3 real failures with root causes** (e.g. table extraction merged cells, vision model misread a plot label, retrieval threshold too lax). I do not fix these just to hide them; I document what's still broken.

### Unit/API tests
Empty question, oversized input, LLM failure (mocked), calculator correctness, chunker never splits a table/example, response schema validity.

---

## 11. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Tables extract wrongly (merged cells, spanning headers) | Visual check vs. rendered page; hand-fix rules; keep markdown + row sentences |
| Vision model misreads figures | Human verification of all 18 descriptions; deterministic tree encoding |
| Free-tier rate limits | Descriptions generated once and committed; local embeddings; retry/backoff |
| Hallucination / general-knowledge leakage | Strict prompt, temp 0, two abstain gates, false-premise tests |
| Threshold hard to tune | Tune on eval set; report precision/recall tradeoff honestly |
| Wrong page numbers | Always use PDF index (1-based), tested against inventory |
| LLM mistakes arithmetic | Python-only calculator, no `eval()` |
| Time (4 days left) | Core first; bonus only after eval passes |

---

## 12. Timeline (7 Dec → 11 Dec 2026)

| Day | Work |
|---|---|
| **Mon 7 Dec** | Inspect PDF page by page, build `inventory.json`, extract text + tables, verify tables |
| **Tue 8 Dec** | Render figures, vision descriptions, hand-verify; formulas; chunker; build FAISS + BM25 |
| **Wed 9 Dec** | FastAPI `/ask`, retriever, generator, abstention, calculator + decision-tree evaluator |
| **Thu 10 Dec** | Write eval set, run, tune threshold/prompts, document failures; write README, ARCHITECTURE, TEST_REPORT, AI_USAGE |
| **Fri 11 Dec** | Record 3–5 min demo, clean repo, make private + share, final run from clean clone, submit |

Buffer: submit a few hours early on the 11th.

---

## 13. Deliverables Checklist

- [ ] Private GitHub repo shared with NidusLab, runs from clean clone
- [ ] `.env.example`, no keys committed
- [ ] `data/figure_descriptions.json` and `chunks.jsonl` committed
- [ ] `README.md` — setup, run, table/figure/maths choices, known limitations
- [ ] `ARCHITECTURE.md` — pipeline diagrams (PDF → chunks, question → answer)
- [ ] `TEST_REPORT.md` — ≥ 20 (target 28) questions, results, ≥ 3 mistakes w/ causes
- [ ] `AI_USAGE.md` — tools used, who wrote what, one rejected AI idea, one AI mistake and how I caught it
- [ ] Demo video (3–5 min): run tool, explain choices, one table + one figure + one calculation question
- [ ] Optional bonus (only if core works): Dockerfile, simple web page, streaming, chat history

---

## 14. AI_USAGE Notes (keep a running log from now)

As I work, I note: which tool, for what; what I changed myself; one idea I rejected (e.g. "use the LLM to do arithmetic directly" or "chunk by fixed 500 characters" — and why); one AI mistake I caught (e.g. a wrong table parse or an invented formula) and how I found it. Writing this live is easier and more honest than reconstructing it at the end.

---

## 15. Open Questions (resolve on Day 1 after reading the PDF)

1. Exact list of formulas/models in the book that need calculator entries.
2. Whether each figure is separable by bbox or needs full-page rendering.
3. Which tables span pages or have merged headers.
4. Units in the house-price example (the task implies 179.5 → $179,500).
5. Final LLM and embedding choice given free-tier limits at build time.
