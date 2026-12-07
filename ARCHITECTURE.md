# Architecture

This document describes both the offline PDF ingestion pipeline and the online FastAPI query pipeline for `pdfChatbot`.

---

## 1. Offline Ingestion Pipeline (PDF → Chunks → Hybrid Index)

```mermaid
flowchart LR
    PDF["data/Machine_Learning_Essentials.pdf (48 pages)"] --> INS["ingest/inspect_pdf.py\n(PyMuPDF dict + renders)"]
    INS --> INV["data/inventory.json\n(15 tables, 18 figs, 10 examples)"]
    INS --> PNG["data/page_images/*.png"]

    PDF --> TBL["ingest/extract_tables.py\n(booktabs rule clustering + 5.3.1 grid)"]
    PDF --> FRM["ingest/extract_formulas.py\n(numbered eqs + worked models)"]
    PDF --> TXT["ingest/extract_text.py\n(layout-aware prose + boxed examples)"]
    PNG --> FIG["ingest/describe_figures.py\n(200-DPI crops + verified descriptions)"]

    TBL --> CHK["ingest/chunker.py\n(unit-first, section-scoped)"]
    FRM --> CHK
    TXT --> CHK
    FIG --> CHK

    CHK --> JSONL["data/chunks.jsonl\n(151 atomic/section-page chunks)"]
    JSONL --> IDX["ingest/build_index.py\n(BAAI/bge-small-en-v1.5 + BM25Okapi)"]
    IDX --> FAISS["data/index/faiss.index\n(IndexFlatIP, 384-d normalized)"]
    IDX --> BM25["data/index/bm25.pkl"]
```

### Key Ingestion Invariants
- **Header & Float Handling:** Running headers (`y < 42pt`, `size < 9.5pt`, non-bold) are stripped. LaTeX floating tables/figures (e.g., `Figure 3.4.1` on p. 18, `Figure 5.3.1` on p. 27) are mapped to their true numbered section (`3.4`, `5.3`) via label prefix lookup.
- **No Duplication:** `extract_text.py` excludes table bboxes and figure drawing areas so prose chunks do not repeat table cells or plot axis labels.
- **Atomic Units:** Tables (15), figures (18), formulas (7), and worked examples (10) are never split. Prose paragraphs merge within a single section up to 280 words (~350 tokens) with 1-paragraph overlap.

---

## 2. Online Query Pipeline (`POST /ask` → `AskResponse`)

```mermaid
flowchart TD
    REQ["POST /ask\n{question: str}"] --> VAL["Pydantic AskRequest\n(strip, non-empty, <= 1000 chars -> 422)"]
    VAL --> RTR["app/rag/router.py\nclassify_question()"]
    VAL --> RET["app/rag/retriever.py\nFAISS top-8 + BM25 top-8 -> RRF + label/type boost"]

    RTR -->|decision_tree| TREE["app/rag/tree_evaluator.py\nDeterministic Figure 7.1.1 walk"]
    TREE --> RES

    RTR -->|calculation / lookup| G1{"Abstain Gate #1\nmax cosine >= 0.55\nor explicit label?"}
    RET --> G1

    G1 -->|No| OOB["Abstain Response\n(sources = [])"]
    G1 -->|Yes & calculation| CALC["LLM extracts {formula, params}\n-> Python FORMULA_REGISTRY.execute()"]
    G1 -->|Yes & lookup| GEN["LLM Grounded QA\n(temp=0, JSON {answer, used_chunk_ids, status})"]

    CALC --> RES["Build deduplicated Source[]\nordered by retrieval rank"]
    GEN --> G2{"Abstain Gate #2\nstatus == not_in_book\nor used_chunk_ids empty?"}
    G2 -->|Yes| OOB
    G2 -->|No| RES
```

---

## 3. Module Map

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI lifespan startup validation, `GET /health`, `POST /ask`, HTTP 422/500/502/503 mapping |
| `app/config.py` | Environment config (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `SCORE_THRESHOLD`, paths) |
| `app/schemas.py` | Pydantic v2 models (`AskRequest`, `AskResponse`, `Source`, `HealthResponse`) |
| `app/llm/client.py` | Gemini / Groq / OpenAI-compatible HTTP client with 2× backoff retry & 1× JSON repair retry |
| `app/rag/retriever.py` | Hybrid FAISS + BM25 retrieval with RRF, explicit `Table/Figure/Equation` boost, type hints |
| `app/rag/router.py` | Routes queries to `decision_tree`, `calculation`, or `lookup` |
| `app/rag/calculator.py` | Eval-free Python formula registry (house price, residual, linear, sigmoid, Bayes, GD, metrics) |
| `app/rag/tree_evaluator.py` | Deterministic evaluator for Figure 7.1.1 loan approval tree |
| `app/rag/abstain.py` | Retrieval score gate (#1) and LLM self-judgement gate (#2) |
| `app/rag/generator.py` | Orchestrates routing, retrieval, abstention, calculation, grounded generation, and citation building |
