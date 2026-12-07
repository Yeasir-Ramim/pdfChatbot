# Test Report

## 1. Automated Unit & API Test Suite (`pytest`)

Command run after final code changes:
```bash
python -m pytest -v
```
Result: **12 / 12 passed** (`0 failed`).

| Test file | Test case | What it verifies | Status |
|---|---|---|---|
| `tests/test_calculator_and_tree.py` | `test_house_price_mr_x_example` | `70 m²`, `5 years` -> `$179,500` (`179.5`), cites `formula_house_price_model` | PASS |
| `tests/test_calculator_and_tree.py` | `test_house_price_book_worked_example` | `100 m²`, `20 years` -> `$220,000`, residual `235 - 220 = +15` | PASS |
| `tests/test_calculator_and_tree.py` | `test_sigmoid_and_bayes_and_gd_and_metrics` | Sigmoid, Bayes' theorem, gradient descent step, confusion matrix metrics | PASS |
| `tests/test_calculator_and_tree.py` | `test_calculator_validation_and_unknown_formula` | Rejects negative area / unknown formula names (no `eval()`) | PASS |
| `tests/test_calculator_and_tree.py` | `test_loan_tree_all_paths` | All 4 branches of Figure 7.1.1 including Mr. X's `income > 40k, debt 0.5 -> Reject` + missing input check | PASS |
| `tests/test_ingest_and_chunker.py` | `test_inventory_matches_book_counts` | 48 pages, 15 tables, 18 figures, 10 worked examples | PASS |
| `tests/test_ingest_and_chunker.py` | `test_chunks_preserve_atomic_units_and_schema` | Schema validity, all 15 tables & 18 figures & 10 worked examples unsplit, exact citations | PASS |
| `tests/test_api.py` | `test_validation_empty_and_oversized` | Empty, whitespace, and >1000-char inputs return HTTP `422` | PASS |
| `tests/test_api.py` | `test_health_and_startup_failure_handling` | Missing data reports `/health` `degraded` and `/ask` HTTP `500` | PASS |
| `tests/test_api.py` | `test_llm_error_and_invalid_json_status_codes` | LLM failure -> `503 {"detail": "LLM unavailable"}`; malformed JSON -> `502` | PASS |
| `tests/test_api.py` | `test_llm_json_repair_retry` | Automatic single repair retry on invalid JSON output | PASS |
| `tests/test_api.py` | `test_mr_x_four_questions_and_abstention` | All 4 Mr. X questions + Gate #1 and Gate #2 abstention with `sources: []` (mocked LLM + real retriever) | PASS |

---

## 2. Live End-to-End Evaluation (`eval/questions.json`, 29 Questions)

Executed live against **Groq (`openai/gpt-oss-120b`)** + real FAISS (`BAAI/bge-small-en-v1.5`) + `BM25Okapi` index (151 chunks):

```bash
python -m eval.run_eval --mode api --delay 1.5
```

- **Automated Keyword + Source Score:** **27 / 29 (93.1%)**
- **Source Citation Accuracy (exact PDF page + label):** **29 / 29 (100.0%)**
- **Out-of-book Hallucinations:** **0 / 3** (`sources: []` on all 3 out-of-book queries)
- **Average End-to-End Latency:** `8505.2 ms` (including 1.5 s inter-query rate-limit spacing)

| Category | Automated Pass / Total | Questions Covered |
|---|---|---|
| `text` | **5 / 6** | Parameter vs hyperparameter (`q_txt_01`), Data drift (`q_txt_02`), Overfitting (`q_txt_03`), Standardisation (`q_txt_04`), Nested CV (`q_txt_05`), Lazy learner (`q_txt_06`) |
| `table` | **6 / 6** | Slow scaling algorithms (`q_tbl_01`, Mr. X), Feature scaling (`q_tbl_02`), OLS/Ridge/Lasso (`q_tbl_03`), High bias remedies (`q_tbl_04`), Bagging vs boosting (`q_tbl_05`), Leaky ReLU (`q_tbl_06`) |
| `figure` | **6 / 6** | Loan tree Reject (`q_fig_01`, Mr. X), Loan tree guarantor Approve (`q_fig_02`), ROC AUC (`q_fig_03`), Early stopping epoch (`q_fig_04`), NN 46 parameters (`q_fig_05`), PCA scree plot (`q_fig_06`) |
| `calculation` | **5 / 5** | House price `$179,500` (`q_calc_01`, Mr. X), House residual (`q_calc_02`), Sigmoid `z=2` (`q_calc_03`), Gradient descent step (`q_calc_04`), Precision/Recall (`q_calc_05`) |
| `false_premise` | **2 / 3** | Ridge zero weights (`q_neg_01`, Mr. X), Naïve Bayes scaling (`q_neg_02`), Tune on test set (`q_neg_03`) |
| `not_in_book` | **3 / 3** | Transformers self-attention (`q_oob_01`), Dijkstra complexity (`q_oob_02`), FIFA World Cup (`q_oob_03`) |

### Manual Review of the 2 Automated Flagged Items
1. **`q_txt_03` (Overfitting):** The model answered accurately (`"learns the noise and accidental quirks... fails to generalise to new data... validation loss stops improving and may rise"`) with exact citations (`p. 16`, `p. 27`), only failing the literal substring check `"worse|higher|degrades"`.
2. **`q_neg_01` (Mr. X false premise: "Does ridge regression set weights to exactly zero?"):** Answered `"No; according to Table 3.5.1, ridge regression does not set weights exactly to zero, and the text notes that ridge 'rarely sets any weight exactly to zero'."` with exact citations (`Table 3.5.1` p. 18, text p. 17). Factually accurate, though it did not proactively name `"lasso"` as the contrasting method.

---

## 3. Real Failures & Mistakes Observed During Development (with Root Causes)

### Failure 1: Cross-page prose chunking broke citations on `q_txt_02`, `q_txt_04`, and `q_txt_05`
- **Observed:** On the first live API eval run (`14/29`), `q_txt_02` (p. 8), `q_txt_04` (p. 18), and `q_txt_05` (p. 25) all produced correct answers (`kw_ok=True`) but cited one page too early (`7`, `17`, `24`).
- **Root cause:** Sections `1.5`, `3.5`, and `5.2` start near the bottom of a page and continue onto the next. `ingest/chunker.py` originally merged paragraphs within the same section across page boundaries and recorded `prose_buffer[0]["page"]`.
- **Fix applied:** Updated `ingest/chunker.py` to flush prose buffers on PDF page changes (expanding `chunks.jsonl` from 132 to 151 chunks) and rebuilt the index, bringing source citation accuracy from `26/29` to **`29/29` (100%)**.

### Failure 2: Configured `llama-3.3-70b-versatile` returned HTTP `404 model_not_found` on Groq
- **Observed:** The initial live Groq smoke test failed with `503 LLM unavailable` because Groq returned `404 {"error": {"code": "model_not_found", "message": "The model llama-3.3-70b-versatile does not exist or you do not have access to it."}}`.
- **Root cause:** Model availability on free-tier providers changes over time (`design_doc.md` §3 explicitly noted confirming model names at build time).
- **Fix applied:** Queried `GET /v1/models` on Groq, verified active JSON-capable models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`), and updated `.env.example` / `app/config.py` defaults to `openai/gpt-oss-120b`.

### Failure 3: Gate #1 alone passed ML/CS-adjacent out-of-book queries (`q_oob_01`, `q_oob_02`)
- **Observed:** In `--mode retrieval` (Gate #1 only, `SCORE_THRESHOLD=0.55`), `q_oob_01` (Transformers, `max_sem=0.684`) and `q_oob_02` (Dijkstra, `max_sem=0.649`) bypassed Gate #1, whereas `FIFA World Cup` (`0.438`) was blocked.
- **Root cause:** Dense embeddings assign ~`0.65–0.69` cosine similarity when query terminology (`"neural"`, `"algorithm"`, `"complexity"`) overlaps with textbook vocabulary, while valid in-book queries like `q_calc_01` score `0.712`.
- **Mitigation:** Gate #2 (strict `temperature=0` grounded prompt) caught all 3 out-of-book queries (`3/3` abstained with `sources: []` in `--mode api`).

### Failure 4: Initial `pdfplumber` table parser missed 6/15 booktabs tables
- **Observed:** Default `pdfplumber.extract_tables()` returned `0` tables on pages 6, 7, 13, 35, 36, and 47 (including `Table A.1.1`) and misread bordered Worked Example / Chapter Summary callouts as 1-column tables.
- **Root cause:** The textbook uses LaTeX **booktabs** horizontal rules without vertical borders.
- **Fix applied:** Replaced default extraction in `ingest/extract_tables.py` with horizontal rule detection + x-interval column clustering + dedicated `Table 5.3.1` grid parsing, verified across all 15 tables.
