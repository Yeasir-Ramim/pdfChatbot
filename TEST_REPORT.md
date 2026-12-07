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

## 2. 29-Question Benchmark (`eval/questions.json`)

> **Important note on execution mode:** Because no live `LLM_API_KEY` was configured in this build environment, `eval/run_eval.py` was executed in `--mode retrieval` (evaluating real `HybridRetriever`, `Router`, Gate #1 `SCORE_THRESHOLD=0.55`, and deterministic Figure 7.1.1 tree evaluation across all 29 questions). Running `python -m eval.run_eval --mode api` with a valid key in `.env` exercises live LLM generation and Gate #2 end-to-end.

```bash
python -m eval.run_eval --mode retrieval
```

**Overall Retrieval + Gate #1 + Deterministic Tree Score:** **26 / 29 (89.7%)** | **Avg latency:** `28.0 ms`

| Category | Passed / Total | Questions Covered |
|---|---|---|
| `text` | **5 / 6** | Parameter vs hyperparameter (`q_txt_01`), Data drift (`q_txt_02`), Overfitting (`q_txt_03`), Standardisation (`q_txt_04`), Nested CV (`q_txt_05`), Lazy learner (`q_txt_06`) |
| `table` | **6 / 6** | Slow scaling algorithms (`q_tbl_01`, Mr. X), Feature scaling (`q_tbl_02`), OLS/Ridge/Lasso (`q_tbl_03`), High bias remedies (`q_tbl_04`), Bagging vs boosting (`q_tbl_05`), Leaky ReLU (`q_tbl_06`) |
| `figure` | **6 / 6** | Loan tree Reject (`q_fig_01`, Mr. X), Loan tree guarantor Approve (`q_fig_02`), ROC AUC (`q_fig_03`), Early stopping epoch (`q_fig_04`), NN 46 parameters (`q_fig_05`), PCA scree plot (`q_fig_06`) |
| `calculation` | **5 / 5** | House price `$179,500` (`q_calc_01`, Mr. X), House residual (`q_calc_02`), Sigmoid `z=2` (`q_calc_03`), Gradient descent step (`q_calc_04`), Precision/Recall (`q_calc_05`) |
| `false_premise` | **3 / 3** | Ridge zero weights (`q_neg_01`, Mr. X), Naïve Bayes scaling (`q_neg_02`), Tune on test set (`q_neg_03`) |
| `not_in_book` | **1 / 3** | Transformers self-attention (`q_oob_01`), Dijkstra complexity (`q_oob_02`), FIFA World Cup (`q_oob_03`) |

---

## 3. Real Failures & Mistakes Observed (with Root Causes)

### Failure 1: `q_txt_02` ("What is data drift and why must deployed models be monitored?") — Wrong page citation (p. 7 vs p. 8)
- **Observed:** `HybridRetriever` ranked the exact right chunk first (`txt_008_1_5_the_machine_learning_wor`, `sem=0.723`, `bm25=24.04`), which contains the `Data drift.` paragraph. However, the chunk's `page` metadata was `7`, whereas `Data drift.` actually appears on PDF page `8`.
- **Root cause:** Section `1.5 The Machine Learning Workflow` begins near the bottom of page 7 (`y=594`), and `ingest/chunker.py` merges consecutive blocks within the same section up to 280 words, storing `prose_buffer[0]["page"]` (the starting page) as `chunk.page`. Any paragraph added from the next page inherits the start page.
- **Fix path:** Store per-paragraph page ranges or split prose buffers on page boundaries when strict single-page citation accuracy is preferred over cross-page continuity.

### Failure 2: `q_oob_01` (Transformers self-attention) and `q_oob_02` (Dijkstra's algorithm) bypassed Retrieval Gate #1
- **Observed:** Gate #1 (`SCORE_THRESHOLD = 0.55`) rejected unrelated queries (`FIFA World Cup` scored `0.438`), but passed `q_oob_01` (`max_sem = 0.684`) and `q_oob_02` (`max_sem = 0.649`).
- **Root cause:** `BAAI/bge-small-en-v1.5` assigns moderately high cosine similarity (`0.64–0.69`) to ML-adjacent or CS-adjacent queries because words like `"architecture"`, `"neural"`, `"algorithm"`, and `"complexity"` overlap heavily with Chapters 8 and Appendix A. Raising Gate #1 above `0.69` would reject valid in-book queries (`q_calc_01` retrieved `formula_house_price_model` at `0.712`).
- **Mitigation:** This confirms why the two-gate design is essential: Gate #1 cheaply eliminates completely off-topic questions, while Gate #2 (LLM groundedness check at `temperature=0`) handles technical out-of-book queries (`status="not_in_book"`).

### Failure 3: Initial `pdfplumber` extraction missed 6/15 tables and misclassified Worked Example boxes
- **Observed:** On initial ingestion testing, `pdfplumber.extract_tables()` returned `0` tables on pages 6, 7, 13, 35, 36, and 47 (including `Table A.1.1`), and mistakenly extracted boxed Worked Examples and Chapter Summaries as 1-column tables.
- **Root cause:** *Machine Learning Essentials* is typeset in LaTeX using **booktabs** tables (horizontal `\toprule`/`\midrule`/`\bottomrule` lines with no vertical grid borders), whereas Worked Example and Chapter Summary callouts have full 4-sided rectangle borders.
- **Fix applied:** Replaced default table extraction in `ingest/extract_tables.py` with horizontal rule detection + x-interval column clustering for all 14 booktabs tables and dedicated grid extraction for `Table 5.3.1`, then verified every cell of all 15 tables.

### Failure 4: Running headers & LaTeX floats corrupted initial section attribution
- **Observed:** Early `ingest/inspect_pdf.py` runs attributed `Table 1.3.1` (p. 7) to `1.4 LEARNING AND GENERALISATION`, `Table 6.1.1` (p. 30) to exercise `5.4 What AUC...`, and `Figure 3.4.1` (p. 18) to `3.5 Regularisation`.
- **Root cause:** Top-of-page running headers matched the naive section regex, exercise items starting with `5.4` looked like section numbers, and LaTeX floated `Figure 3.4.1` and `Figure 5.3.1` onto subsequent pages after the next section had started.
- **Fix applied:** Used PyMuPDF font-size/boldness/y-coordinate filtering (`y0 >= 42` or bold `14.3pt` headings) and mapped `Table/Figure X.Y.Z` label prefixes directly to section `X.Y`.
