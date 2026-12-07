"""Evaluation runner for the 29-question textbook benchmark (design doc §10).

Supports:
- ``--mode retrieval``: evaluates HybridRetriever + Router + Abstain Gate #1 +
  deterministic Figure 7.1.1 TreeEvaluator without requiring an external LLM key.
- ``--mode api``: calls the full RagPipeline (requires ``LLM_API_KEY`` configured)
  and scores answer keywords, citation page/label accuracy, and abstention.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from app.config import Settings
from app.llm.client import LLMClient
from app.rag.abstain import should_abstain_on_retrieval
from app.rag.generator import RagPipeline
from app.rag.retriever import HybridRetriever
from app.rag.router import classify_question
from app.rag.tree_evaluator import evaluate_loan_tree

ROOT_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT_DIR / "eval" / "questions.json"
RESULTS_PATH = ROOT_DIR / "eval" / "eval_results.json"


def _normalize_text(text: str) -> str:
    """Normalize Unicode dashes and non-breaking spaces for fair keyword matching."""
    for ch in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(ch, "-")
    for ch in ("\u00a0", "\u202f", "\u2009"):
        text = text.replace(ch, " ")
    return text.lower()


def _keyword_matches(norm_answer: str, spec: str) -> bool:
    """Match a gold keyword spec (supports 'optA|optB' synonyms)."""
    return any(_normalize_text(opt.strip()) in norm_answer for opt in spec.split("|"))


def _source_matches(actual_sources: list[dict[str, Any]], gold_sources: list[dict[str, Any]]) -> bool:
    if not gold_sources:
        return len(actual_sources) == 0
    for gold in gold_sources:
        g_page = gold["page"]
        g_label = gold.get("label", "").lower()
        for act in actual_sources:
            if int(act["page"]) == int(g_page):
                if not g_label or g_label == str(act.get("label", "")).lower():
                    return True
    return False


def run_retrieval_eval(questions: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """Evaluate retrieval recall@5, deterministic tree/router accuracy, and Gate #1."""
    retriever = HybridRetriever.from_disk(
        chunks_path=settings.chunks_path,
        index_dir=settings.index_dir,
        embedding_model=settings.embedding_model,
    )

    records: list[dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        q = item["question"]
        cat = item["category"]
        route = classify_question(q)
        hits = retriever.retrieve(
            q,
            top_k_retrieve=settings.top_k_retrieve,
            top_k_context=settings.top_k_context,
        )
        gate1_abstain = should_abstain_on_retrieval(hits, settings.score_threshold)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        hit_sources = [
            {
                "page": r.chunk["page"],
                "label": r.chunk.get("label", ""),
                "type": r.chunk["type"],
                "id": r.chunk["id"],
                "sem": round(r.semantic_score, 3),
                "bm25": round(r.bm25_score, 2),
            }
            for r in hits
        ]

        if cat == "not_in_book":
            passed = gate1_abstain
            note = f"Gate #1 {'abstained' if gate1_abstain else 'PASSED TO GATE #2'} (max_sem={max((h.semantic_score for h in hits), default=0):.3f})"
        else:
            src_ok = _source_matches(hit_sources, item["gold_sources"])
            passed = (not gate1_abstain) and src_ok
            note = f"route={route.route}, gate1_abstain={gate1_abstain}, top_src_match={src_ok}"
            if route.route == "decision_tree" and route.tree_params:
                tree_res = evaluate_loan_tree(**route.tree_params)
                kw_ok = all(kw.lower() in tree_res.answer_text.lower() for kw in item["gold_keywords"])
                passed = passed and kw_ok
                note += f", tree_decision={tree_res.decision}"

        records.append(
            {
                "id": item["id"],
                "category": cat,
                "question": q,
                "passed": passed,
                "latency_ms": latency_ms,
                "note": note,
                "top_hits": hit_sources[:3],
            }
        )

    return _summarize("retrieval", records)


def run_api_eval(
    questions: list[dict[str, Any]], settings: Settings, delay: float = 1.5
) -> dict[str, Any]:
    """Evaluate full end-to-end RagPipeline with live LLM."""
    retriever = HybridRetriever.from_disk(
        chunks_path=settings.chunks_path,
        index_dir=settings.index_dir,
        embedding_model=settings.embedding_model,
    )
    llm = LLMClient(settings=settings)
    if not llm.is_configured:
        raise RuntimeError("LLM_API_KEY is required for --mode api")
    pipeline = RagPipeline(settings=settings, retriever=retriever, llm_client=llm)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(questions):
        if idx > 0 and delay > 0:
            time.sleep(delay)
        t0 = time.perf_counter()
        resp = pipeline.answer(item["question"])
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        act_sources = [s.model_dump() for s in resp.sources]
        ans_norm = _normalize_text(resp.answer)

        if item["category"] == "not_in_book":
            passed = len(act_sources) == 0
            note = f"sources_len={len(act_sources)}"
        else:
            missing_kws = [kw for kw in item["gold_keywords"] if not _keyword_matches(ans_norm, kw)]
            kw_ok = len(missing_kws) == 0
            src_ok = _source_matches(act_sources, item["gold_sources"])
            passed = kw_ok and src_ok
            note = f"kw_ok={kw_ok} missing={missing_kws}, src_ok={src_ok}, actual_sources={act_sources}"

        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "passed": passed,
                "latency_ms": latency_ms,
                "note": note,
                "answer": resp.answer,
                "sources": act_sources,
            }
        )

    return _summarize("api", records)


def _summarize(mode: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, dict[str, int]] = {}
    for rec in records:
        cat = rec["category"]
        bucket = by_cat.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if rec["passed"]:
            bucket["passed"] += 1

    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    avg_ms = round(sum(r["latency_ms"] for r in records) / max(1, total), 1)
    return {
        "mode": mode,
        "total": total,
        "passed": passed,
        "accuracy": round(passed / max(1, total), 4),
        "avg_latency_ms": avg_ms,
        "by_category": by_cat,
        "results": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation suite.")
    parser.add_argument("--mode", choices=["retrieval", "api"], default="retrieval")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay in seconds between API eval queries.")
    args = parser.parse_args()

    settings = Settings.from_env()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    summary = (
        run_api_eval(questions, settings, delay=args.delay)
        if args.mode == "api"
        else run_retrieval_eval(questions, settings)
    )
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Eval mode={summary['mode']} | {summary['passed']}/{summary['total']} "
        f"({summary['accuracy']*100:.1f}%) | avg_latency={summary['avg_latency_ms']} ms"
    )
    for cat, stats in summary["by_category"].items():
        print(f"  {cat:15s}: {stats['passed']}/{stats['total']}")
    for rec in summary["results"]:
        if not rec["passed"]:
            print(f"  FAIL [{rec['id']}] ({rec['category']}): {rec['question']} -> {rec.get('note', '')}")


if __name__ == "__main__":
    main()
