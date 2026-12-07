"""Two-gate abstention logic (retrieval score gate + LLM judgement gate, design doc §6.3)."""

from __future__ import annotations

from app.rag.retriever import RetrievedChunk

ABSTAIN_ANSWER = (
    "The book does not cover this. I could not find supporting evidence in "
    "Machine Learning Essentials."
)


def should_abstain_on_retrieval(
    retrieved: list[RetrievedChunk],
    score_threshold: float,
) -> bool:
    """Gate #1: abstain if nothing relevant was retrieved above threshold."""
    if not retrieved:
        return True
    if any(r.label_matched for r in retrieved):
        return False
    best_semantic = max(r.semantic_score for r in retrieved)
    return best_semantic < score_threshold


def is_llm_abstention(llm_payload: dict) -> bool:
    """Gate #2: abstain if the LLM explicitly flags the answer as not in the book."""
    status = str(llm_payload.get("status", "")).strip().lower()
    answer = str(llm_payload.get("answer", "")).strip()
    used_ids = llm_payload.get("used_chunk_ids")
    if status == "not_in_book":
        return True
    if answer == "NOT_IN_BOOK" or answer.startswith("NOT_IN_BOOK"):
        return True
    if not isinstance(used_ids, list) or len(used_ids) == 0:
        return True
    return False
