"""Grounded answer generation pipeline combining retrieval, abstention, calculator, and tree evaluator."""

from __future__ import annotations

import json
from typing import Any

from app.config import Settings
from app.llm.client import LLMClient
from app.rag.abstain import ABSTAIN_ANSWER, is_llm_abstention, should_abstain_on_retrieval
from app.rag.calculator import execute_formula, get_registry_schema
from app.rag.retriever import HybridRetriever, RetrievedChunk
from app.rag.router import classify_question
from app.rag.tree_evaluator import evaluate_loan_tree
from app.schemas import AskResponse, Source

GROUNDED_SYSTEM_PROMPT = """You are a strict, factual assistant answering questions ONLY from the provided context excerpts of the textbook "Machine Learning Essentials".

Rules:
1. Use ONLY the provided context chunks. NEVER use outside knowledge, assumptions, or facts not stated in the context.
2. If the context does not contain enough information to answer the question, reply with status="not_in_book", answer="NOT_IN_BOOK", and used_chunk_ids=[].
3. Whenever the answer is "No" or corrects a false assumption about whether X has a property, check if another item/method in the context DOES have that property; if so, explicitly state both why X does not AND which item/method in the context does (e.g., "No; according to Table ..., only ..."), set status="false_premise", and cite the supporting chunk ID(s).
4. Cite ONLY the chunk IDs you actually used in used_chunk_ids.
5. For tables and figures, quote exact terms, numbers, and relationships accurately.

Return a single valid JSON object with this exact schema:
{
  "answer": "complete 1-3 sentence grounded answer (when correcting a false premise or answering a comparison question, explicitly state both what is false and what the book says holds instead) or NOT_IN_BOOK",
  "used_chunk_ids": ["chunk_id_1"],
  "status": "answered" | "not_in_book" | "false_premise"
}"""

CALC_EXTRACTION_PROMPT = """You are a parameter extractor for a machine learning textbook calculator.
Given the user's question, retrieved formula chunks, and the allowed formula registry, pick the matching formula and extract numeric parameters.

Rules:
1. NEVER perform arithmetic yourself. Only select a registered formula and extract parameter values stated in the question.
2. Only pick a formula if it matches a formula present in the retrieved book context.
3. If no registered formula fits the question or the book does not cover this calculation, return {"status": "not_in_book"}.
4. If the formula fits but required parameter(s) are missing from the question, return {"status": "missing_params", "formula": "<name>", "missing": "<description of missing inputs>"}.
5. Otherwise return:
{
  "status": "ready",
  "formula": "<registered_formula_name>",
  "params": { ... }
}

Return ONLY a valid JSON object."""


def _format_context(retrieved: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for item in retrieved:
        ch = item.chunk
        blocks.append(
            f"[chunk_id={ch['id']} | type={ch['type']} | section={ch['section']} | "
            f"page={ch['page']} | label={ch.get('label', '')}]\n{ch['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_sources(
    used_chunk_ids: list[str],
    retrieved: list[RetrievedChunk],
    chunk_lookup: dict[str, dict[str, Any]],
) -> list[Source]:
    """Build deduplicated, relevance-ordered sources from used_chunk_ids."""
    order_rank = {r.chunk["id"]: idx for idx, r in enumerate(retrieved)}
    valid_ids = [cid for cid in used_chunk_ids if cid in chunk_lookup]
    valid_ids.sort(key=lambda cid: order_rank.get(cid, 999))

    seen_keys: set[tuple[str, int, str, str]] = set()
    sources: list[Source] = []
    for cid in valid_ids:
        ch = chunk_lookup[cid]
        key = (ch["section"], int(ch["page"]), ch["type"], ch.get("label", ""))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        sources.append(
            Source(
                section=ch["section"],
                page=int(ch["page"]),
                type=ch["type"],
                label=ch.get("label", ""),
            )
        )
    return sources


class RagPipeline:
    """End-to-end query orchestrator for POST /ask."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm_client: LLMClient,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm_client = llm_client

    def answer(self, question: str) -> AskResponse:
        route_decision = classify_question(question)
        retrieved = self.retriever.retrieve(
            question,
            top_k_retrieve=self.settings.top_k_retrieve,
            top_k_context=self.settings.top_k_context,
        )

        # Deterministic Figure 7.1.1 loan tree path
        if route_decision.route == "decision_tree" and route_decision.tree_params is not None:
            tree_res = evaluate_loan_tree(**route_decision.tree_params)
            sources = _build_sources(
                [tree_res.source_chunk_id],
                retrieved,
                self.retriever.by_id,
            )
            return AskResponse(answer=tree_res.answer_text, sources=sources)

        # Gate #1: retrieval score check
        if should_abstain_on_retrieval(retrieved, self.settings.score_threshold):
            return AskResponse(answer=ABSTAIN_ANSWER, sources=[])

        # Calculation path: LLM selects formula + params, Python computes
        if route_decision.route == "calculation":
            return self._handle_calculation(question, retrieved)

        # Standard grounded QA path
        return self._handle_grounded_lookup(question, retrieved)

    def _handle_calculation(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> AskResponse:
        # Ensure formula chunks are visible alongside top retrieved chunks
        context_str = _format_context(retrieved)
        registry_json = json.dumps(get_registry_schema(), indent=2)
        user_prompt = (
            f"Question: {question}\n\n"
            f"Formula registry:\n{registry_json}\n\n"
            f"Retrieved textbook context:\n{context_str}"
        )
        parsed = self.llm_client.generate_json(
            CALC_EXTRACTION_PROMPT, user_prompt, temperature=0.0
        )
        status = str(parsed.get("status", "")).strip().lower()

        if status == "not_in_book":
            return AskResponse(answer=ABSTAIN_ANSWER, sources=[])

        if status == "missing_params":
            missing = str(parsed.get("missing", "required input values")).strip()
            formula_name = str(parsed.get("formula", "")).strip()
            msg = f"Cannot compute without all required inputs: {missing}."
            sources: list[Source] = []
            if formula_name:
                # Cite matching formula chunk if present in registry
                for item in get_registry_schema():
                    if item["formula"] == formula_name:
                        break
            return AskResponse(answer=msg, sources=sources)

        if status != "ready":
            # Fall back to standard grounded lookup if extractor didn't select ready
            return self._handle_grounded_lookup(question, retrieved)

        formula_name = str(parsed.get("formula", "")).strip()
        params = parsed.get("params") or {}
        if not isinstance(params, dict):
            return AskResponse(answer=ABSTAIN_ANSWER, sources=[])

        try:
            calc_res = execute_formula(formula_name, params)
        except (KeyError, ValueError) as exc:
            return AskResponse(
                answer=f"Unable to evaluate the formula with the provided values: {exc}",
                sources=[],
            )

        sources = _build_sources(
            [calc_res.source_chunk_id], retrieved, self.retriever.by_id
        )
        return AskResponse(answer=calc_res.answer_text, sources=sources)

    def _handle_grounded_lookup(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> AskResponse:
        context_str = _format_context(retrieved)
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"
        parsed = self.llm_client.generate_json(
            GROUNDED_SYSTEM_PROMPT, user_prompt, temperature=0.0
        )

        # Gate #2: LLM judgement check
        if is_llm_abstention(parsed):
            return AskResponse(answer=ABSTAIN_ANSWER, sources=[])

        used_ids = [str(cid) for cid in parsed.get("used_chunk_ids", [])]
        sources = _build_sources(used_ids, retrieved, self.retriever.by_id)
        if not sources:
            return AskResponse(answer=ABSTAIN_ANSWER, sources=[])

        answer = str(parsed.get("answer", "")).strip()
        return AskResponse(answer=answer, sources=sources)
