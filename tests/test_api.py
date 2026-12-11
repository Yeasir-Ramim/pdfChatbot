"""API and end-to-end pipeline tests using TestClient and mocked LLM responses."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.client import LLMClient, LLMInvalidResponseError, LLMUnavailableError
from app.main import app, build_pipeline
from app.rag.generator import RagPipeline
from app.rag.retriever import HybridRetriever
from app.schemas import AskResponse


@pytest.fixture(scope="module")
def shared_retriever():
    settings = Settings.from_env()
    return HybridRetriever.from_disk(
        chunks_path=settings.chunks_path,
        index_dir=settings.index_dir,
        embedding_model=settings.embedding_model,
    )


def _client_with_mock_llm(retriever: HybridRetriever, mock_generate_json) -> TestClient:
    settings = Settings.from_env()
    llm = LLMClient(settings=settings)
    llm.generate_json = mock_generate_json  # type: ignore[method-assign]
    pipeline = RagPipeline(settings=settings, retriever=retriever, llm_client=llm)

    client = TestClient(app)
    app.state.rag = MagicMock(
        settings=settings,
        pipeline=pipeline,
        startup_error="",
        chunk_count=len(retriever.chunks),
        llm_configured=True,
    )
    return client


def test_validation_empty_and_oversized():
    with TestClient(app) as client:
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Machine Learning Essentials" in ui.text
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.post("/ask", json={"question": "   \n\t  "}).status_code == 422
        assert client.post("/ask", json={"question": "a" * 1001}).status_code == 422


def test_health_and_startup_failure_handling(tmp_path: Path):
    bad_settings = Settings(
        llm_provider="gemini",
        llm_api_key="",
        llm_model="gemini-2.0-flash",
        llm_base_url="",
        embedding_model="BAAI/bge-small-en-v1.5",
        score_threshold=0.55,
        top_k_retrieve=8,
        top_k_context=5,
        pdf_path=tmp_path / "missing.pdf",
        chunks_path=tmp_path / "missing.jsonl",
        index_dir=tmp_path / "missing_idx",
    )
    with pytest.raises(FileNotFoundError):
        build_pipeline(bad_settings)

    client = TestClient(app)
    app.state.rag = MagicMock(
        settings=bad_settings,
        pipeline=None,
        startup_error="Reference PDF missing",
        chunk_count=0,
        llm_configured=False,
    )
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "degraded"
    assert h.json()["index_loaded"] is False
    assert client.post("/ask", json={"question": "What is ML?"}).status_code == 500


def test_llm_error_and_invalid_json_status_codes(shared_retriever: HybridRetriever):
    def fail_unavailable(*args, **kwargs):
        raise LLMUnavailableError("rate limited")

    client = _client_with_mock_llm(shared_retriever, fail_unavailable)
    r503 = client.post("/ask", json={"question": "Which algorithms are slow to scale to big data?"})
    assert r503.status_code == 503
    assert r503.json() == {"detail": "LLM unavailable"}

    def fail_bad_json(*args, **kwargs):
        raise LLMInvalidResponseError("malformed")

    client = _client_with_mock_llm(shared_retriever, fail_bad_json)
    r502 = client.post("/ask", json={"question": "Which algorithms are slow to scale to big data?"})
    assert r502.status_code == 502


def test_llm_json_repair_retry():
    settings = Settings.from_env()
    client = LLMClient(settings=settings)
    responses = iter(["not valid json at all", '{"answer": "ok", "used_chunk_ids": ["tbl_1_2_1"], "status": "answered"}'])
    client.generate_text = lambda *a, **kw: next(responses)  # type: ignore[method-assign]
    parsed = client.generate_json("sys", "user")
    assert parsed["answer"] == "ok"


def test_mr_x_four_questions_and_abstention(shared_retriever: HybridRetriever):
    def scripted_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0):
        q = user_prompt.lower()
        if "formula registry" in user_prompt.lower() and "70" in q and "5" in q:
            return {"status": "ready", "formula": "linear_house_price", "params": {"area": 70, "age": 5}}
        if "slow to scale" in q:
            return {
                "answer": "According to Table A.1.1, k-nearest neighbours and Kernel SVM are slow to scale to big data.",
                "used_chunk_ids": ["table_a_1_1"],
                "status": "answered",
            }
        if "ridge" in q and "exactly zero" in q:
            return {
                "answer": "No. According to Table 3.5.1, ridge regression does not set weights to exactly zero; only lasso regression sets weights to exactly zero.",
                "used_chunk_ids": ["table_3_5_1"],
                "status": "false_premise",
            }
        return {"answer": "NOT_IN_BOOK", "used_chunk_ids": [], "status": "not_in_book"}

    client = _client_with_mock_llm(shared_retriever, scripted_llm)

    # 1. Table (Mr. X)
    r1 = client.post("/ask", json={"question": "Which algorithms are slow to scale to big data?"})
    assert r1.status_code == 200
    d1 = AskResponse(**r1.json())
    assert "k-nearest" in d1.answer.lower() and "svm" in d1.answer.lower()
    assert d1.sources[0].page == 47
    assert d1.sources[0].type == "table"
    assert d1.sources[0].label == "Table A.1.1"

    # 2. Figure (Mr. X) - deterministic without needing LLM
    r2 = client.post("/ask", json={"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"})
    assert r2.status_code == 200
    d2 = AskResponse(**r2.json())
    assert "reject" in d2.answer.lower()
    assert d2.sources[0].page == 33
    assert d2.sources[0].type == "figure"
    assert d2.sources[0].label == "Figure 7.1.1"

    # 3. Maths (Mr. X) - Python calculator computes exact $179,500
    r3 = client.post("/ask", json={"question": "House-price model: 70 m², 5 years old. Price?"})
    assert r3.status_code == 200
    d3 = AskResponse(**r3.json())
    assert "179,500" in d3.answer
    assert d3.sources[0].page == 16
    assert d3.sources[0].type == "formula"

    # 4. False premise (Mr. X)
    r4 = client.post("/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r4.status_code == 200
    d4 = AskResponse(**r4.json())
    assert "no" in d4.answer.lower() and "lasso" in d4.answer.lower()
    assert d4.sources[0].page == 18
    assert d4.sources[0].type == "table"
    assert d4.sources[0].label == "Table 3.5.1"

    # 5. Out-of-book Gate #1 abstention
    r5 = client.post("/ask", json={"question": "Who won the 2022 FIFA World Cup?"})
    assert r5.status_code == 200
    d5 = AskResponse(**r5.json())
    assert d5.sources == []
    assert "does not cover" in d5.answer.lower()

    # 6. Out-of-book Gate #2 LLM abstention (high semantic overlap ML-adjacent topic not in book)
    r6 = client.post("/ask", json={"question": "What is the time complexity of Dijkstra shortest path algorithm?"})
    assert r6.status_code == 200
    d6 = AskResponse(**r6.json())
    assert d6.sources == []
