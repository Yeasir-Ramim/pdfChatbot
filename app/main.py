"""FastAPI entrypoint exposing POST /ask and GET /health (design doc §9)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"

from app.config import Settings
from app.llm.client import LLMClient, LLMInvalidResponseError, LLMUnavailableError
from app.rag.generator import RagPipeline
from app.rag.retriever import HybridRetriever
from app.schemas import AskRequest, AskResponse, HealthResponse

logger = logging.getLogger(__name__)


class AppState:
    """Mutable container holding initialized pipeline or startup error."""

    def __init__(self) -> None:
        self.settings: Settings = Settings.from_env()
        self.pipeline: RagPipeline | None = None
        self.startup_error: str = ""
        self.chunk_count: int = 0
        self.llm_configured: bool = False


def build_pipeline(settings: Settings) -> tuple[RagPipeline, int, bool]:
    """Validate required files and construct the RAG pipeline."""
    if not settings.pdf_path.exists():
        raise FileNotFoundError(f"Reference PDF missing: {settings.pdf_path}")
    if not settings.chunks_path.exists():
        raise FileNotFoundError(f"Chunks file missing: {settings.chunks_path}")

    retriever = HybridRetriever.from_disk(
        chunks_path=settings.chunks_path,
        index_dir=settings.index_dir,
        embedding_model=settings.embedding_model,
    )
    llm_client = LLMClient(settings=settings)
    pipeline = RagPipeline(settings=settings, retriever=retriever, llm_client=llm_client)
    return pipeline, len(retriever.chunks), llm_client.is_configured


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState()
    try:
        pipeline, count, llm_ok = build_pipeline(state.settings)
        state.pipeline = pipeline
        state.chunk_count = count
        state.llm_configured = llm_ok
        logger.info("RAG pipeline initialized (%d chunks, provider=%s)", count, state.settings.llm_provider)
    except Exception as exc:
        state.startup_error = str(exc)
        logger.exception("Startup initialization failed: %s", exc)
    app.state.rag = state
    yield


app = FastAPI(
    title="NidusLab PDF Chatbot",
    description="Grounded Q&A API over Machine_Learning_Essentials.pdf",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error during %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _get_state() -> AppState:
    state: AppState | None = getattr(app.state, "rag", None)
    if state is None:
        state = AppState()
        app.state.rag = state
    return state


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def web_ui() -> HTMLResponse:
    """Serve the simple interactive chat UI."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Web UI not found")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report index, chunk count, and LLM configuration status."""
    state = _get_state()
    loaded = state.pipeline is not None and not state.startup_error
    return HealthResponse(
        status="ok" if loaded else "degraded",
        index_loaded=loaded,
        chunk_count=state.chunk_count,
        llm_provider=state.settings.llm_provider,
        llm_configured=state.llm_configured,
        detail=state.startup_error,
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Answer a question strictly from Machine_Learning_Essentials.pdf."""
    state = _get_state()
    if state.startup_error or state.pipeline is None:
        logger.error("Request rejected due to startup error: %s", state.startup_error)
        raise HTTPException(
            status_code=500,
            detail="Service not ready: required data or index files could not be loaded.",
        )

    try:
        return state.pipeline.answer(payload.question)
    except LLMUnavailableError as exc:
        logger.warning("LLM unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="LLM unavailable") from exc
    except LLMInvalidResponseError as exc:
        logger.warning("LLM invalid JSON response: %s", exc)
        raise HTTPException(status_code=502, detail="Invalid response from LLM") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error answering question")
        raise HTTPException(status_code=500, detail="Internal server error") from exc
