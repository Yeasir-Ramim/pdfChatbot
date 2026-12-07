"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.0-flash",
    "groq": "openai/gpt-oss-120b",
    "openai": "gpt-4o-mini",
}


def _resolve_path(env_val: str, default_rel: str) -> Path:
    raw = (env_val or default_rel).strip()
    p = Path(raw)
    return p if p.is_absolute() else (ROOT_DIR / p)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the PDF chatbot."""

    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str
    embedding_model: str
    score_threshold: float
    top_k_retrieve: int
    top_k_context: int
    pdf_path: Path
    chunks_path: Path
    index_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
        model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS.get(provider, "openai/gpt-oss-120b")
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            fallback_var = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider, "")
            if fallback_var:
                api_key = os.getenv(fallback_var, "").strip()
        return cls(
            llm_provider=provider,
            llm_api_key=api_key,
            llm_model=model,
            llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
            score_threshold=float(os.getenv("SCORE_THRESHOLD", "0.55")),
            top_k_retrieve=int(os.getenv("TOP_K_RETRIEVE", "8")),
            top_k_context=int(os.getenv("TOP_K_CONTEXT", "5")),
            pdf_path=_resolve_path(os.getenv("PDF_PATH", ""), "data/Machine_Learning_Essentials.pdf"),
            chunks_path=_resolve_path(os.getenv("CHUNKS_PATH", ""), "data/chunks.jsonl"),
            index_dir=_resolve_path(os.getenv("INDEX_DIR", ""), "data/index"),
        )
