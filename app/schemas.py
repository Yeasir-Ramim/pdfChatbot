"""Pydantic v2 request and response schemas matching the task API spec (design doc §9)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., description="User question about Machine Learning Essentials.")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace.")
        if len(cleaned) > 1000:
            raise ValueError("Question must not exceed 1000 characters.")
        return cleaned


class Source(BaseModel):
    """Citation entry pointing to the exact book section, PDF page, and content item."""

    section: str
    page: int = Field(..., ge=1, le=48)
    type: Literal["text", "table", "figure", "formula"]
    label: str = ""


class AskResponse(BaseModel):
    """Output payload for POST /ask."""

    answer: str
    sources: list[Source] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Output payload for GET /health."""

    status: Literal["ok", "degraded"]
    index_loaded: bool
    chunk_count: int
    llm_provider: str
    llm_configured: bool
    detail: str = ""
