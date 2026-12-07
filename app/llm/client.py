"""Provider-agnostic LLM client with backoff retries and JSON repair (design doc §9)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from app.config import Settings


class LLMUnavailableError(RuntimeError):
    """Raised when the LLM API cannot be reached, lacks credentials, or fails after retries."""


class LLMInvalidResponseError(RuntimeError):
    """Raised when the LLM returns malformed JSON even after one repair retry."""


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response."""
    text = raw_text.strip()
    fence_m = JSON_FENCE_RE.search(text)
    if fence_m:
        text = fence_m.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise json.JSONDecodeError("Expected JSON object", text, 0)


class LLMClient:
    """Thin HTTP client for Gemini, Groq, and OpenAI-compatible chat endpoints."""

    def __init__(self, settings: Settings, timeout: float = 30.0) -> None:
        self.settings = settings
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        if self.settings.llm_base_url:
            return True
        return bool(
            self.settings.llm_api_key
            and self.settings.llm_api_key != "your_api_key_here"
        )

    def _call_once(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        if not self.is_configured:
            raise LLMUnavailableError(
                "LLM_API_KEY is not configured. Copy .env.example to .env and set LLM_API_KEY."
            )

        provider = self.settings.llm_provider
        if provider == "gemini" and not self.settings.llm_base_url:
            return self._call_gemini(system_prompt, user_prompt, temperature)
        return self._call_openai_compatible(system_prompt, user_prompt, temperature)

    def _call_gemini(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.llm_model}:generateContent?key={self.settings.llm_api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient Gemini error {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMInvalidResponseError(f"Unexpected Gemini payload: {data}") from exc

    def _call_openai_compatible(
        self, system_prompt: str, user_prompt: str, temperature: float
    ) -> str:
        if self.settings.llm_base_url:
            base = self.settings.llm_base_url.rstrip("/")
        elif self.settings.llm_provider == "groq":
            base = "https://api.groq.com/openai/v1"
        else:
            base = "https://api.openai.com/v1"

        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        payload = {
            "model": self.settings.llm_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient LLM error {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMInvalidResponseError(f"Unexpected chat completion payload: {data}") from exc

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """Call LLM with backoff retries (respecting Retry-After on 429) on transient failures."""
        delays = [1.5, 4.0]
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return self._call_once(system_prompt, user_prompt, temperature=temperature)
            except LLMUnavailableError:
                raise
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if attempt < len(delays):
                    retry_after = exc.response.headers.get("Retry-After") if exc.response else None
                    wait_s = delays[attempt]
                    if retry_after:
                        try:
                            wait_s = max(wait_s, min(float(retry_after), 15.0))
                        except ValueError:
                            pass
                    time.sleep(wait_s)
                    continue
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < len(delays):
                    time.sleep(delays[attempt])
                    continue
                break
            except Exception as exc:
                raise LLMUnavailableError(f"LLM request failed: {exc}") from exc
        raise LLMUnavailableError(f"LLM unavailable after retries: {last_exc}")

    def generate_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.0
    ) -> dict[str, Any]:
        """Generate a JSON object with one automatic repair retry on invalid JSON."""
        raw = self.generate_text(system_prompt, user_prompt, temperature=temperature)
        try:
            return parse_json_object(raw)
        except json.JSONDecodeError:
            repair_prompt = (
                "Your previous output was not valid JSON. Return ONLY a single valid JSON object "
                "matching the requested schema, with no extra text.\n\n"
                f"Invalid output:\n{raw}"
            )
            repaired = self.generate_text(system_prompt, repair_prompt, temperature=0.0)
            try:
                return parse_json_object(repaired)
            except json.JSONDecodeError as exc:
                raise LLMInvalidResponseError(
                    f"LLM failed to return valid JSON after repair retry: {repaired!r}"
                ) from exc
