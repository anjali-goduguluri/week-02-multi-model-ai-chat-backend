"""Provider adapters for mock, OpenAI, and Gemini."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

@dataclass
class ChatResult:
    text: str
    provider: str
    mode: str
    usage: dict[str, Any] | None = None

class ProviderError(Exception):
    """Safe, user-displayable provider error."""

class MissingCredentialsError(ProviderError):
    pass

class EmptyResponseError(ProviderError):
    pass

class MockProvider:
    name = "mock"

    def generate(self, prompt: str, history: list[dict[str, str]] | None = None) -> ChatResult:
        # Deliberately deterministic: same prompt always yields same response.
        answer = f"MOCK RESPONSE: You said: {prompt.strip()}"
        return ChatResult(answer, self.name, "mock", {"input_tokens": None, "output_tokens": None})

class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    def generate(self, prompt: str, history: list[dict[str, str]] | None = None) -> ChatResult:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise MissingCredentialsError(
                "OPENAI_API_KEY is missing. Set it in your environment before selecting OpenAI."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderError("OpenAI SDK is not installed. Run: pip install openai") from exc

        messages = []
        for item in history or []:
            role = item.get("role")
            content = item.get("content", "")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        try:
            client = OpenAI(api_key=api_key, timeout=30.0, max_retries=0)
            response = client.responses.create(
                model=self.model,
                input=messages,
            )
            answer = (getattr(response, "output_text", None) or "").strip()
            if not answer:
                raise EmptyResponseError("OpenAI returned no usable text.")
            usage_obj = getattr(response, "usage", None)
            usage = None
            if usage_obj:
                usage = {
                    "input_tokens": getattr(usage_obj, "input_tokens", None),
                    "output_tokens": getattr(usage_obj, "output_tokens", None),
                }
            return ChatResult(answer, self.name, "live", usage)
        except EmptyResponseError:
            raise
        except Exception as exc:
            # Do not include request content or credentials in user-facing errors.
            status = getattr(exc, "status_code", None)
            if status == 401:
                raise ProviderError("OpenAI authentication failed (401). Check the API key.") from exc
            if status == 429:
                raise ProviderError("OpenAI rate limit or quota reached (429). Wait and check usage.") from exc
            if status == 503:
                raise ProviderError("OpenAI service is temporarily unavailable (503). Try later.") from exc
            raise ProviderError(f"OpenAI request failed ({type(exc).__name__}). Check configuration and connection.") from exc

class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def generate(self, prompt: str, history: list[dict[str, str]] | None = None) -> ChatResult:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise MissingCredentialsError(
                "GEMINI_API_KEY is missing. Set it in your environment before selecting Gemini."
            )
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderError("Gemini SDK is not installed. Run: pip install google-genai") from exc
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            answer = (getattr(response, "text", None) or "").strip()
            if not answer:
                raise EmptyResponseError("Gemini returned no usable text; it may have been blocked or empty.")
            usage_meta = getattr(response, "usage_metadata", None)
            usage = None
            if usage_meta:
                usage = {
                    "input_tokens": getattr(usage_meta, "prompt_token_count", None),
                    "output_tokens": getattr(usage_meta, "candidates_token_count", None),
                }
            return ChatResult(answer, self.name, "live", usage)
        except EmptyResponseError:
            raise
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code == 401:
                raise ProviderError("Gemini authentication failed (401). Check the API key.") from exc
            if code == 429:
                raise ProviderError("Gemini rate limit or quota reached (429). Wait and check usage.") from exc
            if code == 503:
                raise ProviderError("Gemini service is temporarily unavailable (503). Try later.") from exc
            raise ProviderError(f"Gemini request failed ({type(exc).__name__}). Check configuration and connection.") from exc

def get_provider(name: str):
    providers = {
        "mock": MockProvider,
        "openai": OpenAIProvider,
        "gemini": GeminiProvider,
    }
    key = name.strip().lower()
    if key not in providers:
        raise ValueError(f"Unknown provider '{name}'. Choose: mock, openai, gemini.")
    return providers[key]()
