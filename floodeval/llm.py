"""Provider-neutral LLM calls using only the standard library (urllib).

Every provider returns an ``LLMResponse`` with the text, token usage and timing,
so the trajectory loop never depends on a provider SDK. Each call is stateless:
one system instruction plus one user message.

Supported providers: ``openai`` (Responses API), ``anthropic`` (Messages API),
``google`` (Gemini generateContent), ``openrouter`` (OpenAI-compatible chat
completions; use it for open-weight models), and ``mock`` for offline tests.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable
from floodeval.http_credentials import bearer_headers


class LLMError(RuntimeError):
    """A call failed. ``transient`` marks errors that may be retried unchanged."""

    def __init__(self, message: str, *, transient: bool, status: int | None = None):
        super().__init__(message)
        self.transient = transient
        self.status = status


@dataclass
class ModelSpec:
    """One registered model configuration (see config/models.example.json)."""

    id: str  # anonymous label used in records, e.g. "M1"
    provider: str
    model: str
    max_output_tokens: int = 8192
    temperature: float | None = None  # None = provider default (reasoning models)
    reasoning: dict[str, Any] = field(default_factory=dict)
    api_key_env: str | None = None
    base_url: str | None = None
    price_per_mtok: dict[str, float] = field(default_factory=dict)  # {"input": .., "output": ..}
    extra_body: dict[str, Any] = field(default_factory=dict)  # e.g. OpenRouter provider pinning (A4)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown model fields: {sorted(unknown)}")
        return cls(**data)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    latency_s: float
    returned_model: str | None
    stop_reason: str | None
    attempts: int = 1
    request_id: str | None = None
    upstream_provider: str | None = None  # OpenRouter: which provider actually served the call

    def cost(self, spec: ModelSpec) -> float | None:
        price = spec.price_per_mtok
        if not price or self.input_tokens is None or self.output_tokens is None:
            return None
        return (
            self.input_tokens * price.get("input", 0.0)
            + self.output_tokens * price.get("output", 0.0)
        ) / 1_000_000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def _post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:2000]
        raise LLMError(
            f"HTTP {error.code}: {detail}",
            transient=error.code in TRANSIENT_STATUS,
            status=error.code,
        ) from error
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        raise LLMError(f"network error: {error}", transient=True) from error


class LLMClient:
    """Calls one registered model. ``transport`` can be replaced in tests."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        transport: Callable[[str, dict, dict, float], dict] = _post_json,
        request_timeout_s: float = 600.0,
        max_transient_retries: int = 1,  # v1.5: one same-request retry for service failures
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.spec = spec
        self._transport = transport
        self._timeout = request_timeout_s
        self._retries = max_transient_retries
        self._sleep = sleep

    # -- public -----------------------------------------------------------
    def generate(self, system: str, user: str) -> LLMResponse:
        """One stateless call. Transient failures are retried with the same request."""
        build = getattr(self, f"_build_{self.spec.provider}", None)
        parse = getattr(self, f"_parse_{self.spec.provider}", None)
        if build is None or parse is None:
            raise ValueError(f"unsupported provider: {self.spec.provider}")
        url, headers, body = build(system, user)
        last_error: LLMError | None = None
        for attempt in range(1, self._retries + 2):
            started = time.perf_counter()
            try:
                raw = self._transport(url, headers, body, self._timeout)
            except LLMError as error:
                last_error = error
                if not error.transient or attempt > self._retries:
                    raise
                self._sleep(min(60.0, 5.0 * 2 ** (attempt - 1)))
                continue
            response = parse(raw)
            response.latency_s = time.perf_counter() - started
            response.attempts = attempt
            return response
        assert last_error is not None
        raise last_error

    # -- helpers ----------------------------------------------------------
    def _key(self) -> str:
        env = self.spec.api_key_env or DEFAULT_KEY_ENV.get(self.spec.provider, "")
        key = os.environ.get(env, "")
        if not key:
            raise LLMError(f"missing API key in environment variable {env}", transient=False)
        return key

    # OpenAI Responses API
    def _build_openai(self, system: str, user: str):
        body: dict[str, Any] = {
            "model": self.spec.model,
            "instructions": system,
            "input": user,
            "max_output_tokens": self.spec.max_output_tokens,
            "store": False,
        }
        if self.spec.temperature is not None:
            body["temperature"] = self.spec.temperature
        if self.spec.reasoning:
            body["reasoning"] = self.spec.reasoning
        url = (self.spec.base_url or "https://api.openai.com/v1") + "/responses"
        return url, bearer_headers(self._key()), body

    @staticmethod
    def _parse_openai(raw: dict) -> LLMResponse:
        texts = []
        for item in raw.get("output", []) or []:
            if item.get("type") == "message":
                for part in item.get("content", []) or []:
                    if part.get("type") in ("output_text", "text"):
                        texts.append(part.get("text", ""))
        usage = raw.get("usage") or {}
        details = usage.get("output_tokens_details") or {}
        return LLMResponse(
            text="".join(texts),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
            latency_s=0.0,
            returned_model=raw.get("model"),
            stop_reason=raw.get("status"),
            request_id=raw.get("id"),
        )

    # Anthropic Messages API
    def _build_anthropic(self, system: str, user: str):
        body: dict[str, Any] = {
            "model": self.spec.model,
            "max_tokens": self.spec.max_output_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.spec.temperature is not None:
            body["temperature"] = self.spec.temperature
        if self.spec.reasoning:
            body["thinking"] = self.spec.reasoning  # e.g. {"type": "enabled", "budget_tokens": 4096}
        url = (self.spec.base_url or "https://api.anthropic.com/v1") + "/messages"
        headers = {"x-api-key": self._key(), "anthropic-version": "2023-06-01"}
        return url, headers, body

    @staticmethod
    def _parse_anthropic(raw: dict) -> LLMResponse:
        text = "".join(
            block.get("text", "")
            for block in raw.get("content", []) or []
            if block.get("type") == "text"
        )
        usage = raw.get("usage") or {}
        return LLMResponse(
            text=text,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            reasoning_tokens=None,  # included in output_tokens by the provider
            latency_s=0.0,
            returned_model=raw.get("model"),
            stop_reason=raw.get("stop_reason"),
            request_id=raw.get("id"),
        )

    # Google Gemini generateContent
    def _build_google(self, system: str, user: str):
        config: dict[str, Any] = {"maxOutputTokens": self.spec.max_output_tokens}
        if self.spec.temperature is not None:
            config["temperature"] = self.spec.temperature
        if self.spec.reasoning:
            config["thinkingConfig"] = self.spec.reasoning
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": config,
        }
        base = self.spec.base_url or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{self.spec.model}:generateContent"
        return url, {"x-goog-api-key": self._key()}, body

    @staticmethod
    def _parse_google(raw: dict) -> LLMResponse:
        candidates = raw.get("candidates") or [{}]
        first = candidates[0]
        parts = (first.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = raw.get("usageMetadata") or {}
        return LLMResponse(
            text=text,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=(usage.get("candidatesTokenCount") or 0)
            + (usage.get("thoughtsTokenCount") or 0)
            if usage
            else None,
            reasoning_tokens=usage.get("thoughtsTokenCount"),
            latency_s=0.0,
            returned_model=raw.get("modelVersion"),
            stop_reason=first.get("finishReason"),
            request_id=raw.get("responseId"),
        )

    # OpenRouter (OpenAI-compatible chat completions), for open-weight models
    def _build_openrouter(self, system: str, user: str):
        body: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.spec.max_output_tokens,
        }
        if self.spec.temperature is not None:
            body["temperature"] = self.spec.temperature
        if self.spec.reasoning:
            body["reasoning"] = self.spec.reasoning
        body.update(self.spec.extra_body)
        url = (self.spec.base_url or "https://openrouter.ai/api/v1") + "/chat/completions"
        return url, bearer_headers(self._key()), body

    @staticmethod
    def _parse_openrouter(raw: dict) -> LLMResponse:
        choice = (raw.get("choices") or [{}])[0]
        usage = raw.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return LLMResponse(
            text=(choice.get("message") or {}).get("content") or "",
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
            latency_s=0.0,
            returned_model=raw.get("model"),
            stop_reason=choice.get("finish_reason"),
            request_id=raw.get("id"),
            upstream_provider=raw.get("provider"),
        )

    # Offline mock: spec.model names a script registered in MOCK_SCRIPTS
    def _build_mock(self, system: str, user: str):
        return "mock://", {}, {"model": self.spec.model, "system": system, "user": user}

    @staticmethod
    def _parse_mock(raw: dict) -> LLMResponse:
        return LLMResponse(
            text=raw["text"],
            input_tokens=raw.get("input_tokens", 0),
            output_tokens=raw.get("output_tokens", 0),
            reasoning_tokens=None,
            latency_s=0.0,
            returned_model="mock",
            stop_reason="completed",
        )


def mock_transport(responses: list[str]) -> Callable[[str, dict, dict, float], dict]:
    """Return a transport that replays ``responses`` in order (for tests and dry runs)."""
    queue = list(responses)

    def transport(url, headers, body, timeout):
        if not queue:
            raise LLMError("mock transport exhausted", transient=False)
        text = queue.pop(0)
        return {"text": text, "input_tokens": len(body["user"]) // 4, "output_tokens": len(text) // 4}

    return transport


def load_models(path: str) -> dict[str, ModelSpec]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    specs = [ModelSpec.from_dict(item) for item in data["models"]]
    ids = [spec.id for spec in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("model ids must be unique")
    return {spec.id: spec for spec in specs}
