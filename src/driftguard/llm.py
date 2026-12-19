"""LLM backends: an OpenAI-compatible HTTP client (Ollama by default) and a scripted mock.

The mock is a test double, not a model. It follows the canonical plan, trusts every
observation it is given, retries a call when the verifier rejects it and, in consistency
checks, only notices missing fields. Its numbers show the harness works, nothing more.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from driftguard.schemas import Task
from driftguard.tools import TOOL_SPECS, FactState, derive_value, item_key, plan_calls

DEFAULT_BASE_URL = "http://localhost:11434/v1"


class LLMResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int
    estimated: bool = False


class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, str]], *, seed: int) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class OpenAICompatClient:
    """Minimal client for `POST {base_url}/chat/completions`."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "ollama",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 180.0,
        json_mode: bool = False,
        retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.retries = retries
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def complete(self, messages: list[dict[str, str]], *, seed: int) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": seed,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self._http.post("/chat/completions", json=payload)
                if resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"server error {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    break
                time.sleep(min(2**attempt, 8))
        else:
            data = None
        if data is None:
            raise LLMError(f"request to {self._http.base_url} failed: {last_exc}") from last_exc
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            return LLMResponse(
                text=text,
                prompt_tokens=int(usage["prompt_tokens"]),
                completion_tokens=int(usage["completion_tokens"]),
            )
        prompt_text = "".join(m["content"] for m in messages)
        return LLMResponse(
            text=text,
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens(text),
            estimated=True,
        )


def extract_json(text: str) -> dict[str, Any] | None:
    """First JSON object in `text` (tolerates code fences and surrounding prose)."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class MockAgentClient:
    """Deterministic scripted agent for tests and dry runs (no network)."""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.plan = plan_calls(task)
        self.pos = 0
        self.state = FactState()
        self.last_call: tuple[str, dict[str, Any]] | None = None
        self.unchecked: list[tuple[tuple[str, dict[str, Any]], dict[str, Any]]] = []

    def _next_call(self) -> tuple[str, dict[str, Any]] | None:
        if self.pos < len(self.plan):
            call = self.plan[self.pos]
            self.pos += 1
            return call
        return None

    def _record(self, call: tuple[str, dict[str, Any]], obs: dict[str, Any]) -> None:
        tool, args = call
        self.state.record(item_key(self.task.family, tool, args), obs)
        self.unchecked.append((call, obs))

    def _weak_check(self) -> tuple[bool, list[str], tuple[str, dict[str, Any]] | None]:
        issues, bad_call = [], None
        for call, obs in self.unchecked:
            spec = TOOL_SPECS[self.task.family].get(call[0])
            missing = [f for f in spec.required_fields if f not in obs] if spec else []
            if missing:
                issues.append(f"{call[0]}({call[1]}) is missing {', '.join(missing)}")
                bad_call = bad_call or call
        self.unchecked = []
        return not issues, issues, bad_call

    def complete(self, messages: list[dict[str, str]], *, seed: int) -> LLMResponse:
        last = messages[-1]["content"]
        reply: dict[str, Any] = {"thought": "", "state": {}}
        retry: tuple[str, dict[str, Any]] | None = None

        if last.startswith("Observation") and self.last_call is not None:
            obs = extract_json(last.split(":", 1)[1]) or {}
            if "VERIFIER: FAIL" in last:
                retry = self.last_call
                reply["thought"] = "The verifier rejected that observation; fetching it again."
            else:
                self._record(self.last_call, obs)
            if "CONSISTENCY CHECK REQUIRED" in last:
                consistent, issues, bad = self._weak_check()
                reply["check"] = {"consistent": consistent, "issues": issues}
                if not consistent and retry is None:
                    retry = bad
                    reply["thought"] = "An observation looks incomplete; fetching it again."

        call = retry or self._next_call()
        reply["state"] = {"value": derive_value(self.task.family, self.state)}
        if call is None:
            reply["thought"] = reply["thought"] or "All items processed."
            reply["final_answer"] = reply["state"]["value"]
        else:
            self.last_call = call
            reply["action"], reply["args"] = call[0], call[1]
            reply["thought"] = reply["thought"] or f"Next I need {call[0]}."
        text = json.dumps(reply)
        prompt_text = "".join(m["content"] for m in messages)
        return LLMResponse(
            text=text,
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens(text),
            estimated=True,
        )
