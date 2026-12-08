"""Minimal OpenAI-compatible chat client (stdlib only).

Works with any server exposing /v1/chat/completions: a vLLM container on
Nosana, Moonshot/Kimi, OpenRouter, Together, or OpenAI itself.

    MGA_BASE_URL=https://<nosana-node>/v1 MGA_MODEL=Qwen/Qwen2.5-32B-Instruct mga run ...
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol


class ChatClient(Protocol):
    model: str

    def complete(self, messages: list[dict], *, temperature: float, seed: int | None, max_tokens: int) -> "Completion": ...


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class OpenAICompatClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 timeout: float = 600, retries: int = 4):
        self.base_url = (base_url or os.environ.get("MGA_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("MGA_API_KEY", "")
        self.model = model or os.environ.get("MGA_MODEL", "")
        if not self.model:
            raise ValueError("set MGA_MODEL or pass model=")
        self.timeout, self.retries = timeout, retries

    def complete(self, messages, *, temperature=0.7, seed=None, max_tokens=2048) -> Completion:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
        )
        delay = 2.0
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                usage = data.get("usage") or {}
                return Completion(
                    text=data["choices"][0]["message"]["content"] or "",
                    input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0),
                    latency_s=time.time() - t0,
                )
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}") from e
            except (urllib.error.URLError, TimeoutError):
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise RuntimeError("unreachable")


class MockClient:
    """Deterministic stand-in for tests: `fn(messages, seed) -> text`."""

    def __init__(self, fn: Callable[[list[dict], int | None], str], model: str = "mock"):
        self.fn, self.model = fn, model
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, temperature=0.7, seed=None, max_tokens=2048) -> Completion:
        self.calls.append(messages)
        return Completion(text=self.fn(messages, seed))

