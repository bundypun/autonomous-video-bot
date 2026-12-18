"""Minimal async client for a LOCAL Ollama server. No cloud. No external tokens.

Ollama exposes a local HTTP API at http://127.0.0.1:11434 by default.
We call /api/generate. We never send data to any cloud LLM.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, List, Optional

import httpx


class OllamaError(RuntimeError):
    """Raised when the local Ollama call fails or returns unusable output."""


def _b64_image(path: str) -> str:
    import base64

    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def _balanced_spans(s: str, opener: str, closer: str):
    """Yield (start, end) for each balanced opener..closer span."""
    start = None
    depth = 0
    for i, ch in enumerate(s):
        if ch == opener:
            if depth == 0:
                start = i
            depth += 1
        elif ch == closer and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield (start, i + 1)
                start = None


def extract_json(text: str) -> Any:
    """Best-effort strict JSON extraction from a model response.

    Handles ```json fences, surrounding prose, and thinking models that emit
    <think>...</think> / <thinking>...</thinking> before the JSON. Prefers the
    LAST balanced JSON object/array. Raises OllamaError.
    """
    if text is None:
        raise OllamaError("Empty model response")
    s = text.strip()
    s = _THINK_RE.sub("", s).strip()           # drop thinking blocks
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # collect balanced spans; try last first
    for opener, closer in (("{", "}"), ("[", "]")):
        spans = list(_balanced_spans(s, opener, closer))
        for start, end in reversed(spans):
            try:
                return json.loads(s[start:end])
            except json.JSONDecodeError:
                continue
    raise OllamaError(f"Could not parse strict JSON from model output:\n{text[:2000]}")


class OllamaClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 600.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        self.timeout = timeout

    async def generate(
        self,
        *,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        images: Optional[List[str]] = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        num_ctx: int = 8192,
        think: bool = False,
        num_gpu: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> str:
        """POST /api/generate (non-streaming). Returns raw response text.

        think=False disables thinking on reasoning models (e.g. qwen3) so strict
        JSON mode returns real JSON instead of an empty object / <think> blocks.

        Shared-GPU coordination:
          num_gpu=0   -> run THIS request on CPU only (does not contend for VRAM).
          keep_alive  -> e.g. "0s" unload model immediately after; "5m" default.
        We never restart or reconfigure the shared Ollama server.
        """
        options: dict[str, Any] = {"temperature": temperature, "num_ctx": num_ctx}
        if num_gpu is not None:
            options["num_gpu"] = num_gpu
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": think,
            "options": options,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if system:
            payload["system"] = system
        if images:
            payload["images"] = [_b64_image(p) for p in images]
        if json_mode:
            payload["format"] = "json"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as e:
            raise OllamaError(
                f"Local Ollama request failed at {self.base_url} "
                f"(model={model!r}): {e}. Is `ollama serve` running and the "
                f"model pulled? `ollama list`."
            ) from e
        except json.JSONDecodeError as e:
            raise OllamaError(f"Ollama returned non-JSON transport body: {e}") from e

        out = data.get("response", "")
        if not isinstance(out, str):
            raise OllamaError(f"Unexpected Ollama 'response' field: {type(out)}")
        return out

    async def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        images: Optional[List[str]] = None,
        temperature: float = 0.2,
        num_ctx: int = 8192,
        num_gpu: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> Any:
        raw = await self.generate(
            model=model,
            prompt=prompt,
            system=system,
            images=images,
            json_mode=True,
            temperature=temperature,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            keep_alive=keep_alive,
        )
        return extract_json(raw)

    async def health(self) -> bool:
        """True if local Ollama answers /api/version."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/api/version")
                return r.status_code == 200
        except httpx.HTTPError:
            return False
