#!/usr/bin/env python3
"""Smoke-test the user-local Ollama model (CPU-only, no cloud).

Usage:
  OLLAMA_BASE_URL=http://127.0.0.1:11435 \
  .venv/bin/python scripts/local_llm_smoke.py

Checks /api/version, then asks for strict Traditional-Chinese JSON.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ollama_client import OllamaClient, OllamaError  # noqa: E402

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:30b-a3b-instruct-2507-q4_K_M")


async def main() -> int:
    client = OllamaClient(base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435"))
    print("health:", await client.health())
    try:
        data = await client.generate_json(
            model=MODEL,
            system=(
                "你是本地影片企劃助手。只輸出嚴格 JSON，不要 markdown，不要解釋。"
                "所有文字使用繁體中文。"
            ),
            prompt=(
                "為一部 45 秒的每日靈修短片寫 3 個鏡頭標題。"
                '輸出 JSON: {"title": "...", "shots": ["...", "...", "..."]}。'
                "主題：在困難中仍然分享。"
            ),
            temperature=0.3,
            num_ctx=4096,
            num_gpu=0,
            keep_alive="0s",
        )
        print(json.dumps(data, ensure_ascii=False, indent=2))
        assert isinstance(data, dict) and len(data.get("shots", [])) == 3
        print("OK: strict JSON returned")
        return 0
    except OllamaError as exc:
        print("FAILED:", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
