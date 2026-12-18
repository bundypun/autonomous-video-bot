#!/usr/bin/env python3
"""Check that the user-local model handles OpenAI-style tool calling.

OpenCode talks to Ollama's OpenAI-compatible /v1/chat/completions endpoint and
relies on tool calls. This verifies the endpoint, the model tag, and one tool
call, all on 127.0.0.1 (CPU-only server, no cloud).
"""
from __future__ import annotations

import json
import os
import sys

import httpx

BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:30b-a3b-instruct-2507-q4_K_M")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_render_status",
            "description": "Return how many shots of a work have been rendered.",
            "parameters": {
                "type": "object",
                "properties": {"work": {"type": "string"}},
                "required": ["work"],
            },
        },
    }
]


def main() -> int:
    with httpx.Client(base_url=BASE, timeout=600.0) as c:
        tags = c.get("/api/tags").json()
        names = [m["name"] for m in tags.get("models", [])]
        print("installed:", names)
        if MODEL not in names:
            print(f"FAIL: {MODEL} not in /api/tags")
            return 1
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": "Check the render status for faith_03_obey using the tool, then say done.",
                    }
                ],
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0,
                "stream": False,
            },
        )
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        print("finish_reason:", data["choices"][0].get("finish_reason"))
        print("content:", (msg.get("content") or "")[:200])
        for call in calls:
            print("tool_call:", call["function"]["name"], call["function"].get("arguments"))
        if not calls:
            print("FAIL: model did not emit a tool call")
            return 1
        print("OK: OpenAI-compatible tool call works")
        return 0


if __name__ == "__main__":
    sys.exit(main())
