#!/usr/bin/env python3
"""Example: Claude (Anthropic Messages API) calling your specialist LoRAs as a native tool.

Requires: pip install anthropic
Set ANTHROPIC_API_KEY in .env and start the router:
  tinker-lora serve --config router.config.json --port 8095
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

from dotenv import load_dotenv

load_dotenv()

ROUTER_URL = os.getenv("LORA_ROUTER_URL", "http://127.0.0.1:8095").rstrip("/")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")

SYSTEM = (
    "You are the user's reasoning assistant. Delegate voice-sensitive writing to the draft_with_lora tool. "
    "Pass ONLY concrete facts and the topic angle in 'spark' (never meta instructions). If p_human < 0.65, "
    "refine the factual spark and retry once."
)

TOOLS = [
    {
        "name": "draft_with_lora",
        "description": "Draft text in the user's real voice using a fine-tuned Tinker specialist LoRA.",
        "input_schema": {
            "type": "object",
            "required": ["task", "spark"],
            "properties": {
                "task": {"type": "string", "description": "Task name configured on the hybrid router."},
                "spark": {"type": "string", "description": "Concrete facts and angle only. No meta instructions."},
                "format": {"type": "string", "default": "arrows"},
                "length_band": {"type": "string", "default": "medium (650-1250 chars)"},
                "candidates": {"type": "integer", "default": 3},
            },
        },
    }
]


def call_router(args: dict) -> dict:
    req = urllib.request.Request(
        f"{ROUTER_URL}/route",
        data=json.dumps(args).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    import anthropic

    user_request = " ".join(sys.argv[1:]).strip() or (
        "Write a short tweet explaining that 300 clean examples beat 50,000 scraped posts when training a voice LoRA."
    )
    client = anthropic.Anthropic()
    messages: list[dict] = [{"role": "user", "content": user_request}]

    for _ in range(4):
        resp = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )
        if resp.stop_reason != "tool_use":
            for block in resp.content:
                if getattr(block, "type", "") == "text":
                    print(block.text)
            return

        messages.append({"role": "assistant", "content": resp.content})
        tool_results = []
        for block in resp.content:
            if block.type == "tool_use" and block.name == "draft_with_lora":
                result = call_router(block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps({
                        "text": result.get("text"),
                        "p_human": result.get("p_human"),
                        "clean": result.get("clean"),
                    }),
                })
        messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    main()
