#!/usr/bin/env python3
"""Example: Frontier LLM (OpenAI / OpenRouter / Tinker base model) calling your specialist LoRAs as a function tool.

Run the router first:
  tinker-lora serve --config router.config.json --port 8095
Then run:
  python integrations/openai_tool_example.py "Draft a LinkedIn post about why small LoRAs beat mega-prompts"
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

ROUTER_URL = os.getenv("LORA_ROUTER_URL", "http://127.0.0.1:8095").rstrip("/")
ORCHESTRATOR_MODEL = os.getenv("ORCHESTRATOR_MODEL", "openai/gpt-4.1")

ORCHESTRATOR_SYSTEM = (
    "You are a frontier reasoning assistant. You have access to the user's fine-tuned writing LoRAs through "
    "the draft_with_lora tool. Never write social posts, replies, or client messages yourself when a specialist "
    "LoRA exists. First distill ONLY concrete facts and the topic angle into 'spark' (never include meta instructions "
    "like 'remix', 'write a tweet about', or 'make it punchy'). Then call draft_with_lora, check p_human, and return "
    "the winning draft directly."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "draft_with_lora",
            "description": "Call a fine-tuned specialist LoRA via the local hybrid router using concrete facts only.",
            "parameters": {
                "type": "object",
                "required": ["task", "spark"],
                "properties": {
                    "task": {"type": "string", "description": "Specialist task name (e.g. short_tweet, linkedin, x_reply, comms, saas_copy)."},
                    "spark": {"type": "string", "description": "Terse factual brief containing only concrete facts and the core angle."},
                    "format": {"type": "string", "enum": ["arrows", "bullets", "numbered", "stacked_beats", "dense_paragraphs", "casual"], "default": "arrows"},
                    "length_band": {"type": "string", "default": "medium (650-1250 chars)"},
                    "candidates": {"type": "integer", "default": 3},
                },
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
    user_request = " ".join(sys.argv[1:]).strip() or (
        "Turn this note into a LinkedIn post with arrows: we replaced one 2,000-word prompt with 5 tiny specialist "
        "LoRAs trained on our real writing. Output stopped sounding like AI and costs under $2 to train."
    )

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY.")
    base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
    client = OpenAI(api_key=api_key, base_url=base_url)

    messages: list[dict] = [
        {"role": "system", "content": ORCHESTRATOR_SYSTEM},
        {"role": "user", "content": user_request},
    ]

    for _ in range(4):
        resp = client.chat.completions.create(
            model=ORCHESTRATOR_MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=1200,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            print(msg.content or "")
            return
        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = call_router(args)
            print(f"[tool draft_with_lora] task={args.get('task')} p_human={result.get('p_human')} clean={result.get('clean')}", file=sys.stderr)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps({
                    "text": result.get("text"),
                    "p_human": result.get("p_human"),
                    "format_match": result.get("format_match"),
                    "clean": result.get("clean"),
                }),
            })


if __name__ == "__main__":
    main()
