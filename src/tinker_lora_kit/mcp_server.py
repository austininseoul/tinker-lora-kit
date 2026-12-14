#!/usr/bin/env python3
"""Step 6: Zero-bloat stdio MCP Server so Claude Code, Claude Desktop, Cursor, or any MCP host can call your LoRAs as tools.

Architecture principle:
  Frontier LLM = Brain (reasons, reads context, extracts concrete facts).
  Specialist LoRA = Voice/Format Execution Tool (renders facts in your voice without AI slop).
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Any

from tinker_lora_kit.env_util import load_env

load_env()

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "tinker-lora-kit", "version": "0.1.0"}

META_INSTRUCTION_RE = re.compile(
    r"\b(remix|rewrite this|write me a|make it sound|change \d+%|20% changed|in my voice|format:\s*greentext)\b",
    re.I,
)

TOOLS = [
    {
        "name": "list_lora_specialists",
        "description": (
            "List all configured specialist LoRAs available on the local Hybrid Router, including their task names, "
            "presets, and whether a local ModernBERT human-voice judge is attached."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "draft_with_lora",
        "description": (
            "Call a fine-tuned specialist LoRA to write in the user's real voice. "
            "IMPORTANT: LoRAs are narrow execution tools, not instruction-takers. Put ONLY concrete facts, numbers, "
            "and the core angle in 'spark'. Never pass meta instructions like 'remix this', 'write a tweet about', "
            "or 'change 20%'. Generates multiple candidates, ranks them with the local human-voice judge, and retries "
            "once automatically if p_human is below min_p_human."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["task", "spark"],
            "properties": {
                "task": {"type": "string", "description": "Specialist task name from list_lora_specialists (e.g. short_tweet, linkedin, x_reply, comms, saas_copy)."},
                "spark": {"type": "string", "description": "Terse factual brief containing only concrete facts, numbers, and the point to make."},
                "style": {"type": "string", "default": "tactical_playbook", "description": "Post style for social_post tasks (tactical_playbook, teardown_audit, data_study, build_log, contrarian_take)."},
                "format": {"type": "string", "default": "arrows", "description": "Output format (arrows, bullets, numbered, stacked_beats, dense_paragraphs, casual)."},
                "length_band": {"type": "string", "default": "medium (650-1250 chars)", "description": "Target length band."},
                "parent_tweet": {"type": "string", "default": "", "description": "Required when task uses the x_reply preset."},
                "angle": {"type": "string", "default": "", "description": "Optional reaction angle for x_reply."},
                "context": {"type": "string", "default": "", "description": "Recent Slack/Discord chat snippet for comms tasks."},
                "candidates": {"type": "integer", "default": 3, "minimum": 1, "maximum": 6},
                "min_p_human": {"type": "number", "default": 0.65, "description": "Retry once if the winning candidate scores below this threshold when a judge is active."},
            },
        },
    },
    {
        "name": "score_drafts",
        "description": "Score one or more candidate texts against the local ModernBERT human-voice judge for a configured task.",
        "inputSchema": {
            "type": "object",
            "required": ["task", "texts"],
            "properties": {
                "task": {"type": "string"},
                "texts": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            },
        },
    },
]


def _router_url() -> str:
    return os.getenv("LORA_ROUTER_URL", "http://127.0.0.1:8095").rstrip("/")


def _http_json(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{_router_url()}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "list_lora_specialists":
        return _http_json("GET", "/tasks")

    if name == "score_drafts":
        return _http_json("POST", "/score", {"task": arguments["task"], "texts": arguments["texts"]})

    if name == "draft_with_lora":
        spark = str(arguments.get("spark", "")).strip()
        warnings: list[str] = []
        if META_INSTRUCTION_RE.search(spark):
            warnings.append(
                "Warning: 'spark' appears to contain meta-instructions. Strip editing commands and pass only concrete facts."
            )
        min_p = float(arguments.get("min_p_human", 0.65))
        body = {k: v for k, v in arguments.items() if k != "min_p_human"}
        best = _http_json("POST", "/route", body)
        if best.get("p_human", 1.0) < min_p and best.get("p_human") != 0.5:
            retry = _http_json("POST", "/route", body)
            if retry.get("p_human", 0.0) > best.get("p_human", 0.0):
                best = retry
                best["retried"] = True
        if warnings:
            best["warnings"] = warnings
        return best

    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return the response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        params = msg.get("params") or {}
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            result = handle_tool_call(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error calling {tool_name}: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main(argv: list[str] | None = None) -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_rpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
