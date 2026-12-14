#!/usr/bin/env python3
"""Unified CLI for tinker-lora-kit: scan -> clean -> judge -> train -> export -> serve -> mcp."""
from __future__ import annotations

import os
import sys

from tinker_lora_kit.env_util import load_env


USAGE = """tinker-lora <command> [options]

Commands:
  scan     Scan local files or exports (Markdown, CSV, X archive, Discord, Slack, .mbox, JSONL) into raw.jsonl
  clean    Scrub raw.jsonl, tag format/length, extract Sparks, and split train.jsonl / eval.jsonl
  judge    Train a $0 local ModernBERT-base CPU judge (or score a JSONL with --score-file)
  train    Run the 3-stage Tinker LoRA trainer (SFT -> ReST -> Joint SFT -> Held-Out Eval)
  export   Download portable adapter_model.safetensors + adapter_config.json from Tinker
  serve    Start the FastAPI Multi-LoRA Hybrid Router
  mcp      Start the stdio MCP server for Claude Code, Claude Desktop, Cursor, or any MCP client
  check    Verify environment variables and optional dependencies
"""


def _run_check() -> None:
    load_env()
    print("=== tinker-lora-kit environment check ===")
    print(f"TINKER_API_KEY       : {'SET' if os.getenv('TINKER_API_KEY') else 'MISSING'}")
    print(f"OPENROUTER_API_KEY   : {'SET' if os.getenv('OPENROUTER_API_KEY') else 'not set'}")
    print(f"OPENAI_API_KEY       : {'SET' if os.getenv('OPENAI_API_KEY') else 'not set'}")
    if os.getenv("TINKER_BASE_URL"):
        print("WARNING: TINKER_BASE_URL is set! Unset it and use TINKER_OAI_BASE_URL so native tinker SDK works.")
    for pkg in ("openai", "torch", "transformers", "fastapi", "uvicorn", "tinker", "tinker_cookbook"):
        try:
            __import__(pkg)
            status = "installed"
        except ImportError:
            status = "missing (optional)"
        print(f"  {pkg:<16}: {status}")


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(USAGE)
        return

    cmd, rest = args[0], args[1:]
    if cmd == "check":
        _run_check()
    elif cmd == "scan":
        from tinker_lora_kit.scan_data import main as fn
        fn(rest)
    elif cmd == "clean":
        from tinker_lora_kit.clean_dataset import main as fn
        fn(rest)
    elif cmd == "judge":
        from tinker_lora_kit.train_local_judge import main as fn
        fn(rest)
    elif cmd == "train":
        from tinker_lora_kit.train_lora_tinker import main as fn
        fn(rest)
    elif cmd == "export":
        from tinker_lora_kit.download_weights import main as fn
        fn(rest)
    elif cmd == "serve":
        from tinker_lora_kit.hybrid_router_server import main as fn
        fn(rest)
    elif cmd == "mcp":
        from tinker_lora_kit.mcp_server import main as fn
        fn(rest)
    else:
        print(f"Unknown command: {cmd}\n\n{USAGE}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
