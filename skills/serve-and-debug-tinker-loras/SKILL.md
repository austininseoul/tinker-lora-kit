---
name: "serve-and-debug-tinker-loras"
description: "Configure router.config.json, run the FastAPI Multi-LoRA Hybrid Router and stdio MCP server, test checkpoints in Tinker Playground, and troubleshoot Tinker API errors (HTTP 402 storage limit, HTTP 403 User-Agent, reasoning_effort, TINKER_BASE_URL override, and tag leaks)."
---

# Serve and Debug Tinker LoRAs

Run the `tinker-lora-kit` Hybrid Router and MCP server reliably and fix common Tinker serving issues.

## Serving Setup

### Step 1: Configure `router.config.json`

Copy `router.config.example.json` to `router.config.json` and map each specialist task to its `tinker://.../sampler_weights/...` path, preset, and optional local ModernBERT detector directory.

Choose the router backend in `router.config.json` (or `ROUTER_BACKEND` in `.env`):

- `"oai"` (default): calls Tinker's OpenAI-compatible HTTP endpoint (`TINKER_OAI_BASE_URL`) with `reasoning_effort: "none"` and `User-Agent: OpenAI/Python`. Works on any CPU machine without `tinker-cookbook`.
- `"tinker_sdk"`: calls native `tinker.ServiceClient()` with `effort=0.0`. Requires `tinker` and `tinker-cookbook`.

### Step 2: Start and verify the Hybrid Router

```bash
tinker-lora serve --config ./router.config.json --host 127.0.0.1 --port 8095
curl -s http://127.0.0.1:8095/health
curl -s http://127.0.0.1:8095/tasks
```

Confirm `"ok": true`, `"tinker_api_key_configured": true`, and all expected tasks appear in `tasks`.

If restarting on Linux after killing a tmux session, verify no orphaned `uvicorn` PID is still holding port `8095` (`ss -lptn "sport = :8095"` or `lsof -i :8095`) before relaunching.

### Step 3: Wire the stdio MCP server into a frontier client

Add to `~/.claude.json`, Claude Desktop config, or `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "tinker-lora-kit": {
      "command": "/path/to/tinker-lora-kit/.venv/bin/tinker-lora",
      "args": ["mcp"],
      "env": {
        "LORA_ROUTER_URL": "http://127.0.0.1:8095"
      }
    }
  }
}
```

## Testing Live in Tinker Playground

When testing a checkpoint directly at `https://tinker.thinkingmachines.ai/playground?mode=checkpoint`:

1. Load a `sampler_weights/...` checkpoint (training `weights/` and export `external_weights/` do not run in Playground).
2. Set **Reasoning effort** to **None (`0.0`)** on `Inkling-2-Mini` LoRAs, or toggle **Reasoning effort** **Off** on Qwen LoRAs.
3. Paste the preset's exact **System prompt** from `src/tinker_lora_kit/presets.py` into the sidebar **System prompt** box.
4. Send only structured facts (`Spark:`, `Parent tweet:`, `Surface:`, etc.) in **Message**.

## Fast Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Native `tinker.ServiceClient()` fails with 404 or connection error | `TINKER_BASE_URL` was pointed at the OAI URL | Unset `TINKER_BASE_URL`; use `TINKER_OAI_BASE_URL` instead. |
| Raw Python `urllib` call to Tinker OAI returns HTTP `403` | Default Python User-Agent blocked | Send `User-Agent: OpenAI/Python`. |
| Tinker OAI returns `content: null` or slow verbose output | Reasoning tokens consumed `max_tokens` | Pass `"reasoning_effort": "none"` for `Inkling-2-Mini`, or boolean `False` for Qwen models; raise `max_tokens` when calling base models with tools. |
| Training or export returns HTTP `402` | Prepaid balance is `$0.00` or free checkpoint storage (~100 GB) is full | Check Tinker Billing balance, or delete already-downloaded remote `external_weights` staging blobs while keeping `sampler_weights`. |
| Output contains `<\|content_thinking\|>` or stray tags | Special renderer tokens not stripped | Run output through `clean_model_text()` in `router_core.py` and confirm `effort=0.0` / `reasoning_effort: "none"`. |
| Draft echoes `"remix"` or invents fake names/links | Meta-instructions in `spark` or dirty training data | Strip meta-instructions from `spark`; audit dataset for URLs/handles and re-run `tinker-lora clean`. |
