# tinker-lora-kit

End-to-end toolkit to go from **your own raw writing** to **fine-tuned specialist LoRAs on Tinker** (no local GPU required) and wire them directly into **your frontier LLMs** (Claude Code, Claude Desktop, Cursor, OpenAI, Anthropic, or Node/Bun) as narrow execution tools.

## Why This Exists

Frontier models are great at reasoning, planning, and handling messy context, but they default to recognizable AI writing tropes even with huge style prompts. Small specialist LoRAs (`thinkingmachines/Inkling-2-Mini`, LoRA `rank=32`) are bad at open-ended instruction-following, but they lock tightly onto one voice, format, or JSON contract for ~$1 to $2 of training compute.

Pair them:

```
You (messy request)
  │
  ▼
Frontier LLM (Claude / GPT / Gemini)  ──► reasons, reads context, extracts concrete facts
  │
  │  MCP / tool call: draft_with_lora(task="linkedin", spark="<concrete facts only>")
  ▼
Hybrid Multi-LoRA Router (CPU FastAPI) ──► calls specialist LoRA on Tinker (N=3 candidates)
  │                                    ──► scores locally with $0 ModernBERT CPU judge
  │                                    ──► enforces format/length/zero-leak rules
  ▼
Clean draft in your real voice
```

**Core rule:** LoRAs are tools, not instruction-takers. Give the LoRA concrete facts and the topic angle only. Never pass meta-editing commands like "remix 20%" or "write a tweet about this".

---

## Features

- **Step 0 — Personal Data Scanners (`tinker-lora scan`):** Auto-scan your own Markdown/Obsidian notes, LinkedIn `Shares.csv`, X/Twitter archive (`tweets.js`), Discord JSON exports, Slack exports, Gmail/Apple Mail `.mbox` sent-mail archives, or generic JSONL into one clean `raw.jsonl`.
- **Step 1 — Data Hygiene & Spark Extraction (`tinker-lora clean`):** Strips URLs (`https://`, `lnkd.in`, `bit.ly`, `t.co`), `#hashtags`, unprompted `@handles`, invisible Unicode spacers, keycap emojis, closer CTA bait, and AI slop. Tags format and length bands, extracts terse factual Sparks, and creates a leak-free stratified `train.jsonl` / `eval.jsonl` split.
- **Step 2 — `$0` Local CPU Judge (`tinker-lora judge`):** Generates matched frontier-model negatives on identical prompts and fine-tunes `answerdotai/ModernBERT-base` locally on CPU (no GPU needed, pure-Python ROC-AUC).
- **Step 3 — 3-Stage Tinker LoRA Trainer (`tinker-lora train`):** Stage 1 Base SFT -> Stage 2 ReST Mining (4 drafts/brief + hard filters + ModernBERT judge + non-thinking fact check) -> Stage 3 Joint SFT -> Held-out unseen eval + Zero-Regression Promotion Gate.
- **Step 4 — Own Your Weights (`tinker-lora export`):** Downloads `adapter_model.safetensors` and `adapter_config.json` locally from Tinker `external_weights` so you can self-host anytime.
- **Step 5 — Multi-LoRA Hybrid Router (`tinker-lora serve`):** Lightweight CPU FastAPI server serving N specialist LoRAs behind `POST /route` and `POST /score` with best-of-N reranking (works via Tinker's OpenAI-compatible HTTP endpoint or native Tinker SDK).
- **Step 6 — Frontier LLM Integrations (`tinker-lora mcp` + `integrations/`):** Built-in stdio **MCP server** for Claude Code, Claude Desktop, and Cursor, plus drop-in OpenAI, Anthropic, and Node/Bun tool-calling adapters.

---

## Installation

Python 3.11+ required.

```bash
git clone https://github.com/austininseoul/tinker-lora-kit.git
cd tinker-lora-kit
python3 -m venv .venv
source .venv/bin/activate

# Install everything (or pick extras: .[clean], .[judge], .[train], .[serve])
pip install -e ".[all]"

cp .env.example .env
# Edit .env with your TINKER_API_KEY and OPENROUTER_API_KEY (or OPENAI_API_KEY)
tinker-lora check
```

> **Important:** Do **not** set `TINKER_BASE_URL` in `.env`. Overriding it breaks native `tinker.ServiceClient()` training calls. Use `TINKER_OAI_BASE_URL` for OpenAI-compatible HTTP inference instead.

---

## End-to-End Quickstart

### Step 0: Scan your own data into `raw.jsonl`

Point `scan` at a folder of mixed exports (`auto`) or a specific source:

```bash
# Auto-detect every supported export inside a folder
tinker-lora scan --source auto --path ./my-exports --out ./raw.jsonl

# Or target a specific platform export:
tinker-lora scan --source x-archive --path ./twitter-archive/data/tweets.js --out ./raw_x.jsonl
tinker-lora scan --source csv       --path ./linkedin-export/Shares.csv --text-col ShareCommentary --out ./raw_li.jsonl
tinker-lora scan --source markdown  --path ./obsidian-vault/Published --out ./raw_notes.jsonl
tinker-lora scan --source discord   --path ./discord-exports --author "yourname" --include-context --out ./raw_discord.jsonl
tinker-lora scan --source slack     --path ./slack-export --author "U012345" --include-context --out ./raw_slack.jsonl
tinker-lora scan --source mbox      --path ./Sent.mbox --from-email "you@domain.com" --out ./raw_email.jsonl
```

Want to try the full pipeline immediately without your own exports?
- **Full public demo dataset (336 real scrubbed YouTube comments):** [`examples/youtube_comments_demo/raw.jsonl`](examples/youtube_comments_demo/README.md) — ready for `clean --eval-count 30`, `judge`, and `train` out of the box.
- **Tiny 8-row smoke test:** `examples/sample_raw.jsonl`.

### Step 1: Clean, scrub, and extract factual Sparks

```bash
tinker-lora clean \
  --input ./raw.jsonl \
  --out-dir ./run_data \
  --preset social_post \
  --eval-count 30 \
  --min-chars 180 \
  --max-chars 2400
```

Offline smoke test (no API key needed):

```bash
tinker-lora clean \
  --input ./examples/sample_raw.jsonl \
  --out-dir ./run_data \
  --heuristic-sparks \
  --eval-count 2
```

Available presets: `social_post`, `short_tweet`, `x_reply`, `comms`, `saas_copy`, `article_outline`.

### Step 2: Train a `$0` local ModernBERT CPU judge

```bash
tinker-lora judge \
  --train-gold ./run_data/train.jsonl \
  --eval-gold ./run_data/eval.jsonl \
  --out-dir ./detector_v1 \
  --frontier-models "anthropic/claude-sonnet-4,openai/gpt-4.1"
```

Check `./detector_v1/summary.json` and confirm held-out `best_auc_all_pct >= 90` and `leaks == 0`.

### Step 3: Train your specialist LoRA on Tinker (~$1 to $2)

```bash
tinker-lora train \
  --run-name my-voice-v1 \
  --preset social_post \
  --train ./run_data/train.jsonl \
  --eval ./run_data/eval.jsonl \
  --detector-dir ./detector_v1 \
  --out-dir ./runs/my-voice-v1 \
  --base-model thinkingmachines/Inkling-2-Mini \
  --rank 32 \
  --epochs 3 \
  --rest-briefs 150 \
  --rest-threshold 0.78
```

When training `v2`, pass `--compare-control ./runs/my-voice-v1/summary.json` to run the automatic **Zero-Regression Promotion Gate**.

### Step 4: Download portable safetensors weights

```bash
tinker-lora export \
  --tinker-path "tinker://<run-id>:train:1/external_weights/my-voice-v1-final-ext" \
  --out-dir ./exported-weights/my-voice-v1
```

### Step 5: Serve multiple specialists behind one Hybrid Router

Copy `router.config.example.json` to `router.config.json`, fill in your `sampler_weights` paths, and start the router:

```bash
cp router.config.example.json router.config.json
tinker-lora serve --config ./router.config.json --host 127.0.0.1 --port 8095
```

Test it:

```bash
curl -s http://127.0.0.1:8095/route \
  -H "Content-Type: application/json" \
  -d '{
    "task": "linkedin",
    "style": "tactical_playbook",
    "format": "arrows",
    "length_band": "medium (650-1250 chars)",
    "spark": "5 rules for cutting losing ad sets before they burn budget: spend rank, checkout cost, frequency, booked calls, and 3-second hook rate",
    "candidates": 3
  }'
```

### Step 6: Wire your LoRAs into your frontier LLMs

#### Option A: MCP Server (Claude Code, Claude Desktop, Cursor, Windsurf)

Add this entry to your MCP config (`~/.claude.json`, Claude Desktop config, or Cursor `.cursor/mcp.json`):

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

Your frontier agent now gets three native tools:
- `list_lora_specialists` — discovers available specialist tasks and presets
- `draft_with_lora` — generates N candidates, ranks with your local judge, warns on meta-instructions, and auto-retries once if `p_human` is low
- `score_drafts` — scores any text against your local ModernBERT judge

#### Option B: SDK Tool Calling (OpenAI, OpenRouter, Anthropic, Node/Bun)

- **OpenAI / OpenRouter:** `python integrations/openai_tool_example.py "Your request..."`
- **Anthropic Claude:** `python integrations/anthropic_tool_example.py "Your request..."`
- **Node / Bun:** import `draftWithLora` or `callTinkerCheckpointDirect` from `integrations/client.mjs`

#### Option C: Agent Skills (`skills/`)

Install the 4 bundled `SKILL.md` skills into Claude Code, Codex, Cursor, or Aside so your coding/reasoning agent knows the full workflow and never misuses a LoRA as an instruction-taker:

| Skill | What it teaches your agent |
|---|---|
| [`skills/scan-and-clean-lora-data`](skills/scan-and-clean-lora-data/SKILL.md) | Scan personal exports (Markdown, LinkedIn CSV, X archive, Discord, Slack, `.mbox`), scrub leaks, extract factual Sparks, and split `train.jsonl` / `eval.jsonl`. |
| [`skills/train-tinker-specialist-lora`](skills/train-tinker-specialist-lora/SKILL.md) | Train a `$0` local ModernBERT CPU judge, run the 3-stage Tinker trainer (SFT -> ReST -> Joint SFT), enforce the Zero-Regression Gate, and export `safetensors`. |
| [`skills/use-lora-as-frontier-tool`](skills/use-lora-as-frontier-tool/SKILL.md) | Call your trained LoRAs from a frontier LLM via MCP or `/route` using concrete facts only, score checks, and automatic retry. |
| [`skills/serve-and-debug-tinker-loras`](skills/serve-and-debug-tinker-loras/SKILL.md) | Configure `router.config.json`, run `serve` and `mcp`, test in Tinker Playground (`Reasoning effort = None`), and fix common Tinker API errors. |

Copy `skills/*` into your agent's skills directory (for example `~/.claude/skills/` or `<aside-account>/skills/user/`), or install with:

```bash
npx skills add austininseoul/tinker-lora-kit
```

---

## Testing Your LoRAs in Tinker Playground

See [`docs/tinker-playground.md`](docs/tinker-playground.md) for the exact 4-step Playground setup (always set **Reasoning effort** to **None (`0.0`)** on `Inkling-2-Mini` LoRAs and paste your preset's System prompt).

## Additional Docs

- [`docs/data-schema.md`](docs/data-schema.md) — Export guides, JSONL schema, and Spark writing rules
- [`docs/pitfall-checklist.md`](docs/pitfall-checklist.md) — Hard-won Tinker SDK, data-leak, and evaluation traps
- [`docs/tinker-playground.md`](docs/tinker-playground.md) — Running checkpoints live in Tinker's web Playground

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT
