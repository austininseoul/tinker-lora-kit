---
name: "use-lora-as-frontier-tool"
description: "Orchestrate fine-tuned Tinker specialist LoRAs as narrow execution tools from a frontier LLM via MCP (draft_with_lora, list_lora_specialists, score_drafts) or the local Hybrid Router (/route, /score). Use whenever a frontier agent needs to write social posts, X replies, Slack/Discord comms, or SaaS copy in a user's trained voice."
---

# Use LoRAs as Frontier LLM Tools

Delegate voice-sensitive or format-strict writing from a frontier reasoning model to fine-tuned specialist LoRAs through `tinker-lora-kit`.

## Core Rule: LoRAs Are Tools, Not Instruction-Takers

Split the work cleanly between the two models:

- **Frontier LLM (you):** Talk to the user, read files or threads, do research, decide what to say, strip meta-language, and assemble clean concrete facts.
- **Specialist LoRA (the tool):** Render those concrete facts in the user's real voice, rhythm, and format without AI writing clichés.

Never ask a LoRA to follow editing commands, meta-framing, or multi-step reasoning.

## Workflow

### Step 1: Discover configured specialists

Call `list_lora_specialists` (MCP) or `GET /tasks` on `LORA_ROUTER_URL` (default `http://127.0.0.1:8095`) to see exact task names, presets, and which tasks have a local ModernBERT judge attached.

Pick the single narrow task that matches the output channel (`short_tweet`, `linkedin`, `x_reply`, `comms`, `saas_copy`). Do not force one task to write another channel's format.

### Step 2: Distill a clean factual `spark`

Before calling `draft_with_lora` (or `POST /route`), rewrite the user's request into raw facts only:

- **Good `spark`:** `"3 reasons we replaced one giant prompt with 5 specialist LoRAs: consistent voice across formats, under $2 training cost on Tinker, and zero AI clichés after ModernBERT reranking."`
- **Bad `spark`:** `"Remix this outlier post 20% in my voice and make it punchy with greentext format."`

Never put these inside `spark`:
- `"remix"`, `"rewrite this"`, `"write me a tweet about"`, `"change 20%"`, `"in my voice"`, `"make it sound human"`, or inline format instructions like `"Format: greentext"`.
- Invented metrics, fake client names, or unverified claims.

For channel-specific presets, populate the structured fields instead of stuffing everything into `spark`:
- `x_reply`: pass `parent_tweet` plus optional terse `angle`.
- `comms`: pass recent chat snippet in `context` and the factual goal in `spark`.

### Step 3: Call the specialist with best-of-N reranking

Call `draft_with_lora` with `candidates: 3` (and `min_p_human: 0.65` when a judge is active):

```json
{
  "task": "linkedin",
  "style": "tactical_playbook",
  "format": "arrows",
  "length_band": "medium (650-1250 chars)",
  "spark": "5 concrete rules for cutting losing ad sets before they burn budget: spend rank, checkout cost, frequency, booked calls, and 3-second hook rate",
  "candidates": 3,
  "min_p_human": 0.65
}
```

### Step 4: Verify before returning to the user

Inspect the returned JSON (`text`, `p_human`, `clean`, `format_match`, `warnings`):

1. If `warnings` flags meta-instructions, strip them from `spark` and call again.
2. If `clean` is `false` or `p_human < 0.65` (on judged tasks), tighten the facts in `spark` and retry once.
3. Preserve the LoRA's voice when presenting the draft. Do not "polish" the draft back into frontier-model prose, or you undo the LoRA's value.
4. Only make minimal factual fixes if a number or name drifted from the source facts.
