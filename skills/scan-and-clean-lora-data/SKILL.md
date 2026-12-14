---
name: "scan-and-clean-lora-data"
description: "Scan local writing files and platform exports (Markdown, Obsidian, LinkedIn CSV, X archive tweets.js, Discord JSON, Slack JSON, Gmail/Apple Mail mbox, JSONL), scrub leaks and AI slop, extract factual Sparks, and build leak-free train.jsonl and eval.jsonl datasets for Tinker LoRA fine-tuning."
---

# Scan and Clean LoRA Data

Build a clean, leak-free `train.jsonl` and `eval.jsonl` dataset from raw personal writing or platform exports using `tinker-lora-kit`.

## Core Hygiene Rules

1. **Clean data beats volume.** Aim for `200` to `500` clean examples you would publish under your own name rather than thousands of noisy scrapes.
2. **One task per dataset.** Never mix short tweets, long articles, and Slack replies into one LoRA dataset. Train separate specialist adapters instead.
3. **Eliminate silent leaks before training.** Strip all URLs (`https://`, `lnkd.in`, `bit.ly`, `t.co`), `#hashtags`, unprompted `@handles`, invisible Unicode spacers (`\u3164`, `\u200b` to `\u200d`, `\ufeff`), keycap emojis, and closer CTA bait (`"DM me..."`, `"link in the comments"`, `"Found this useful?"`).
4. **Keep Sparks strictly factual.** Sparks must be `15` to `40` words containing concrete points, numbers, and lessons without copying signature phrasing or adding meta-editing commands.
5. **Freeze `eval.jsonl` early.** Carve out `20` to `40` held-out examples stratified by format before training any judge or LoRA, and keep that same `eval.jsonl` across `v1`, `v2`, and `v3`.

## Workflow

### Step 1: Scan raw exports into `raw.jsonl`

Run `tinker-lora scan` with `--dry-run` first to verify counts by source, then write `raw.jsonl`:

```bash
# Auto-detect mixed files inside one folder
tinker-lora scan --source auto --path ./my-exports --dry-run
tinker-lora scan --source auto --path ./my-exports --out ./raw.jsonl
```

Platform-specific commands:

```bash
# X / Twitter official archive (excludes retweets and @replies by default)
tinker-lora scan --source x-archive --path ./twitter-archive/data/tweets.js --out ./raw_x.jsonl

# LinkedIn Posts / Shares CSV
tinker-lora scan --source csv --path ./linkedin-export/Shares.csv --text-col ShareCommentary --out ./raw_li.jsonl

# Obsidian / Substack / local notes
tinker-lora scan --source markdown --path ./notes --out ./raw_notes.jsonl

# Discord or Slack exports (always filter to the target author; add --include-context for comms LoRAs)
tinker-lora scan --source discord --path ./discord-exports --author "yourname" --include-context --out ./raw_discord.jsonl
tinker-lora scan --source slack --path ./slack-export --author "U012345" --include-context --out ./raw_slack.jsonl

# Gmail Takeout or Apple Mail .mbox (strips quoted reply chains and signatures)
tinker-lora scan --source mbox --path ./Sent.mbox --from-email "you@domain.com" --out ./raw_email.jsonl
```

### Step 2: Scrub, tag formats, extract Sparks, and split train/eval

Pick the preset matching the target LoRA (`social_post`, `short_tweet`, `x_reply`, `comms`, `saas_copy`, or `article_outline`):

```bash
tinker-lora clean \
  --input ./raw.jsonl \
  --out-dir ./run_data \
  --preset social_post \
  --eval-count 30 \
  --min-chars 180 \
  --max-chars 2400
```

Use a fast non-thinking Spark model (`--spark-model openai/gpt-4.1-mini`). For offline smoke tests without API keys, pass `--heuristic-sparks`.

### Step 3: Verify `stats.json` and spot-check outputs

Read `./run_data/stats.json` and inspect `5` random lines of `train.jsonl` and `eval.jsonl`:

- Confirm zero overlap between `train.jsonl` and `eval.jsonl` IDs or text prefixes.
- Confirm `format` buckets (`arrows`, `bullets`, `numbered`, `stacked_beats`, `dense_paragraphs`) are not severely skewed (at least `15` to `20` examples per active format).
- Confirm `user_prompt` contains concrete facts only and `text` has zero URLs, hashtags, or stray `@handles`.

Reference: `docs/data-schema.md` in the repository root.
