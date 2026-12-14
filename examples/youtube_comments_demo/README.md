# Public Demo Dataset: YouTube Comments (`raw.jsonl`)

A ready-to-run public dataset of **336 real, scrubbed, anonymized public top-level YouTube comments** collected from 31 popular tech, AI, engineering, science, and startup videos.

Use this dataset to test the full `tinker-lora-kit` pipeline (`scan` -> `clean` -> `judge` -> `train`) end to end without exporting personal data first.

## Dataset Summary

- **Rows:** `336` deduplicated comments (`180` to `1,365` chars, median `283` chars)
- **Source channels (31 videos):** Andrej Karpathy (`62`), 3Blue1Brown (`58`), Veritasium (`51`), ThePrimeagen (`48`), Lex Fridman (`32`), Fireship (`27`), Y Combinator (`22`), Computerphile (`18`), ThePrimeagenHighlights (`18`)
- **Hygiene & Privacy:** Author names and `@handles` are omitted, and URLs, hashtags, promo spam, chapter-timestamp lists, emails, phone numbers, and AI slop patterns are scrubbed out.
- **Fields:** `id`, `source`, `video_id`, `video_title`, `channel`, `like_count`, `context`, `parent_tweet`, `text`

Because each row includes `context` and `parent_tweet` (the source video title and channel), the same file works with `x_reply`, `comms`, `short_tweet`, or `social_post` presets.

## Try the Full Pipeline

### 1. Verify scan compatibility (`--dry-run`)

```bash
tinker-lora scan --source jsonl --path ./examples/youtube_comments_demo/raw.jsonl --dry-run
```

### 2. Clean, extract Sparks, and split `train.jsonl` / `eval.jsonl`

Offline test (no API key required):

```bash
tinker-lora clean \
  --input ./examples/youtube_comments_demo/raw.jsonl \
  --out-dir ./demo_run_data \
  --preset x_reply \
  --eval-count 30 \
  --heuristic-sparks
```

With real LLM Spark extraction (requires `OPENROUTER_API_KEY` or `OPENAI_API_KEY`):

```bash
tinker-lora clean \
  --input ./examples/youtube_comments_demo/raw.jsonl \
  --out-dir ./demo_run_data \
  --preset x_reply \
  --eval-count 30
```

This creates `306` training rows (`train.jsonl`), `30` held-out evaluation rows (`eval.jsonl`), and `stats.json`.

### 3. Train a `$0` local ModernBERT CPU judge

```bash
tinker-lora judge \
  --train-gold ./demo_run_data/train.jsonl \
  --eval-gold ./demo_run_data/eval.jsonl \
  --out-dir ./demo_detector_v1 \
  --frontier-models "anthropic/claude-sonnet-4,openai/gpt-4.1"
```

### 4. Train a specialist LoRA on Tinker (`~$1` to `$2`)

```bash
tinker-lora train \
  --run-name yt-comment-demo-v1 \
  --preset x_reply \
  --train ./demo_run_data/train.jsonl \
  --eval ./demo_run_data/eval.jsonl \
  --detector-dir ./demo_detector_v1 \
  --out-dir ./runs/yt-comment-demo-v1 \
  --base-model thinkingmachines/Inkling-2-Mini \
  --rank 32 \
  --epochs 3 \
  --rest-briefs 150 \
  --rest-threshold 0.78
```
