---
name: "train-tinker-specialist-lora"
description: "Train a $0 local ModernBERT-base CPU judge, run the 3-stage Tinker specialist LoRA training loop (SFT, ReST mining, Joint SFT, held-out eval), apply the Zero-Regression Promotion Gate, and export portable adapter_model.safetensors weights."
---

# Train Tinker Specialist LoRA

Train, grade, gate, and export a single-purpose LoRA adapter on Thinking Machines Lab's Tinker platform using `tinker-lora-kit`.

## Pre-Flight Checks

1. Run `tinker-lora check` and confirm `TINKER_API_KEY` and `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`) are set in `.env`.
2. **Never set `TINKER_BASE_URL` in `.env`.** Overriding it breaks native `tinker.ServiceClient()` training calls. Store the OpenAI-compatible inference URL in `TINKER_OAI_BASE_URL` instead.
3. For long runs over SSH, always launch inside a detached `tmux` session logging to a file so an expired SSH pipe does not orphan the run.

## Workflow

### Step 1: Train a `$0` local ModernBERT CPU judge

Generate matched frontier-model negatives on the exact same prompts as your gold dataset and fine-tune `answerdotai/ModernBERT-base` locally on CPU:

```bash
tinker-lora judge \
  --train-gold ./run_data/train.jsonl \
  --eval-gold ./run_data/eval.jsonl \
  --out-dir ./detector_v1 \
  --frontier-models "anthropic/claude-sonnet-4,openai/gpt-4.1"
```

Inspect `./detector_v1/summary.json` before training any LoRA:

- Require `best_auc_all_pct >= 90.0` and `leaks == 0`.
- Train one judge per domain (never reuse a short-tweet judge on long articles or emails).

Optional gold-set audit:

```bash
tinker-lora judge --out-dir ./detector_v1 --score-file ./run_data/train.jsonl
```

### Step 2: Run the 3-stage Tinker training loop

Executes Stage 1 Base SFT (upsampling thinner structured formats `2x`), Stage 2 format-balanced ReST mining (`4` drafts per brief filtered for cleanliness, format, length, ModernBERT score, and non-thinking fact check), Stage 3 Joint SFT on a fresh LoRA (`gold + 2x ReST winners`), and held-out evaluation on unseen `eval.jsonl`:

```bash
tinker-lora train \
  --run-name my-specialist-v1 \
  --preset social_post \
  --train ./run_data/train.jsonl \
  --eval ./run_data/eval.jsonl \
  --detector-dir ./detector_v1 \
  --out-dir ./runs/my-specialist-v1 \
  --base-model thinkingmachines/Inkling-2-Mini \
  --rank 32 \
  --epochs 3 \
  --rest-briefs 150 \
  --rest-threshold 0.78
```

When iterating on `v2+`, always pass `--compare-control ./runs/my-specialist-v1/summary.json` to run the automatic Zero-Regression Promotion Gate.

### Step 3: Enforce the Zero-Regression Promotion Gate

Inspect `./runs/<run-name>/summary.json` and manually read `5` to `10` entries in `eval_outputs.json`. Promote the checkpoint only when all checks pass:

1. `promotion_gate.promote == true` (beats or matches live control on `mean_p_human_pct` and `format_match_pct`).
2. `url_leaks == 0` and `hashtag_leaks == 0`.
3. Zero invented client names, fake numbers, repeated paragraphs, or `<|...|>` tag leaks in `eval_outputs.json`.

If a run regresses, keep the previous checkpoint live, fix the dataset or filter rule, and train the next version.

### Step 4: Export portable safetensors weights

Download `adapter_model.safetensors` and `adapter_config.json` from Tinker `external_weights` on every winning run:

```bash
tinker-lora export \
  --tinker-path "<external_path from summary.json>" \
  --out-dir ./exported-weights/my-specialist-v1
```

Verify both `adapter_config.json` and `adapter_model.safetensors` exist and are non-empty on disk. After downloading locally, you can delete old remote `external_weights` staging blobs if you hit Tinker's free storage limit (`HTTP 402`), while keeping `sampler_weights` live.

Reference: `docs/pitfall-checklist.md` in the repository root.
