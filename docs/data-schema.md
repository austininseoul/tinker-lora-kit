# Dataset Schema, Personal Data Exports, and Spark Rules

## How to Export Your Own Writing

`tinker-lora scan` turns raw local exports into a clean `raw.jsonl` file:

| Platform | How to get your data | Scanner command |
|---|---|---|
| **X / Twitter** | Settings -> Your account -> Download an archive of your data -> unzip -> `data/tweets.js` | `tinker-lora scan --source x-archive --path ./data/tweets.js --out raw_x.jsonl` |
| **LinkedIn** | Settings -> Data privacy -> Get a copy of your data -> Posts (`Shares.csv`) | `tinker-lora scan --source csv --path ./Shares.csv --text-col ShareCommentary --out raw_li.jsonl` |
| **Obsidian / Substack / Notes** | Point directly at your Markdown or `.txt` folder | `tinker-lora scan --source markdown --path ./notes --out raw_notes.jsonl` |
| **Discord** | Export channel JSON via DiscordChatExporter | `tinker-lora scan --source discord --path ./exports --author "yourname" --include-context --out raw_discord.jsonl` |
| **Slack** | Workspace Settings -> Import/Export Data -> channel JSON folders | `tinker-lora scan --source slack --path ./slack-export --author "U012345" --include-context --out raw_slack.jsonl` |
| **Gmail / Apple Mail** | Google Takeout (Mail -> Sent `.mbox`) or Mail.app Export Mailbox | `tinker-lora scan --source mbox --path ./Sent.mbox --from-email "you@domain.com" --out raw_mail.jsonl` |
| **Mixed folder** | Drop any combination of the files above into one folder | `tinker-lora scan --source auto --path ./my-exports --out raw.jsonl` |

---

## Raw Input Schema (`raw.jsonl`)

One JSON object per line. Only `text` is required:

```json
{"text": "Real human example post text...", "author": "optional", "style": "optional"}
```

Optional fields used by specific presets:
- `x_reply`: `parent_tweet`, `angle`
- `comms`: `context`, `channel_type`
- `saas_copy`: `surface`, `component`, `tone`

---

## Cleaned Training / Eval Record (`train.jsonl` / `eval.jsonl`)

Produced by `tinker-lora clean`:

```json
{
  "id": "item_0042",
  "preset": "social_post",
  "style": "tactical_playbook",
  "format": "arrows",
  "length_band": "medium (650-1250 chars)",
  "spark": "5 concrete rules for cutting underperforming ad sets based on spend rank, checkout cost, frequency, booked calls, and 3-second hook rate",
  "user_prompt": "Style: tactical_playbook\nFormat: arrows\nFormatRule: Use '→ ' arrow lines for key points (at least 3 lines). Never use '-', numbered lists, URLs, or hashtags.\nLength: medium (650-1250 chars)\nSpark: ...",
  "text": "Clean scrubbed target output..."
}
```

---

## Spark Design Rules

1. Keep Sparks terse (`15` to `40` words) and strictly factual.
2. Include concrete numbers, constraints, and key lessons that appear in the gold output so the LoRA never invents metrics.
3. Never copy signature phrasing or punchlines from the gold output into the Spark, or the LoRA learns to echo prompts instead of writing naturally.
4. Never include meta instructions ("remix this", "make it punchy", "write a tweet about") in a Spark.

## Eval Split Rules

1. Carve out held-out `eval.jsonl` (`20` to `40` items, stratified across formats) **before** Stage 1 SFT and **before** training your local ModernBERT judge.
2. Keep the exact same held-out `eval.jsonl` across `v1`, `v2`, `v3` so every promotion gate check is apples-to-apples.
