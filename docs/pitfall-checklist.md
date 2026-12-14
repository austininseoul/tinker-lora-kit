# Tinker LoRA Pitfall Checklist

Hard-won failure modes and exact fixes to check before spending compute or promoting a model.

## 1. Tinker SDK & API Gotchas

- **Do not override `TINKER_BASE_URL`.** Setting `TINKER_BASE_URL` to Tinker's OpenAI-compatible URL breaks native `tinker.ServiceClient()` training calls. Always store the OpenAI-compatible URL in `TINKER_OAI_BASE_URL`.
- **Set `User-Agent: OpenAI/Python` on raw HTTP calls.** Python's default `urllib` User-Agent can trigger HTTP `403` on Tinker's OpenAI-compatible endpoint. Both `hybrid_router_server.py` and `integrations/client.mjs` handle this automatically.
- **Disable reasoning on `Inkling-2-Mini` LoRAs.** Pass `effort=0.0` in native Tinker renderers, `"reasoning_effort": "none"` on the OAI endpoint, and click **None (`0.0`)** in Tinker Playground. For Qwen models, pass boolean `reasoning_effort: False` on the OAI endpoint or toggle Reasoning off in the Playground.
- **Checkpoint storage limit (HTTP `402`).** If Tinker reports free checkpoint storage is full, delete old `external_weights` staging blobs after you have downloaded them locally. Keep your live `sampler_weights`.
- **Use `tinker.RestClient()` directly.** `ServiceClient.create_rest_client()` is deprecated. Always verify both `adapter_config.json` and `adapter_model.safetensors` exist after export.

## 2. Data Leakage & Hallucination Traps

- **URL hallucinations (`lnkd.in`, `bit.ly`, `t.co`).** If even 5% of training posts contain shortened links, a small LoRA will invent fake URLs on unseen prompts. Strip all URLs before training and reject any ReST candidate containing links.
- **Fake `@handles` and brand names.** Scrub `@mentions` from scraped social posts unless mentions are explicitly part of the input Spark.
- **Reasoning-tag leaks (`<|content_thinking|>`).** Use a fast non-thinking model (`openai/gpt-4.1-mini`) for Spark extraction and fact-judging, and strip `<|...|>` tokens during sampling.
- **Invisible scheduler characters.** Strip `\u3164` (Hangul filler), `\u200b` to `\u200d`, and `\ufeff`, plus trailing `#hashtag` blocks and closer CTA bait (`"DM me..."`, `"link in the comments"`).

## 3. Architecture & Evaluation Traps

- **One specialist LoRA per task.** Combining short tweets, long posts, articles, and chat messages in one adapter causes length collapse and style bleed. Keep separate LoRAs on the same frozen base model.
- **Do not treat a LoRA as an instruction-taker.** Let your frontier LLM handle conversation, research, and planning. Pass only concrete facts to the LoRA tool.
- **Train one ModernBERT judge per domain.** A short-tweet judge scores long articles poorly. Always generate matched frontier-model negatives on identical prompts with zero train/eval overlap.
- **Balance rare formats.** Upsample rarer formats `2x` in Stage 1 and mine equal ReST quotas per format in Stage 2.
- **Obey the Zero-Regression Promotion Gate.** If `v2` raises format match but drops `mean_p_human` or leaks a URL, hold `v1` live, fix the dataset, and retrain `v3`.
