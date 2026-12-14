# Testing Your LoRAs in Tinker Playground

You can test any trained `sampler_weights` checkpoint directly in the browser at `https://tinker.thinkingmachines.ai/playground?mode=checkpoint`.

## 4-Step Playground Checklist

1. **Select a sampler checkpoint.**
   - Open **Checkpoints** in Tinker and click **Sample**, or open:
     `https://tinker.thinkingmachines.ai/playground?mode=checkpoint&checkpoint=<url-encoded-tinker-path>`
   - Only `sampler_weights/...` checkpoints can run in the Playground (`weights/...` and `external_weights/...` cannot).
2. **Turn Reasoning effort to None (`0.0`).**
   - On `Inkling-2-Mini`, click **None** under **Reasoning effort** so the value reads `0.0`.
   - On Qwen models (`Qwen3.5-9B`, `Qwen3.6-35B-A3B`), switch the **Reasoning effort** toggle **Off**.
   - Leaving the default `0.9` adds thinking latency and can dilute your trained voice.
3. **Paste the trained System prompt.**
   - Copy the system prompt for your preset from `src/tinker_lora_kit/presets.py` into the right-hand **System prompt** box.
4. **Send structured facts only.**
   - For `short_tweet`: `Spark: <concrete facts>`
   - For `social_post`: `Style:`, `Format:`, `FormatRule:`, `Length:`, `Spark:`
   - For `x_reply`: `Parent tweet:`, `Length:`, optional `Angle:`
   - For `comms`: `Length:`, `Format:`, `Channel type:`, `Recent chat:`, `Intent:`
   - For `saas_copy`: `Surface:`, `Component:`, `Tone:`, `FormatRule:`, `Spark:`

> In production, your Hybrid Router (`tinker-lora serve`) and MCP Server (`tinker-lora mcp`) inject the system prompt, field labels, and `reasoning_effort: "none"` automatically so neither you nor your frontier LLM have to format them by hand.
