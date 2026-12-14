/**
 * Zero-dependency Node/Bun client for tinker-lora-kit.
 * Supports calling your local FastAPI Hybrid Router OR calling any Tinker LoRA checkpoint directly.
 */

const DEFAULT_ROUTER_URL = process.env.LORA_ROUTER_URL || "http://127.0.0.1:8095";
const DEFAULT_TINKER_OAI_BASE =
  process.env.TINKER_OAI_BASE_URL || "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1";

/**
 * Draft text through your local Multi-LoRA Hybrid Router (best-of-N + local ModernBERT reranking).
 */
export async function draftWithLora({
  task,
  spark,
  style = "tactical_playbook",
  format = "arrows",
  lengthBand = "medium (650-1250 chars)",
  candidates = 3,
  routerUrl = DEFAULT_ROUTER_URL,
}) {
  const res = await fetch(`${routerUrl.replace(/\/$/, "")}/route`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      task,
      spark,
      style,
      format,
      length_band: lengthBand,
      candidates,
    }),
  });
  if (!res.ok) {
    throw new Error(`Router HTTP ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

/**
 * Call a Tinker sampler_weights checkpoint directly over Tinker's OpenAI-compatible HTTP endpoint
 * with reasoning_effort disabled (required for Inkling-2-Mini LoRAs trained at effort=0.0).
 */
export async function callTinkerCheckpointDirect({
  checkpoint,
  systemPrompt,
  userPrompt,
  temperature = 0.72,
  maxTokens = 600,
  apiKey = process.env.TINKER_API_KEY,
  baseUrl = DEFAULT_TINKER_OAI_BASE,
}) {
  if (!apiKey) {
    throw new Error("TINKER_API_KEY is required.");
  }
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/chat/completions`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
      "User-Agent": "OpenAI/Python",
    },
    body: JSON.stringify({
      model: checkpoint,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
      temperature,
      max_tokens: maxTokens,
      reasoning_effort: "none",
    }),
  });
  if (!res.ok) {
    throw new Error(`Tinker HTTP ${res.status}: ${await res.text()}`);
  }
  const data = await res.json();
  const raw = data?.choices?.[0]?.message?.content || "";
  return raw.replace(/<\|[a-z0-9_]+\|>/g, "").trim();
}
