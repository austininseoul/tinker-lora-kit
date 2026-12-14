"""Pure-Python config loading, text cleanup, OAI sampling, and candidate ranking for the Hybrid Router."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from tinker_lora_kit.clean_dataset import detect_format, is_clean
from tinker_lora_kit.train_lora_tinker import length_in_band

DEFAULT_OAI_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
SPECIAL_TAG_RE = re.compile(r"<\|[a-z0-9_]+\|>")


def load_router_config() -> dict[str, Any]:
    """Load task routing config from ROUTER_CONFIG_PATH or legacy ROUTER_MODELS_JSON env vars."""
    cfg_path = os.getenv("ROUTER_CONFIG_PATH", "./router.config.json")
    base_model = os.getenv("TINKER_BASE_MODEL", "thinkingmachines/Inkling-2-Mini")
    backend = os.getenv("ROUTER_BACKEND", "oai")
    tasks: dict[str, dict[str, Any]] = {}

    if cfg_path and Path(cfg_path).exists():
        raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        base_model = raw.get("base_model", base_model)
        backend = raw.get("backend", backend)
        for name, spec in (raw.get("tasks") or {}).items():
            tasks[name] = {
                "preset": spec.get("preset", "social_post"),
                "model": spec["model"],
                "detector": spec.get("detector", ""),
                "description": spec.get("description", ""),
                "system_prompt": spec.get("system_prompt", ""),
                "default_max_tokens": int(spec.get("default_max_tokens", 1100)),
                "default_temperature": float(spec.get("default_temperature", 0.74)),
            }

    env_models = json.loads(os.getenv("ROUTER_MODELS_JSON", "{}") or "{}")
    env_detectors = json.loads(os.getenv("ROUTER_DETECTORS_JSON", "{}") or "{}")
    for name, model_path in env_models.items():
        tasks[name] = {
            "preset": tasks.get(name, {}).get("preset", "social_post"),
            "model": model_path,
            "detector": env_detectors.get(name, tasks.get(name, {}).get("detector", "")),
            "description": tasks.get(name, {}).get("description", f"Specialist LoRA for {name}"),
            "system_prompt": tasks.get(name, {}).get("system_prompt", ""),
            "default_max_tokens": tasks.get(name, {}).get("default_max_tokens", 1100),
            "default_temperature": tasks.get(name, {}).get("default_temperature", 0.74),
        }

    return {"base_model": base_model, "backend": backend, "tasks": tasks}


def clean_model_text(txt: str) -> str:
    if "<|content_text|>" in txt:
        txt = txt.split("<|content_text|>")[-1]
    return SPECIAL_TAG_RE.sub("", txt or "").strip()


def rank_candidates(
    drafts: list[str],
    scores: list[float],
    *,
    want_format: str | None = None,
    want_length_band: str | None = None,
    check_format: bool = True,
) -> list[dict[str, Any]]:
    ranked: list[tuple[tuple[int, int, int, float], dict[str, Any]]] = []
    for d, sc in zip(drafts, scores):
        got_fmt = detect_format(d)
        fmt_ok = (got_fmt == want_format) if (check_format and want_format) else True
        len_ok = length_in_band(len(d), want_length_band) if (check_format and want_length_band) else True
        clean_ok = is_clean(d)
        rank_key = (int(clean_ok), int(fmt_ok), int(len_ok), float(sc))
        ranked.append((
            rank_key,
            {
                "text": d,
                "p_human": round(float(sc), 4),
                "got_format": got_fmt,
                "format_match": fmt_ok,
                "length_match": len_ok,
                "clean": clean_ok,
                "char_len": len(d),
            },
        ))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [row for _, row in ranked]


def oai_sample_once(
    *,
    model_path: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    api_key = os.getenv("TINKER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TINKER_API_KEY is not set.")
    base_url = os.getenv("TINKER_OAI_BASE_URL", DEFAULT_OAI_BASE).rstrip("/")
    payload = {
        "model": model_path,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "OpenAI/Python",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = (((body.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    return clean_model_text(content)
