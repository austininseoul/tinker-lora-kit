#!/usr/bin/env python3
"""Step 5: Lightweight CPU FastAPI Hybrid Router serving N specialist Tinker LoRAs with best-of-N local judge reranking."""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from tinker_lora_kit.clean_dataset import detect_format, is_clean
from tinker_lora_kit.env_util import load_env
from tinker_lora_kit.presets import build_user_prompt, get_preset
from tinker_lora_kit.router_core import clean_model_text, load_router_config, oai_sample_once, rank_candidates
from tinker_lora_kit.train_lora_tinker import score_detector

load_env()


app = FastAPI(title="Tinker Multi-LoRA Hybrid Router", version="0.1.0")
_cfg: dict[str, Any] = load_router_config()
_svc = None
_samplers: dict[str, object] = {}
_detectors: dict[str, tuple] = {}
_renderer = None


def _get_renderer():
    global _renderer
    if _renderer is None:
        from tinker_cookbook import model_info, renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        fam = _cfg["base_model"].split(":")[0]
        tok = get_tokenizer(fam)
        _renderer = renderers.get_renderer(model_info.get_recommended_renderer_names(fam)[0], tok, model_name=fam)
    return _renderer


async def _get_sdk_sampler(task: str):
    global _svc
    import tinker

    os.environ.pop("TINKER_BASE_URL", None)
    if task not in _samplers:
        if _svc is None:
            _svc = tinker.ServiceClient(display_name="tinker-lora-kit-router")
        _samplers[task] = await _svc.create_sampling_client_async(model_path=_cfg["tasks"][task]["model"])
    return _samplers[task]


def _get_detector(task: str):
    spec = _cfg["tasks"].get(task) or {}
    path = spec.get("detector", "")
    if not path or not Path(path).exists():
        return None
    if task not in _detectors:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(4)
        tok = AutoTokenizer.from_pretrained(path)
        mod = AutoModelForSequenceClassification.from_pretrained(path).eval()
        _detectors[task] = (mod, tok)
    return _detectors[task]


class RouteRequest(BaseModel):
    task: str
    spark: str
    style: str = "tactical_playbook"
    format: str = "arrows"
    length_band: str = "medium (650-1250 chars)"
    parent_tweet: str = ""
    angle: str = ""
    context: str = ""
    channel_type: str = "team"
    surface: str = "marketing_landing"
    component: str = "hero_block"
    tone: str = "crisp_direct"
    candidates: int = Field(default=3, ge=1, le=6)
    temperature: float | None = Field(default=None, ge=0.05, le=1.2)
    max_tokens: int | None = Field(default=None, ge=60, le=2400)


class ScoreRequest(BaseModel):
    task: str
    texts: list[str] = Field(min_length=1, max_length=64)


@app.get("/health")
def health():
    return {
        "ok": True,
        "backend": _cfg["backend"],
        "base_model": _cfg["base_model"],
        "tasks": sorted(_cfg["tasks"].keys()),
        "detectors_configured": sorted(k for k, v in _cfg["tasks"].items() if v.get("detector")),
        "tinker_api_key_configured": bool(os.getenv("TINKER_API_KEY")),
    }


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": {
            k: {
                "preset": v["preset"],
                "description": v.get("description") or get_preset(v["preset"]).description,
                "has_detector": bool(v.get("detector") and Path(v["detector"]).exists()),
            }
            for k, v in _cfg["tasks"].items()
        }
    }


@app.post("/score")
def score_texts(req: ScoreRequest):
    if req.task not in _cfg["tasks"]:
        raise HTTPException(status_code=400, detail=f"Unknown task '{req.task}'. Configured: {sorted(_cfg['tasks'])}")
    det = _get_detector(req.task)
    if not det:
        raise HTTPException(status_code=404, detail=f"No local ModernBERT detector configured for task '{req.task}'.")
    probs = score_detector(det[0], det[1], req.texts)
    return {
        "task": req.task,
        "scores": [
            {"text": t, "p_human": round(p, 4), "clean": is_clean(t), "format": detect_format(t)}
            for t, p in zip(req.texts, probs)
        ],
    }


@app.post("/route")
async def route(req: RouteRequest):
    t0 = time.time()
    if req.task not in _cfg["tasks"]:
        raise HTTPException(status_code=400, detail=f"Unknown task '{req.task}'. Configured: {sorted(_cfg['tasks'])}")

    spec = _cfg["tasks"][req.task]
    preset_name = spec["preset"]
    system_prompt = spec.get("system_prompt") or get_preset(preset_name).system_prompt
    temperature = req.temperature if req.temperature is not None else spec["default_temperature"]
    max_tokens = req.max_tokens if req.max_tokens is not None else spec["default_max_tokens"]

    user_prompt = build_user_prompt(
        preset_name,
        spark=req.spark,
        style=req.style,
        fmt=req.format,
        length_band=req.length_band,
        parent_tweet=req.parent_tweet,
        angle=req.angle,
        context=req.context,
        channel_type=req.channel_type,
        surface=req.surface,
        component=req.component,
        tone=req.tone,
    )

    drafts: list[str] = []
    if _cfg["backend"] == "tinker_sdk":
        from tinker import types
        from tinker_cookbook import renderers

        sampler = await _get_sdk_sampler(req.task)
        renderer = _get_renderer()
        prompt = renderer.build_generation_prompt(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            effort=0.0,
        )
        resp = await sampler.sample_async(
            prompt=prompt,
            num_samples=req.candidates,
            sampling_params=types.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=renderer.get_stop_sequences(),
            ),
        )
        for seq in resp.sequences:
            parsed, _ = renderer.parse_response(seq.tokens)
            d = clean_model_text(renderers.get_text_content(parsed))
            if d:
                drafts.append(d)
    else:
        loop = asyncio.get_running_loop()
        futs = [
            loop.run_in_executor(
                None,
                lambda: oai_sample_once(
                    model_path=spec["model"],
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ),
            )
            for _ in range(req.candidates)
        ]
        results = await asyncio.gather(*futs, return_exceptions=True)
        for r in results:
            if isinstance(r, str) and r:
                drafts.append(r)

    if not drafts:
        raise HTTPException(status_code=502, detail="Model returned no usable drafts.")

    det = _get_detector(req.task)
    scores = score_detector(det[0], det[1], drafts) if det else [0.5] * len(drafts)
    ranked = rank_candidates(
        drafts,
        scores,
        want_format=req.format,
        want_length_band=req.length_band,
        check_format=(preset_name == "social_post"),
    )
    best = ranked[0]
    return {
        "routed_to": req.task,
        "preset": preset_name,
        "model_used": spec["model"],
        "candidates_scored": len(ranked),
        "elapsed_sec": round(time.time() - t0, 2),
        **best,
        "all_candidates": ranked,
    }


def main(argv: list[str] | None = None) -> None:
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser(description="Start the FastAPI Multi-LoRA Hybrid Router.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--config", default=None, help="Path to router.config.json")
    args = ap.parse_args(argv)
    if args.config:
        os.environ["ROUTER_CONFIG_PATH"] = args.config
        global _cfg
        _cfg = load_router_config()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
