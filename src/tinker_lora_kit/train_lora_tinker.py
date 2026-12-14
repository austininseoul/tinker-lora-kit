#!/usr/bin/env python3
"""Step 3: 3-Stage Specialist LoRA Trainer on Tinker (Stage 1 SFT -> Stage 2 ReST -> Stage 3 Joint SFT -> Eval)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from tinker_lora_kit.clean_dataset import HASHTAG_RE, URL_RE, detect_format, is_clean, scrub_text
from tinker_lora_kit.env_util import load_env
from tinker_lora_kit.presets import PRESETS, get_preset

load_env()

FACT_JUDGE_SYS = (
    "Compare the factual Spark to the drafted post. Output FAIL if the draft contains any URL, #hashtag, invented person "
    "or client names, fake numbers not in the spark, repeated lines, or generic closer CTA bait. Otherwise output PASS. "
    "Output ONLY one word: PASS or FAIL."
)


def length_in_band(n: int, band: str) -> bool:
    if band.startswith("short"):
        return 180 <= n <= 780
    if band.startswith("medium"):
        return 550 <= n <= 1450
    return 1050 <= n <= 2800


def evaluate_promotion_gate(candidate: dict, control: dict | None = None) -> dict:
    """Apply the Zero-Regression Promotion Gate against hard safety bounds and an optional control run."""
    reasons: list[str] = []
    if candidate.get("url_leaks", 0) > 0:
        reasons.append(f"url_leaks={candidate['url_leaks']} (must be 0)")
    if candidate.get("hashtag_leaks", 0) > 0:
        reasons.append(f"hashtag_leaks={candidate['hashtag_leaks']} (must be 0)")
    if control:
        if candidate.get("mean_p_human_pct", 0) + 1.0 < control.get("mean_p_human_pct", 0):
            reasons.append(
                f"mean_p_human_pct regressed ({candidate['mean_p_human_pct']}% vs control {control['mean_p_human_pct']}%)"
            )
        if candidate.get("format_match_pct", 0) + 2.0 < control.get("format_match_pct", 0):
            reasons.append(
                f"format_match_pct regressed ({candidate['format_match_pct']}% vs control {control['format_match_pct']}%)"
            )
    return {"promote": len(reasons) == 0, "reasons": reasons}


def score_detector(model, tok, texts: list[str], batch_size: int = 16) -> list[float]:
    import torch

    if not texts:
        return []
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt")
            probs.extend(torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist())
    return probs


async def fact_judge_batch(pairs: list[tuple[str, str]], model_id: str) -> list[bool]:
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key or not pairs:
        return [True] * len(pairs)
    from openai import AsyncOpenAI

    base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    sem = asyncio.Semaphore(20)

    async def _one(spark: str, draft: str) -> bool:
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": FACT_JUDGE_SYS},
                        {"role": "user", "content": f"Spark:\n{spark}\n\nDraft:\n{draft}"},
                    ],
                    max_tokens=20,
                    temperature=0.0,
                )
                return "PASS" in (resp.choices[0].message.content or "").upper()
            except Exception:
                return False

    return await asyncio.gather(*[_one(s, d) for s, d in pairs])


async def run(args) -> None:
    import tinker
    import torch
    from tinker import types
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # Guard against accidental TINKER_BASE_URL override breaking native SDK
    os.environ.pop("TINKER_BASE_URL", None)

    torch.set_num_threads(8)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = args.system_prompt or get_preset(args.preset).system_prompt
    train_rows = [json.loads(l) for l in Path(args.train).read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in Path(args.eval).read_text(encoding="utf-8").splitlines() if l.strip()]

    tok_mb = AutoTokenizer.from_pretrained(args.detector_dir)
    mod_mb = AutoModelForSequenceClassification.from_pretrained(args.detector_dir).eval()

    fam = args.base_model.split(":")[0]
    tok = get_tokenizer(fam)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_names(fam)[0], tok, model_name=fam)

    def build_datum(user_prompt: str, target_text: str):
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_text},
        ]
        model_input, weights = renderer.build_supervised_example(msgs, effort=0.0)
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, dtype=torch.float32)
        return datum_from_model_input_weights(model_input, weights)

    async def train_epochs(tc, datums, epochs: int, batch_size: int, base_lr: float, tag: str) -> None:
        for ep in range(1, epochs + 1):
            t0 = time.time()
            idxs = list(range(len(datums)))
            rng.shuffle(idxs)
            lr_now = base_lr * max(0.25, 1.0 - (ep - 1) / epochs)
            for st in range(0, len(idxs), batch_size):
                bd = [datums[i] for i in idxs[st : st + batch_size]]
                fb = tc.forward_backward(bd, loss_fn="cross_entropy")
                opt = tc.optim_step(types.AdamParams(learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-8))
                await fb
                await opt
            print(f"[{tag} ep {ep}/{epochs}] lr={lr_now:.6f} secs={time.time()-t0:.1f}", flush=True)

    # Stage 1 SFT (upsample thinner structured formats 2x)
    gold_datums = []
    for r in train_rows:
        d = build_datum(r["user_prompt"], r["text"])
        reps = 2 if r.get("format") in ("arrows", "bullets", "numbered") else 1
        gold_datums.extend([d] * reps)

    svc = tinker.ServiceClient(display_name=args.run_name)
    tc1 = await svc.create_lora_training_client_async(base_model=args.base_model, rank=args.rank)
    print(f"[STAGE 1 SFT] datums={len(gold_datums)} tok_ep={sum(d.model_input.length for d in gold_datums):,}", flush=True)
    await train_epochs(tc1, gold_datums, args.epochs, args.batch_size, args.lr, "Stage1")
    s1_ck = await (await tc1.save_weights_for_sampler_async(name=f"{args.run_name}-sft"))
    s1_sampler = await svc.create_sampling_client_async(model_path=s1_ck.path)

    # Stage 2 ReST Mining (format-balanced quotas)
    by_fmt = defaultdict(list)
    for r in train_rows:
        by_fmt[r.get("format", "dense_paragraphs")].append(r)
    mine_sub = []
    quota = max(1, args.rest_briefs // max(len(by_fmt), 1))
    for arr in by_fmt.values():
        arr_c = list(arr)
        rng.shuffle(arr_c)
        mine_sub.extend(arr_c[:quota])
    rng.shuffle(mine_sub)

    sem = asyncio.Semaphore(10)

    async def _mine(r: dict):
        async with sem:
            p = renderer.build_generation_prompt(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": r["user_prompt"]}],
                effort=0.0,
            )
            resp = await s1_sampler.sample_async(
                prompt=p,
                num_samples=4,
                sampling_params=types.SamplingParams(max_tokens=1100, temperature=0.76, stop=renderer.get_stop_sequences()),
            )
        cands, seen = [], set()
        for seq in resp.sequences:
            parsed, _ = renderer.parse_response(seq.tokens)
            d = scrub_text(re.sub(r"<\|[a-z0-9_]+\|>", "", renderers.get_text_content(parsed)), strip_handles=False)
            norm = " ".join(d.lower().split())
            if not d or norm in seen or not is_clean(d):
                continue
            if detect_format(d) != r.get("format") or not length_in_band(len(d), r.get("length_band", "medium")):
                continue
            seen.add(norm)
            cands.append(d)
        return r, cands

    pools = await asyncio.gather(*[_mine(r) for r in mine_sub])
    flat = [(r, d) for r, cs in pools for d in cs]
    probs = score_detector(mod_mb, tok_mb, [d for _, d in flat])
    best_by_id = {}
    for (r, d), pr in zip(flat, probs):
        if pr >= args.rest_threshold:
            best_by_id.setdefault(r["id"], []).append((pr, r, d))
    top_cands = [sorted(v, key=lambda x: x[0], reverse=True)[0] for v in best_by_id.values()]
    verdicts = await fact_judge_batch([(r["spark"], d) for _, r, d in top_cands], args.fact_judge_model)
    rest_winners = [
        {"user_prompt": r["user_prompt"], "text": d, "p_human": round(pr, 4), "format": r.get("format")}
        for (pr, r, d), ok in zip(top_cands, verdicts)
        if ok
    ]
    print(f"[STAGE 2 ReST] briefs={len(mine_sub)} clean={len(flat)} det_pass={len(top_cands)} winners={len(rest_winners)}", flush=True)

    # Stage 3 Joint SFT (fresh LoRA on gold + 2x verified ReST winners)
    joint_datums = list(gold_datums)
    for w in rest_winners:
        wd = build_datum(w["user_prompt"], w["text"])
        joint_datums.extend([wd, wd])

    tc3 = await svc.create_lora_training_client_async(base_model=args.base_model, rank=args.rank)
    print(f"[STAGE 3 JOINT SFT] datums={len(joint_datums)} tok_ep={sum(d.model_input.length for d in joint_datums):,}", flush=True)
    await train_epochs(tc3, joint_datums, args.epochs, args.batch_size, args.lr, "Stage3")

    ck = await (await tc3.save_weights_for_sampler_async(name=f"{args.run_name}-final"))
    ext_ck = await (await tc3.save_weights_external_async(name=f"{args.run_name}-final-ext"))

    # Held-out unseen evaluation
    final_sampler = await svc.create_sampling_client_async(model_path=ck.path)

    async def _eval_one(r: dict):
        async with sem:
            p = renderer.build_generation_prompt(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": r["user_prompt"]}],
                effort=0.0,
            )
            resp = await final_sampler.sample_async(
                prompt=p,
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1100, temperature=0.70, stop=renderer.get_stop_sequences()),
            )
            parsed, _ = renderer.parse_response(resp.sequences[0].tokens)
            d = re.sub(r"<\|[a-z0-9_]+\|>", "", renderers.get_text_content(parsed)).strip()
            got_fmt = detect_format(d)
            return {
                "id": r["id"],
                "want_fmt": r.get("format"),
                "got_fmt": got_fmt,
                "fmt_match": got_fmt == r.get("format"),
                "len_match": length_in_band(len(d), r.get("length_band", "medium")),
                "clean": is_clean(d),
                "has_url": bool(URL_RE.search(d)),
                "has_hashtag": bool(HASHTAG_RE.search(d)),
                "char_len": len(d),
                "draft": d,
            }

    ev_rows = await asyncio.gather(*[_eval_one(r) for r in eval_rows])
    ev_probs = score_detector(mod_mb, tok_mb, [r["draft"] for r in ev_rows])
    for r, pr in zip(ev_rows, ev_probs):
        r["p_human"] = round(pr, 4)

    n = max(len(ev_rows), 1)
    summary = {
        "run_name": args.run_name,
        "preset": args.preset,
        "base_model": args.base_model,
        "sampler_path": ck.path,
        "external_path": ext_ck.path,
        "train_n": len(train_rows),
        "eval_n": len(eval_rows),
        "rest_winners": len(rest_winners),
        "mean_p_human_pct": round(sum(ev_probs) / n * 100, 1),
        "turing_pass_0.5_pct": round(100.0 * sum(1 for p in ev_probs if p >= 0.5) / n, 1),
        "format_match_pct": round(100.0 * sum(1 for r in ev_rows if r["fmt_match"]) / n, 1),
        "length_match_pct": round(100.0 * sum(1 for r in ev_rows if r["len_match"]) / n, 1),
        "clean_pct": round(100.0 * sum(1 for r in ev_rows if r["clean"]) / n, 1),
        "url_leaks": sum(1 for r in ev_rows if r["has_url"]),
        "hashtag_leaks": sum(1 for r in ev_rows if r["has_hashtag"]),
    }
    control = json.loads(Path(args.compare_control).read_text(encoding="utf-8")) if args.compare_control else None
    summary["promotion_gate"] = evaluate_promotion_gate(summary, control)

    (out_dir / "eval_outputs.json").write_text(json.dumps(ev_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train a 3-stage specialist LoRA on Tinker.")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--detector-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="social_post")
    ap.add_argument("--system-prompt", default=None, help="Override preset system prompt.")
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=8.5e-5)
    ap.add_argument("--rest-briefs", type=int, default=150)
    ap.add_argument("--rest-threshold", type=float, default=0.78)
    ap.add_argument("--fact-judge-model", default="openai/gpt-4.1-mini")
    ap.add_argument("--compare-control", default=None, help="Optional previous summary.json for Zero-Regression Gate.")
    ap.add_argument("--seed", type=int, default=2026)
    asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
