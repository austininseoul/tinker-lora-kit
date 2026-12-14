#!/usr/bin/env python3
"""Step 2: Train a $0 local ModernBERT-base CPU judge against matched frontier-model negatives."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

from tinker_lora_kit.env_util import load_env

load_env()

GEN_SYS = (
    "Write a high-quality output matching the requested prompt constraints and factual brief. "
    "Output only the requested text."
)


def auc_score(human_p: list[float], ai_p: list[float]) -> float:
    """Compute ROC-AUC percentage in pure Python (zero scikit-learn dependency)."""
    if not human_p or not ai_p:
        return 0.0
    wins = sum(1.0 if h > a else (0.5 if h == a else 0.0) for h in human_p for a in ai_p)
    return round(100.0 * wins / (len(human_p) * len(ai_p)), 1)


async def synth_negatives(rows: list[dict], models: list[str], concurrency: int = 16) -> list[dict]:
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY to synthesize matched AI negatives.")
    from openai import AsyncOpenAI

    base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    sem = asyncio.Semaphore(concurrency)

    async def _one(r: dict, model_id: str) -> dict | None:
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "system", "content": GEN_SYS}, {"role": "user", "content": r["user_prompt"]}],
                    max_tokens=900,
                    temperature=0.75,
                )
                txt = (resp.choices[0].message.content or "").strip()
                return {"text": txt, "model": model_id, "label": 0} if len(txt) >= 40 else None
            except Exception:
                return None

    jobs = [_one(r, m) for r in rows for m in models]
    res = await asyncio.gather(*jobs)
    return [x for x in res if x is not None]


def predict_probs(model, tok, texts: list[str], batch_size: int = 16) -> list[float]:
    import torch

    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt")
            logits = model(**enc).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return probs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train a local ModernBERT-base CPU judge or score a JSONL file.")
    ap.add_argument("--train-gold", help="Cleaned train.jsonl")
    ap.add_argument("--eval-gold", help="Cleaned eval.jsonl")
    ap.add_argument("--out-dir", required=True, help="Directory to save or load the ModernBERT judge.")
    ap.add_argument("--score-file", default=None, help="Optional JSONL to score with an existing judge in --out-dir.")
    ap.add_argument("--base-backbone", default="answerdotai/ModernBERT-base")
    ap.add_argument("--frontier-models", default="anthropic/claude-sonnet-4,openai/gpt-4.1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    import torch
    import torch.nn as nn
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)

    if args.score_file:
        tok = AutoTokenizer.from_pretrained(out_dir)
        model = AutoModelForSequenceClassification.from_pretrained(out_dir).eval()
        rows = [json.loads(l) for l in Path(args.score_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        probs = predict_probs(model, tok, [r["text"] for r in rows])
        mean_p = round(100.0 * sum(probs) / max(len(probs), 1), 1)
        pass_pct = round(100.0 * sum(1 for p in probs if p >= 0.5) / max(len(probs), 1), 1)
        print(json.dumps({"count": len(rows), "mean_p_human_pct": mean_p, "turing_pass_0.5_pct": pass_pct}, indent=2))
        return

    if not args.train_gold or not args.eval_gold:
        raise ValueError("--train-gold and --eval-gold are required unless using --score-file.")

    out_dir.mkdir(parents=True, exist_ok=True)
    train_gold = [json.loads(l) for l in Path(args.train_gold).read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_gold = [json.loads(l) for l in Path(args.eval_gold).read_text(encoding="utf-8").splitlines() if l.strip()]
    models = [m.strip() for m in args.frontier_models.split(",") if m.strip()]

    print(
        f"[JUDGE] Synthesizing matched negatives ({models}) for {len(train_gold)} train / {len(eval_gold)} eval...",
        flush=True,
    )
    train_neg = asyncio.run(synth_negatives(train_gold, models))
    eval_neg = asyncio.run(synth_negatives(eval_gold, models))

    train_pairs = [(r["text"], 1) for r in train_gold] + [(r["text"], 0) for r in train_neg]
    eval_h = [r["text"] for r in eval_gold]
    eval_a = [r["text"] for r in eval_neg]

    train_set = {t[:100] for t, _ in train_pairs}
    leaks = sum(1 for t in eval_h + eval_a if t[:100] in train_set)

    tok = AutoTokenizer.from_pretrained(args.base_backbone)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_backbone, num_labels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()

    rng = random.Random(2026)
    best_auc, best_ep = 0.0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_pairs)
        for i in range(0, len(train_pairs), args.batch_size):
            batch = train_pairs[i : i + args.batch_size]
            enc = tok([x[0] for x in batch], padding=True, truncation=True, max_length=512, return_tensors="pt")
            y = torch.tensor([x[1] for x in batch], dtype=torch.long)
            opt.zero_grad()
            loss = loss_fn(model(**enc).logits, y)
            loss.backward()
            opt.step()

        hp = predict_probs(model, tok, eval_h)
        ap_probs = predict_probs(model, tok, eval_a)
        ep_auc = auc_score(hp, ap_probs)
        print(
            f"[JUDGE ep {ep}/{args.epochs}] auc={ep_auc}% human_mean={sum(hp)/max(len(hp),1)*100:.1f}% "
            f"ai_mean={sum(ap_probs)/max(len(ap_probs),1)*100:.1f}%",
            flush=True,
        )
        if ep_auc >= best_auc:
            best_auc, best_ep = ep_auc, ep
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)

    summary = {
        "backbone": args.base_backbone,
        "frontier_models": models,
        "train_human": len(train_gold),
        "train_ai": len(train_neg),
        "eval_human": len(eval_gold),
        "eval_ai": len(eval_neg),
        "leaks": leaks,
        "best_auc_all_pct": best_auc,
        "best_epoch": best_ep,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[JUDGE DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
