#!/usr/bin/env python3
"""Step 1: Scrub raw examples, tag format/length, extract terse factual Sparks, and split train/eval."""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from tinker_lora_kit.env_util import load_env
from tinker_lora_kit.presets import FORMAT_RULES, PRESETS, build_user_prompt

load_env()

URL_RE = re.compile(r"https?://\S+|\blnkd\.in/\S+|\bbit\.ly/\S+|\bt\.co/\S+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.I)
HASHTAG_RE = re.compile(r"(?:^|\s)#[A-Za-z][A-Za-z0-9_]{1,}")
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}")
KEYCAP_RE = re.compile(r"[0-9#\*]\ufe0f?\u20e3|🔟")
EMOJI_BUL_RE = re.compile(r"(?:^|\n)\s*[🚀🔥💡✅❌👉👇🧠🎯⚡📈💰🔹🔸]\s+")
CTA_BAIT_RE = re.compile(
    r"(?:found this useful|follow and like|follow me for more|dm me\s+[\"']?[a-z]|link in the comments|"
    r"full breakdown in the comments|comment\s+[\"']?[a-z]{2,14}[\"']?\s*(?:below|and i)|repost this|save this for later)",
    re.I,
)
SLOP_RE = re.compile(
    r"\b(?:read that again|let that sink in|agree\?|thoughts\?|here'?s the truth|this is just the beginning|game[- ]changer|delve into)\b|—|<\|[a-z0-9_]+\|>",
    re.I,
)

SPARK_SYS = (
    "Read this human post and output exactly 2 lines:\n"
    "STYLE: <teardown_audit | data_study | tactical_playbook | build_log | contrarian_take>\n"
    "SPARK: <15-38 word terse factual brief capturing concrete points, numbers, and lesson without copying phrasing>\n"
    "Output ONLY those 2 lines."
)


def scrub_text(text: str, strip_handles: bool = True) -> str:
    t = html.unescape(text or "")
    t = re.sub(r"[\u3164\u200b\u200c\u200d\ufeff]", "", t)
    t = re.sub(r"([0-9])\ufe0f?\u20e3\s*", r"\1. ", t).replace("🔟", "10.")
    lines = []
    for line in t.split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if URL_RE.search(s):
            rest = URL_RE.sub("", s).strip(" :-•→|")
            if len(rest) < 45:
                continue
            line = URL_RE.sub("", line).strip()
        line = re.sub(r"(?:^|\s)#[A-Za-z][A-Za-z0-9_]{1,}\b", "", line).rstrip()
        if strip_handles:
            line = HANDLE_RE.sub("", line)
            line = re.sub(r" {2,}", " ", line).strip()
        if line.strip():
            lines.append(line)
    t = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    for _ in range(2):
        if len(paras) >= 2 and len(paras[-1]) <= 220 and CTA_BAIT_RE.search(paras[-1]):
            paras.pop()
        else:
            break
    return "\n\n".join(paras).strip()


def detect_format(t: str) -> str:
    if len(re.findall(r"(?:^|\n)\s*(?:→|->|↳)\s*\S", t)) >= 2:
        return "arrows"
    if len(re.findall(r"(?:^|\n)\s*(?:\d+[.)/]\s+\S|\d+\s*-\s+\S)", t)) >= 2:
        return "numbered"
    if len(re.findall(r"(?:^|\n)\s*[-•*]\s+\S", t)) >= 2:
        return "bullets"
    paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    avg_p = sum(len(p) for p in paras) / max(len(paras), 1)
    if len(paras) >= 5 and avg_p < 130:
        return "stacked_beats"
    return "dense_paragraphs"


def length_band(n: int) -> str:
    if n < 650:
        return "short (250-650 chars)"
    if n < 1250:
        return "medium (650-1250 chars)"
    return "long (1250-2400 chars)"


def build_prompt(style: str, fmt: str, lb: str, spark: str, preset: str = "social_post", **extra) -> str:
    return build_user_prompt(preset, spark=spark, style=style, fmt=fmt, length_band=lb, **extra)


def is_clean(t: str) -> bool:
    return not (
        URL_RE.search(t)
        or HASHTAG_RE.search(t)
        or KEYCAP_RE.search(t)
        or EMOJI_BUL_RE.search(t)
        or CTA_BAIT_RE.search(t)
        or SLOP_RE.search(t)
    )


def heuristic_spark(text: str) -> str:
    """Offline fallback spark extractor for dry-runs and unit tests (no API key required)."""
    flat = " ".join(text.split())
    words = flat.split()[:28]
    return " ".join(words).strip(" .,:;")


async def extract_sparks(
    items: list[dict],
    model: str,
    concurrency: int,
    preset: str = "social_post",
    use_heuristic: bool = False,
) -> list[dict]:
    client = None
    if not use_heuristic:
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set OPENROUTER_API_KEY or OPENAI_API_KEY to extract Sparks, or pass --heuristic-sparks for offline testing."
            )
        from openai import AsyncOpenAI

        base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
        client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    sem = asyncio.Semaphore(concurrency)

    async def _one(r: dict) -> dict | None:
        if r.get("spark"):
            style = r.get("style", "tactical_playbook")
            spark = str(r["spark"]).strip()
        elif use_heuristic or client is None:
            style = r.get("style", "tactical_playbook")
            spark = heuristic_spark(r["text"])
        else:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": SPARK_SYS}, {"role": "user", "content": r["text"][:2200]}],
                    max_tokens=140,
                    temperature=0.1,
                )
            out = (resp.choices[0].message.content or "").strip()
            m_st = re.search(r"STYLE:\s*([a-z_]+)", out, re.I)
            m_sp = re.search(r"SPARK:\s*(.+)", out, re.I | re.S)
            if not m_sp:
                return None
            style = m_st.group(1).lower() if m_st else "tactical_playbook"
            spark = m_sp.group(1).strip().splitlines()[0].strip()

        if len(spark) < 12:
            return None
        fmt = detect_format(r["text"])
        lb = length_band(len(r["text"]))
        user_prompt = build_prompt(
            style,
            fmt,
            lb,
            spark,
            preset=preset,
            parent_tweet=r.get("parent_tweet", ""),
            angle=r.get("angle", ""),
            context=r.get("context", ""),
            channel_type=r.get("channel_type", "team"),
            surface=r.get("surface", "marketing_landing"),
            component=r.get("component", "hero_block"),
            tone=r.get("tone", "crisp_direct"),
        )
        return {
            **r,
            "preset": preset,
            "style": style,
            "format": fmt,
            "length_band": lb,
            "spark": spark,
            "user_prompt": user_prompt,
        }

    done = await asyncio.gather(*[_one(r) for r in items])
    return [x for x in done if x is not None]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Clean raw JSONL, extract factual Sparks, and split train/eval.")
    ap.add_argument("--input", required=True, help="Raw JSONL with {'text': ...}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="social_post")
    ap.add_argument("--eval-count", type=int, default=30)
    ap.add_argument("--min-chars", type=int, default=180)
    ap.add_argument("--max-chars", type=int, default=2600)
    ap.add_argument("--keep-handles", action="store_true")
    ap.add_argument("--spark-model", default="openai/gpt-4.1-mini")
    ap.add_argument("--heuristic-sparks", action="store_true", help="Skip LLM calls and build heuristic sparks offline.")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned, seen = [], set()
    raw_lines = [l for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    for idx, line in enumerate(raw_lines):
        r = json.loads(line)
        t = scrub_text(r.get("text", ""), strip_handles=not args.keep_handles)
        if not (args.min_chars <= len(t) <= args.max_chars) or not is_clean(t):
            continue
        key = " ".join(t.lower().split())[:100]
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"id": r.get("id", f"item_{idx:05d}"), **{k: v for k, v in r.items() if k != "text"}, "text": t})

    labeled = asyncio.run(
        extract_sparks(
            cleaned,
            args.spark_model,
            concurrency=20,
            preset=args.preset,
            use_heuristic=args.heuristic_sparks,
        )
    )
    rng = random.Random(args.seed)
    by_fmt = defaultdict(list)
    for r in labeled:
        by_fmt[r["format"]].append(r)

    eval_rows, eval_ids = [], set()
    target_eval = min(args.eval_count, max(1, len(labeled) // 4)) if len(labeled) >= 4 else 0
    if target_eval > 0:
        per_fmt = max(1, target_eval // max(len(by_fmt), 1))
        for fmt, arr in sorted(by_fmt.items()):
            rng.shuffle(arr)
            for x in arr[:per_fmt]:
                if len(eval_rows) < target_eval:
                    eval_rows.append(x)
                    eval_ids.add(x["id"])
        remaining = [r for r in labeled if r["id"] not in eval_ids]
        rng.shuffle(remaining)
        while len(eval_rows) < target_eval and remaining:
            x = remaining.pop()
            eval_rows.append(x)
            eval_ids.add(x["id"])
    train_rows = [r for r in labeled if r["id"] not in eval_ids]

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_rows) + ("\n" if eval_rows else ""),
        encoding="utf-8",
    )
    stats = {
        "input_rows": len(raw_lines),
        "clean_rows": len(cleaned),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "preset": args.preset,
        "formats_train": dict(Counter(r["format"] for r in train_rows)),
        "formats_eval": dict(Counter(r["format"] for r in eval_rows)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"CLEAN_DONE: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
