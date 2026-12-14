#!/usr/bin/env python3
"""Step 0: Scan your own local files and exports into a unified raw.jsonl dataset.

Supported sources:
  - auto       : Recursively scan a folder of mixed exports (.md, .txt, .csv, .jsonl, .mbox, tweets.js, Discord/Slack JSON)
  - markdown   : Obsidian vaults, Substack drafts, blog folders, .md/.txt files
  - csv        : LinkedIn Shares.csv / Posts.csv, Notion tables, spreadsheet exports
  - x-archive  : Official X/Twitter data archive (tweets.js / tweet.js)
  - discord    : DiscordChatExporter JSON exports (filter by --author, optional --include-context)
  - slack      : Slack export JSON files or folders (filter by --author, optional --include-context)
  - mbox       : Gmail Takeout / Apple Mail / Thunderbird .mbox sent-mail archives (filter by --from-email)
  - jsonl      : Existing JSON or JSONL files (--text-field)
"""
from __future__ import annotations

import argparse
import csv
import email.policy
import html
import json
import mailbox
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".obsidian", ".trash", "dist", "build"}
FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
QUOTED_HEADER_RE = re.compile(r"^\s*On .+ wrote:\s*$", re.I)
SIGNATURE_RE = re.compile(r"^\s*--\s*$")
CSV_TEXT_CANDIDATES = (
    "ShareCommentary",
    "sharecommentary",
    "text",
    "Text",
    "content",
    "Content",
    "body",
    "Body",
    "post",
    "Post",
    "message",
    "Message",
    "full_text",
)


def _norm_ws(text: str) -> str:
    t = html.unescape(text or "").replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _strip_email_quotes(body: str) -> str:
    """Keep only the author's new message in an email (strip quoted reply chains and signatures)."""
    out: list[str] = []
    for line in body.replace("\r\n", "\n").split("\n"):
        if SIGNATURE_RE.match(line) or QUOTED_HEADER_RE.match(line):
            break
        if line.lstrip().startswith(">"):
            continue
        if line.strip().startswith("-----Original Message-----"):
            break
        out.append(line)
    return _norm_ws("\n".join(out))


def _extract_email_plain_text(msg) -> str:
    if msg.is_multipart():
        parts: list[str] = []
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    parts.append(payload.decode(charset, errors="replace"))
        return "\n".join(parts)
    payload = msg.get_payload(decode=True)
    if payload is None:
        raw = msg.get_payload()
        return raw if isinstance(raw, str) else ""
    charset = msg.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def scan_markdown(path: Path, split_headings: bool = False) -> list[dict]:
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt"}
        and not any(part in SKIP_DIRS for part in p.parts)
    ]
    rows: list[dict] = []
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="replace")
        body = FRONTMATTER_RE.sub("", raw).strip()
        if not body:
            continue
        if split_headings:
            chunks = re.split(r"\n(?=#{1,3}\s+)", body)
            for idx, ch in enumerate(chunks):
                txt = _norm_ws(ch)
                if txt:
                    rows.append({
                        "text": txt,
                        "source": "markdown",
                        "origin": f"{f.name}#sec{idx}",
                    })
        else:
            rows.append({
                "text": _norm_ws(body),
                "source": "markdown",
                "origin": f.name,
            })
    return rows


def scan_csv(path: Path, text_col: str | None = None, delimiter: str | None = None) -> list[dict]:
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*.csv"))
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    rows: list[dict] = []
    for f in files:
        delim = delimiter or ("\t" if f.suffix.lower() == ".tsv" else ",")
        with f.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            if not reader.fieldnames:
                continue
            col = text_col
            if not col:
                for cand in CSV_TEXT_CANDIDATES:
                    if cand in reader.fieldnames:
                        col = cand
                        break
            if not col or col not in reader.fieldnames:
                continue
            for idx, rec in enumerate(reader):
                txt = _norm_ws(rec.get(col) or "")
                if not txt:
                    continue
                item = {"text": txt, "source": "csv", "origin": f"{f.name}:{idx + 2}"}
                if "Date" in rec and rec["Date"]:
                    item["created_at"] = rec["Date"]
                rows.append(item)
    return rows


def scan_x_archive(path: Path, exclude_retweets: bool = True, exclude_replies: bool = True) -> list[dict]:
    """Parse official X/Twitter archive tweets.js / tweet.js files."""
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("tweet*.js"))
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    rows: list[dict] = []
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="replace").strip()
        eq_idx = raw.find("=")
        if raw.startswith("window.") and eq_idx != -1:
            raw = raw[eq_idx + 1 :].strip().rstrip(";")
        data = json.loads(raw)
        for entry in data:
            tw = entry.get("tweet", entry) if isinstance(entry, dict) else {}
            txt = _norm_ws(tw.get("full_text") or tw.get("text") or "")
            if not txt:
                continue
            if exclude_retweets and (txt.startswith("RT @") or tw.get("retweeted")):
                continue
            if exclude_replies and (txt.startswith("@") or tw.get("in_reply_to_status_id_str")):
                continue
            rows.append({
                "text": txt,
                "source": "x_archive",
                "origin": str(tw.get("id_str") or tw.get("id") or f.name),
                "created_at": tw.get("created_at", ""),
            })
    return rows


def scan_discord(path: Path, author: str | None = None, include_context: bool = False) -> list[dict]:
    """Parse DiscordChatExporter JSON files."""
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*.json"))
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    author_l = (author or "").strip().lower()
    rows: list[dict] = []
    for f in files:
        try:
            doc = json.loads(f.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        msgs = doc.get("messages") if isinstance(doc, dict) else None
        if not isinstance(msgs, list):
            continue
        channel_name = (doc.get("channel") or {}).get("name", f.stem)
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            a = m.get("author") or {}
            a_name = str(a.get("name") or "")
            a_nick = str(a.get("nickname") or "")
            a_id = str(a.get("id") or "")
            if a.get("isBot"):
                continue
            if author_l and author_l not in {a_name.lower(), a_nick.lower(), a_id.lower()}:
                continue
            txt = _norm_ws(m.get("content") or "")
            if not txt:
                continue
            rec: dict = {
                "text": txt,
                "source": "discord",
                "author": a_name or a_nick,
                "origin": f"{channel_name}:{m.get('id', i)}",
                "created_at": m.get("timestamp", ""),
            }
            if include_context and i > 0:
                ctx_lines = []
                for prev in msgs[max(0, i - 3) : i]:
                    pa = (prev.get("author") or {}).get("name") or "User"
                    pc = _norm_ws(prev.get("content") or "")
                    if pc:
                        ctx_lines.append(f"{pa}: {pc[:220]}")
                if ctx_lines:
                    rec["context"] = "\n".join(ctx_lines)
            rows.append(rec)
    return rows


def scan_slack(path: Path, author: str | None = None, include_context: bool = False) -> list[dict]:
    """Parse Slack channel export JSON arrays."""
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*.json"))
        if p.is_file() and p.name not in {"users.json", "channels.json", "integration_logs.json"}
        and not any(part in SKIP_DIRS for part in p.parts)
    ]
    author_l = (author or "").strip().lower()
    rows: list[dict] = []
    for f in files:
        try:
            msgs = json.loads(f.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(msgs, list):
            continue
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("type") != "message" or m.get("subtype"):
                continue
            user_id = str(m.get("user") or "")
            prof = m.get("user_profile") or {}
            uname = str(prof.get("display_name") or prof.get("real_name") or prof.get("name") or "")
            if author_l and author_l not in {user_id.lower(), uname.lower()}:
                continue
            txt = _norm_ws(m.get("text") or "")
            if not txt:
                continue
            rec: dict = {
                "text": txt,
                "source": "slack",
                "author": uname or user_id,
                "origin": f"{f.parent.name}/{f.name}:{m.get('ts', i)}",
            }
            if include_context and i > 0:
                ctx_lines = []
                for prev in msgs[max(0, i - 3) : i]:
                    if isinstance(prev, dict) and prev.get("text"):
                        pu = (prev.get("user_profile") or {}).get("display_name") or prev.get("user") or "User"
                        ctx_lines.append(f"{pu}: {_norm_ws(prev['text'])[:220]}")
                if ctx_lines:
                    rec["context"] = "\n".join(ctx_lines)
            rows.append(rec)
    return rows


def scan_mbox(path: Path, from_email: str | None = None) -> list[dict]:
    """Parse Gmail Takeout / Thunderbird / Apple Mail .mbox archives."""
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*.mbox"))
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    from_l = (from_email or "").strip().lower()
    rows: list[dict] = []
    for f in files:
        box = mailbox.mbox(str(f), factory=lambda fp: email.message_from_binary_file(fp, policy=email.policy.default))
        try:
            for idx, msg in enumerate(box):
                sender = str(msg.get("From") or "")
                if from_l and from_l not in sender.lower():
                    continue
                body = _strip_email_quotes(_extract_email_plain_text(msg))
                if not body:
                    continue
                rows.append({
                    "text": body,
                    "source": "mbox",
                    "subject": str(msg.get("Subject") or ""),
                    "origin": f"{f.name}:{idx}",
                    "created_at": str(msg.get("Date") or ""),
                })
        finally:
            box.close()
    return rows


def scan_jsonl(path: Path, text_field: str = "text") -> list[dict]:
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*.jsonl"))
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    rows: list[dict] = []
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            continue
        if raw.startswith("["):
            items = json.loads(raw)
        else:
            items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for idx, rec in enumerate(items):
            if not isinstance(rec, dict):
                continue
            txt = _norm_ws(str(rec.get(text_field) or ""))
            if not txt:
                continue
            rows.append({
                **{k: v for k, v in rec.items() if k != text_field},
                "text": txt,
                "source": rec.get("source", "jsonl"),
                "origin": rec.get("origin", f"{f.name}:{idx}"),
            })
    return rows


def scan_auto(
    path: Path,
    *,
    author: str | None = None,
    from_email: str | None = None,
    text_col: str | None = None,
    text_field: str = "text",
    split_headings: bool = False,
    include_context: bool = False,
    exclude_retweets: bool = True,
    exclude_replies: bool = True,
) -> list[dict]:
    """Auto-detect and scan every supported file under a file or directory."""
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*"))
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    rows: list[dict] = []
    for f in files:
        suf = f.suffix.lower()
        name_l = f.name.lower()
        if suf in {".md", ".markdown", ".txt"}:
            rows.extend(scan_markdown(f, split_headings=split_headings))
        elif suf in {".csv", ".tsv"}:
            rows.extend(scan_csv(f, text_col=text_col))
        elif suf == ".mbox":
            rows.extend(scan_mbox(f, from_email=from_email))
        elif suf == ".jsonl":
            rows.extend(scan_jsonl(f, text_field=text_field))
        elif suf == ".js" and "tweet" in name_l:
            rows.extend(scan_x_archive(f, exclude_retweets=exclude_retweets, exclude_replies=exclude_replies))
        elif suf == ".json":
            try:
                peek = json.loads(f.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if isinstance(peek, dict) and isinstance(peek.get("messages"), list):
                rows.extend(scan_discord(f, author=author, include_context=include_context))
            elif isinstance(peek, list) and peek and isinstance(peek[0], dict):
                if peek[0].get("type") == "message":
                    rows.extend(scan_slack(f, author=author, include_context=include_context))
                elif "tweet" in peek[0] or "full_text" in peek[0]:
                    rows.extend(scan_x_archive(f, exclude_retweets=exclude_retweets, exclude_replies=exclude_replies))
                elif text_field in peek[0]:
                    rows.extend(scan_jsonl(f, text_field=text_field))
    return rows


def filter_and_dedup(rows: Iterable[dict], min_chars: int = 40, max_chars: int = 12000) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for idx, r in enumerate(rows):
        txt = _norm_ws(r.get("text") or "")
        if not (min_chars <= len(txt) <= max_chars):
            continue
        key = " ".join(txt.lower().split())[:140]
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": r.get("id", f"scan_{idx:05d}"), **r, "text": txt})
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Scan your local files and platform exports into raw.jsonl.")
    ap.add_argument(
        "--source",
        choices=["auto", "markdown", "csv", "x-archive", "discord", "slack", "mbox", "jsonl"],
        default="auto",
        help="Input export type (default: auto-detect every file in --path).",
    )
    ap.add_argument("--path", required=True, help="File or folder to scan.")
    ap.add_argument("--out", default="./raw_scanned.jsonl", help="Output JSONL path.")
    ap.add_argument("--author", default=None, help="Filter Discord/Slack messages to this author name/ID.")
    ap.add_argument("--from-email", default=None, help="Filter .mbox emails to this sender address.")
    ap.add_argument("--text-col", default=None, help="Explicit CSV column containing post text.")
    ap.add_argument("--text-field", default="text", help="JSON/JSONL field containing text (default: text).")
    ap.add_argument("--split-headings", action="store_true", help="Split Markdown files into chunks by heading.")
    ap.add_argument("--include-context", action="store_true", help="Attach prior 3 chat messages for Discord/Slack.")
    ap.add_argument("--keep-retweets", action="store_true", help="Include retweets when scanning X archives.")
    ap.add_argument("--keep-replies", action="store_true", help="Include @replies when scanning X archives.")
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--dry-run", action="store_true", help="Print scan stats without writing output file.")
    args = ap.parse_args(argv)

    p = Path(args.path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Scan path does not exist: {p}")

    if args.source == "markdown":
        raw = scan_markdown(p, split_headings=args.split_headings)
    elif args.source == "csv":
        raw = scan_csv(p, text_col=args.text_col)
    elif args.source == "x-archive":
        raw = scan_x_archive(p, exclude_retweets=not args.keep_retweets, exclude_replies=not args.keep_replies)
    elif args.source == "discord":
        raw = scan_discord(p, author=args.author, include_context=args.include_context)
    elif args.source == "slack":
        raw = scan_slack(p, author=args.author, include_context=args.include_context)
    elif args.source == "mbox":
        raw = scan_mbox(p, from_email=args.from_email)
    elif args.source == "jsonl":
        raw = scan_jsonl(p, text_field=args.text_field)
    else:
        raw = scan_auto(
            p,
            author=args.author,
            from_email=args.from_email,
            text_col=args.text_col,
            text_field=args.text_field,
            split_headings=args.split_headings,
            include_context=args.include_context,
            exclude_retweets=not args.keep_retweets,
            exclude_replies=not args.keep_replies,
        )

    cleaned = filter_and_dedup(raw, min_chars=args.min_chars, max_chars=args.max_chars)
    by_src = dict(Counter(r.get("source", "unknown") for r in cleaned))

    if args.dry_run:
        print(f"DRY_RUN: scanned={len(raw)} kept={len(cleaned)} sources={by_src}")
        return

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned) + ("\n" if cleaned else ""),
        encoding="utf-8",
    )
    print(f"SCAN_DONE: scanned={len(raw)} kept={len(cleaned)} sources={by_src} out={out_path}")


if __name__ == "__main__":
    main()
