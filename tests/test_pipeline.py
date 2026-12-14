"""Offline unit tests for tinker-lora-kit (scanners, cleaner, presets, promotion gate, router ranking, MCP)."""
from __future__ import annotations

import csv
import email.message
import json
import mailbox
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tinker_lora_kit.clean_dataset import detect_format, is_clean, length_band, main as clean_main, scrub_text
from tinker_lora_kit.router_core import clean_model_text, load_router_config, rank_candidates
from tinker_lora_kit.mcp_server import handle_rpc_message
from tinker_lora_kit.presets import PRESETS, build_user_prompt
from tinker_lora_kit.scan_data import (
    filter_and_dedup,
    scan_auto,
    scan_csv,
    scan_discord,
    scan_jsonl,
    scan_markdown,
    scan_mbox,
    scan_slack,
    scan_x_archive,
)
from tinker_lora_kit.train_local_judge import auc_score
from tinker_lora_kit.train_lora_tinker import evaluate_promotion_gate


class TestDataScanners(unittest.TestCase):
    def test_all_scanners_and_auto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Markdown with YAML frontmatter
            (root / "note.md").write_text(
                "---\ntitle: Test Note\n---\n\n# First Section\n\n"
                "Small specialist LoRAs keep voice consistent across every channel.\n\n"
                "## Second Section\n\nClean datasets outperform huge noisy scrapes every time.\n",
                encoding="utf-8",
            )

            # 2. LinkedIn Shares.csv
            with (root / "Shares.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["Date", "ShareCommentary"])
                w.writeheader()
                w.writerow({
                    "Date": "2026-11-01",
                    "ShareCommentary": "We cut ad creative turnaround from 5 days to 24 hours by separating ideation from editing.",
                })

            # 3. X archive tweets.js
            tweets = [
                {"tweet": {"id_str": "1", "full_text": "Training a narrow 3.4B LoRA on 300 clean examples costs less than a coffee."}},
                {"tweet": {"id_str": "2", "full_text": "RT @someone: retweet should be excluded by default"}},
                {"tweet": {"id_str": "3", "full_text": "@friend reply should be excluded by default", "in_reply_to_status_id_str": "99"}},
            ]
            (root / "tweets.js").write_text("window.YTD.tweets.part0 = " + json.dumps(tweets) + ";", encoding="utf-8")

            # 4. DiscordChatExporter JSON
            discord_doc = {
                "channel": {"name": "client-ops"},
                "messages": [
                    {"id": "m1", "author": {"id": "u1", "name": "client", "isBot": False}, "content": "did the new ads go live yet?"},
                    {"id": "m2", "author": {"id": "u2", "name": "founder", "isBot": False}, "content": "two hooks are live now and the third exports in 20 minutes"},
                    {"id": "m3", "author": {"id": "u3", "name": "bot", "isBot": True}, "content": "Automated notification from bot"},
                ],
            }
            (root / "discord_channel.json").write_text(json.dumps(discord_doc), encoding="utf-8")

            # 5. Slack channel JSON
            slack_msgs = [
                {"type": "message", "user": "U1", "ts": "1.0", "text": "can we ship the release today?"},
                {"type": "message", "user": "U2", "ts": "2.0", "text": "yes, tests passed on main and the release build is ready now"},
            ]
            (root / "slack_2026-12-01.json").write_text(json.dumps(slack_msgs), encoding="utf-8")

            # 6. Email .mbox with quoted reply & signature
            mbox_path = root / "Sent.mbox"
            box = mailbox.mbox(str(mbox_path))
            msg = email.message.EmailMessage()
            msg["From"] = "me@example.com"
            msg["To"] = "client@example.com"
            msg["Subject"] = "Weekly update"
            msg.set_content(
                "Two new hooks are live in the account today and early CTR looks strong.\n\n"
                "-- \nMy Signature\n\nOn Mon, Client wrote:\n> Old quoted message"
            )
            box.add(msg)
            box.flush()
            box.close()

            # Verify individual scanners
            md_rows = scan_markdown(root / "note.md", split_headings=True)
            self.assertEqual(len(md_rows), 2)
            self.assertNotIn("title: Test Note", md_rows[0]["text"])

            csv_rows = scan_csv(root / "Shares.csv")
            self.assertEqual(len(csv_rows), 1)
            self.assertIn("creative turnaround", csv_rows[0]["text"])

            x_rows = scan_x_archive(root / "tweets.js")
            self.assertEqual(len(x_rows), 1)
            self.assertIn("3.4B LoRA", x_rows[0]["text"])

            dc_rows = scan_discord(root / "discord_channel.json", author="founder", include_context=True)
            self.assertEqual(len(dc_rows), 1)
            self.assertIn("client: did the new ads go live yet?", dc_rows[0]["context"])

            sl_rows = scan_slack(root / "slack_2026-12-01.json", author="U2", include_context=True)
            self.assertEqual(len(sl_rows), 1)
            self.assertIn("U1: can we ship", sl_rows[0]["context"])

            mb_rows = scan_mbox(mbox_path, from_email="me@example.com")
            self.assertEqual(len(mb_rows), 1)
            self.assertNotIn("My Signature", mb_rows[0]["text"])
            self.assertNotIn("Old quoted message", mb_rows[0]["text"])

            # Verify auto scanner collects all 6 sources
            auto_rows = filter_and_dedup(scan_auto(root, from_email="me@example.com"), min_chars=25)
            sources = {r["source"] for r in auto_rows}
            self.assertEqual(sources, {"markdown", "csv", "x_archive", "discord", "slack", "mbox"})


class TestCleanerAndPresets(unittest.TestCase):
    def test_scrub_and_detect_format(self):
        dirty = (
            "Check this out https://lnkd.in/abc123 @randomhandle #AI #Growth\n\n"
            "→ First real concrete lesson with numbers\n"
            "→ Second concrete lesson from real ops\n"
            "→ Third concrete lesson for the team\n\n"
            "Found this useful? Repost this and DM me 'GUIDE' below!"
        )
        cleaned = scrub_text(dirty)
        self.assertTrue(is_clean(cleaned))
        self.assertNotIn("lnkd.in", cleaned)
        self.assertNotIn("#AI", cleaned)
        self.assertNotIn("@randomhandle", cleaned)
        self.assertNotIn("Repost this", cleaned)
        self.assertEqual(detect_format(cleaned), "arrows")
        self.assertEqual(length_band(300), "short (250-650 chars)")

    def test_end_to_end_clean_cli_offline(self):
        sample = Path(__file__).resolve().parent.parent / "examples" / "sample_raw.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_data"
            clean_main(["--input", str(sample), "--out-dir", str(out_dir), "--heuristic-sparks", "--eval-count", "2"])
            train_rows = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            eval_rows = [json.loads(l) for l in (out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(eval_rows), 2)
            self.assertEqual(len(train_rows), 6)
            self.assertTrue(all("Spark:" in r["user_prompt"] for r in train_rows))
            self.assertFalse({r["id"] for r in train_rows} & {r["id"] for r in eval_rows})

    def test_public_youtube_comments_demo_dataset(self):
        demo = Path(__file__).resolve().parent.parent / "examples" / "youtube_comments_demo" / "raw.jsonl"
        scanned = scan_jsonl(demo)
        self.assertGreaterEqual(len(scanned), 300)
        self.assertTrue(all(is_clean(r["text"]) for r in scanned))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "yt_demo_run"
            clean_main([
                "--input",
                str(demo),
                "--out-dir",
                str(out_dir),
                "--preset",
                "x_reply",
                "--heuristic-sparks",
                "--eval-count",
                "30",
            ])
            train_rows = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            eval_rows = [json.loads(l) for l in (out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(eval_rows), 30)
            self.assertGreaterEqual(len(train_rows), 270)
            self.assertFalse({r["id"] for r in train_rows} & {r["id"] for r in eval_rows})
            self.assertTrue(all("Parent tweet:" in r["user_prompt"] for r in train_rows))

    def test_all_presets_build_prompts(self):
        for name in PRESETS:
            prompt = build_user_prompt(name, spark="concrete fact about deployment latency")
            self.assertTrue(len(prompt) > 10)


class TestJudgeGateRouterAndMCP(unittest.TestCase):
    def test_auc_and_promotion_gate(self):
        self.assertEqual(auc_score([0.9, 0.8], [0.2, 0.1]), 100.0)
        self.assertEqual(auc_score([0.1, 0.2], [0.8, 0.9]), 0.0)

        ctrl = {"mean_p_human_pct": 82.0, "format_match_pct": 90.0, "url_leaks": 0, "hashtag_leaks": 0}
        good = {"mean_p_human_pct": 85.0, "format_match_pct": 92.0, "url_leaks": 0, "hashtag_leaks": 0}
        bad = {"mean_p_human_pct": 76.0, "format_match_pct": 92.0, "url_leaks": 1, "hashtag_leaks": 0}
        self.assertTrue(evaluate_promotion_gate(good, ctrl)["promote"])
        gate_bad = evaluate_promotion_gate(bad, ctrl)
        self.assertFalse(gate_bad["promote"])
        self.assertEqual(len(gate_bad["reasons"]), 2)

    def test_rank_candidates_and_clean_text(self):
        self.assertEqual(clean_model_text("<|content_thinking|>abc<|content_text|>real output<|end|>"), "real output")
        good_arrows = "Intro line.\n\n→ Point one with detail\n→ Point two with detail\n→ Point three with detail\n\n" + ("word " * 120)
        leaky = "Intro https://bit.ly/fake\n\n→ Point one\n→ Point two\n→ Point three"
        ranked = rank_candidates([leaky, good_arrows], [0.99, 0.82], want_format="arrows", want_length_band="medium (650-1250 chars)")
        self.assertEqual(ranked[0]["text"], good_arrows)
        self.assertTrue(ranked[0]["clean"])

    def test_router_config_from_json_file(self):
        example = Path(__file__).resolve().parent.parent / "router.config.example.json"
        with mock.patch.dict("os.environ", {"ROUTER_CONFIG_PATH": str(example), "ROUTER_MODELS_JSON": ""}):
            cfg = load_router_config()
            self.assertIn("linkedin", cfg["tasks"])
            self.assertEqual(cfg["tasks"]["x_reply"]["preset"], "x_reply")

    def test_mcp_protocol_and_retry(self):
        init = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "tinker-lora-kit")

        listed = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(tool_names, ["list_lora_specialists", "draft_with_lora", "score_drafts"])

        # Mock router returning low score first, then higher score on automatic retry
        fake_responses = [
            {"text": "first draft", "p_human": 0.42, "clean": True},
            {"text": "better retry draft", "p_human": 0.88, "clean": True},
        ]
        with mock.patch("tinker_lora_kit.mcp_server._http_json", side_effect=fake_responses) as m:
            resp = handle_rpc_message({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "draft_with_lora",
                    "arguments": {"task": "short_tweet", "spark": "remix this into a punchy tweet about latency"},
                },
            })
            self.assertFalse(resp["result"]["isError"])
            payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual(payload["text"], "better retry draft")
            self.assertTrue(payload["retried"])
            self.assertTrue(payload["warnings"])
            self.assertEqual(m.call_count, 2)


if __name__ == "__main__":
    unittest.main()
