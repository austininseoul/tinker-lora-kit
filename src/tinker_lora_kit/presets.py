"""Task presets (system prompts, format rules, and prompt builders) for specialist LoRAs."""
from __future__ import annotations

from dataclasses import dataclass


FORMAT_RULES: dict[str, str] = {
    "arrows": "Use '→ ' arrow lines for key points (at least 3 lines). Never use '-', numbered lists, URLs, or hashtags.",
    "bullets": "Start every list item with '- ' (at least 3 items). Never use '→' arrows, numbers, URLs, or hashtags.",
    "numbered": "Use plain '1. 2. 3.' numbered items. Never use '→' arrows, '-', keycap emojis, URLs, or hashtags.",
    "stacked_beats": "Use 5 or more short 1-sentence standalone lines separated by blank lines. No bullets, arrows, or lists.",
    "dense_paragraphs": "Write 2 to 4 natural multi-sentence paragraphs (2-4 sentences each). No bullets, arrows, lists, or 1-line beats.",
}

SAAS_COPY_RULES: dict[str, str] = {
    "hero_block": "Exactly 3 labeled lines: 'Headline: ...' (2 to 9 words, sentence case), 'Subhead: ...' (1 to 2 plain sentences), 'CTA: ...' (2 to 4 words, sentence case).",
    "feature_card": "Exactly 2 labeled lines: 'Title: ...' (2 to 7 words, sentence case), 'Description: ...' (1 to 2 concrete benefit sentences).",
    "ux_copy": "1 to 2 concise sentences in second-person ('you'/'your'), goal-first, sentence case, direct, no filler words.",
    "error_message": "Clear, non-blaming error stating what happened and how to move forward. Never say 'Something went wrong'.",
}


@dataclass(frozen=True)
class TaskPreset:
    name: str
    system_prompt: str
    description: str


PRESETS: dict[str, TaskPreset] = {
    "social_post": TaskPreset(
        name="social_post",
        description="Structured LinkedIn or long-form X posts with strict style, format, and length rules.",
        system_prompt=(
            "You write crisp, high-signal, human-sounding posts strictly matching the requested Style, Format, FormatRule, "
            "Length band, and factual Spark. Hard rules: zero URLs, zero hashtags, zero keycap emojis, zero emoji bullet walls, "
            "zero em-dashes, zero AI cliches ('not X, it's Y', 'Read that again', 'Let that sink in', 'delve'), zero generic "
            "closer CTAs ('DM me', 'link in the comments'), and zero invented names or fake stats. Output only the post."
        ),
    ),
    "short_tweet": TaskPreset(
        name="short_tweet",
        description="Short, natural X posts from a terse factual Spark.",
        system_prompt=(
            "Turn a short rough spark into a tweet that sounds completely like a real person typing on X. "
            "Keep it sharp, direct, and natural, never like a marketer, AI assistant, or LinkedIn post. "
            "Stay faithful to the actual point and facts in the spark without inventing numbers, models, URLs, or @handles. "
            "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
            "'Here's how...', 'Fix:', em-dashes, or hashtags. Output only the tweet."
        ),
    ),
    "x_reply": TaskPreset(
        name="x_reply",
        description="Sharp, human X replies to a parent tweet.",
        system_prompt=(
            "You write sharp, natural, human-sounding X replies to a given parent tweet. "
            "Match the requested Length band and react naturally to the tweet (and Angle when provided). "
            "Hard rules: zero URLs, zero hashtags, zero @mentions, zero em-dashes, zero AI reply cliches "
            "('Great point', 'Spot on', 'This resonates', 'Love this', 'So true', 'What are you building', "
            "'Let's connect', 'Not X, it's Y', 'Read that again', 'Let that sink in', 'delve'), "
            "and zero corporate stiffness. Output only the reply text."
        ),
    ),
    "comms": TaskPreset(
        name="comms",
        description="Casual, direct Slack, Discord, or email replies stripped of corporate stiffness.",
        system_prompt=(
            "You write natural, casual, direct team and client messages like a real human on Discord or Slack. "
            "Follow the requested Length ('short' or 'long') and Format ('casual', 'paragraphs', 'bullets' with '- ', "
            "or 'numbered' with '1. 2. 3.'). Sound 100% human: practical, direct, zero corporate stiffness, zero AI filler "
            "(never say 'Certainly', 'I hope this finds you well', 'at your earliest convenience', 'Feel free to reach out'), "
            "zero '**Bold:**' section labels, zero '###' headings, zero em-dashes. Stay faithful to the facts. Output only the message."
        ),
    ),
    "saas_copy": TaskPreset(
        name="saas_copy",
        description="Crisp SaaS marketing and product UX copy in sentence case with zero buzzwords.",
        system_prompt=(
            "You write crisp, high-craft SaaS product UX and landing-page marketing copy matching the requested "
            "Surface, Component, Tone, FormatRule, and factual Spark. Follow modern SaaS conventions: sentence case, "
            "user goal first, second-person voice ('you', 'your'), short direct lines, zero AI buzzwords "
            "('elevate', 'supercharge', 'unleash', 'revolutionize', 'seamlessly', 'game-changer', 'delve'), zero URLs, "
            "zero hashtags, zero em-dashes, zero emojis, zero unprompted company names, and never write 'Something went wrong'. "
            "Output only the copy."
        ),
    ),
    "article_outline": TaskPreset(
        name="article_outline",
        description="High-retention long-form article outlines (title, opening hook, section headings).",
        system_prompt=(
            "You plan high-retention long-form articles like top founders and writers. "
            "Given a rough Brief, output a sharp Title, a punchy 2-4 line opening hook, and a clear sequence of section "
            "headings ('## ...') that tell a compelling story. Never use generic corporate titles "
            "('The Ultimate Guide to...', 'Unlocking the Power of...'), em-dashes, or fluff. Output only the outline."
        ),
    ),
}


def get_preset(name: str) -> TaskPreset:
    return PRESETS.get(name, PRESETS["social_post"])


def build_user_prompt(
    preset_name: str,
    *,
    spark: str,
    style: str = "tactical_playbook",
    fmt: str = "arrows",
    length_band: str = "medium (650-1250 chars)",
    parent_tweet: str = "",
    angle: str = "",
    context: str = "",
    channel_type: str = "team",
    surface: str = "marketing_landing",
    component: str = "hero_block",
    tone: str = "crisp_direct",
) -> str:
    """Build the exact user prompt expected by a specialist preset."""
    if preset_name == "short_tweet":
        base = spark if spark.lower().startswith("spark:") else f"Spark: {spark}"
        return f"Format: {fmt}\n{base}" if fmt and fmt not in ("auto", "arrows") else base

    if preset_name == "x_reply":
        pt = (parent_tweet or spark).strip()
        lb = length_band or "short (20-110 chars)"
        out = f"Parent tweet:\n{pt}\n\nLength: {lb}"
        if angle and angle.strip():
            out += f"\nAngle: {angle.strip()}"
        return out

    if preset_name == "comms":
        length_simple = "long" if "long" in (length_band or "").lower() else "short"
        fmt_simple = fmt if fmt in ("casual", "paragraphs", "bullets", "numbered") else "casual"
        ctx = (context or "Person A: hey quick update on this?").strip()
        return (
            f"Length: {length_simple}\n"
            f"Format: {fmt_simple}\n"
            f"Channel type: {channel_type}\n"
            f"Recent chat:\n{ctx}\n\n"
            f"Intent: {spark.strip()}\n\n"
            f"Write the reply:"
        )

    if preset_name == "saas_copy":
        rule = SAAS_COPY_RULES.get(component, SAAS_COPY_RULES["hero_block"])
        return (
            f"Surface: {surface}\n"
            f"Component: {component}\n"
            f"Tone: {tone}\n"
            f"FormatRule: {rule}\n"
            f"Spark: {spark.strip()}"
        )

    if preset_name == "article_outline":
        return f"Brief: {spark.strip()}\n\nWrite the article outline (Title, Opening Hook, and Section Headings):"

    # Default: social_post (LinkedIn / structured NoteTweet)
    rule = FORMAT_RULES.get(fmt, "")
    return f"Style: {style}\nFormat: {fmt}\nFormatRule: {rule}\nLength: {length_band}\nSpark: {spark.strip()}"
