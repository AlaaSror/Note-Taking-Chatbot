"""Small parsing utilities shared across the services layer."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

_RELATIVE_PATTERNS = {
    "today": lambda now: now.replace(hour=0, minute=0, second=0, microsecond=0),
    "yesterday": lambda now: (now - timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    ),
    "this week": lambda now: now - timedelta(days=now.weekday()),
    "last week": lambda now: now - timedelta(days=now.weekday() + 7),
    "this month": lambda now: now.replace(day=1, hour=0, minute=0, second=0, microsecond=0),
}


def parse_relative_date(text: str, now: datetime | None = None) -> datetime | None:
    """Parse simple relative-date phrases like 'last week' or 'yesterday'.

    Returns the start of the matched period, or ``None`` if nothing matched.
    Falls back to ``dateutil`` for absolute dates (e.g. "July 4", "2024-01-01").
    """
    now = now or datetime.now(timezone.utc)
    lowered = text.lower()

    for phrase, resolver in _RELATIVE_PATTERNS.items():
        if phrase in lowered:
            return resolver(now)

    # Try an absolute date via dateutil, but only if the text looks date-ish
    # to avoid accidentally parsing unrelated free text as "today".
    if re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(/\d{2,4})?", lowered) or re.search(
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}", lowered
    ):
        try:
            from dateutil import parser as dateutil_parser

            return dateutil_parser.parse(text, fuzzy=True, default=now).replace(
                tzinfo=timezone.utc
            )
        except (ValueError, OverflowError):
            return None
    return None


def extract_hashtags(text: str) -> list[str]:
    """Extract '#tag' style hashtags from free text."""
    return re.findall(r"#(\w+)", text)


def clean_title_from_body(body: str, max_len: int = 60) -> str:
    """Generate a short title from the first line/sentence of a note body."""
    first_line = body.strip().splitlines()[0] if body.strip() else "Untitled Note"
    first_sentence = re.split(r"(?<=[.!?])\s", first_line)[0]
    title = first_sentence.strip().rstrip(".!?")
    if len(title) > max_len:
        title = title[:max_len].rsplit(" ", 1)[0] + "…"
    title = capitalize_first(title)
    return title or "Untitled Note"


def capitalize_first(text: str) -> str:
    """Capitalize the first letter of ``text``, leaving the rest untouched.

    A last-resort safety net for when a note's title/body ends up as a raw,
    lowercase-first fragment (e.g. an LLM response that didn't apply its
    usual cleanup for a casually-phrased message) -- this doesn't rewrite
    grammar or wording, just fixes sentence-initial casing so a note never
    visibly starts with a lowercase letter.
    """
    stripped = text
    if not stripped or stripped[0] in "-*":  # don't touch bullet lists
        return text
    return stripped[0].upper() + stripped[1:]


def maybe_bulletify(text: str) -> str:
    """Heuristically reformat an obvious list ("milk, eggs, and bread") into
    a Markdown bullet list. Used by the rule-based fallback path as a safety
    net -- the LLM path is instructed to do this itself in the system
    prompt. Leaves ordinary prose untouched.
    """
    stripped = text.strip()
    if not stripped or "\n" in stripped:
        return text  # already multi-line; don't second-guess it

    # Split on commas and "and", which is how people naturally list items.
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", stripped.rstrip("."))
    parts = [p.strip() for p in parts if p.strip()]

    # Only treat this as a list if there are several short, noun-phrase-like
    # items -- avoids mangling normal sentences that happen to contain "and".
    if len(parts) >= 3 and all(1 <= len(p.split()) <= 6 for p in parts):
        bullets = [f"- {p[0].upper() + p[1:] if len(p) > 1 else p.upper()}" for p in parts]
        return "\n".join(bullets)
    return text
