"""Intent parsing: turn a free-text user message into structured intent.

Primary path: call an LLM (Anthropic Claude or Groq -- see "Provider
selection" below) with a strict JSON-output system prompt.

Fallback path: if no API key is configured for either provider, or the API
call fails for any reason, fall back to a small set of rule-based
regex/keyword heuristics so the app remains fully runnable offline / with no
API key at all. The fallback is intentionally conservative: when it is
unsure, it returns "unknown" so the chatbot asks a clarifying question
rather than guessing.

Provider selection
-------------------
Controlled by the ``LLM_PROVIDER`` environment variable:

- ``LLM_PROVIDER=anthropic`` (default if unset and ``ANTHROPIC_API_KEY`` is
  present) -- uses the ``anthropic`` SDK and ``ANTHROPIC_API_KEY``.
- ``LLM_PROVIDER=groq`` -- uses the ``groq`` SDK and ``GROQ_API_KEY``.

If ``LLM_PROVIDER`` is not set explicitly, the app auto-detects: it prefers
Anthropic if ``ANTHROPIC_API_KEY`` is set, otherwise falls back to Groq if
``GROQ_API_KEY`` is set, otherwise uses the rule-based parser.

Model names are configurable via ``NOTE_AGENT_MODEL`` (defaults depend on
provider -- see ``DEFAULT_MODELS`` below).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

from agent.llm_client import call_llm, resolve_provider
from agent.prompts import (
    INTENT_SYSTEM_PROMPT,
    NOTE_CONTENT_SYSTEM_PROMPT,
    build_note_content_user_turn,
    build_user_turn,
)

# Safety net: load .env here too, in case this module is imported directly
# (e.g. in a script or test) without going through app.py first.
load_dotenv()

# Kept for backwards compatibility with call sites (e.g. the UI sidebar)
# that import ``_resolve_provider`` from this module.
_resolve_provider = resolve_provider

VALID_INTENTS = {
    "add_note", "search_notes", "update_note", "delete_note", "view_note",
    "undo", "confirm", "deny", "reference_followup", "chit_chat", "unknown",
}


@dataclass
class ParsedIntent:
    intent: str = "unknown"
    title: Optional[str] = None
    body: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    category: Optional[str] = None
    search_query: Optional[str] = None
    reference_ordinal: Optional[int] = None
    reference_hint: Optional[str] = None
    append: bool = False
    replace_old: Optional[str] = None
    replace_new: Optional[str] = None
    confidence: float = 0.0

    @classmethod
    def from_json_dict(cls, data: dict) -> "ParsedIntent":
        intent = data.get("intent") if data.get("intent") in VALID_INTENTS else "unknown"
        return cls(
            intent=intent,
            title=data.get("title") or None,
            body=data.get("body") or None,
            tags=list(data.get("tags") or []),
            category=data.get("category") or None,
            search_query=data.get("search_query") or None,
            reference_ordinal=data.get("reference_ordinal"),
            reference_hint=data.get("reference_hint") or None,
            append=bool(data.get("append", False)),
            replace_old=data.get("replace_old") or None,
            replace_new=data.get("replace_new") or None,
            confidence=float(data.get("confidence", 0.5)),
        )


def _extract_json(text: str) -> dict:
    text = text.strip()
    # Strip accidental markdown fences just in case.
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output")
    return json.loads(match.group(0))


def parse_intent_llm(
    user_message: str, history_text: str, current_note_text: Optional[str] = None
) -> Optional[ParsedIntent]:
    """Try to parse intent via the configured LLM provider (Anthropic or Groq).

    ``current_note_text`` is the actual saved content of whichever note is
    currently in conversational scope (if any). Passing it lets the model
    ground "replace X with Y" style edits in what was really saved, rather
    than in the user's own earlier phrasing from the chat transcript --
    those two can diverge once a note's content has been cleaned up/rephrased
    at creation time.

    Returns None if no provider is configured, or on any API/parsing failure,
    so the caller can transparently fall back to the rule-based parser.
    """
    if resolve_provider() is None:
        return None
    user_turn = build_user_turn(user_message, history_text, current_note_text)
    raw_text = call_llm(INTENT_SYSTEM_PROMPT, user_turn, max_tokens=700)
    if raw_text is None:
        return None
    try:
        data = _extract_json(raw_text)
        return ParsedIntent.from_json_dict(data)
    except Exception:
        # Any parsing failure -> fall back to rules rather than crash.
        return None


# ---------------------------------------------------------------------------
# Rule-based fallback
# ---------------------------------------------------------------------------

_ORDINAL_WORDS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5,
}


def _find_ordinal(text: str) -> Optional[int]:
    lowered = text.lower()
    for word, num in _ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", lowered):
            return num
    return None


def _find_quoted_or_hinted_title(text: str) -> Optional[str]:
    quoted = re.search(r"[\"']([^\"']+)[\"']", text)
    if quoted:
        return quoted.group(1)
    # "delete my standup note" -> "standup"
    m = re.search(
        r"(?:my|the)\s+(.+?)\s+note\b", text, flags=re.IGNORECASE
    )
    if m:
        return m.group(1).strip()
    # "delete the note about the old office address" / "update the note on
    # standup" -> "the old office address" / "standup". Checked after the
    # "my/the X note" form above since that's the more specific pattern.
    m = re.search(
        r"\bnote\s+(?:about|on|for|called|titled)\s+(.+?)(?=[.!?]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    return None


def _extract_hashtag_tags(text: str) -> list[str]:
    return re.findall(r"#(\w+)", text)


_TAG_CLAUSE_RE = re.compile(
    r"\s*,?\s*(?:and\s+)?(?:tag|label)\s+it\s+(?:as\s+)?(.+)$", re.IGNORECASE
)


def _extract_tag_clause(text: str) -> tuple[str, list[str]]:
    """Strip a trailing "...and tag it as X and Y" / "tag it X, Y" clause
    out of ``text``, returning (remaining_text, tags). This keeps tag
    instructions from leaking into a guessed title or body.
    """
    match = _TAG_CLAUSE_RE.search(text)
    if not match:
        return text, []
    remaining = text[: match.start()].strip().rstrip(".!,")
    tag_part = match.group(1).strip().rstrip(".!")
    tags = [
        t.strip().lower()
        for t in re.split(r"\s*(?:,|and)\s*", tag_part)
        if t.strip()
    ]
    return remaining, tags


_PREFIX_PHRASES = [
    r"^(?:please\s+)?(?:can you\s+)?(?:keep|make|create|add|save|write|jot down|note down)\s+"
    r"(?:a\s+)?note\s+(?:for|about|on|that|saying)?\s*:?\s*",
    r"^note\s+that\s*:?\s*",
    r"^(?:i want to |i'd like to )?note down\s*:?\s*",
    r"^remember\s+(?:that|this)\s*:?\s*",
]


def _strip_instruction_prefix(text: str) -> str:
    """Strip leading command phrasing so a raw message can serve as a note
    body without echoing back the user's meta-instruction verbatim.

    Only used by the rule-based fallback; the LLM path is instructed to do
    this cleanup itself in the system prompt.
    """
    cleaned = text.strip()
    for pattern in _PREFIX_PHRASES:
        new_cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
        if new_cleaned != cleaned:
            cleaned = new_cleaned.strip()
            break
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned or text.strip()


_CREATION_FILLER_WORDS = {
    "create", "a", "an", "the", "new", "note", "make", "add", "please",
    "can", "you", "about", "on", "titled", "called", "for", "keep", "write",
    "jot", "down", "that", "saying", "i", "want", "to", "id", "like",
}


def _looks_like_bare_creation_request(text: str, title: Optional[str]) -> bool:
    """True if, once the note command words (and any extracted title) are
    stripped out, nothing meaningful remains -- e.g. "create a new note".
    """
    working = text.lower()
    if title:
        working = working.replace(title.lower(), " ")
    words = [w for w in re.findall(r"[a-z']+", working) if w not in _CREATION_FILLER_WORDS]
    return len(words) == 0


# Matches instruction-shaped phrases that only *reference* content without
# actually stating it, e.g. "add today's conclusion to it" or "include the
# meeting notes to it". These should NOT be stored as the note body.
_VAGUE_CONTENT_REFERENCE_RE = re.compile(
    r"^(?:add|include|put|jot down|note down)\s+(?:today'?s?|the|our|my)\s+\w+\s+"
    r"(?:to\s+it|to\s+the\s+note|in\s+it)\.?$",
    re.IGNORECASE,
)


def _looks_like_vague_content_reference(text: str) -> bool:
    return bool(_VAGUE_CONTENT_REFERENCE_RE.match(text.strip()))


# "note down what happened at standup" / "make a note of how the call went"
# -- these describe what to write about, not the content itself.
_UNANSWERED_QUESTION_RE = re.compile(r"^(what|how|why|who|when|which)\b", re.IGNORECASE)


def _looks_like_unanswered_question(text: str) -> bool:
    return bool(_UNANSWERED_QUESTION_RE.match(text.strip()))


def parse_intent_rules(user_message: str) -> ParsedIntent:
    """Conservative regex/keyword fallback intent parser."""
    text = user_message.strip()
    lowered = text.lower()

    if is_short_yes(text):
        return ParsedIntent(intent="confirm", confidence=0.9)
    if is_short_no(text):
        return ParsedIntent(intent="deny", confidence=0.9)

    ordinal = _find_ordinal(text)
    hint = _find_quoted_or_hinted_title(text)
    tags = _extract_hashtag_tags(text)

    if re.search(r"\b(undo|revert|go back)\b", lowered):
        return ParsedIntent(intent="undo", confidence=0.8)

    replace_match = re.search(r"\breplace\s+(.+?)\s+with\s+(.+)", text, flags=re.IGNORECASE)
    if replace_match:
        return ParsedIntent(
            intent="update_note",
            replace_old=replace_match.group(1).strip().rstrip(".!"),
            replace_new=replace_match.group(2).strip().rstrip(".!"),
            reference_ordinal=ordinal,
            reference_hint=hint,
            confidence=0.75,
        )

    if re.search(r"\b(delete|remove|trash)\b", lowered):
        return ParsedIntent(
            intent="delete_note", reference_ordinal=ordinal, reference_hint=hint, confidence=0.7
        )

    has_reference_pronoun = bool(re.search(r"\b(it|that note|that one)\b", lowered))
    if re.search(r"\b(display|show|view|read|summarize|summary)\b", lowered) and (
        has_reference_pronoun or ordinal is not None
    ):
        return ParsedIntent(
            intent="view_note", reference_ordinal=ordinal, reference_hint=hint, confidence=0.7
        )

    # Question-style ("what did I write/create today?") and explicit search
    # verbs must be checked BEFORE the add_note check below, since words
    # like "create"/"write" also appear in add_note phrasing -- without this
    # ordering, "what did I create today" would be misread as a request to
    # create a note titled "what did I create today".
    is_question = bool(re.match(r"^(what|when|which)\b", lowered))
    is_search_verb = bool(re.search(r"\b(show|find|search|look up)\b", lowered)) or bool(
        re.search(r"\blist\s+(my\s+)?notes\b", lowered)
    )
    if is_question or is_search_verb:
        return ParsedIntent(intent="search_notes", search_query=text, confidence=0.65)

    if re.search(
        r"\b(create|add|save|remember|new note|make a note|note that|note down)\b", lowered
    ) and not re.search(r"\balso\s+add\b|\badd\b.*\b(too|as well)\b", lowered):
        # Capture a title after "titled X"/"called X", but stop before any
        # trailing "with the content ..." / "with content ..." or
        # "tag it as ..." clause so we don't swallow the note's body or its
        # tag instructions into the title.
        # "titled X" / "called X" name an EXACT title -- capture through to
        # end of clause. "about X" / "on X" name a TOPIC, which may be
        # immediately followed by the actual content (e.g. "note about the
        # team standup, we agreed to move it to Tuesdays") -- for those,
        # stop at the first comma/dash/semicolon too, so real content isn't
        # swallowed into the title and lost.
        title_match = re.search(
            r"note (?:titled|called)\s+(.+?)"
            r"(?=[.!?]|\s+with\s+(?:the\s+)?content\b"
            r"|\s*,?\s*(?:and\s+)?(?:tag|label)\s+it\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        if not title_match:
            title_match = re.search(
                r"note (?:about|on)\s+(.+?)"
                r"(?=[.!?,;]|\s+[-\u2013\u2014]\s+"
                r"|\s+with\s+(?:the\s+)?content\b"
                r"|\s*,?\s*(?:and\s+)?(?:tag|label)\s+it\b|$)",
                text,
                flags=re.IGNORECASE,
            )
        title = title_match.group(1).strip().title() if title_match else None
        explicit_tags = list(tags)
        title, tag_clause_tags = _extract_tag_clause(title) if title else (title, [])
        explicit_tags = explicit_tags or tag_clause_tags
        body_match = re.search(r"with\s+(?:the\s+)?content\s+(.+)", text, flags=re.IGNORECASE)

        if body_match:
            body = body_match.group(1).strip()
            body, extra_tags = _extract_tag_clause(body)
            explicit_tags = explicit_tags or extra_tags
        else:
            if title_match:
                # Only look at whatever comes AFTER the "note called X"
                # clause -- that's the only part that could plausibly be
                # real content the user supplied alongside the title.
                remainder = text[title_match.end():].strip().lstrip(".!?:,- ").strip()
            else:
                # Strip the "create a note"/"note down"/etc. command
                # phrasing first, so the checks below see whatever content
                # (if any) actually follows it.
                remainder = _strip_instruction_prefix(text)

            remainder, extra_tags = _extract_tag_clause(remainder)
            explicit_tags = explicit_tags or extra_tags

            if not remainder:
                body = None  # e.g. "create a note called AI Research" -- no content yet
            elif _looks_like_vague_content_reference(remainder):
                # e.g. "...called AI Research. add today's conclusion to it"
                # -- references content without ever stating it.
                body = None
            elif _looks_like_unanswered_question(remainder):
                # e.g. "note down what happened at standup" -- describes
                # what to write about, not the content itself.
                body = None
            elif _looks_like_bare_creation_request(remainder, None):
                # e.g. "create a new note" -- nothing but command words.
                body = None
            else:
                body = remainder
        return ParsedIntent(
            intent="add_note", title=title, body=body, tags=explicit_tags, confidence=0.6
        )

    if re.search(r"\b(too|also|as well)\b", lowered) and re.search(
        r"\b(add|include)\b", lowered
    ):
        append_match = re.search(
            r"\b(?:also\s+)?(?:add|include)\s+(?:that\s+)?(.+?)(?:\s+(?:too|as well))?\.?$",
            text,
            flags=re.IGNORECASE,
        )
        append_body = (append_match.group(1).strip() if append_match else text) or text
        if append_body:
            append_body = append_body[0].upper() + append_body[1:]
        return ParsedIntent(
            intent="update_note",
            body=append_body,
            append=True,
            reference_ordinal=ordinal,
            reference_hint=hint,
            confidence=0.6,
        )

    if re.search(r"\b(update|edit|change|rename|modify)\b", lowered):
        new_title_match = re.search(r"rename (?:it |that )?to (.+)", lowered)
        return ParsedIntent(
            intent="update_note",
            title=new_title_match.group(1).strip() if new_title_match else None,
            body=text if not new_title_match else None,
            reference_ordinal=ordinal,
            reference_hint=hint,
            confidence=0.55,
        )

    if has_reference_pronoun:
        return ParsedIntent(
            intent="reference_followup",
            body=text,
            reference_ordinal=ordinal,
            reference_hint=hint,
            confidence=0.4,
        )

    if re.search(r"\b(hi|hello|hey|thanks|thank you)\b", lowered):
        return ParsedIntent(intent="chit_chat", confidence=0.7)

    return ParsedIntent(intent="unknown", confidence=0.2)


def clean_note_content_llm(
    raw_text: str, existing_title: Optional[str] = None
) -> Optional[dict]:
    """Clean up a raw reply to "what would you like the note to say?" via the
    LLM: fix typos/casing, produce a title, and infer tags/category -- the
    same quality bar as a normal add_note, but for the two-step
    ask-then-answer flow, which doesn't go through intent classification.

    Returns None (caller should fall back to the rule-based cleanup) if no
    provider is configured or the call/parse fails for any reason.
    """
    if resolve_provider() is None:
        return None
    user_turn = build_note_content_user_turn(raw_text, existing_title)
    raw_response = call_llm(NOTE_CONTENT_SYSTEM_PROMPT, user_turn, max_tokens=500)
    if raw_response is None:
        return None
    try:
        return _extract_json(raw_response)
    except Exception:
        return None


def is_short_yes(text: str) -> bool:
    from agent.confirmation import is_affirmative
    return is_affirmative(text)


def is_short_no(text: str) -> bool:
    from agent.confirmation import is_negative
    return is_negative(text)


def parse_intent(
    user_message: str, history_text: str = "", current_note_text: Optional[str] = None
) -> ParsedIntent:
    """Main entry point: try the LLM parser, fall back to rules."""
    result = parse_intent_llm(user_message, history_text, current_note_text)
    if result is not None and result.confidence >= 0.4:
        return result
    return parse_intent_rules(user_message)
