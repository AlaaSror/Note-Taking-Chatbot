"""Helpers for detecting yes/no confirmation responses.

Kept as simple, dependency-free rule matching -- confirmation intent should
be unambiguous and fast, not routed through an LLM call.
"""

from __future__ import annotations

_YES_WORDS = {"yes", "y", "yep", "yeah", "confirm", "sure", "do it", "go ahead", "ok", "okay"}
_NO_WORDS = {"no", "n", "nope", "cancel", "stop", "don't", "dont", "never mind", "nevermind"}


def is_affirmative(text: str) -> bool:
    normalized = text.strip().lower().rstrip(".!")
    if normalized in _YES_WORDS:
        return True
    # Match on the leading word only, not any prefix -- "startswith('yes')"
    # would otherwise misfire on unrelated words like "yesterday".
    first_word = normalized.split()[0] if normalized.split() else ""
    return first_word in {"yes", "yep", "yeah"}


def is_negative(text: str) -> bool:
    normalized = text.strip().lower().rstrip(".!")
    if normalized in _NO_WORDS:
        return True
    # Same reasoning as above -- "startswith('no')" would otherwise misfire
    # on unrelated words like "note" or "nothing" ("note down my meeting").
    first_word = normalized.split()[0] if normalized.split() else ""
    return first_word in {"no", "nope"}


def confirmation_prompt(action_description: str) -> str:
    return f"{action_description}\nType **Yes** to confirm or **No** to cancel."
