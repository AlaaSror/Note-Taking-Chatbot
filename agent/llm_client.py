"""Shared, provider-agnostic helper for one-shot LLM calls.

Both intent parsing (``agent/intent.py``) and semantic search re-ranking
(``services/search.py``) need to send a system prompt + user prompt to
whichever LLM provider is configured and get back raw text. This module is
the single place that knows how to do that for Anthropic and Groq, so the
provider-selection logic isn't duplicated across the codebase.
"""

from __future__ import annotations

import os
from typing import Optional

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-6",
    "groq": "llama-3.3-70b-versatile",
}


def resolve_provider() -> Optional[str]:
    """Decide which LLM provider (if any) to use, based on env vars.

    Explicit ``LLM_PROVIDER`` wins. Otherwise auto-detect: prefer Anthropic,
    fall back to Groq, fall back to None (callers should use a non-LLM path).
    """
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in ("anthropic", "groq"):
        return explicit
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    return None


def get_model(provider: str) -> str:
    return os.environ.get("NOTE_AGENT_MODEL") or DEFAULT_MODELS[provider]


def _call_anthropic(system_prompt: str, user_prompt: str, max_tokens: int) -> Optional[str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=get_model("anthropic"),
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text_blocks = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return "\n".join(text_blocks)
    except ImportError:
        return None


def _call_groq(system_prompt: str, user_prompt: str, max_tokens: int) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=get_model("groq"),
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content
    except ImportError:
        return None


def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 600) -> Optional[str]:
    """Call whichever LLM provider is configured. Returns None on any failure
    (no provider configured, missing SDK, network/API error) so callers can
    transparently fall back to a non-LLM code path.
    """
    provider = resolve_provider()
    if provider is None:
        return None
    try:
        if provider == "anthropic":
            return _call_anthropic(system_prompt, user_prompt, max_tokens)
        if provider == "groq":
            return _call_groq(system_prompt, user_prompt, max_tokens)
    except Exception:
        return None
    return None
