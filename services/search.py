"""Search notes by keyword, tag, category, date, or free-form/semantic query.

Two layers of search are combined:

1. **Keyword/tag/category/date scoring** -- fast, dependency-free, always
   available. Good for exact-ish matches ("docker", "#backend", "last week").
2. **LLM semantic re-ranking** (used when an LLM provider is configured) --
   for queries like "login security notes" that should match a note titled
   "OAuth Authentication" despite sharing no literal keywords. The keyword
   layer narrows candidates (e.g. by date), then the LLM judges topical
   relevance over that candidate set and returns the ids that actually
   matter. If no provider is configured, or the call fails, we transparently
   fall back to keyword-only results.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sqlalchemy.orm import Session

from agent.llm_client import call_llm, resolve_provider
from agent.prompts import SEARCH_SYSTEM_PROMPT, build_search_user_turn
from services.notes import NoteResult, all_notes
from services.parser import parse_relative_date

# Generic query/meta words that should NOT be treated as content keywords --
# either because they're structural English filler, or because they're
# already handled separately by the date filter (e.g. "today", "create").
_STOPWORDS = {
    "a", "an", "the", "my", "about", "for", "on", "in", "of", "did", "i",
    "write", "wrote", "note", "notes", "show", "find", "what", "was",
    "were", "is", "are", "to", "and", "or", "last", "this", "that",
    "create", "created", "make", "made", "add", "added", "any",
    "today", "yesterday", "week", "month", "day", "days", "recent", "recently",
    "me", "please", "can", "you", "do", "does", "have", "has",
}


@dataclass
class SearchQuery:
    keywords: list[str]
    tags: list[str]
    category: str | None
    since: str | None  # ISO date string, notes created/updated on/after this


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9']+", text.lower()) if t not in _STOPWORDS]


def build_query(raw_text: str, tags: list[str] | None = None, category: str | None = None) -> SearchQuery:
    since_dt = parse_relative_date(raw_text)
    return SearchQuery(
        keywords=_tokenize(raw_text),
        tags=[t.lower() for t in (tags or [])],
        category=category.lower() if category else None,
        since=since_dt.isoformat() if since_dt else None,
    )


def _last_activity(note: NoteResult) -> str:
    """Most recent timestamp for a note: updated_at if it's been edited,
    otherwise created_at (updated_at is None until a real edit happens)."""
    return note.updated_at or note.created_at


def _score(note: NoteResult, query: SearchQuery) -> float:
    haystack = f"{note.title} {note.body}".lower()
    score = 0.0
    for kw in query.keywords:
        if kw in haystack:
            score += 2.0 if kw in note.title.lower() else 1.0
    if query.tags:
        note_tags = {t.lower() for t in note.tags}
        overlap = len(note_tags & set(query.tags))
        score += overlap * 3.0
    if query.category and note.category.lower() == query.category:
        score += 3.0
    return score


def _keyword_search(candidates: list[NoteResult], query: SearchQuery, limit: int) -> list[NoteResult]:
    if not query.keywords and not query.tags and not query.category:
        # No specific topical filters (date filtering, if any, already
        # happened before this is called): return everything eligible.
        return candidates[:limit]

    scored = [(n, _score(n, query)) for n in candidates]
    scored = [pair for pair in scored if pair[1] > 0]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [n for n, _ in scored[:limit]]


def _snippet(text: str, max_len: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_len else text[:max_len].rsplit(" ", 1)[0] + "..."


def _llm_semantic_search(
    query_text: str, candidates: list[NoteResult], limit: int
) -> list[NoteResult] | None:
    """Ask the configured LLM to judge topical relevance over `candidates`.

    Returns None (not []) if no provider is configured or the call fails,
    so the caller can distinguish "couldn't try semantic search" from
    "tried it and found nothing".
    """
    if resolve_provider() is None or not candidates or not query_text.strip():
        return None

    by_id = {n.id: n for n in candidates}
    lines = []
    for n in candidates[:60]:  # cap prompt size
        tag_str = ", ".join(n.tags) if n.tags else "none"
        lines.append(
            f"id={n.id} | title=\"{n.title}\" | tags=[{tag_str}] | "
            f"category=\"{n.category or 'none'}\" | snippet=\"{_snippet(n.body)}\""
        )
    candidates_text = "\n".join(lines)

    raw = call_llm(
        SEARCH_SYSTEM_PROMPT,
        build_search_user_turn(query_text, candidates_text),
        max_tokens=400,
    )
    if raw is None:
        return None
    try:
        cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group(0))
        ids = data.get("relevant_ids", [])
        results = [by_id[i] for i in ids if i in by_id]
        return results[:limit]
    except Exception:
        return None


def search_notes(
    session: Session,
    raw_text: str = "",
    tags: list[str] | None = None,
    category: str | None = None,
    limit: int = 10,
) -> list[NoteResult]:
    """Run a combined keyword + tag + category + date + semantic search."""
    query = build_query(raw_text, tags=tags, category=category)
    candidates = all_notes(session)

    if query.since:
        candidates = [n for n in candidates if _last_activity(n) >= query.since]

    keyword_results = _keyword_search(candidates, query, limit)

    # If the keyword layer already found good matches on a topical query,
    # trust it -- it's cheaper and exact-ish matches are usually what's
    # wanted. Only reach for semantic re-ranking when keywords exist but
    # keyword search came up empty (the "login security" -> "OAuth
    # Authentication" case), or when there were no topical keywords at all
    # beyond a date filter (nothing to rank, so skip semantic entirely).
    if keyword_results or not query.keywords:
        return keyword_results

    semantic_results = _llm_semantic_search(raw_text, candidates, limit)
    if semantic_results:
        return semantic_results
    return keyword_results


def find_by_title_fragment(session: Session, fragment: str, limit: int = 10) -> list[NoteResult]:
    """Find notes whose title contains the given fragment (case-insensitive)."""
    fragment_l = fragment.lower().strip()
    if not fragment_l:
        return []
    return [n for n in all_notes(session) if fragment_l in n.title.lower()][:limit]
