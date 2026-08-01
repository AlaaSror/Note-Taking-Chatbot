"""Business-logic layer for note operations.

This sits between the conversational agent and the raw CRUD functions,
handling things like auto-title generation and formatting notes for
display in the chat UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from sqlalchemy.orm import Session

from database import crud
from database.models import Note
from services.parser import clean_title_from_body


@dataclass
class NoteResult:
    """A lightweight, session-independent snapshot of a note.

    We detach data from the SQLAlchemy object immediately after each
    operation so it can be safely passed around / stored in conversation
    memory after the DB session has closed.
    """

    id: int
    title: str
    body: str
    tags: list[str]
    category: str
    created_at: str
    updated_at: Optional[str] = None  # None until the note is actually edited

    @classmethod
    def from_note(cls, note: Note) -> "NoteResult":
        d = note.to_dict()
        return cls(**d)

    def format_short(self) -> str:
        tag_str = f" [{', '.join(self.tags)}]" if self.tags else ""
        cat_str = f" ({self.category})" if self.category else ""
        return f"**{self.title}**{cat_str}{tag_str}"

    def format_full(self) -> str:
        tag_str = ", ".join(self.tags) if self.tags else "none"
        cat_str = self.category or "none"
        timestamp_line = (
            f"Updated: {self.updated_at[:16].replace('T', ' ')}"
            if self.updated_at
            else f"Created: {self.created_at[:16].replace('T', ' ')} (never edited)"
        )
        return (
            f"**{self.title}**\n"
            f"{self.body}\n\n"
            f"_Category: {cat_str} | Tags: {tag_str} | {timestamp_line}_"
        )


def add_note(
    session: Session,
    title: str | None,
    body: str = "",
    tags: list[str] | None = None,
    category: str = "",
) -> NoteResult:
    """Create a note, auto-generating a title from the body if needed."""
    final_title = (title or "").strip() or clean_title_from_body(body)
    note = crud.create_note(session, title=final_title, body=body, tags=tags, category=category)
    return NoteResult.from_note(note)


def edit_note(
    session: Session,
    note_id: int,
    title: str | None = None,
    body: str | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    append_body: bool = False,
) -> NoteResult | None:
    note = crud.update_note(
        session,
        note_id,
        title=title,
        body=body,
        tags=tags,
        category=category,
        append_body=append_body,
    )
    return NoteResult.from_note(note) if note else None


def remove_note(session: Session, note_id: int) -> bool:
    return crud.delete_note(session, note_id)


def get_note_result(session: Session, note_id: int) -> NoteResult | None:
    note = crud.get_note(session, note_id)
    return NoteResult.from_note(note) if note else None


def all_notes(session: Session) -> list[NoteResult]:
    return [NoteResult.from_note(n) for n in crud.get_all_notes(session)]
