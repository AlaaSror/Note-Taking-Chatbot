"""Low-level CRUD helpers for the ``Note`` model.

Every function takes an explicit SQLAlchemy ``Session`` so callers control
the transaction boundary (see ``database.database.get_session``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Note, utc_now


def create_note(
    session: Session,
    title: str,
    body: str = "",
    tags: Optional[list[str]] = None,
    category: str = "",
) -> Note:
    note = Note(title=title.strip(), body=body.strip(), category=category.strip())
    note.tag_list = tags or []
    session.add(note)
    session.flush()  # populate note.id without ending the transaction
    session.refresh(note)
    return note


def get_note(session: Session, note_id: int) -> Optional[Note]:
    return session.get(Note, note_id)


def get_all_notes(session: Session) -> list[Note]:
    return list(session.scalars(select(Note).order_by(Note.updated_at.desc())))


def update_note(
    session: Session,
    note_id: int,
    title: Optional[str] = None,
    body: Optional[str] = None,
    tags: Optional[list[str]] = None,
    category: Optional[str] = None,
    append_body: bool = False,
) -> Optional[Note]:
    note = session.get(Note, note_id)
    if note is None:
        return None
    if title is not None:
        note.title = title.strip()
    if body is not None:
        if append_body and note.body:
            note.body = f"{note.body}\n{body}".strip()
        else:
            note.body = body.strip()
    if tags is not None:
        note.tag_list = tags
    if category is not None:
        note.category = category.strip()
    note.updated_at = utc_now()
    session.flush()
    session.refresh(note)
    return note


def delete_note(session: Session, note_id: int) -> bool:
    note = session.get(Note, note_id)
    if note is None:
        return False
    session.delete(note)
    session.flush()
    return True
