"""In-memory conversational state.

This is intentionally kept separate from the notes database: it tracks
*dialogue* context (what note(s) we were just talking about, whether we're
waiting on a yes/no confirmation, chat transcript) rather than persisted
note data. It lives for the duration of a session and is safe to store in
``st.session_state`` in the Streamlit UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

from services.notes import NoteResult

Role = Literal["user", "assistant"]


@dataclass
class ChatMessage:
    role: Role
    content: str
    timestamp: str = ""


@dataclass
class PendingConfirmation:
    """A destructive/significant action awaiting explicit user confirmation.

    ``note_ids``/``note_titles`` are set instead of ``note_id``/``note_title``
    for a bulk action (action="delete_bulk") covering several notes at once,
    e.g. the user picked "both"/"all" during disambiguation.
    """

    action: str  # e.g. "delete", "delete_bulk", "overwrite"
    note_id: Optional[int] = None
    note_title: Optional[str] = None
    payload: dict = field(default_factory=dict)  # extra data needed to perform the action
    note_ids: Optional[list[int]] = None
    note_titles: Optional[list[str]] = None


@dataclass
class PendingDisambiguation:
    """A set of candidate notes we asked the user to choose between."""

    candidates: list[NoteResult]
    intended_action: str  # "update", "delete", "summarize", etc.
    payload: dict = field(default_factory=dict)


@dataclass
class PendingNoteCreation:
    """A note the user asked to create, but for which we still need the
    actual content before it can be saved. ``title``/``tags``/``category``
    may already be known (e.g. from "create a note called X") -- we're just
    waiting on the body text.
    """

    title: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    category: Optional[str] = None


@dataclass
class ActionRecord:
    """A single undoable action, pushed after a create/update/delete succeeds.

    ``before`` holds a full snapshot of the note's fields *prior* to the
    action (``None`` for "create", since there was nothing before it).
    Undo pops the most recent record and reverses it.
    """

    action_type: str  # "create" | "update" | "delete"
    note_id: int
    note_title: str
    before: Optional[dict] = None  # dict shape: title/body/tags/category


class ConversationMemory:
    """Holds everything needed to resolve context-dependent follow-ups."""

    def __init__(self) -> None:
        self.history: list[ChatMessage] = []
        self.last_note: Optional[NoteResult] = None
        self.last_mentioned_notes: list[NoteResult] = []
        self.pending_confirmation: Optional[PendingConfirmation] = None
        self.pending_disambiguation: Optional[PendingDisambiguation] = None
        self.pending_note_creation: Optional[PendingNoteCreation] = None
        self.action_history: list[ActionRecord] = []

    # -- history -----------------------------------------------------
    def add_message(self, role: Role, content: str) -> None:
        timestamp = datetime.now().strftime("%I:%M %p").lstrip("0")
        self.history.append(ChatMessage(role=role, content=content, timestamp=timestamp))

    def recent_history_text(self, n: int = 8) -> str:
        recent = self.history[-n:]
        return "\n".join(f"{m.role}: {m.content}" for m in recent)

    # -- note context --------------------------------------------------
    def remember_note(self, note: NoteResult) -> None:
        self.last_note = note
        self.last_mentioned_notes = [note]

    def remember_notes(self, notes: list[NoteResult]) -> None:
        self.last_mentioned_notes = notes
        if len(notes) == 1:
            self.last_note = notes[0]

    def resolve_reference(self, ordinal: Optional[int] = None) -> Optional[NoteResult]:
        """Resolve a phrase like 'it', 'that note', or 'the second one'.

        ``ordinal`` is 1-indexed if provided (e.g. 2 for "the second one").
        """
        if ordinal is not None and 1 <= ordinal <= len(self.last_mentioned_notes):
            return self.last_mentioned_notes[ordinal - 1]
        return self.last_note

    # -- confirmation state -------------------------------------------
    def set_pending_confirmation(self, pending: PendingConfirmation) -> None:
        self.pending_confirmation = pending

    def clear_pending_confirmation(self) -> None:
        self.pending_confirmation = None

    def set_pending_disambiguation(self, pending: PendingDisambiguation) -> None:
        self.pending_disambiguation = pending

    def clear_pending_disambiguation(self) -> None:
        self.pending_disambiguation = None

    # -- note-creation state --------------------------------------------
    def set_pending_note_creation(self, pending: PendingNoteCreation) -> None:
        self.pending_note_creation = pending

    def clear_pending_note_creation(self) -> None:
        self.pending_note_creation = None

    # -- undo history ----------------------------------------------------
    def push_action(self, record: ActionRecord) -> None:
        self.action_history.append(record)

    def pop_action(self) -> Optional[ActionRecord]:
        if not self.action_history:
            return None
        return self.action_history.pop()
