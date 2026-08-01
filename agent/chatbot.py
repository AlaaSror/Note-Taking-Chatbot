"""The conversational orchestrator.

``NoteChatbot.handle_message`` is the single entry point the UI calls. It:

1. Checks for a pending confirmation / disambiguation and resolves it first.
2. Otherwise parses intent (LLM or rule-based fallback).
3. Resolves any "that note" / "the second one" style references using
   ``ConversationMemory``.
4. Performs the requested operation, requiring confirmation for destructive
   or content-replacing actions and asking for disambiguation when a
   reference is ambiguous.
5. Never invents notes/results: if nothing matches, it says so plainly.
"""

from __future__ import annotations

import re

from database.database import get_session
from services import notes as notes_service
from services import search as search_service
from services.notes import NoteResult
from services.parser import capitalize_first, maybe_bulletify

from agent.confirmation import confirmation_prompt, is_negative
from agent.intent import ParsedIntent, clean_note_content_llm, parse_intent
from agent.memory import (
    ActionRecord,
    ConversationMemory,
    PendingConfirmation,
    PendingDisambiguation,
    PendingNoteCreation,
)


class NoteChatbot:
    def __init__(self, memory: ConversationMemory | None = None) -> None:
        self.memory = memory or ConversationMemory()

    # ------------------------------------------------------------------
    def handle_message(self, user_message: str) -> str:
        self.memory.add_message("user", user_message)
        response = self._route(user_message)
        self.memory.add_message("assistant", response)
        return response

    # ------------------------------------------------------------------
    def _route(self, user_message: str) -> str:
        # 1. Pending confirmation takes priority over everything else.
        if self.memory.pending_confirmation is not None:
            return self._resolve_confirmation(user_message)

        # 2. Pending note creation -- we asked the user for the note's
        # content and are waiting on their reply.
        if self.memory.pending_note_creation is not None:
            return self._resolve_pending_note_creation(user_message)

        # 3. Pending disambiguation ("which note did you mean?").
        if self.memory.pending_disambiguation is not None:
            return self._resolve_disambiguation(user_message)

        # 4. Normal intent parsing. Give the parser the ACTUAL saved content
        # of whichever note is currently in scope (if any) -- not just the
        # chat transcript -- so "update the time to X instead" style edits
        # ground replace_old in what's really stored rather than in the
        # user's own earlier (possibly since-cleaned-up) phrasing.
        current_note_text = None
        if self.memory.last_note is not None:
            current_note_text = f"{self.memory.last_note.title}\n{self.memory.last_note.body}"
        parsed = parse_intent(user_message, self.memory.recent_history_text(), current_note_text)

        handlers = {
            "add_note": self._handle_add,
            "search_notes": self._handle_search,
            "update_note": self._handle_update,
            "delete_note": self._handle_delete,
            "view_note": self._handle_summarize,
            "undo": self._handle_undo,
            "reference_followup": self._handle_reference_followup,
            "chit_chat": self._handle_chitchat,
            "confirm": lambda p, m: "There's nothing pending to confirm right now.",
            "deny": lambda p, m: "There's nothing pending to cancel right now.",
            "unknown": self._handle_unknown,
        }
        handler = handlers.get(parsed.intent, self._handle_unknown)
        return handler(parsed, user_message)

    # -- add -------------------------------------------------------------
    def _handle_add(self, parsed: ParsedIntent, raw: str) -> str:
        # If the user hasn't actually supplied any note content yet -- either
        # they gave no content at all ("create a new note") or only a vague
        # reference to content that was never stated ("add today's meeting
        # notes to it") -- don't invent a body or store the instruction
        # sentence itself. Ask for the real content instead.
        body = parsed.body
        if body and "\n-" not in body and "\n*" not in body:
            body = maybe_bulletify(body)
        if body:
            body = capitalize_first(body)
        title = capitalize_first(parsed.title) if parsed.title else parsed.title

        if not body or not body.strip():
            self.memory.set_pending_note_creation(
                PendingNoteCreation(
                    title=title, tags=parsed.tags, category=parsed.category
                )
            )
            if title:
                return f"Sure -- what would you like the note **{title}** to say?"
            return "Sure -- what would you like the note to say?"

        with get_session() as session:
            result = notes_service.add_note(
                session,
                title=title,
                body=body,
                tags=parsed.tags,
                category=parsed.category or "",
            )
        self.memory.remember_note(result)
        self.memory.push_action(
            ActionRecord(action_type="create", note_id=result.id, note_title=result.title)
        )
        return f"Done. I created **{result.title}**."

    def _resolve_pending_note_creation(self, user_message: str) -> str:
        """Handle the user's reply to "what would you like the note to say?"."""
        pending = self.memory.pending_note_creation
        assert pending is not None

        if is_negative(user_message) or user_message.strip().lower() in {
            "cancel", "never mind", "nevermind",
        }:
            self.memory.clear_pending_note_creation()
            return "Okay, I won't create that note."

        raw_reply = user_message.strip()
        cleaned = clean_note_content_llm(raw_reply, existing_title=pending.title)
        if cleaned:
            # An explicit correction in this reply ("make the title X", "call
            # it X") always wins over whatever title was guessed earlier --
            # even if that earlier guess was wrong (e.g. it accidentally
            # swallowed a trailing "...and tag it as X" clause).
            title_override = cleaned.get("title_override")
            title = title_override or pending.title or cleaned.get("title")
            body = cleaned.get("body") or raw_reply
            if cleaned.get("regenerate_tags"):
                tags = list(cleaned.get("tags") or [])
            else:
                tags = pending.tags or list(cleaned.get("tags") or [])
            category = pending.category or cleaned.get("category")
        else:
            # No LLM provider configured (or the call failed) -- fall back to
            # the same rule-based safety net used elsewhere in the app.
            body = raw_reply
            if "\n-" not in body and "\n*" not in body:
                body = maybe_bulletify(body)
            body = capitalize_first(body)
            title = pending.title
            tags = pending.tags
            category = pending.category

        with get_session() as session:
            result = notes_service.add_note(
                session,
                title=title,
                body=body,
                tags=tags,
                category=category or "",
            )
        self.memory.clear_pending_note_creation()
        self.memory.remember_note(result)
        self.memory.push_action(
            ActionRecord(action_type="create", note_id=result.id, note_title=result.title)
        )
        return f"Done. I created **{result.title}**."

    # -- search ------------------------------------------------------------
    def _handle_search(self, parsed: ParsedIntent, raw: str) -> str:
        query_text = parsed.search_query or raw
        with get_session() as session:
            results = search_service.search_notes(
                session, raw_text=query_text, tags=parsed.tags, category=parsed.category
            )
        if not results:
            self.memory.remember_notes([])
            return "I couldn't find any notes matching that. Nothing has been created or assumed."
        self.memory.remember_notes(results)
        lines = [f"I found {len(results)} matching note(s):"]
        for i, r in enumerate(results, start=1):
            lines.append(f"{i}. {r.format_short()}")
        return "\n".join(lines)

    # -- update ------------------------------------------------------------
    def _handle_update(self, parsed: ParsedIntent, raw: str) -> str:
        candidates = self._find_candidates(parsed)
        if candidates is None:
            return "I couldn't find any note matching that reference. Could you tell me which note you mean?"
        if len(candidates) > 1:
            self.memory.set_pending_disambiguation(
                PendingDisambiguation(
                    candidates=candidates,
                    intended_action="update",
                    payload={
                        "title": parsed.title,
                        "body": parsed.body,
                        "tags": parsed.tags,
                        "category": parsed.category,
                        "append": parsed.append,
                        "replace_old": parsed.replace_old,
                        "replace_new": parsed.replace_new,
                    },
                )
            )
            return self._disambiguation_prompt(candidates, "update")

        target = candidates[0]
        if parsed.replace_old and parsed.replace_new:
            return self._perform_text_replace(target, parsed.replace_old, parsed.replace_new)
        return self._perform_or_confirm_update(
            target,
            title=parsed.title,
            body=parsed.body,
            tags=parsed.tags,
            category=parsed.category,
            append=parsed.append,
        )

    def _perform_or_confirm_update(
        self,
        target: NoteResult,
        title: str | None,
        body: str | None,
        tags: list[str] | None,
        category: str | None,
        append: bool,
    ) -> str:
        # Appending content, renaming, or changing tags/category are
        # low-risk and don't need confirmation. *Replacing* the body's
        # content does -- regardless of how short the new text is, since a
        # short replacement can still discard everything the note had.
        is_replacement = bool(body) and not append
        if is_replacement:
            self.memory.set_pending_confirmation(
                PendingConfirmation(
                    action="overwrite",
                    note_id=target.id,
                    note_title=target.title,
                    payload={
                        "title": title, "body": body, "tags": tags,
                        "category": category, "append": append,
                    },
                )
            )
            return confirmation_prompt(
                f"You're about to replace most of the content of **{target.title}**."
            )

        before_snapshot = target.__dict__.copy()
        with get_session() as session:
            updated = notes_service.edit_note(
                session,
                target.id,
                title=title,
                body=body,
                tags=tags,
                category=category,
                append_body=append,
            )
        if updated is None:
            return "That note no longer exists, so I couldn't update it."
        self.memory.remember_note(updated)
        self.memory.push_action(
            ActionRecord(
                action_type="update",
                note_id=updated.id,
                note_title=updated.title,
                before=before_snapshot,
            )
        )
        return f"Updated **{updated.title}**."

    def _perform_text_replace(self, target: NoteResult, old: str, new: str) -> str:
        """Do a precise, in-place substring replacement within a note's
        body, preserving everything else. This is intentionally treated as
        low-risk (no confirmation) since -- unlike a full body overwrite --
        the rest of the note's content is left untouched.
        """
        if old.lower() not in target.body.lower():
            return (
                f"I couldn't find \"{old}\" in **{target.title}**, so nothing was changed. "
                f"Here's the current content:\n\n{target.format_full()}"
            )

        pattern = re.compile(re.escape(old), re.IGNORECASE)
        new_body = pattern.sub(new, target.body, count=1)

        before_snapshot = target.__dict__.copy()
        with get_session() as session:
            updated = notes_service.edit_note(session, target.id, body=new_body)
        if updated is None:
            return "That note no longer exists, so I couldn't update it."
        self.memory.remember_note(updated)
        self.memory.push_action(
            ActionRecord(
                action_type="update",
                note_id=updated.id,
                note_title=updated.title,
                before=before_snapshot,
            )
        )
        return f"Replaced \"{old}\" with \"{new}\" in **{updated.title}**."

    # -- delete ------------------------------------------------------------
    def _handle_delete(self, parsed: ParsedIntent, raw: str) -> str:
        candidates = self._find_candidates(parsed)
        if candidates is None:
            return "I couldn't find any note matching that reference. Could you tell me which note you mean?"
        if len(candidates) > 1:
            self.memory.set_pending_disambiguation(
                PendingDisambiguation(candidates=candidates, intended_action="delete")
            )
            return self._disambiguation_prompt(candidates, "delete")

        target = candidates[0]
        self.memory.set_pending_confirmation(
            PendingConfirmation(action="delete", note_id=target.id, note_title=target.title)
        )
        return confirmation_prompt(f"You're about to permanently delete **{target.title}**.")

    # -- reference follow-ups ("delete it", "summarize the second one") --
    def _handle_reference_followup(self, parsed: ParsedIntent, raw: str) -> str:
        lowered = raw.lower()
        if any(w in lowered for w in ("delete", "remove", "trash")):
            return self._handle_delete(parsed, raw)
        if any(w in lowered for w in ("summarize", "summary", "display", "show", "view", "read", "what does it say")):
            return self._handle_summarize(parsed, raw)
        if any(w in lowered for w in ("undo", "revert")):
            return self._handle_undo(parsed, raw)
        if any(w in lowered for w in ("rename", "update", "edit", "change", "add", "too", "also")):
            return self._handle_update(parsed, raw)
        return self._handle_unknown(parsed, raw)

    def _handle_summarize(self, parsed: ParsedIntent, raw: str) -> str:
        candidates = self._find_candidates(parsed)
        if not candidates:
            return "I don't have a note in context to summarize. Could you specify which one?"
        if len(candidates) > 1:
            self.memory.set_pending_disambiguation(
                PendingDisambiguation(candidates=candidates, intended_action="summarize")
            )
            return self._disambiguation_prompt(candidates, "summarize")
        target = candidates[0]
        return target.format_full()

    # -- undo ----------------------------------------------------------
    def _handle_undo(self, parsed: ParsedIntent, raw: str) -> str:
        record = self.memory.pop_action()
        if record is None:
            return "There's nothing to undo."

        if record.action_type == "create":
            with get_session() as session:
                removed = notes_service.remove_note(session, record.note_id)
            if not removed:
                return f"Couldn't undo: **{record.note_title}** no longer exists."
            if self.memory.last_note and self.memory.last_note.id == record.note_id:
                self.memory.last_note = None
            return f"Undone: removed the note **{record.note_title}** I just created."

        if record.action_type == "update":
            before = record.before or {}
            with get_session() as session:
                restored = notes_service.edit_note(
                    session,
                    record.note_id,
                    title=before.get("title"),
                    body=before.get("body"),
                    tags=before.get("tags"),
                    category=before.get("category"),
                    append_body=False,
                )
            if restored is None:
                return f"Couldn't undo: **{record.note_title}** no longer exists."
            self.memory.remember_note(restored)
            return f"Undone: reverted **{restored.title}** to its previous version."

        if record.action_type == "delete":
            before = record.before or {}
            with get_session() as session:
                restored = notes_service.add_note(
                    session,
                    title=before.get("title") or record.note_title,
                    body=before.get("body") or "",
                    tags=before.get("tags") or [],
                    category=before.get("category") or "",
                )
            self.memory.remember_note(restored)
            return f"Undone: restored **{restored.title}** (as a new note, since it was deleted)."

        return "Nothing was undone."

    # -- chit-chat / unknown ----------------------------------------------
    def _handle_chitchat(self, parsed: ParsedIntent, raw: str) -> str:
        return (
            "Hi! I can create, search, edit, and delete notes for you -- "
            "just tell me what you'd like to do."
        )

    def _handle_unknown(self, parsed: ParsedIntent, raw: str) -> str:
        return (
            "I'm not sure what you'd like me to do with your notes. "
            "You can ask me to create a note, search your notes, update one, or delete one."
        )

    # ------------------------------------------------------------------
    # Confirmation / disambiguation resolution
    # ------------------------------------------------------------------
    def _resolve_confirmation(self, user_message: str) -> str:
        from agent.confirmation import is_affirmative, is_negative

        pending = self.memory.pending_confirmation
        assert pending is not None

        # "undo" is a natural way to say "cancel that proposed action" while
        # a confirmation is pending, even though it isn't a literal "no".
        # This is scoped to this confirmation-resolution context only --
        # elsewhere "undo" means "revert my last change" (see _handle_undo).
        if user_message.strip().lower().startswith("undo"):
            self.memory.clear_pending_confirmation()
            return "Okay, I cancelled that action. Nothing was changed."

        if is_affirmative(user_message):
            self.memory.clear_pending_confirmation()
            if pending.action == "delete_bulk":
                note_ids = pending.note_ids or []
                deleted_titles = []
                with get_session() as session:
                    for note_id in note_ids:
                        before = notes_service.get_note_result(session, note_id)
                        removed = notes_service.remove_note(session, note_id)
                        if removed and before is not None:
                            deleted_titles.append(before.title)
                            if self.memory.last_note and self.memory.last_note.id == note_id:
                                self.memory.last_note = None
                            self.memory.push_action(
                                ActionRecord(
                                    action_type="delete",
                                    note_id=note_id,
                                    note_title=before.title,
                                    before=before.__dict__.copy(),
                                )
                            )
                if not deleted_titles:
                    return "Those notes no longer existed -- nothing to delete."
                listed = ", ".join(f"**{t}**" for t in deleted_titles)
                return f"Deleted {len(deleted_titles)} notes: {listed}."
            if pending.action == "delete":
                with get_session() as session:
                    before = notes_service.get_note_result(session, pending.note_id)
                    removed = notes_service.remove_note(session, pending.note_id)
                if removed:
                    if self.memory.last_note and self.memory.last_note.id == pending.note_id:
                        self.memory.last_note = None
                    if before is not None:
                        self.memory.push_action(
                            ActionRecord(
                                action_type="delete",
                                note_id=pending.note_id,
                                note_title=pending.note_title,
                                before=before.__dict__.copy(),
                            )
                        )
                    return f"Deleted **{pending.note_title}**."
                return "That note no longer existed -- nothing to delete."
            if pending.action == "overwrite":
                payload = pending.payload
                with get_session() as session:
                    before = notes_service.get_note_result(session, pending.note_id)
                    updated = notes_service.edit_note(
                        session,
                        pending.note_id,
                        title=payload.get("title"),
                        body=payload.get("body"),
                        tags=payload.get("tags"),
                        category=payload.get("category"),
                        append_body=payload.get("append", False),
                    )
                if updated is None:
                    return "That note no longer exists, so I couldn't update it."
                self.memory.remember_note(updated)
                if before is not None:
                    self.memory.push_action(
                        ActionRecord(
                            action_type="update",
                            note_id=updated.id,
                            note_title=updated.title,
                            before=before.__dict__.copy(),
                        )
                    )
                return f"Updated **{updated.title}**."
            return "Confirmed."
        if is_negative(user_message):
            self.memory.clear_pending_confirmation()
            return "Okay, I cancelled that action. Nothing was changed."
        subject = (
            ", ".join(f"**{t}**" for t in pending.note_titles)
            if pending.note_titles
            else f"**{pending.note_title}**"
        )
        return confirmation_prompt(f"Please confirm: are you sure about this action on {subject}?")

    def _resolve_disambiguation(self, user_message: str) -> str:
        pending = self.memory.pending_disambiguation
        assert pending is not None

        choices = self._match_disambiguation_choices(user_message, pending.candidates)
        if not choices:
            options = "\n".join(
                f"{i}. {c.format_short()}" for i, c in enumerate(pending.candidates, start=1)
            )
            return (
                "I didn't catch which one you meant. Please reply with a number "
                "(or \"all\"/\"both\" to select more than one):\n" + options
            )

        if len(choices) > 1:
            return self._resolve_multi_disambiguation(pending, choices)

        choice = choices[0]
        self.memory.clear_pending_disambiguation()
        self.memory.remember_note(choice)

        if pending.intended_action == "delete":
            self.memory.set_pending_confirmation(
                PendingConfirmation(action="delete", note_id=choice.id, note_title=choice.title)
            )
            return confirmation_prompt(f"You're about to permanently delete **{choice.title}**.")
        if pending.intended_action == "update":
            payload = pending.payload or {}
            if payload.get("replace_old") and payload.get("replace_new"):
                return self._perform_text_replace(
                    choice, payload["replace_old"], payload["replace_new"]
                )
            return self._perform_or_confirm_update(
                choice,
                title=payload.get("title"),
                body=payload.get("body"),
                tags=payload.get("tags"),
                category=payload.get("category"),
                append=bool(payload.get("append", False)),
            )
        if pending.intended_action == "summarize":
            return choice.format_full()
        return f"Got it, referring to **{choice.title}**."

    def _resolve_multi_disambiguation(
        self, pending: PendingDisambiguation, choices: list[NoteResult]
    ) -> str:
        """Handle a disambiguation reply that picked MORE THAN ONE candidate
        (e.g. "all", "both", "1 and 2").
        """
        if pending.intended_action == "delete":
            self.memory.clear_pending_disambiguation()
            self.memory.set_pending_confirmation(
                PendingConfirmation(
                    action="delete_bulk",
                    note_ids=[c.id for c in choices],
                    note_titles=[c.title for c in choices],
                )
            )
            listed = ", ".join(f"**{c.title}**" for c in choices)
            return confirmation_prompt(
                f"You're about to permanently delete {len(choices)} notes: {listed}."
            )
        if pending.intended_action == "summarize":
            self.memory.clear_pending_disambiguation()
            self.memory.remember_notes(choices)
            return "\n\n---\n\n".join(c.format_full() for c in choices)
        # Bulk update isn't supported yet (risk of e.g. renaming multiple
        # notes to the same title) -- ask the user to narrow it down instead
        # of silently acting on just one of their picks.
        options = "\n".join(
            f"{i}. {c.format_short()}" for i, c in enumerate(pending.candidates, start=1)
        )
        return (
            "I can only update one note at a time -- which one did you mean?\n" + options
        )

    @staticmethod
    def _match_disambiguation_choice(
        user_message: str, candidates: list[NoteResult]
    ) -> NoteResult | None:
        choices = NoteChatbot._match_disambiguation_choices(user_message, candidates)
        if choices and len(choices) == 1:
            return choices[0]
        return None

    @staticmethod
    def _match_disambiguation_choices(
        user_message: str, candidates: list[NoteResult]
    ) -> list[NoteResult] | None:
        """Resolve a disambiguation reply to one OR MORE candidates.

        Supports a single pick (number, ordinal word, or title fragment, as
        before), a whole-set pick ("all"/"both"), and multiple explicit picks
        ("1 and 2", "1, 3"). Returns None if nothing could be resolved.
        """
        text = user_message.strip().lower()

        if re.search(r"\b(all|both|every one|everything)\b", text):
            return list(candidates)

        # One or more numbers, e.g. "2", "1 and 2", "1, 3".
        num_matches = re.findall(r"\d+", text)
        if num_matches:
            picked = []
            for n in num_matches:
                idx = int(n)
                if 1 <= idx <= len(candidates) and candidates[idx - 1] not in picked:
                    picked.append(candidates[idx - 1])
            if picked:
                return picked

        ordinal_words = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        picked = []
        for word, idx in ordinal_words.items():
            if re.search(rf"\b{word}\b", text) and idx <= len(candidates):
                if candidates[idx - 1] not in picked:
                    picked.append(candidates[idx - 1])
        if picked:
            return picked

        # Fall back to matching by title fragment.
        for c in candidates:
            if c.title.lower() in text or text in c.title.lower():
                return [c]
        return None

    @staticmethod
    def _disambiguation_prompt(candidates: list[NoteResult], action: str) -> str:
        options = "\n".join(f"{i}. {c.format_short()}" for i, c in enumerate(candidates, start=1))
        return (
            f"I found {len(candidates)} matching notes. Which one would you like to {action}?\n"
            + options
        )

    # ------------------------------------------------------------------
    def _find_candidates(self, parsed: ParsedIntent) -> list[NoteResult] | None:
        """Resolve reference_hint / reference_ordinal / memory into candidate notes.

        Returns None if nothing at all could be resolved (caller should ask
        the user to clarify from scratch). Returns [] only when a search was
        explicitly attempted and truly found nothing -- callers should treat
        that the same as None in this codebase, so we never return an empty
        list here.
        """
        # Ordinal reference against the last set of mentioned notes.
        if parsed.reference_ordinal is not None:
            resolved = self.memory.resolve_reference(parsed.reference_ordinal)
            if resolved:
                return [resolved]

        # Explicit title/hint reference -> search the DB, not just memory,
        # so "delete my standup note" works even without prior context. If
        # the user named a SPECIFIC note and nothing matches, stop here --
        # don't silently fall back to whatever was last discussed, or we
        # risk updating/deleting the wrong note entirely.
        if parsed.reference_hint:
            with get_session() as session:
                matches = search_service.find_by_title_fragment(session, parsed.reference_hint)
            return matches or None

        # Fall back to whatever was last discussed in this conversation.
        if self.memory.last_mentioned_notes:
            return self.memory.last_mentioned_notes
        if self.memory.last_note:
            return [self.memory.last_note]

        return None
