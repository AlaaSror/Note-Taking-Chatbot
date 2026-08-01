"""Streamlit chat interface for the note-taking agent.

Visual design: a corkboard of colored index cards for the note list (each
note gets a consistent pastel color + slight rotation based on its id, like
a real pinned note) paired with a clean, quiet chat panel. The signature
element is the pinned note cards; everything else stays understated so the
notes themselves stay the visual focus.
"""

from __future__ import annotations

import streamlit as st

from agent.chatbot import NoteChatbot
from agent.intent import _resolve_provider
from agent.memory import ConversationMemory
from database.database import get_session, init_db
from services.notes import NoteResult, all_notes

# -- Design tokens ---------------------------------------------------------
# A small, consistent palette of "sticky note" colors, cycled by note id so
# each note keeps the same color across reruns. Ink/charcoal for text and
# structure keeps the cards themselves as the one bold, colorful element.
_INK = "#2B2A28"
_PAPER = "#FBFAF8"
_ACCENT = "#3E5C50"  # deep pine -- used sparingly for focus/active states

_NOTE_PALETTE = [
    ("#FDE8A8", "#B98900"),  # amber
    ("#C9EAD4", "#2F8F5B"),  # sage green
    ("#E3D6F7", "#7A52B8"),  # violet
    ("#CFE6F7", "#2E6FA3"),  # sky blue
    ("#FBDADA", "#C24E4E"),  # blush red
    ("#D6F0EA", "#1F9C82"),  # teal
]

_PIN_TILT = [-3, 2, -1.5, 3, -2.5, 1.5]


def _note_style(note_id: int) -> tuple[str, str, float]:
    bg, accent = _NOTE_PALETTE[note_id % len(_NOTE_PALETTE)]
    tilt = _PIN_TILT[note_id % len(_PIN_TILT)]
    return bg, accent, tilt


CUSTOM_CSS = f"""
<style>
:root {{
    --ink: {_INK};
    --paper: {_PAPER};
    --accent: {_ACCENT};
}}

/* Header card */
.na-header {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 18px 22px;
    border-radius: 16px;
    background: linear-gradient(135deg, var(--accent) 0%, #2f4a40 100%);
    color: #fff;
    margin-bottom: 22px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.12);
}}
.na-header .na-icon {{
    font-size: 30px;
    width: 46px;
    height: 46px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(255,255,255,0.16);
    border-radius: 12px;
    flex-shrink: 0;
}}
.na-header h1 {{
    font-size: 22px;
    margin: 0;
    line-height: 1.2;
}}
.na-header p {{
    margin: 2px 0 0 0;
    font-size: 13.5px;
    opacity: 0.85;
}}

/* Sidebar search */
.na-sidebar-title {{
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
}}

/* Sticky note cards */
.na-card {{
    border-radius: 10px;
    padding: 12px 14px 10px 14px;
    margin-bottom: 16px;
    position: relative;
    box-shadow: 0 3px 8px rgba(0,0,0,0.15);
    color: #1d1d1b;
}}
.na-card .na-pin {{
    position: absolute;
    top: -9px;
    left: 14px;
    font-size: 18px;
    filter: drop-shadow(0 2px 2px rgba(0,0,0,0.35));
}}
.na-card .na-title {{
    font-weight: 700;
    font-size: 14.5px;
    margin: 4px 0 4px 0;
}}
.na-card .na-body {{
    font-size: 12.5px;
    line-height: 1.4;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    opacity: 0.88;
    white-space: pre-line;
}}
.na-card .na-meta {{
    margin-top: 8px;
    font-size: 10.5px;
    opacity: 0.75;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
}}
.na-card .na-chip {{
    display: inline-block;
    font-size: 10px;
    padding: 1px 7px;
    border-radius: 999px;
    background: rgba(0,0,0,0.08);
    margin-right: 4px;
}}

/* Status pill */
.na-status {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(62,92,80,0.12);
    color: var(--accent);
    font-weight: 600;
    margin-bottom: 10px;
}}
.na-status.na-status-off {{
    background: rgba(180,140,20,0.14);
    color: #8a6a10;
}}
.na-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}}

/* Chat message timestamp */
.na-timestamp {{
    font-size: 10.5px;
    opacity: 0.55;
    margin-top: 2px;
}}

.na-empty {{
    font-size: 13px;
    opacity: 0.7;
    padding: 10px 2px;
}}

/* Collapsible note cards -- minimized by default, expand on click */
[data-testid="stExpander"] {{
    margin-bottom: 10px;
}}
[data-testid="stExpander"] summary {{
    font-size: 13.5px;
    font-weight: 600;
    padding: 8px 10px;
    border-radius: 8px;
}}
[data-testid="stExpander"] summary:hover {{
    background: rgba(0,0,0,0.04);
}}
.na-card-full {{
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 4px;
    color: #1d1d1b;
}}
.na-card-full .na-body-full {{
    font-size: 12.5px;
    line-height: 1.5;
    white-space: pre-line;
    opacity: 0.9;
    margin: 6px 0 8px 0;
}}
.na-card-full .na-meta {{
    font-size: 10.5px;
    opacity: 0.75;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
}}
.na-card-full .na-chip {{
    display: inline-block;
    font-size: 10px;
    padding: 1px 7px;
    border-radius: 999px;
    background: rgba(0,0,0,0.08);
    margin-right: 4px;
}}

/* Footer (status pill + reset) sits at the very end of the sidebar,
   separated from the scrollable note list above it. */
.na-sidebar-footer {{
    margin-top: 6px;
}}
</style>
"""


def _init_state() -> None:
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = NoteChatbot(st.session_state.memory)


def _format_when(iso_ts: str | None) -> str:
    if not iso_ts:
        return ""
    date_part, time_part = iso_ts[:16].split("T")
    return f"{date_part} · {time_part}"


_NOTE_DOTS = ["🟡", "🟢", "🟣", "🔵", "🔴", "🟤"]


def _render_note_card(note: NoteResult) -> None:
    """Render a note minimized (title + color dot + category) inside a
    collapsed expander; the full sticky-note card (body, tags, timestamp)
    only appears once the user clicks to expand it.
    """
    bg, accent, _tilt = _note_style(note.id)
    dot = _NOTE_DOTS[note.id % len(_NOTE_DOTS)]
    when_label = "Updated" if note.updated_at else "Created"
    when_value = _format_when(note.updated_at or note.created_at)

    chips = ""
    if note.category:
        chips += f'<span class="na-chip">{note.category}</span>'
    for tag in note.tags[:3]:
        chips += f'<span class="na-chip">#{tag}</span>'

    label = f"{dot} {note.title}" + (f"  ·  {note.category}" if note.category else "")

    with st.expander(label, expanded=False):
        st.markdown(
            f"""
            <div class="na-card-full" style="background:{bg}; border-left: 4px solid {accent};">
                <div class="na-body-full">{note.body or "(empty note)"}</div>
                <div class="na-meta">
                    <span>{chips}</span>
                    <span>{when_label}: {when_value}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="na-sidebar-title">🗂️ All Notes</div>', unsafe_allow_html=True)

        search_term = st.text_input(
            "Search notes", placeholder="Search notes...", label_visibility="collapsed"
        )

        with get_session() as session:
            results = all_notes(session)

        if search_term.strip():
            term = search_term.strip().lower()
            results = [
                n for n in results
                if term in n.title.lower() or term in n.body.lower()
                or any(term in t.lower() for t in n.tags)
            ]

        # Notes live in a bounded-height, independently scrollable box.
        # This keeps the status pill / reset button anchored right after
        # it -- at the end of the sidebar -- no matter how many notes
        # there are, instead of the user having to scroll past every note
        # to reach them.
        notes_box = st.container(height=420, border=False)
        with notes_box:
            if not results:
                message = (
                    "No notes match your search." if search_term.strip()
                    else "No notes yet -- ask the assistant to create one!"
                )
                st.markdown(f'<div class="na-empty">{message}</div>', unsafe_allow_html=True)
            else:
                for note in results:
                    _render_note_card(note)

        st.divider()

        st.markdown('<div class="na-sidebar-footer">', unsafe_allow_html=True)
        provider = _resolve_provider()
        if provider == "anthropic":
            st.markdown(
                '<div class="na-status"><span class="na-dot"></span>Claude-powered NLU active</div>',
                unsafe_allow_html=True,
            )
        elif provider == "groq":
            st.markdown(
                '<div class="na-status"><span class="na-dot"></span>Groq-powered NLU active</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="na-status na-status-off"><span class="na-dot"></span>'
                'Rule-based NLU fallback</div>',
                unsafe_allow_html=True,
            )

        if st.button("↺ Reset conversation", use_container_width=True):
            st.session_state.memory = ConversationMemory()
            st.session_state.chatbot = NoteChatbot(st.session_state.memory)
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


def run_ui() -> None:
    st.set_page_config(page_title="Note Assistant", page_icon="📝", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_db()
    _init_state()

    st.markdown(
        """
        <div class="na-header">
            <div class="na-icon">📝</div>
            <div>
                <h1>Note Assistant</h1>
                <p>Your smart conversational note-taking assistant</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_sidebar()

    memory: ConversationMemory = st.session_state.memory
    chatbot: NoteChatbot = st.session_state.chatbot

    if not memory.history:
        st.info(
            "Try: *\"Create a note about the client call\"*, *\"Show my notes from today\"*, "
            "or *\"Delete my standup note\"*. Destructive actions always ask for confirmation first.",
            icon="💡",
        )

    # Replay chat history.
    for msg in memory.history:
        avatar = "🧑" if msg.role == "user" else "🤖"
        with st.chat_message(msg.role, avatar=avatar):
            st.markdown(msg.content)
            if getattr(msg, "timestamp", None):
                st.markdown(f'<div class="na-timestamp">{msg.timestamp}</div>', unsafe_allow_html=True)

    user_input = st.chat_input("Type your message...")
    if user_input:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                response = chatbot.handle_message(user_input)
            st.markdown(response)
        st.rerun()


if __name__ == "__main__":
    run_ui()
