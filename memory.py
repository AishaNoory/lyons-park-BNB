"""
memory.py — Per-session in-process memory for the Lyons Park BNB Agent.

Each Uvicorn worker maintains its own dict. This is intentional: we do NOT
share agent state across workers; the LlamaIndex agent is stateless enough
that reconstructing context from the last N stored messages is sufficient.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, List

from llama_index.core.memory import ChatMemoryBuffer

from config import CONVERSATION_CONTEXT_WINDOW, CONVERSATION_MAX_STORED, MEMORY_TOKEN_LIMIT

logger = logging.getLogger(__name__)

# ── In-process stores (per worker) ─────────────────────────────────────────────

_session_memories: Dict[str, ChatMemoryBuffer] = {}
_conversation_context: Dict[str, List[dict]] = {}


# ── Public helpers ──────────────────────────────────────────────────────────────

def get_or_create_memory(session_id: str) -> ChatMemoryBuffer:
    """Return the ChatMemoryBuffer for *session_id*, creating it if absent."""
    if session_id not in _session_memories:
        _session_memories[session_id] = ChatMemoryBuffer.from_defaults(
            token_limit=MEMORY_TOKEN_LIMIT
        )
        _conversation_context[session_id] = []
    return _session_memories[session_id]


def add_to_context(session_id: str, role: str, content: str) -> None:
    """Append a message to the rolling conversation context store."""
    if session_id not in _conversation_context:
        _conversation_context[session_id] = []

    _conversation_context[session_id].append(
        {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    # Trim to prevent unbounded growth
    if len(_conversation_context[session_id]) > CONVERSATION_MAX_STORED:
        _conversation_context[session_id] = _conversation_context[session_id][
            -CONVERSATION_MAX_STORED:
        ]


def get_context_string(session_id: str) -> str:
    """Return the last N exchanges formatted as a plain-text string."""
    messages = _conversation_context.get(session_id, [])[-CONVERSATION_CONTEXT_WINDOW:]
    return "\n".join(
        f"{m['role'].title()}: {m['content'][:200]}…" for m in messages
    )


def clear_session(session_id: str) -> None:
    """Wipe memory and context for *session_id*."""
    if session_id in _session_memories:
        _session_memories[session_id].clear()
        del _session_memories[session_id]
    _conversation_context.pop(session_id, None)
    logger.info("Cleared memory for session %s", session_id)


# Expose the raw dicts so main.py can import them (kept for compatibility)
session_memories = _session_memories
conversation_context = _conversation_context