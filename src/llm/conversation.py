from __future__ import annotations

import logging

from src.common.conversation_base import SteerableConversation

log = logging.getLogger(__name__)


class ConversationManager(SteerableConversation):
    """Manages a rolling conversation window with token-budget pruning."""

    def __init__(self, system_prompt: str, max_tokens: int = 8192) -> None:
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._messages: list[dict[str, str]] = []
        self._operator_steers: list[str] = []
        self._pending_whisper: str | None = None

    # ------------------------------------------------------------------
    # Public API (steer/whisper methods come from SteerableConversation)
    # ------------------------------------------------------------------

    def add_user(self, content: str) -> None:
        """Append a user message and prune if over budget."""
        self._messages.append({"role": "user", "content": content})
        self._prune()

    def add_assistant(self, content: str) -> None:
        """Append an assistant message and prune if over budget."""
        self._messages.append({"role": "assistant", "content": content})
        self._prune()

    # get_messages() is provided by SteerableConversation.

    def clear(self) -> None:
        """Drop all conversation history (system prompt is retained on next get_messages call)."""
        self._messages.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _estimate_tokens(self) -> int:
        """Rough token estimate: len(content)//4 + 4 overhead per message.

        Counts the system prompt plus every stored message.
        """
        total = len(self._system_prompt) // 4 + 4
        for msg in self._messages:
            total += len(msg["content"]) // 4 + 4
        return total

    def _prune(self) -> None:
        """Drop the oldest user+assistant *pairs* until we are within budget.

        We always drop in pairs so the conversation stays well-formed
        (alternating user / assistant).  A lone leading user message is
        never dropped by itself -- only complete pairs are removed.
        """
        while self._estimate_tokens() > self._max_tokens and len(self._messages) >= 2:
            # Only drop if the first two messages form a user/assistant pair.
            if self._messages[0]["role"] == "user" and self._messages[1]["role"] == "assistant":
                self._messages = self._messages[2:]
            else:
                # FIX #8: Non-alternating messages (e.g., two user messages
                # from interrupted turns). Drop the first message regardless
                # of role to prevent unbounded growth.
                log.warning(
                    "Pruning non-alternating message: role=%s",
                    self._messages[0]["role"],
                )
                self._messages.pop(0)
