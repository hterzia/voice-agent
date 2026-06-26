"""Phone-call-aware conversation management with goal-preserving pruning."""

from __future__ import annotations

import logging

from src.common.conversation_base import SteerableConversation

log = logging.getLogger(__name__)


class PhoneCallConversationManager(SteerableConversation):
    """Manages conversation for phone calls with goal-preserving pruning.

    Same interface as ConversationManager (duck typed):
    - add_user(content)
    - add_assistant(content)
    - get_messages() -> list[dict]

    Pruning strategy:
    - Never prunes the system prompt (contains the goal)
    - Compresses middle turns every 10 exchanges into a bracketed summary
    - Preserves last 3 turns (recent context)
    """

    def __init__(self, system_prompt: str, max_tokens: int = 3072) -> None:
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._messages: list[dict[str, str]] = []
        self._turn_count = 0
        self._operator_steers: list[str] = []
        self._pending_whisper: str | None = None

    # steer/whisper methods come from SteerableConversation

    def add_user(self, content: str) -> None:
        """Append a user message and prune if over budget."""
        self._messages.append({"role": "user", "content": content})
        self._turn_count += 1
        if self._turn_count % 10 == 0:
            self._compress_history()
        self._prune()

    def add_assistant(self, content: str) -> None:
        """Append an assistant message and prune if over budget."""
        self._messages.append({"role": "assistant", "content": content})
        self._prune()

    # get_messages() is provided by SteerableConversation.

    def clear(self) -> None:
        """Drop all conversation history."""
        self._messages.clear()
        self._turn_count = 0

    def _estimate_tokens(self) -> int:
        """Rough token estimate: len(content)//4 + 4 overhead per message."""
        total = len(self._system_prompt) // 4 + 4
        for msg in self._messages:
            total += len(msg["content"]) // 4 + 4
        return total

    def _compress_history(self) -> None:
        """Replace old turns with a bracketed summary, keeping recent 3 turns (6 messages)."""
        if len(self._messages) < 10:
            return

        keep_recent = 6  # last 3 user/assistant pairs
        to_summarize = self._messages[:-keep_recent]
        kept = self._messages[-keep_recent:]

        summary_parts = []
        for msg in to_summarize:
            role = "Them" if msg["role"] == "user" else "You"
            content = msg["content"][:250]
            summary_parts.append(f"{role}: {content}")

        summary = "[Earlier in this call: " + " | ".join(summary_parts) + "]"

        self._messages = [
            {"role": "user", "content": summary},
            {"role": "assistant", "content": "(acknowledged)"},
        ] + kept

    # Index of the first message that follows the opening user/assistant pair.
    # Removing the pair starting here drops the *middle* of the conversation
    # while preserving the goal-bearing opening turns at indices 0 and 1.
    _MIDDLE_PAIR_START = 2

    # Smallest history _prune() will touch. Below this we keep everything: the
    # opening pair (goal context) plus at most one recent pair is too little to
    # safely thin further.
    _MIN_PRUNABLE = 4

    def _prune(self) -> None:
        """Trim history to fit the token budget, protecting goal + recent turns.

        The system prompt lives outside ``self._messages`` (it is prepended only
        in :meth:`get_messages`), so it can never be dropped here.

        Each iteration removes exactly one user/assistant pair, preferring the
        *middle* of the conversation so that both the opening turns (which carry
        the call goal) and the most recent turns (live context) survive:

        * While more than the opening pair + one trailing message remains
          (``len > _MIN_PRUNABLE``), drop the pair right after the opening pair.
          This eats the middle and keeps indices 0/1 intact.
        * Once the history is down to exactly the opening pair + one recent pair
          (``len == _MIN_PRUNABLE``), there is no middle left, so drop the
          opening pair instead — collapsing toward the most recent exchange.
        """
        while (
            self._estimate_tokens() > self._max_tokens and len(self._messages) >= self._MIN_PRUNABLE
        ):
            if len(self._messages) > self._MIN_PRUNABLE:
                self._remove_middle_pair()
            else:
                self._remove_opening_pair()

    def _remove_middle_pair(self) -> None:
        """Drop the user/assistant pair just after the opening turns."""
        # Two consecutive pops at the same index remove a pair: after the first
        # pop the following message slides into _MIDDLE_PAIR_START.
        self._messages.pop(self._MIDDLE_PAIR_START)
        if len(self._messages) > self._MIDDLE_PAIR_START:
            self._messages.pop(self._MIDDLE_PAIR_START)

    def _remove_opening_pair(self) -> None:
        """Drop the opening user/assistant pair, collapsing toward recent turns."""
        self._messages.pop(0)
        if self._messages:
            self._messages.pop(0)
