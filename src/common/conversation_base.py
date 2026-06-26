"""Shared conversation-manager behavior.

`SteerableConversation` holds the operator-steer / pending-whisper methods that
are identical between the web/native `ConversationManager` (`src/llm/conversation.py`)
and the phone `PhoneCallConversationManager` (`src/telephony/conversation.py`). Both
managers mix this in; each still owns its own message storage and pruning strategy.

This is a leaf util — it imports nothing from the stages or products, so both
`src/llm` and `src/telephony` may depend on it without violating layering.
"""

from __future__ import annotations


class SteerableConversation:
    """Operator-steer + pending-whisper behavior shared by conversation managers.

    Mixers must initialise ``self._system_prompt``, ``self._messages``,
    ``self._operator_steers: list[str]`` and ``self._pending_whisper: str | None``
    in their own ``__init__``. Each manager keeps its own pruning strategy; only
    the steer/whisper methods and the final message assembly live here.
    """

    _system_prompt: str
    _messages: list[dict[str, str]]
    _operator_steers: list[str]
    _pending_whisper: str | None

    def get_messages(self) -> list[dict[str, str]]:
        """Return the full message list including the system prompt.

        Prepends the system prompt, injects any operator steers as a system
        directive, appends the rolling history, and folds in a one-shot pending
        whisper (consumed on read).
        """
        messages = [{"role": "system", "content": self._system_prompt}]
        if self._operator_steers:
            steer_text = "; ".join(self._operator_steers)
            messages.append(
                {
                    "role": "system",
                    "content": f"IMPORTANT — You must follow these operator directives for the rest of this conversation: {steer_text}",
                }
            )
        messages.extend(self._messages)
        if self._pending_whisper:
            messages.append(
                {
                    "role": "system",
                    "content": f"[Operator guidance: {self._pending_whisper}. Work this into the conversation naturally — you may bring it up now or wait for an appropriate moment.]",
                }
            )
            self._pending_whisper = None
        return messages

    def add_steer(self, text: str) -> None:
        self._operator_steers.append(text)

    def remove_steer(self, index: int) -> None:
        if 0 <= index < len(self._operator_steers):
            self._operator_steers.pop(index)

    def clear_steers(self) -> None:
        self._operator_steers.clear()

    def get_steers(self) -> list[str]:
        return list(self._operator_steers)

    def replace_steers(self, text: str) -> None:
        self._operator_steers = [text]

    def set_pending_whisper(self, text: str) -> None:
        self._pending_whisper = text
