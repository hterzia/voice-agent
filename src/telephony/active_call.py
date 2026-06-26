# src/telephony/active_call.py
"""ActiveCall — first-class object owning all per-call state and operator methods."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.state import AgentState

if TYPE_CHECKING:
    pass


class CallDirection(enum.Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


@dataclass
class ActiveCall:
    """All state for a single in-progress call."""

    call_id: str
    transport_name: str
    direction: CallDirection
    remote_number: str | None
    metadata: dict

    # Pipeline components — Optional during the dialing phase; filled once
    # the Twilio media stream connects and the bridge/orchestrator are wired.
    bridge: Any | None  # CallBridge
    orchestrator_task: Any  # asyncio.Task | None
    state: Any  # AgentStateManager
    resources: Any  # CallResources
    conversation: Any  # PhoneCallConversationManager | None
    providers: tuple  # (vad, asr, llm, tts) — may be (None,)*4 until ready
    recorder: Any | None
    tts: Any | None
    llm: Any | None

    # Mutable state
    start_time: float = field(default_factory=time.monotonic)
    transcript: list[dict] = field(default_factory=list)
    operator_ws_clients: set = field(default_factory=set)
    _steers: list[str] = field(default_factory=list)

    # Call lifecycle state — for the operator's card view, independent of
    # the agent's SPEAKING/LISTENING FSM.
    call_state: str = "dialing"  # dialing | ringing | live | no_answer | failed | ended
    call_state_reason: str | None = None

    # Task that owns bridge/provider/orchestrator setup during the dialing
    # phase. `end_call` cancels it so a hang-up mid-build doesn't let the
    # orchestrator race into a half-constructed pipeline.
    pipeline_task: Any | None = None

    @property
    def duration_s(self) -> float:
        return time.monotonic() - self.start_time

    def summary(self) -> dict:
        agent_state = "idle"
        if self.state is not None:
            s = self.state.state
            agent_state = s.value if hasattr(s, "value") else str(s)
        return {
            "call_id": self.call_id,
            "transport": self.transport_name,
            "direction": self.direction.value,
            "remote_number": self.remote_number,
            "duration_s": int(self.duration_s),
            "agent_state": agent_state,
            "call_state": self.call_state,
            "call_state_reason": self.call_state_reason,
            "turn_count": sum(1 for t in self.transcript if t.get("role") == "user"),
            "metadata": self.metadata,
        }

    # --- Operator methods (moved from PhoneGateway) ---

    async def takeover(self) -> None:
        self.state.request_stop_playback()
        self.state.transition(AgentState.OPERATOR)

    async def handback(self, context: str | None = None) -> None:
        if context and self.conversation:
            self.conversation.add_assistant(f"[Operator spoke: {context}]")
        self.state.stop_playback.clear()
        self.state.transition(AgentState.LISTENING)

    async def whisper(self, text: str) -> None:
        if self.conversation:
            self.conversation.set_pending_whisper(text)

    async def inject(self, text: str) -> None:
        # Fire-and-forget from operator REST/WS handlers. If the call ends
        # mid-synthesis, the `synthesize_stream` loop raises and is absorbed
        # below; the trailing `state.transition(LISTENING)` becomes a no-op on
        # an abandoned state machine (call is already removed from CallManager).
        if not self.tts:
            return
        self.state.request_stop_playback()
        self.state.transition(AgentState.OPERATOR)
        await self.tts.cancel()
        if self.llm:
            await self.llm.cancel()
        pq = self.resources.playback_q.async_q
        while not pq.empty():
            try:
                pq.get_nowait()
            except Exception:
                break
        self.state.clear_stop_playback()
        try:
            async for chunk in self.tts.synthesize_stream(text):
                pq.put_nowait(chunk)
            if self.conversation:
                self.conversation.add_assistant(text)
        except Exception:
            pass  # Call may have ended during inject
        self.state.transition(AgentState.LISTENING)

    async def steer(self, text: str, mode: str = "add") -> None:
        if not self.conversation:
            return
        if mode == "replace":
            self.conversation.replace_steers(text)
            self._steers = [text]
        else:
            self.conversation.add_steer(text)
            self._steers.append(text)

    async def steer_remove(self, index: int) -> None:
        if 0 <= index < len(self._steers):
            self._steers.pop(index)
            if self.conversation:
                self.conversation.remove_steer(index)

    async def steer_clear(self) -> None:
        self._steers.clear()
        if self.conversation:
            self.conversation.clear_steers()
