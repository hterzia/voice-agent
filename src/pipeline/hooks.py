"""Callback interface for pipeline events."""

from __future__ import annotations


class PipelineHooks:
    """Callback interface for pipeline events. Override methods to receive events."""

    async def on_state_change(self, state: str) -> None:
        pass

    async def on_transcript(self, role: str, text: str) -> None:
        pass

    async def on_latency(self, report: dict) -> None:
        pass

    async def on_health(self, status: dict) -> None:
        pass

    async def on_vad_level(self, probability: float) -> None:
        pass

    async def gate_audio(self, vad_prob: float) -> bool:
        """Return False to drop this audio chunk. Default: always process.

        Composition is logical AND with short-circuit: under
        :class:`CompositeHooks` the chunk is processed only if *every* listener
        returns True, and the first listener to return False stops further calls.
        So any single hook can veto a chunk, and a vetoing hook may run before
        later hooks see it.
        """
        return True

    async def sampling_overrides(self) -> dict:
        """Return kwargs to merge into the LLM chat_stream call. Default: none."""
        return {}

    async def filter_token(self, token: str) -> str | None:
        """Per-token filter during LLM streaming.

        Return the (possibly modified) token, or ``None`` to drop it.
        Default: return the input unchanged.
        """
        return token

    async def on_tick(self) -> str | None:
        """Pipeline-loop heartbeat.

        Return a reason string to terminate the call, or ``None`` to continue.
        Default: ``None``.
        """
        return None

    async def transform_response(self, text: str) -> str:
        """Called after LLM response is fully assembled, before TTS.

        Return the (possibly transformed) text to speak. Default: unchanged.
        """
        return text


class CompositeHooks(PipelineHooks):
    """Fans out hook calls to multiple listeners."""

    def __init__(self, listeners: list[PipelineHooks]) -> None:
        self._listeners = listeners

    async def on_state_change(self, state: str) -> None:
        for listener in self._listeners:
            await listener.on_state_change(state)

    async def on_transcript(self, role: str, text: str) -> None:
        for listener in self._listeners:
            await listener.on_transcript(role, text)

    async def on_latency(self, report: dict) -> None:
        for listener in self._listeners:
            await listener.on_latency(report)

    async def on_health(self, status: dict) -> None:
        for listener in self._listeners:
            await listener.on_health(status)

    async def on_vad_level(self, probability: float) -> None:
        for listener in self._listeners:
            await listener.on_vad_level(probability)

    async def gate_audio(self, vad_prob: float) -> bool:
        """Logical AND with short-circuit: the first listener to veto (return
        False) stops the chunk; later listeners are not consulted."""
        for listener in self._listeners:
            if not await listener.gate_audio(vad_prob):
                return False
        return True

    async def sampling_overrides(self) -> dict:
        merged: dict = {}
        for listener in self._listeners:
            merged.update(await listener.sampling_overrides())
        return merged

    async def filter_token(self, token: str) -> str | None:
        """Chain: each listener's output feeds the next; ``None`` short-circuits."""
        current: str | None = token
        for listener in self._listeners:
            if current is None:
                return None
            current = await listener.filter_token(current)
        return current

    async def on_tick(self) -> str | None:
        """Iterate; first non-``None`` reason wins."""
        for listener in self._listeners:
            reason = await listener.on_tick()
            if reason is not None:
                return reason
        return None

    async def transform_response(self, text: str) -> str:
        """Chain: each listener's output feeds the next."""
        current = text
        for listener in self._listeners:
            current = await listener.transform_response(current)
        return current
