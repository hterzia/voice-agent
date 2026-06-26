"""CallManager — central registry for all active calls across transports.

Enforces a global concurrent call limit, maintains a wait queue for overflow
when at capacity (inbound only), and handles full call lifecycle from admission
through teardown.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import janus

from src.pipeline.hooks import CompositeHooks, PipelineHooks
from src.providers import create_providers
from src.state import AgentStateManager
from src.telephony.active_call import ActiveCall, CallDirection
from src.telephony.protocols import CallResources, ResourceError, TransportError

log = logging.getLogger(__name__)

# Default TTL for queued inbound calls (seconds).
_DEFAULT_WAIT_TTL_S = 120


class CallListBroadcaster:
    """Fan-out of JSON messages to a set of WebSocket subscribers.

    Used directly for the global call-roster channel (/ws/calls) and
    sub-classed for per-call operator streams.
    """

    def __init__(self) -> None:
        self._ws: set = set()

    def add(self, ws) -> None:
        self._ws.add(ws)

    def discard(self, ws) -> None:
        self._ws.discard(ws)

    async def _broadcast(self, msg: dict) -> None:
        """Send *msg* to all subscribers, dropping dead connections."""
        dead: set = set()
        for c in list(self._ws):
            try:
                await c.send_json(msg)
            except Exception:
                log.debug("Dropping dead broadcast subscriber", exc_info=True)
                dead.add(c)
        self._ws -= dead

    async def fire(self, msg: dict) -> None:
        await self._broadcast(msg)


class _TranscriptLogger(PipelineHooks):
    """Hook that appends transcripts to a call's list and feeds the timeout mgr.

    Captures nothing from any enclosing scope — both collaborators are passed
    explicitly to ``__init__`` (moved verbatim from ``_build_pipeline_for_call``).
    """

    def __init__(self, transcript_list, timeout_ref):
        self._t = transcript_list
        self._tm = timeout_ref

    async def on_transcript(self, role, text):
        self._t.append({"role": role, "text": text})
        self._tm.on_transcript(role, text)


class _OperatorBroadcaster(CallListBroadcaster, PipelineHooks):
    """Hook that fans out state/transcript events to a call's operator sockets.

    The socket set is passed explicitly to ``__init__`` (moved verbatim from
    ``_build_pipeline_for_call``).
    """

    def __init__(self, ws_set):
        CallListBroadcaster.__init__(self)
        self._ws = ws_set

    async def on_state_change(self, st):
        await self._broadcast({"type": "state", "value": st})

    async def on_transcript(self, role, text):
        await self._broadcast({"type": "transcript", "role": role, "text": text})


# Map Twilio CallStatus strings to our card-facing call_state values.
_TWILIO_STATUS_TO_CALL_STATE = {
    "initiated": "dialing",
    "queued": "dialing",
    "ringing": "ringing",
    "in-progress": "live",
    "answered": "live",
    "completed": "ended",
    "busy": "no_answer",
    "no-answer": "no_answer",
    "canceled": "no_answer",
    "failed": "failed",
}


@dataclass
class PendingCall:
    """An inbound call waiting for capacity."""

    transport_name: str
    caller_id: str | None
    metadata: dict
    created_at: float = field(default_factory=time.monotonic)
    ttl_s: float = _DEFAULT_WAIT_TTL_S


class CallManager:
    """Central call registry — admission, lifecycle, teardown.

    Parameters
    ----------
    phone_config:
        The ``phone`` section of the app config (or a mock with matching attrs).
    app_config:
        Full AppConfig, passed to ``create_providers``.  Optional — when
        ``None`` providers are stubbed (useful for tests that mock providers).
    """

    def __init__(self, phone_config: Any, app_config: Any = None) -> None:
        self._phone_config = phone_config
        self._app_config = app_config
        self._max_concurrent: int = phone_config.max_concurrent_calls

        self._calls: dict[str, ActiveCall] = {}
        self._wait_queue: list[PendingCall] = []
        self._transports: dict[str, Any] = {}
        self._lock = asyncio.Lock()
        self._last_result: dict | None = None
        self._list_broadcaster = CallListBroadcaster()

    # ------------------------------------------------------------------
    # Transport registration
    # ------------------------------------------------------------------

    def register_transport(self, transport: Any) -> None:
        """Register a transport and wire its incoming-call callback."""
        self._transports[transport.name] = transport
        transport.on_incoming_call = self._handle_incoming
        transport.on_call_ended = self._handle_transport_disconnect
        # Optional — only transports that emit lifecycle updates (e.g. Twilio) set it.
        if hasattr(transport, "on_call_status"):
            transport.on_call_status = self._handle_call_status
        log.info("Registered transport: %s", transport.name)

    # ------------------------------------------------------------------
    # Public helpers for /ws/calls
    # ------------------------------------------------------------------

    def get_list_broadcaster(self) -> CallListBroadcaster:
        return self._list_broadcaster

    async def set_call_state(
        self,
        call_id: str,
        state: str,
        reason: str | None = None,
    ) -> None:
        call = self._calls.get(call_id)
        if call is None:
            return
        if call.call_state == state and call.call_state_reason == reason:
            return
        call.call_state = state
        call.call_state_reason = reason
        await self._list_broadcaster.fire(
            {
                "type": "state",
                "call_id": call_id,
                "state": state,
                "reason": reason,
            }
        )
        log.info("Call %s state → %s%s", call_id, state, f" ({reason})" if reason else "")

    async def _handle_call_status(self, call_id: str, twilio_status: str) -> None:
        mapped = _TWILIO_STATUS_TO_CALL_STATE.get(twilio_status)
        if mapped is None:
            return
        # Don't demote an already-live call back to dialing/ringing.
        call = self._calls.get(call_id)
        if call is None:
            return
        # Suppress redundant `initiated`/`queued` callbacks: cards are admitted
        # in call_state="dialing" already, so Twilio's first lifecycle ping is
        # purely informational and would just emit a wasted WS frame whose only
        # difference is the `reason` field flipping from None → "initiated".
        if mapped == "dialing" and call.call_state == "dialing":
            return
        # Never regress from live or from a terminal state.
        if call.call_state in ("live", "no_answer", "failed", "ended") and mapped in (
            "dialing",
            "ringing",
        ):
            return
        # "completed" means Twilio hung up — cleanup happens via on_call_ended;
        # don't overwrite a live call to "ended" here since end_call fires its own event.
        if mapped == "ended":
            return
        await self.set_call_state(call_id, mapped, reason=twilio_status)

    # ------------------------------------------------------------------
    # Incoming call handler (called by transports)
    # ------------------------------------------------------------------

    async def _handle_incoming(
        self,
        transport_name: str,
        caller_id: str | None,
        metadata: dict,
    ) -> None:
        """Called by a transport when a new inbound call arrives."""
        async with self._lock:
            if len(self._calls) >= self._max_concurrent:
                log.warning(
                    "At capacity (%d/%d) — queuing inbound from %s",
                    len(self._calls),
                    self._max_concurrent,
                    caller_id,
                )
                self._wait_queue.append(
                    PendingCall(
                        transport_name=transport_name,
                        caller_id=caller_id,
                        metadata=metadata,
                    )
                )
                return

            # Admit inside the lock to prevent two concurrent inbound calls
            # from both passing the capacity check (asyncio lock is non-blocking
            # to other coroutines while awaiting — only other admission attempts
            # are serialized, which is exactly what we want).
            await self._admit_call_locked(
                transport_name,
                caller_id,
                metadata,
                CallDirection.INBOUND,
            )

    async def _handle_transport_disconnect(
        self,
        transport_name: str,
        call_id: str,
    ) -> None:
        """Called by a transport when the remote side hangs up."""
        if call_id in self._calls:
            log.info("Transport disconnect for %s — cleaning up", call_id)
            await self.end_call(call_id)

    # ------------------------------------------------------------------
    # Outbound calls
    # ------------------------------------------------------------------

    async def place_call(
        self,
        number: str,
        transport_name: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        """Initiate an outbound call. Returns the call_id.

        Raises ``ResourceError`` if at capacity (outbound calls are never
        queued — the caller gets an immediate error).
        """
        transport_name = transport_name or self._phone_config.default_outbound_transport

        async with self._lock:
            if len(self._calls) >= self._max_concurrent:
                raise ResourceError(f"At capacity ({len(self._calls)}/{self._max_concurrent})")

            return await self._admit_call_locked(
                transport_name,
                number,
                metadata or {},
                CallDirection.OUTBOUND,
            )

    # ------------------------------------------------------------------
    # Core admission
    # ------------------------------------------------------------------

    @staticmethod
    def _cleanup_queues_and_raise(
        capture_q: janus.Queue,
        playback_q: janus.Queue,
        exc: Exception,
    ) -> None:
        """Close the per-call queues and re-raise as a TransportError.

        ``TransportError`` instances pass through unchanged; anything else is
        wrapped. Always raises — never returns normally.
        """
        capture_q.close()
        playback_q.close()
        if isinstance(exc, TransportError):
            raise exc
        raise TransportError(str(exc)) from exc

    def _create_call(
        self,
        *,
        call_id: str,
        transport_name: str,
        direction: CallDirection,
        remote: str | None,
        metadata: dict,
        state: AgentStateManager,
        resources: CallResources,
        recorder: Any,
        call_state: str,
    ) -> ActiveCall:
        """Build the per-call ActiveCall shell shared by both admit paths.

        Identical for the fast (dialing) and blocking (live) paths except for
        ``call_state``; bridge/orchestrator/conversation/providers are wired in
        later by ``_build_pipeline_for_call``.
        """
        return ActiveCall(
            call_id=call_id,
            transport_name=transport_name,
            direction=direction,
            remote_number=remote,
            metadata=metadata,
            bridge=None,
            orchestrator_task=None,
            state=state,
            resources=resources,
            conversation=None,
            providers=(None, None, None, None),
            recorder=recorder,
            tts=None,
            llm=None,
            call_state=call_state,
        )

    async def _admit_call_locked(
        self,
        transport_name: str,
        remote: str | None,
        metadata: dict,
        direction: CallDirection,
    ) -> str:
        """Shared admission path — MUST be called with self._lock held.

        Outbound over a transport that implements ``place_call_initiate``
        (Twilio) admits non-blocking: ActiveCall is registered with
        ``call_state="dialing"`` and a background task completes the pipeline
        once the media stream connects. Inbound and other transports use the
        existing blocking flow.
        """
        call_id = secrets.token_hex(4)
        transport = self._transports[transport_name]

        # Per-call resources
        state = AgentStateManager()
        capture_q = janus.Queue(maxsize=200)
        playback_q = janus.Queue(maxsize=0)  # UNBOUNDED — critical

        recorder = None
        if self._phone_config.recording_enabled:
            from src.telephony.recorder import CallRecorder

            recorder = CallRecorder(
                output_dir=self._phone_config.recording_dir,
                direction=direction.value,
                caller_id=remote or "unknown",
            )

        resources = CallResources(
            capture_q=capture_q,
            playback_q=playback_q,
            state=state,
            recorder=recorder,
        )

        # ---- Fast path: outbound Twilio (non-blocking) ----
        # Must be explicitly True — truthy Mock objects don't qualify, so tests
        # with MagicMock transports fall through to the blocking path.
        if (
            direction == CallDirection.OUTBOUND
            and getattr(transport, "supports_async_dial", False) is True
        ):
            try:
                _call_sid, bridge_fut = await transport.place_call_initiate(
                    remote,
                    call_id,
                    resources,
                )
            except Exception as exc:
                self._cleanup_queues_and_raise(capture_q, playback_q, exc)

            call = self._create_call(
                call_id=call_id,
                transport_name=transport_name,
                direction=direction,
                remote=remote,
                metadata=metadata,
                state=state,
                resources=resources,
                recorder=recorder,
                call_state="dialing",
            )
            self._calls[call_id] = call
            log.info(
                "Call admitted (dialing): %s outbound %s via %s (%d/%d)",
                call_id,
                remote,
                transport_name,
                len(self._calls),
                self._max_concurrent,
            )
            await self._list_broadcaster.fire(
                {
                    "type": "call_added",
                    "call": call.summary(),
                }
            )

            pipeline_task = asyncio.create_task(
                self._complete_outbound_pipeline(call, bridge_fut),
            )
            call.pipeline_task = pipeline_task

            def _on_pipeline_done(task: asyncio.Task) -> None:
                try:
                    exc = task.exception()
                except asyncio.CancelledError:
                    return
                if exc:
                    log.error(
                        "Outbound pipeline task crashed for %s: %s",
                        call_id,
                        exc,
                        exc_info=exc,
                    )

            pipeline_task.add_done_callback(_on_pipeline_done)
            return call_id

        # ---- Blocking path: inbound, or transport without initiate ----
        try:
            if direction == CallDirection.INBOUND:
                bridge = await transport.accept_call(
                    call_id,
                    resources,
                    metadata=metadata,
                )
            else:
                bridge = await transport.place_call(
                    remote,
                    call_id,
                    resources,
                )
        except Exception as exc:
            self._cleanup_queues_and_raise(capture_q, playback_q, exc)

        call = self._create_call(
            call_id=call_id,
            transport_name=transport_name,
            direction=direction,
            remote=remote,
            metadata=metadata,
            state=state,
            resources=resources,
            recorder=recorder,
            call_state="live",
        )
        self._calls[call_id] = call
        await self._list_broadcaster.fire(
            {
                "type": "call_added",
                "call": call.summary(),
            }
        )
        await self._build_pipeline_for_call(call, bridge)
        log.info(
            "Call admitted: %s %s %s via %s (%d/%d)",
            call_id,
            direction.value,
            remote,
            transport_name,
            len(self._calls),
            self._max_concurrent,
        )
        return call_id

    # ------------------------------------------------------------------
    # Pipeline builder (shared by fast + blocking paths)
    # ------------------------------------------------------------------

    async def _complete_outbound_pipeline(
        self,
        call: ActiveCall,
        bridge_fut: asyncio.Future,
    ) -> None:
        """Wait for the Twilio media stream then wire the full pipeline.

        On success: fires `live`.
        On failure: fires `no_answer`/`failed` ONLY if the Twilio status
        callback hasn't already transitioned the card to a terminal state —
        otherwise we'd race and overwrite (e.g. Twilio "no-answer" arriving
        before we see the bridge_fut cancellation, then us overwriting with
        "failed"). Either way, ends the call so the slot is freed.
        """
        try:
            bridge = await bridge_fut
        except (asyncio.CancelledError, Exception) as exc:
            if isinstance(exc, asyncio.CancelledError):
                msg = "cancelled"
                default_state = "no_answer"
            else:
                msg = str(exc)
                default_state = "no_answer" if "timeout" in msg.lower() else "failed"
            log.warning("Outbound %s failed before stream: %s", call.call_id, msg)
            current = self._calls.get(call.call_id)
            if current is not None and current.call_state in ("dialing", "ringing"):
                await self.set_call_state(call.call_id, default_state, reason=msg)
            await self.end_call(call.call_id)
            return

        try:
            await self._build_pipeline_for_call(call, bridge)
        except Exception:
            log.exception("Pipeline build failed for %s", call.call_id)
            current = self._calls.get(call.call_id)
            if current is not None and current.call_state in ("dialing", "ringing"):
                await self.set_call_state(call.call_id, "failed", reason="pipeline_build_error")
            await self.end_call(call.call_id)
            return

        await self.set_call_state(call.call_id, "live")

    async def _build_pipeline_for_call(
        self,
        call: ActiveCall,
        bridge: Any,
    ) -> None:
        """Wire bridge + providers + conversation + orchestrator onto ``call``.

        Mutates ``call`` in place. Safe to call whether ``self._app_config`` is
        set (production) or None (test mode — skips orchestrator build).
        """
        call_id = call.call_id
        transport_name = call.transport_name
        direction = call.direction
        metadata = call.metadata
        remote = call.remote_number
        state = call.state
        resources = call.resources
        recorder = call.recorder
        capture_q = resources.capture_q
        playback_q = resources.playback_q

        async def _on_disconnect(reason: str) -> None:
            await self._handle_transport_disconnect(transport_name, call_id)

        bridge.on_disconnect = _on_disconnect
        await bridge.start(capture_enabled=False)
        call.bridge = bridge

        if self._app_config is None:
            # Test mode — skip provider/orchestrator build
            return

        providers = create_providers(self._app_config)
        vad, asr, llm, tts = providers
        tts = self._resolve_providers(vad, tts, metadata)

        no_hangup = metadata.get("no_hangup", False) if metadata else False
        conversation = self._build_conversation(direction, remote, metadata)

        from src.pipeline.orchestrator import (
            Orchestrator,  # noqa: F401  — kept for test back-compat until Task 6.6
        )
        from src.telephony.phone_orchestrator import PhoneOrchestrator

        hold_detector, signal_filter, timeout_mgr, hooks = self._build_phone_collaborators(
            call, direction, state, no_hangup
        )

        if recorder is not None:
            recorder.start()

        await self._synthesize_greeting(direction, tts, conversation, playback_q, call_id)

        bridge.enable_capture()

        orchestrator = PhoneOrchestrator(
            config=self._app_config,
            state=state,
            providers=(vad, asr, llm, tts),
            capture_q=capture_q,
            playback_q=playback_q,
            hold_detector=hold_detector,
            signal_filter=signal_filter,
            timeout_manager=timeout_mgr,
            conversation=conversation,
            hooks=hooks,
        )

        def _on_orch_done(task: asyncio.Task) -> None:
            # Mirrors _on_pipeline_done: a cancelled task raises from .exception(),
            # which we swallow; a real crash is logged.
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                return
            if exc:
                log.error("Orchestrator crashed: %s", exc, exc_info=exc)

        orchestrator_task = asyncio.create_task(orchestrator.run())
        orchestrator_task.add_done_callback(_on_orch_done)

        call.conversation = conversation
        call.providers = providers
        call.tts = tts
        call.llm = llm
        call.orchestrator_task = orchestrator_task

    def _resolve_providers(self, vad: Any, tts: Any, metadata: dict | None) -> Any:
        """Apply the phone VAD threshold and per-call voice override.

        Returns the (possibly replaced) ``tts`` provider; ``vad`` is mutated in
        place. Logic is verbatim from ``_build_pipeline_for_call``.
        """
        if vad is not None and hasattr(vad, "_threshold"):
            vad._threshold = self._phone_config.vad_threshold

        voice = metadata.get("voice") if metadata else None
        if voice and tts is not None:
            from src.tts.factory import create_tts_provider

            cfg = self._app_config.tts
            tts = create_tts_provider(
                cfg.provider,
                cfg.url,
                voice=voice,
                speed=cfg.speed,
                language=cfg.language,
                stock_url=cfg.stock_url,
            )
        return tts

    def _build_conversation(
        self,
        direction: CallDirection,
        remote: str | None,
        metadata: dict | None,
    ) -> Any:
        """Build the per-direction ConversationManager. Verbatim extraction."""
        goal = metadata.get("goal") if metadata else None
        context = metadata.get("context") if metadata else None

        if direction == CallDirection.OUTBOUND:
            from src.telephony.conversation import PhoneCallConversationManager
            from src.telephony.prompts import build_outbound_prompt

            prompt = build_outbound_prompt(
                number=remote or "outbound",
                goal=goal or "Handle this phone call on behalf of the user",
                context=context or "None provided.",
            )
            return PhoneCallConversationManager(system_prompt=prompt)

        from src.llm.conversation import ConversationManager
        from src.telephony.prompts import select_inbound_prompt

        # Inbound persona is config-driven; defaults to "default" → INBOUND_PROMPT,
        # so existing behavior is unchanged unless phone.inbound_persona is set.
        persona = getattr(self._phone_config, "inbound_persona", "default")
        return ConversationManager(system_prompt=select_inbound_prompt(persona))

    def _build_phone_collaborators(
        self,
        call: ActiveCall,
        direction: CallDirection,
        state: Any,
        no_hangup: bool,
    ) -> tuple[Any, Any, Any, Any]:
        """Assemble the phone collaborators + pipeline hooks. Verbatim extraction.

        Returns ``(hold_detector, signal_filter, timeout_mgr, hooks)``.
        """
        call_id = call.call_id

        from src.telephony.hold_detector import HoldDetector
        from src.telephony.prompts import CompletionSignalFilter, GoalWatcher
        from src.telephony.timeout import CallTimeoutManager

        hold_detector = HoldDetector(
            hold_onset_seconds=15.0,
            vad_threshold=self._phone_config.vad_threshold,
        )

        signal_filter = None
        if direction == CallDirection.OUTBOUND:
            goal_watcher = GoalWatcher(
                lambda: asyncio.create_task(self.end_call(call_id)),
                state,
            )
            signal_filter = CompletionSignalFilter(
                on_signal=goal_watcher.on_goal_signal if not no_hangup else None
            )

        timeout_mgr = CallTimeoutManager(
            max_duration_s=self._phone_config.max_call_duration_s,
            idle_timeout_s=self._phone_config.idle_timeout_s,
            loop_detection_window=self._phone_config.loop_detection_window,
        )

        hooks = CompositeHooks(
            [
                _TranscriptLogger(call.transcript, timeout_mgr),
                _OperatorBroadcaster(call.operator_ws_clients),
            ]
        )
        return hold_detector, signal_filter, timeout_mgr, hooks

    @staticmethod
    async def _synthesize_greeting(
        direction: CallDirection,
        tts: Any,
        conversation: Any,
        playback_q: Any,
        call_id: str,
    ) -> None:
        """Synthesize and enqueue the opening greeting. Verbatim extraction."""
        from src.telephony.prompts import INBOUND_GREETING, OUTBOUND_GREETING

        greeting = OUTBOUND_GREETING if direction == CallDirection.OUTBOUND else INBOUND_GREETING
        try:
            async for chunk in tts.synthesize_stream(greeting):
                try:
                    playback_q.async_q.put_nowait(chunk)
                except Exception:
                    log.debug("Greeting playback enqueue failed for %s", call_id, exc_info=True)
                    break
            conversation.add_assistant(greeting)
            log.info("Greeting synthesized: %s", greeting)
        except Exception as e:
            log.warning("Failed to synthesize greeting: %s", e)

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    @staticmethod
    async def _cancel_task(task: asyncio.Task | None) -> None:
        """Cancel *task* and await it, swallowing CancelledError/Exception.

        No-op for ``None`` or already-finished tasks (cancelling a done task is
        a no-op anyway, so this preserves the prior per-call behavior exactly).
        """
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    async def end_call(self, call_id: str) -> None:
        """Full teardown with explicit ordering.

        1. Pop from registry (atomic under lock — prevents double teardown)
        2. Cancel the pipeline-build task (must precede bridge.stop)
        3. bridge.stop()
        4. Cancel orchestrator task
        5. Close providers
        6. transport.hang_up()
        7. recorder.save() (in executor)
        8. Close janus queues
        9. Drain wait queue
        """
        # 1. Pop atomically — second caller gets None and returns
        async with self._lock:
            call = self._calls.pop(call_id, None)
        if call is None:
            return

        # 2. Cancel the pipeline-build task FIRST. Without this, a hang-up
        # mid-build lets _build_pipeline_for_call finish synthesizing the
        # greeting and starting the orchestrator on a call that's already
        # torn down — the orchestrator then crashes against closed queues.
        await self._cancel_task(call.pipeline_task)

        # 3. Stop the audio bridge (may be None if the call never progressed past dialing)
        await self._teardown_bridge(call, call_id)

        # 4. Cancel orchestrator task
        await self._cancel_task(call.orchestrator_task)

        # 5. Close providers (if they have close())
        await self._close_providers(call, call_id)

        # 6. Telephony signaling teardown
        await self._hangup_transport(call, call_id)

        # 7. Save recording (synchronous — run in executor)
        await self._save_recording(call, call_id)

        # 8. Close janus queues
        self._close_queues(call, call_id)

        # Store result so /call/result backward compat route can return it
        self._last_result = {
            "direction": call.direction.value if call.direction else None,
            "call_id": call_id,
            "caller_id": call.remote_number,
            "duration_seconds": int(call.duration_s),
            "transcript": call.transcript,
        }

        log.info(
            "Call ended: %s (%d active)",
            call_id,
            len(self._calls),
        )

        # Broadcast to /ws/calls subscribers so cards can fade out.
        await self._broadcast_call_ended(call_id)

        # 9. Admit next queued call
        await self._drain_wait_queue()

    # ------------------------------------------------------------------
    # Teardown phases (called in order by end_call — DO NOT reorder)
    # ------------------------------------------------------------------

    @staticmethod
    async def _teardown_bridge(call: ActiveCall, call_id: str) -> None:
        """Phase 3 — stop the audio bridge (may be None pre-dialing). Verbatim."""
        if call.bridge is not None:
            try:
                await call.bridge.stop()
            except Exception:
                log.exception("Error stopping bridge for %s", call_id)

    @staticmethod
    async def _close_providers(call: ActiveCall, call_id: str) -> None:
        """Phase 5 — close any provider exposing ``close()``. Verbatim."""
        for provider in call.providers:
            if provider is not None and hasattr(provider, "close"):
                try:
                    close = provider.close()
                    if asyncio.iscoroutine(close):
                        await close
                except Exception:
                    log.exception("Error closing provider for %s", call_id)

    async def _hangup_transport(self, call: ActiveCall, call_id: str) -> None:
        """Phase 6 — telephony signaling teardown. Verbatim."""
        transport = self._transports.get(call.transport_name)
        if transport:
            try:
                await transport.hang_up(call_id)
            except Exception:
                log.exception("Error hanging up %s", call_id)

    @staticmethod
    async def _save_recording(call: ActiveCall, call_id: str) -> None:
        """Phase 7 — save recording in executor + transcript/metadata. Verbatim."""
        if call.recorder is not None:
            try:
                loop = asyncio.get_running_loop()
                rec_result = await loop.run_in_executor(None, call.recorder.save)
                # Save transcript + metadata alongside WAV files
                if rec_result and rec_result.mixed_path:
                    rec_dir = Path(rec_result.mixed_path).parent
                    transcript_path = rec_dir / "transcript.json"
                    transcript_path.write_text(
                        json.dumps(
                            call.transcript,
                            indent=2,
                            ensure_ascii=False,
                        )
                    )
                    log.info("Transcript saved: %s", transcript_path)
                    system_prompt = None
                    if call.conversation:
                        system_prompt = getattr(call.conversation, "_system_prompt", None)
                    metadata = {
                        "system_prompt": system_prompt,
                        "direction": call.direction.value if call.direction else None,
                        "call_id": call_id,
                        "caller_id": call.remote_number,
                    }
                    (rec_dir / "metadata.json").write_text(
                        json.dumps(metadata, indent=2, ensure_ascii=False)
                    )
            except Exception:
                log.exception("Error saving recording for %s", call_id)

    @staticmethod
    def _close_queues(call: ActiveCall, call_id: str) -> None:
        """Phase 8 — close the per-call janus queues. Verbatim."""
        try:
            call.resources.capture_q.close()
        except Exception:
            log.debug("Error closing capture_q for %s", call_id, exc_info=True)
        try:
            call.resources.playback_q.close()
        except Exception:
            log.debug("Error closing playback_q for %s", call_id, exc_info=True)

    async def _broadcast_call_ended(self, call_id: str) -> None:
        """Broadcast `call_ended` to /ws/calls subscribers. Verbatim."""
        try:
            await self._list_broadcaster.fire(
                {
                    "type": "call_ended",
                    "call_id": call_id,
                }
            )
        except Exception:
            log.exception("Error broadcasting call_ended for %s", call_id)

    # ------------------------------------------------------------------
    # Wait queue
    # ------------------------------------------------------------------

    async def _cancel_expired_pending(self, pending: PendingCall, *, race: bool = False) -> None:
        """Hang up an expired pending caller (best-effort; still hearing hold music)."""
        log.info("Pending call expired%s: %s", " (race)" if race else "", pending.caller_id)
        transport = self._transports.get(pending.transport_name)
        if transport and pending.metadata.get("call_sid"):
            try:
                await transport.cancel_pending_call(pending.metadata["call_sid"])
            except Exception:
                log.debug("cancel_pending_call failed for %s", pending.caller_id, exc_info=True)

    async def _drain_wait_queue(self) -> None:
        """Admit the next queued inbound call if capacity is available.

        Expired entries are hung up so the caller doesn't hear hold music forever.
        """
        now = time.monotonic()

        # Collect expired entries outside the lock so we can await hang_up
        expired: list[PendingCall] = []
        async with self._lock:
            fresh: list[PendingCall] = []
            for p in self._wait_queue:
                if (now - p.created_at) >= p.ttl_s:
                    expired.append(p)
                else:
                    fresh.append(p)
            self._wait_queue = fresh

        # Hang up expired callers (they're still hearing hold music)
        for pending in expired:
            await self._cancel_expired_pending(pending)

        async with self._lock:
            now = time.monotonic()  # refresh for accurate TTL check
            while self._wait_queue and len(self._calls) < self._max_concurrent:
                pending = self._wait_queue.pop(0)

                # Double-check TTL (race window)
                if (now - pending.created_at) >= pending.ttl_s:
                    await self._cancel_expired_pending(pending, race=True)
                    continue

                log.info(
                    "Draining wait queue: admitting %s from %s",
                    pending.caller_id,
                    pending.transport_name,
                )
                try:
                    await self._admit_call_locked(
                        pending.transport_name,
                        pending.caller_id,
                        pending.metadata,
                        CallDirection.INBOUND,
                    )
                except Exception:
                    log.exception("Failed to admit queued call %s", pending.caller_id)

    # ------------------------------------------------------------------
    # Query API (for operator console)
    # ------------------------------------------------------------------

    def list_calls(self) -> list[dict]:
        """Return summary dicts for all active calls."""
        return [call.summary() for call in self._calls.values()]

    def get_call(self, call_id: str) -> ActiveCall | None:
        """Return the ActiveCall for *call_id*, or None."""
        return self._calls.get(call_id)

    def first_call_id(self) -> str | None:
        """Return the id of the first active call, or None. CallRegistry adapter."""
        return next(iter(self._calls), None)

    # ------------------------------------------------------------------
    # CallRegistry adapter methods — thin delegations for the operator
    # console router. Each returns True when the call existed and the
    # action was dispatched, False when the call was unknown.
    # ------------------------------------------------------------------

    async def hangup(self, call_id: str) -> bool:
        if call_id not in self._calls:
            return False
        await self.end_call(call_id)
        return True

    async def takeover(self, call_id: str) -> bool:
        call = self._calls.get(call_id)
        if call is None:
            return False
        await call.takeover()
        return True

    async def handback(self, call_id: str, context: str = "") -> bool:
        call = self._calls.get(call_id)
        if call is None:
            return False
        await call.handback(context)
        return True

    async def whisper(self, call_id: str, text: str) -> bool:
        call = self._calls.get(call_id)
        if call is None:
            return False
        await call.whisper(text)
        return True

    async def inject(self, call_id: str, text: str) -> bool:
        call = self._calls.get(call_id)
        if call is None:
            return False
        # Fire-and-forget: the REST endpoint must return immediately so the
        # operator UI doesn't block while TTS synthesizes the injected line.
        asyncio.create_task(call.inject(text))
        return True

    async def steer(self, call_id: str, text: str, mode: str = "add") -> bool:
        call = self._calls.get(call_id)
        if call is None:
            return False
        await call.steer(text, mode=mode)
        return True
