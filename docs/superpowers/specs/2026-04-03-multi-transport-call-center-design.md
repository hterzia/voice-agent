# Multi-Transport Call Center Design

**Date:** 2026-04-03
**Status:** Draft
**Author:** Claude + Hrag

## Problem

The phone gateway currently supports a single call at a time via ADB (Android Debug Bridge) controlling a rooted phone. This limits the system to one concurrent call with a hardware dependency. For production use, the system needs to handle multiple simultaneous calls through cloud telephony (Twilio), while keeping ADB for local development. Future telephony providers (SIP trunks, Vonage, SignalWire) should be easy to add without touching core pipeline code.

## Goals

1. Multiple concurrent inbound and outbound calls (limited by GPU capacity, not hardware)
2. Multiple telephony transports active simultaneously (ADB + Twilio + future providers)
3. Global call limit shared across all transports (one GPU pool)
4. Operator console works identically regardless of transport
5. Zero changes to the audio pipeline (VAD, ASR, LLM, TTS, Orchestrator)
6. ADB mode continues working exactly as it does today

## Non-Goals

- Building a generic PBX framework
- SIP/VoIP protocol implementation (future work)
- Multi-server / distributed call routing
- Changing GPU assignments or model servers

## Architecture

```
CallManager (global registry, capacity enforcement, model lifecycle)
  |
  +-- TransportRegistry
  |     +-- ADBTransport (poll loop, single-call, creates PhoneAudioBridge)
  |     +-- TwilioTransport (webhook server, multi-call, creates TwilioCallBridge)
  |     +-- ... future transports (one file each)
  |
  +-- ActiveCall pool (global concurrent limit)
  |     +-- ActiveCall (first-class object with full lifecycle)
  |           +-- owns: bridge, orchestrator, state, queues, conversation, providers, recorder
  |           +-- lifecycle: start() / stop()
  |           +-- operator: inject() / takeover() / handback() / whisper() / steer()
  |
  +-- WaitQueue (pending calls when at capacity, TTL-based expiry)
```

### Call Flow: Inbound (Twilio)

```
1. Caller dials Twilio number
2. Twilio POSTs to /twilio/voice webhook
3. TwilioTransport:
   a. Creates asyncio.Future keyed by call_sid, stores in _pending
   b. Fires on_incoming_call(transport_name, caller_id, metadata) as background task
   c. Returns TwiML immediately: <Play loop="0">hold.wav</Play>
4. CallManager receives on_incoming_call:
   a. If at capacity: add to WaitQueue with TTL, return (caller hears hold music)
   b. If capacity available: allocate slot (try/finally for cleanup)
   c. Ensure models are running (ModelManager)
   d. Create CallResources (queues, state, recorder)
   e. Call transport.accept_call(call_id, resources)
5. TwilioTransport.accept_call:
   a. Update live Twilio call via REST API to redirect to <Connect><Stream url="wss://..." track="both_tracks"/></Connect>
   b. Await _pending[call_sid] Future with 30s timeout
   c. WebSocket connects, handle_stream_websocket resolves the Future
   d. Create TwilioCallBridge(ws, stream_sid, resources)
   e. Start bridge, return it
6. CallManager:
   a. Create ActiveCall with bridge, wire orchestrator
   b. ActiveCall.start() — orchestrator begins VAD/ASR/LLM/TTS loop
   c. Register in _calls dict
```

### Call Flow: Inbound (ADB)

```
1. Phone rings (cellular network)
2. ADBTransport._poll_loop detects RINGING via adb.get_call_state()
3. ADBTransport:
   a. Gets caller_id via adb.get_caller_id()
   b. Fires on_incoming_call(transport_name, caller_id, metadata)
4. CallManager receives on_incoming_call:
   a. Check capacity (ADB is always 1, but global limit applies)
   b. Ensure models are running
   c. Create CallResources
   d. Call transport.accept_call(call_id, resources)
5. ADBTransport.accept_call:
   a. adb.keep_awake(True)
   b. adb.answer_call()
   c. Create PhoneAudioBridge(adb, resources.capture_q, resources.playback_q, config, resources.state, resources.recorder)
   d. Start bridge, return it
6. CallManager:
   a. Create ActiveCall, wire orchestrator
   b. Push hold audio into playback_q if models still warming
   c. ActiveCall.start()
   d. Register in _calls dict
```

### Call Flow: Outbound

```
1. Operator sends POST /call {number, transport?, goal}
2. CallManager:
   a. Resolve transport (explicit or default_outbound_transport from config)
   b. Check capacity
   c. Ensure models running
   d. Create CallResources
   e. Call transport.place_call(number, call_id, resources)
3. Transport.place_call:
   ADB: adb.place_call(number) -> poll OFFHOOK with timeout -> create bridge
   Twilio: client.calls.create() -> wait for WebSocket Future -> create bridge
   Raises TransportError on failure (busy, no answer, timeout)
4. CallManager:
   a. Create ActiveCall, wire orchestrator
   b. ActiveCall.start()
   c. Register in _calls dict
```

### Call Flow: Teardown

```
1. Trigger: goal completion, operator hangup, timeout, bridge disconnect, caller hangup
2. CallManager.end_call(call_id):
   a. bridge.stop()          -- audio pipeline teardown (cancel tasks, drain queues)
   b. orchestrator cancel    -- cancel + await task
   c. provider cleanup       -- await provider.close() for each (prevents httpx leaks)
   d. transport.hang_up()    -- telephony signaling (ADB: keyevent, Twilio: REST API)
   e. recorder.save()        -- write WAV files + transcript JSON
   f. queue.close()          -- close janus queues (both capture and playback)
   g. del _calls[call_id]    -- unregister
   h. drain WaitQueue        -- if pending calls, admit next (try/except, re-queue on failure)
```

## Protocols

### CallBridge (per-call audio channel)

```python
class CallBridge(Protocol):
    """Transport-agnostic audio I/O for a single call.
    
    Implementations connect a telephony source (ADB subprocess, Twilio WebSocket,
    SIP RTP stream) to the pipeline's janus queues. The bridge does NOT own the
    queues — they are passed via constructor in CallResources.
    """

    async def start(self, capture_enabled: bool = False) -> None:
        """Start capture and playback loops. Default capture_enabled=False
        because bridges start silent and enable capture once models are ready."""
        ...

    async def stop(self) -> None:
        """Tear down audio pipeline only (cancel tasks, drain internal buffers).
        Does NOT do telephony signaling — that is Transport.hang_up()."""
        ...

    def enable_capture(self) -> None:
        """Enable audio capture after models are warm."""
        ...

    @property
    def is_healthy(self) -> bool:
        """Both capture and playback channels operational."""
        ...

    async def subscribe_monitor(self) -> asyncio.Queue:
        """Subscribe to live audio feed for operator console.
        Returns queue of (type_byte, pcm_ndarray) tuples.
        0x01 = caller audio (16kHz), 0x02 = AI audio (24kHz)."""
        ...

    async def unsubscribe_monitor(self, q: asyncio.Queue) -> None:
        """Remove a monitor subscriber."""
        ...

    on_disconnect: Callable[[str], Awaitable[None]] | None
    """Callback fired when transport connection dies unexpectedly.
    Must be idempotent — may race with CallManager.end_call()."""


class TransportError(Exception):
    """Raised by Transport.accept_call/place_call on failure.
    Examples: caller hung up, WebSocket timeout, busy signal, ADB device lost."""
    pass


class ResourceError(Exception):
    """Raised by CallManager when at capacity and cannot admit a new call."""
    pass
```

### CallResources (shared dependencies passed to bridge)

```python
@dataclass
class CallResources:
    """Dependencies created by CallManager, passed to Transport for bridge construction.
    Contains everything a bridge needs that is NOT transport-specific."""
    capture_q: janus.Queue      # 16kHz float32 chunks -> pipeline (maxsize=200)
    playback_q: janus.Queue     # 24kHz float32 chunks <- pipeline (maxsize=0, UNBOUNDED)
    state: AgentStateManager    # Thread-safe state for echo suppression + barge-in
    recorder: CallRecorder | None = None
```

### Transport (telephony provider lifecycle)

```python
class Transport(Protocol):
    """A telephony provider that can detect, accept, place, and end calls.
    
    Each transport runs independently. Multiple transports can be active
    simultaneously. The transport creates bridge instances internally,
    binding its own transport-specific dependencies (ADB controller,
    Twilio WebSocket, SIP socket).
    """

    name: str  # "adb", "twilio", "sip", etc.

    async def start(self) -> None:
        """Begin listening for calls. ADB: start poll loop. Twilio: start webhook server + tunnel."""
        ...

    async def stop(self) -> None:
        """Shutdown. Kill monitoring, close connections, clean up transport resources."""
        ...

    @property
    def is_available(self) -> bool:
        """Transport is operational and can accept calls.
        ADB: USB device connected. Twilio: webhook server + tunnel healthy."""
        ...

    on_incoming_call: Callable[[str, str | None, dict], Awaitable[None]] | None
    """Callback fired when transport detects an incoming call.
    Args: (transport_name, caller_id_or_none, metadata_dict).
    Must be fired as a background task — never block the transport's event loop.
    Metadata examples: {"call_sid": "CA..."} for Twilio, {"ring_count": 2} for ADB."""

    on_call_ended: Callable[[str, str], Awaitable[None]] | None
    """Callback fired when the remote party hangs up or the call ends externally.
    Args: (transport_name, call_id).
    ADB: poll loop detects IDLE while call is active.
    Twilio: status callback receives 'completed' event.
    CallManager uses this to trigger end_call() for remote hangups."""

    async def accept_call(self, call_id: str, resources: CallResources, metadata: dict | None = None) -> CallBridge:
        """Accept a pending inbound call and return a ready bridge.
        ADB: answer phone, create PhoneAudioBridge.
        Twilio: redirect call to media stream, await WebSocket, create TwilioCallBridge.
        metadata is passed through from on_incoming_call (contains call_sid for Twilio, etc.).
        Raises TransportError on failure (caller hung up, WebSocket timeout, etc.)."""
        ...

    async def place_call(self, number: str, call_id: str, resources: CallResources) -> CallBridge:
        """Place an outbound call and return a ready bridge.
        ADB: dial number, poll for OFFHOOK, create PhoneAudioBridge.
        Twilio: REST API calls.create(), wait for WebSocket, create TwilioCallBridge.
        Raises TransportError on failure (busy, no answer, timeout)."""
        ...

    async def hang_up(self, call_id: str) -> None:
        """End the telephony session. Signaling only — bridge.stop() handles audio teardown.
        ADB: adb.hang_up() (keyevent 6). Twilio: calls(sid).update(status='completed')."""
        ...
```

## ActiveCall (first-class object)

```python
@dataclass
class ActiveCall:
    """All state for a single in-progress call. Owns its full lifecycle."""

    call_id: str
    transport_name: str
    direction: CallDirection        # INBOUND / OUTBOUND
    remote_number: str | None
    start_time: float
    metadata: dict                  # Transport-specific: call_sid, ring_count, etc.

    # Pipeline components (per-call, never shared)
    bridge: CallBridge
    orchestrator: Orchestrator
    orchestrator_task: asyncio.Task
    state: AgentStateManager
    resources: CallResources
    conversation: PhoneCallConversationManager
    providers: tuple[VADProvider, ASRProvider, LLMProvider, TTSProvider]
    recorder: CallRecorder | None

    # Operator state
    operator_ws_clients: set[WebSocket]
    transcript: list[dict]

    # --- Lifecycle ---

    async def start(self) -> None:
        """Start bridge and orchestrator. Call is live after this returns."""
        ...

    async def stop(self) -> None:
        """Full teardown: bridge.stop -> cancel orchestrator -> close providers -> close queues."""
        ...

    # --- Operator methods (moved from PhoneGateway) ---

    async def takeover(self) -> None:
        """Operator takes control. Sets OPERATOR state, stops AI playback."""
        ...

    async def handback(self, context: str | None = None) -> None:
        """Return control to AI. Injects context into conversation, resumes LISTENING."""
        ...

    async def whisper(self, text: str) -> None:
        """Inject operator guidance into next LLM turn."""
        ...

    async def inject(self, text: str) -> None:
        """Synthesize and play text directly, bypassing LLM."""
        ...

    async def steer(self, text: str, mode: str = "add") -> None:
        """Add/replace operator directive in system prompt."""
        ...

    async def steer_remove(self, index: int) -> None: ...
    async def steer_clear(self) -> None: ...
```

## Transport Implementations

### ADBTransport

Wraps existing `ADBController` + `PhoneAudioBridge`. Reorganizes code from `PhoneGateway._monitor_loop`, `_handle_inbound`, `_handle_outbound`.

```python
class ADBTransport:
    """Single-call transport via Android Debug Bridge."""

    name = "adb"

    def __init__(self, adb: ADBController, config: ADBTransportConfig):
        self._adb = adb
        self._config = config
        self._busy = False          # Guard during place_call OFFHOOK polling
        self._active_call_id: str | None = None
        self.on_incoming_call = None

    async def start(self):
        # Kill stale VoLTE processes
        # Deploy VoLTE DEX if audio_mode == "volte"
        # Start _poll_loop task

    async def _poll_loop(self):
        # Every poll_interval_ms:
        #   state = adb.get_call_state()
        #   if RINGING and not _busy and no active call:
        #     caller_id = adb.get_caller_id()
        #     fire on_incoming_call as background task
        #   if IDLE and _active_call_id and not _busy:
        #     fire on_call_ended callback (remote hangup detection)
        # Track _consecutive_adb_failures, fire on_error if threshold hit

    async def accept_call(self, call_id, resources) -> CallBridge:
        # adb.keep_awake(True)
        # adb.answer_call()
        # bridge = PhoneAudioBridge(adb, resources.capture_q, resources.playback_q,
        #                           config, resources.state, resources.recorder)
        # _active_call_id = call_id
        # return bridge

    async def place_call(self, number, call_id, resources) -> CallBridge:
        # _busy = True (suppress poll loop IDLE interpretation)
        # try:
        #   adb.keep_awake(True)
        #   adb.place_call(number)
        #   poll for OFFHOOK with grace period and timeout
        #   bridge = PhoneAudioBridge(...)
        #   _active_call_id = call_id
        #   return bridge
        # finally:
        #   _busy = False

    async def hang_up(self, call_id):
        # adb.hang_up()
        # _active_call_id = None
        # adb.keep_awake(False)

    @property
    def is_available(self):
        # Check ADB device connected and no active call
```

**PhoneAudioBridge: unchanged.** Already conforms to CallBridge protocol. No code modifications needed. The only delta is the default value of `capture_enabled` in `start()` (False vs True), which is irrelevant for Protocol structural typing since callers always pass it explicitly.

### TwilioTransport

New. Uses Future-based rendezvous for webhook-to-WebSocket handoff.

```python
class TwilioTransport:
    """Multi-call transport via Twilio Media Streams."""

    name = "twilio"

    def __init__(self, config: TwilioTransportConfig):
        self._config = config
        self._client: TwilioClient = None       # Twilio REST client
        self._pending: dict[str, asyncio.Future] = {}  # call_sid -> Future[WebSocket]
        self._call_sid_map: dict[str, str] = {}  # call_id -> call_sid
        self.on_incoming_call = None

    async def start(self):
        # Initialize Twilio REST client
        # Start tunnel (ngrok or cloudflare, based on config)
        # Register webhook routes on the shared FastAPI app:
        #   POST /twilio/voice    -> handle_voice_webhook
        #   POST /twilio/status   -> handle_status_callback
        #   WS   /twilio/stream   -> handle_stream_websocket

    # --- Webhook handlers ---

    async def handle_voice_webhook(self, request):
        # Extract call_sid, caller_id from POST body
        # Create Future, store in _pending[call_sid]
        # Fire on_incoming_call as background task:
        #   asyncio.create_task(self.on_incoming_call("twilio", caller_id,
        #                       {"call_sid": call_sid, "from": caller_id}))
        # Return TwiML immediately:
        #   <Response>
        #     <Play loop="0">hold.wav</Play>
        #   </Response>
        # (Caller hears hold music until CallManager calls accept_call,
        #  which redirects the call to the media stream)

    async def handle_status_callback(self, request):
        # Twilio calls this on call state changes (completed, failed, busy, no-answer)
        # If call_sid in _pending: clean up orphaned Future
        # Fire on_caller_abandoned if applicable

    async def handle_stream_websocket(self, ws):
        # Read initial handshake events from Twilio WebSocket:
        #   "connected" -> protocol ack
        #   "start"     -> extract stream_sid, call_sid
        #                  resolve _pending[call_sid].set_result((ws, stream_sid))
        #
        # IMPORTANT: WebSocket ownership handoff pattern.
        # FastAPI/Starlette closes the WebSocket if the handler coroutine returns.
        # So this handler must NOT return while the call is active. Pattern:
        #
        #   1. Read "connected" and "start" events
        #   2. Resolve Future (accept_call unblocks, creates TwilioCallBridge)
        #   3. Wait on a bridge_done Event — bridge sets this when call ends
        #   4. Handler returns, framework closes WebSocket cleanly
        #
        # The TwilioCallBridge's _ws_reader_loop takes over reading the WebSocket
        # after the "start" event. This handler just keeps alive (awaits the Event).
        # The bridge is started inside accept_call, which runs in a different task,
        # but the WebSocket stays open because THIS coroutine is still alive.
        #
        #   bridge_done = asyncio.Event()
        #   # ... resolve Future with (ws, stream_sid, bridge_done) ...
        #   await bridge_done.wait()  # blocks until call ends

    # --- Transport protocol ---

    async def accept_call(self, call_id, resources, metadata=None) -> CallBridge:
        # Get call_sid from metadata (passed through from on_incoming_call)
        # call_sid = metadata["call_sid"]
        #
        # Step 1: Redirect live call from hold music to media stream FIRST:
        #   self._client.calls(call_sid).update(
        #     twiml='<Response><Connect><Stream url="wss://..." track="both_tracks"/></Connect></Response>')
        #
        # Step 2: THEN wait for WebSocket to connect (Twilio opens it after redirect):
        #   try:
        #     ws, stream_sid = await asyncio.wait_for(
        #         self._pending[call_sid], timeout=30.0)
        #   except asyncio.TimeoutError:
        #     del self._pending[call_sid]
        #     raise TransportError("Twilio WebSocket did not connect")
        #
        # Store mapping: _call_sid_map[call_id] = call_sid
        # bridge = TwilioCallBridge(ws, stream_sid, resources, self._config)
        # return bridge

    async def place_call(self, number, call_id, resources) -> CallBridge:
        # Create Future for this call
        # Place call via REST API:
        #   call = self._client.calls.create(
        #     to=number, from_=self._config.phone_number,
        #     url=f"{self._config.public_url}/twilio/voice-outbound",
        #     status_callback=f"{self._config.public_url}/twilio/status")
        # Store: _pending[call.sid] = Future, _call_sid_map[call_id] = call.sid
        # Wait for WebSocket:
        #   ws, stream_sid = await asyncio.wait_for(
        #       self._pending[call.sid], timeout=30.0)
        # bridge = TwilioCallBridge(ws, stream_sid, resources, self._config)
        # return bridge

    async def hang_up(self, call_id):
        # call_sid = _call_sid_map.pop(call_id)
        # self._client.calls(call_sid).update(status="completed")
```

### TwilioCallBridge

Per-call audio bridge wrapping a Twilio Media Streams WebSocket.

```python
class TwilioCallBridge:
    """Bridges Twilio Media Streams WebSocket to pipeline janus queues.

    Audio path:
      Capture:  Twilio WS (mulaw 8kHz) -> decode -> resample 16kHz -> chunk 512 -> AGC -> capture_q
      Playback: playback_q (24kHz f32) -> resample 8kHz -> encode mulaw -> Twilio WS

    Single-reader pattern: one task reads the WebSocket and dispatches media events
    to the capture pipeline. The playback task only writes to the WebSocket.
    """

    def __init__(self, ws, stream_sid: str, resources: CallResources, config):
        self._ws = ws
        self._stream_sid = stream_sid
        self._capture_q = resources.capture_q
        self._playback_q = resources.playback_q
        self._state = resources.state
        self._recorder = resources.recorder
        self._config = config

        # Pre-create resamplers once (Kaiser-windowed sinc filter coefficients are expensive)
        self._upsample = torchaudio.transforms.Resample(8000, 16000)
        self._downsample_rec = torchaudio.transforms.Resample(24000, 16000)  # for recorder
        self._downsample_play = torchaudio.transforms.Resample(24000, 8000)  # for Twilio

        # AGC for normalizing capture audio (same as PhoneAudioBridge)
        self._agc = AutomaticGainControl(target_rms=0.08)
        self._mute_during_playback = config.mute_capture_during_playback  # echo suppression

        self._chunk_buffer = np.array([], dtype=np.float32)  # residual for 512-sample chunking
        self._last_media_time = time.monotonic()
        self._running = False
        self.on_disconnect = None

    async def start(self, capture_enabled=False):
        self._running = True
        self._capture_enabled = capture_enabled
        # Start three tasks:
        # 1. _ws_reader_loop — single reader, dispatches to capture pipeline
        # 2. _playback_loop — reads playback_q, writes to WebSocket
        # 3. (capture processing is inline in _ws_reader_loop)

    async def _ws_reader_loop(self):
        """Single WebSocket reader. Dispatches media events to capture pipeline.
        Only this task calls ws.receive(). Playback task only writes."""
        try:
            async for raw in self._ws.iter_text():
                msg = json.loads(raw)
                event = msg.get("event")
                if event == "media":
                    self._last_media_time = time.monotonic()
                    if self._capture_enabled:
                        # Decode mulaw -> PCM 8kHz
                        payload = base64.b64decode(msg["media"]["payload"])
                        pcm_8k = audioop.ulaw2lin(payload, 2)  # int16
                        pcm_8k_f32 = np.frombuffer(pcm_8k, dtype=np.int16).astype(np.float32) / 32768.0
                        # Resample 8kHz -> 16kHz
                        pcm_16k = self._upsample(torch.from_numpy(pcm_8k_f32)).numpy()
                        # Feed recorder (before AGC, at 16kHz)
                        if self._recorder:
                            self._recorder.feed_capture(pcm_16k)
                        # Accumulate to 512-sample chunks (preserve residual)
                        self._chunk_buffer = np.concatenate([self._chunk_buffer, pcm_16k])
                        while len(self._chunk_buffer) >= 512:
                            chunk = self._chunk_buffer[:512]
                            self._chunk_buffer = self._chunk_buffer[512:]
                            # Echo suppression: skip if SPEAKING (same as PhoneAudioBridge)
                            if self._state.state == AgentState.SPEAKING and self._mute_during_playback:
                                continue
                            # AGC (normalize for ASR/VAD)
                            chunk = self._agc.process(chunk)
                            self._capture_q.async_q.put_nowait(chunk)
                    else:
                        pass  # Discard audio while capture disabled (models warming)
                elif event == "dtmf":
                    pass  # Log for now, handle in future
                elif event == "stop":
                    break
        except Exception as e:
            log.warning("Twilio WS reader error: %s", e)
        finally:
            if self.on_disconnect and self._running:
                asyncio.create_task(self.on_disconnect("websocket_closed"))

    async def _playback_loop(self):
        """Read from playback_q, encode mulaw, send to Twilio WebSocket.
        Uses absolute-time pacing to prevent drift over long calls."""
        start_time = time.monotonic()
        samples_sent = 0
        while self._running:
            try:
                audio = await asyncio.wait_for(
                    self._playback_q.async_q.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            # Check barge-in
            if self._state.stop_playback.is_set():
                # Send clear event to flush Twilio's buffer
                await self._ws.send_json({"event": "clear", "streamSid": self._stream_sid})
                # NOTE: do NOT call stop_playback.clear() here — the orchestrator
                # owns that lifecycle (clears it in _pipeline_loop). Bridge only drains.
                # Drain remaining queue
                while not self._playback_q.async_q.empty():
                    self._playback_q.async_q.get_nowait()
                # Reset pacing after drain (prevents burst on next audio)
                start_time = time.monotonic()
                samples_sent = 0
                continue
            # Record playback (resample 24kHz -> 16kHz for recorder)
            if self._recorder:
                rec_16k = self._downsample_rec(torch.from_numpy(audio)).numpy()
                self._recorder.feed_playback(rec_16k)
            # Resample 24kHz -> 8kHz
            pcm_8k = self._downsample_play(torch.from_numpy(audio)).numpy()
            pcm_int16 = (pcm_8k * 32767).astype(np.int16)
            # Encode mulaw
            mulaw = audioop.lin2ulaw(pcm_int16.tobytes(), 2)
            # Chunk into 20ms frames (160 samples at 8kHz) and send with pacing
            for i in range(0, len(mulaw), 160):  # 160 bytes = 160 samples (mulaw is 1 byte/sample)
                chunk = mulaw[i:i+160]
                payload = base64.b64encode(chunk).decode()
                await self._ws.send_json({
                    "event": "media",
                    "streamSid": self._stream_sid,
                    "media": {"payload": payload}
                })
                # Absolute-time pacing (prevents drift over long calls)
                samples_sent += 160
                target_time = start_time + samples_sent / 8000.0
                sleep_time = target_time - time.monotonic()
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)

    async def stop(self):
        self._running = False
        # Cancel tasks, flush residual buffer (do NOT carry stale audio to next call)
        self._chunk_buffer = np.array([], dtype=np.float32)

    def enable_capture(self):
        self._capture_enabled = True

    @property
    def is_healthy(self):
        # Check WebSocket is still open AND last media event within 5 seconds
        # (5s threshold accounts for Twilio setup gaps and network jitter)
        ws_open = self._ws.client_state != WebSocketState.DISCONNECTED
        media_recent = (time.monotonic() - self._last_media_time) < 5.0
        return self._running and ws_open and media_recent

    async def subscribe_monitor(self) -> asyncio.Queue:
        # Same pattern as PhoneAudioBridge: locked subscriber list,
        # notify from capture/playback loops with (type_byte, pcm_ndarray)
        ...

    async def unsubscribe_monitor(self, q) -> None:
        ...
```

## CallManager

```python
class CallManager:
    """Central registry managing all active calls across all transports."""

    def __init__(self, config: PhoneConfig):
        self._calls: dict[str, ActiveCall] = {}
        self._lock = asyncio.Lock()
        self._max_concurrent = config.max_concurrent_calls
        self._wait_queue: list[PendingCall] = []
        self._transports: dict[str, Transport] = {}
        self._default_outbound = config.default_outbound_transport
        self._model_manager = ModelManager(config)

    # --- Transport registration ---

    def register_transport(self, transport: Transport) -> None:
        """Register a transport and wire its on_incoming_call to the manager."""
        transport.on_incoming_call = self._handle_incoming
        self._transports[transport.name] = transport

    # --- Inbound ---

    async def _handle_incoming(self, transport_name: str, caller_id: str | None, metadata: dict):
        """Called by transports when an inbound call arrives."""
        async with self._lock:
            if len(self._calls) >= self._max_concurrent:
                pending = PendingCall(
                    transport_name=transport_name,
                    caller_id=caller_id,
                    metadata=metadata,
                    created_at=time.monotonic(),
                    ttl_s=120.0,  # 2 minutes max wait
                )
                self._wait_queue.append(pending)
                log.info("Call queued (at capacity %d): %s from %s",
                         self._max_concurrent, transport_name, caller_id)
                return

        await self._admit_call(transport_name, caller_id, metadata, CallDirection.INBOUND)

    # --- Outbound ---

    async def place_call(self, number: str, transport_name: str | None = None,
                         goal: str | None = None) -> str:
        """Place an outbound call. Returns call_id. Raises if at capacity."""
        transport_name = transport_name or self._default_outbound
        async with self._lock:
            if len(self._calls) >= self._max_concurrent:
                raise ResourceError(f"At capacity ({self._max_concurrent} calls)")

        metadata = {"goal": goal} if goal else {}
        call_id = await self._admit_call(
            transport_name, number, metadata, CallDirection.OUTBOUND)
        return call_id

    # --- Shared pipeline setup ---

    async def _admit_call(self, transport_name, remote, metadata, direction) -> str:
        """Create all per-call resources, get bridge from transport, start pipeline."""
        call_id = self._generate_call_id()
        transport = self._transports[transport_name]

        # Ensure models are running
        await self._model_manager.ensure_ready()

        # Create per-call resources
        state = AgentStateManager()
        capture_q = janus.Queue(maxsize=200)
        playback_q = janus.Queue(maxsize=0)  # UNBOUNDED — critical
        recorder = CallRecorder(...) if config.recording_enabled else None
        resources = CallResources(capture_q, playback_q, state, recorder)

        # Get bridge from transport (may raise TransportError)
        try:
            if direction == CallDirection.INBOUND:
                bridge = await transport.accept_call(call_id, resources, metadata=metadata)
            else:
                bridge = await transport.place_call(remote, call_id, resources)
        except TransportError:
            # Clean up allocated resources
            capture_q.close()
            playback_q.close()
            raise

        # Create per-call providers
        vad, asr, llm, tts = create_providers(config)

        # Build conversation manager
        conversation = PhoneCallConversationManager(...)

        # Build call timeout manager (max duration + idle timeout)
        timeout_mgr = CallTimeoutManager(
            max_duration_s=config.max_call_duration_s,
            idle_timeout_s=config.idle_timeout_s,
            loop_detection_window=config.loop_detection_window,
        )

        # Build hooks and phone-specific pipeline components
        hooks = build_phone_hooks(config, state, conversation, direction, ...)
        hold_detector = HoldDetector(config)
        signal_filter = CompletionSignalFilter()

        # Pre-synthesize greeting (before orchestrator starts, reduces first-turn latency)
        greeting_text = get_greeting_text(direction, metadata)
        if greeting_text:
            async for chunk in tts.synthesize_stream(greeting_text):
                playback_q.async_q.put_nowait(chunk)

        # Wire orchestrator (must match actual constructor signature)
        orchestrator = Orchestrator(
            config=config, state=state,
            vad=vad, asr=asr, llm=llm, tts=tts,
            capture_queue=capture_q, playback_queue=playback_q,
            hooks=hooks, conversation=conversation,
            phone_mode=True,  # 3-word minimum flush for phone TTS quality
            hold_detector=hold_detector,
            signal_filter=signal_filter,
        )
        orch_task = asyncio.create_task(orchestrator.run())

        # Build ActiveCall
        call = ActiveCall(
            call_id=call_id,
            transport_name=transport_name,
            direction=direction,
            remote_number=remote,
            start_time=time.monotonic(),
            metadata=metadata,
            bridge=bridge,
            orchestrator=orchestrator,
            orchestrator_task=orch_task,
            state=state,
            resources=resources,
            conversation=conversation,
            providers=(vad, asr, llm, tts),
            recorder=recorder,
            operator_ws_clients=set(),
            transcript=[],
        )

        async with self._lock:
            self._calls[call_id] = call

        return call_id

    # --- Teardown ---

    async def end_call(self, call_id: str) -> None:
        """Full call teardown with explicit cleanup ordering."""
        async with self._lock:
            call = self._calls.pop(call_id, None)
        if not call:
            return

        # 1. Audio pipeline
        await call.bridge.stop()

        # 2. Orchestrator
        call.orchestrator_task.cancel()
        try:
            await call.orchestrator_task
        except asyncio.CancelledError:
            pass

        # 3. Providers (prevent httpx connection pool leaks)
        for p in call.providers:
            if hasattr(p, 'close'):
                try:
                    await p.close()
                except Exception:
                    pass

        # 4. Telephony signaling
        transport = self._transports.get(call.transport_name)
        if transport:
            try:
                await transport.hang_up(call_id)
            except Exception:
                pass

        # 5. Recording (save() is synchronous — use executor to avoid blocking event loop)
        if call.recorder:
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, call.recorder.save)
            except Exception:
                pass

        # 6. Queues
        call.resources.capture_q.close()
        call.resources.playback_q.close()

        # 7. Admit next queued call (if any)
        await self._drain_wait_queue()

    async def _drain_wait_queue(self):
        """Try to admit the oldest non-expired pending call."""
        now = time.monotonic()
        while self._wait_queue:
            pending = self._wait_queue[0]
            # Check TTL
            if now - pending.created_at > pending.ttl_s:
                self._wait_queue.pop(0)
                log.info("Pending call expired: %s", pending.caller_id)
                continue
            # Check capacity
            if len(self._calls) >= self._max_concurrent:
                break
            self._wait_queue.pop(0)
            try:
                await self._admit_call(
                    pending.transport_name, pending.caller_id,
                    pending.metadata, CallDirection.INBOUND)
            except Exception as e:
                log.error("Failed to admit queued call: %s", e)
                # Don't re-queue — the caller has likely abandoned
            break

    # --- Operator API ---

    def list_calls(self) -> list[dict]:
        """Summary of all active calls for operator console."""
        return [
            {
                "call_id": c.call_id,
                "transport": c.transport_name,
                "direction": c.direction.value,
                "remote_number": c.remote_number,
                "duration_s": int(time.monotonic() - c.start_time),
                "agent_state": c.state.state.value,
                "turn_count": sum(1 for t in c.transcript if t.get("role") == "user"),
            }
            for c in self._calls.values()
        ]

    def get_call(self, call_id: str) -> ActiveCall | None:
        return self._calls.get(call_id)
```

## WaitQueue

```python
@dataclass
class PendingCall:
    transport_name: str
    caller_id: str | None
    metadata: dict
    created_at: float           # time.monotonic()
    ttl_s: float = 120.0       # Max 2 minutes waiting
```

Wait queue behavior per transport:
- **ADB:** Phone keeps ringing. If caller hangs up, ADB poll detects IDLE. Transport fires on_caller_abandoned callback. CallManager removes from wait queue.
- **Twilio:** TwiML plays hold music on loop. If caller hangs up, Twilio fires status callback (completed). Transport cleans up orphaned Future and fires on_caller_abandoned. CallManager removes from wait queue.

## ModelManager

```python
class ModelManager:
    """Shared model lifecycle. Always-on for multi-call mode."""

    def __init__(self, config):
        self._ready = False

    async def ensure_ready(self):
        """Ensure ASR, LLM, TTS model servers are running and healthy.
        Idempotent — multiple concurrent calls safely share this."""
        if self._ready:
            return
        # docker compose up -d asr llm tts
        # probe health endpoints with timeout
        self._ready = True

    async def shutdown(self):
        """Stop model servers. Only called on gateway shutdown."""
        # docker compose stop asr llm tts
        self._ready = False
```

For multi-call mode, models stay running. The `models_auto_stop` feature from the current gateway is disabled when `max_concurrent_calls > 1`.

## Configuration

### settings.yaml additions

```yaml
phone:
  # Global settings
  max_concurrent_calls: 4          # Global limit across all transports
  default_outbound_transport: "twilio"  # Default for POST /call without explicit transport

  # Transport-specific (enable by providing config)
  adb:
    device_id: null                # Auto-detect
    audio_mode: "volte"            # "alsa" | "volte"
    poll_interval_ms: 500
    # ... existing ADB fields (alsa_card, volte_dex_path, etc.)

  twilio:
    account_sid: ""                # Or env: VA_PHONE__TWILIO__ACCOUNT_SID
    auth_token: ""                 # Or env: VA_PHONE__TWILIO__AUTH_TOKEN
    phone_number: ""               # E.164 format
    public_url: ""                 # Webhook base URL (or auto via tunnel)
    tunnel_provider: "ngrok"       # "ngrok" | "cloudflare" | "none"
    tunnel_domain: null            # Optional fixed domain
    validate_signatures: true      # Validate X-Twilio-Signature on webhooks

  # Shared call settings (apply to all transports)
  max_call_duration_s: 900
  idle_timeout_s: 60
  recording_enabled: true
  recording_dir: "recordings"
  hold_wav_path: "assets/hold.wav"
```

### Pydantic config additions in src/config.py

```python
class ADBTransportConfig(BaseModel):
    device_id: str | None = None
    audio_mode: str = "volte"
    poll_interval_ms: int = 500
    alsa_card: int = 0
    # ... existing ADB fields

class TwilioTransportConfig(BaseModel):
    account_sid: str = ""
    auth_token: str = ""
    phone_number: str = ""
    public_url: str = ""
    tunnel_provider: str = "ngrok"
    tunnel_domain: str | None = None
    validate_signatures: bool = True

class PhoneConfig(BaseModel):
    max_concurrent_calls: int = 4
    default_outbound_transport: str = "twilio"
    adb: ADBTransportConfig | None = None
    twilio: TwilioTransportConfig | None = None
    # ... shared call settings
```

Transport is auto-detected from config: if `phone.adb` is present, register ADBTransport. If `phone.twilio` is present, register TwilioTransport. Both can be present simultaneously.

### Backward compatibility

The config restructuring nests ADB fields under `phone.adb.*` instead of flat `phone.*`. To avoid breaking existing `settings.yaml` files, the Pydantic config loading should support both formats during migration:
- If `phone.adb` is a dict, use nested format (new)
- If `phone.device_id` or `phone.audio_mode` exist at top level, auto-populate `phone.adb` from flat fields (legacy)
- Emit a deprecation warning for flat format

## API Changes

### New endpoints

```
GET  /calls                      — List all active calls (operator console)
POST /call                       — Place outbound call {number, transport?, goal?}
POST /call/{call_id}/hangup      — End a specific call
GET  /call/{call_id}             — Call details + metadata (includes transport type)
WS   /ws/operator/{call_id}      — Scoped operator WebSocket for a specific call

# Twilio webhooks (only when Twilio transport active)
POST /twilio/voice               — Inbound call webhook (returns TwiML)
POST /twilio/voice-outbound      — Outbound call webhook (returns TwiML with Stream)
POST /twilio/status              — Call status changes
WS   /twilio/stream              — Media stream WebSocket
```

### Modified endpoints

```
POST /call                       — Add optional "transport" field to request body
GET  /health                     — Include transport status and active call count
WS   /ws/operator                — Deprecated in favor of /ws/operator/{call_id}
                                   (keep for backward compat, connects to first active call)
```

## File Organization

```
src/telephony/
    __init__.py
    __main__.py                    # UPDATED: create transports from config, register with CallManager
    protocols.py                   # NEW: CallBridge, Transport, CallResources, TransportError
    call_manager.py                # NEW: CallManager, ActiveCall, PendingCall, ModelManager
    bridge.py                      # UNCHANGED: PhoneAudioBridge (conforms to CallBridge)
    adb_transport.py               # NEW: ADBTransport (extracted from PhoneGateway)
    twilio_transport.py            # NEW: TwilioTransport + TwilioCallBridge
    api.py                         # REFACTORED: call_id-scoped routes, multi-call operator WS
    gateway.py                     # DEPRECATED: kept for reference during migration, then removed

    # Unchanged:
    adb.py                         # ADBController — no changes
    call_classifier.py
    conversation.py
    dtmf.py
    hold.py
    hold_detector.py
    prompts.py
    recorder.py
    timeout.py
    dex/
    static/
```

## LLM Server Tuning (for concurrent calls)

When `max_concurrent_calls > 1`, adjust docker-compose.yml:

```yaml
llm:
  command:
    - --max-num-seqs=4             # Up from 1 (allows 4 concurrent inferences)
    - --max-model-len=4096         # Down from 8192 (phone calls rarely exceed this)
    - --gpu-memory-utilization=0.85 # Slight reduction for KV cache headroom
```

This change is NOT automatic — it is a manual docker-compose edit when moving to multi-call. The system works with `max-num-seqs=1` but calls will serialize on the LLM (one at a time, others queue).

## Testing Strategy

All development happens without GPUs (models down for training). Every component is testable via mocks.

### Unit tests (no GPU, no Twilio, no ADB)

1. **CallBridge protocol conformance** — verify PhoneAudioBridge satisfies CallBridge via `isinstance(bridge, CallBridge)` with `runtime_checkable`

2. **TwilioCallBridge with MockTwilioWS** — simulate Twilio's WebSocket protocol:
   ```python
   class MockTwilioWS:
       """Simulates Twilio Media Streams WebSocket."""
       async def inject_media(self, mulaw_bytes): ...     # Simulate inbound audio
       async def get_sent_media(self) -> list[bytes]: ... # Collect outbound audio
       async def send_start_event(self, call_sid, stream_sid): ...
       async def send_stop_event(self): ...
   ```
   - Feed known mulaw audio, verify capture_q receives correctly resampled 16kHz f32
   - Put audio on playback_q, verify mock receives correctly encoded mulaw
   - Test chunk accumulation (residual buffer preservation across frames)
   - Test is_healthy threshold (5s timeout)
   - Test barge-in (stop_playback event → clear message sent)
   - Test WebSocket disconnect → on_disconnect fires

3. **CallManager** — test with mock transports:
   - Register/remove calls, verify global limit enforcement
   - Test wait queue: admit at capacity, verify queuing, verify drain on end_call
   - Test TTL expiry on pending calls
   - Test concurrent admission via asyncio.gather
   - Test teardown ordering (bridge.stop before transport.hang_up)
   - Test capacity slot cleanup on TransportError

4. **ADBTransport** — test with mock ADBController:
   - Poll loop: inject RINGING state, verify on_incoming_call fires
   - accept_call: verify answer_call + bridge creation
   - place_call: simulate OFFHOOK sequence, verify bridge returned
   - place_call timeout: simulate no OFFHOOK, verify TransportError
   - _busy guard: verify poll loop skips during place_call

5. **TwilioTransport** — test webhook handlers:
   - POST /twilio/voice: verify TwiML response + Future creation
   - WebSocket /twilio/stream: verify Future resolution
   - Rendezvous: verify accept_call gets WebSocket from Future
   - Timeout: verify 30s timeout on Future + cleanup
   - Status callback: verify orphaned Future cleanup

6. **ActiveCall** — test operator methods with mock providers:
   - takeover/handback state transitions
   - whisper injection into conversation
   - inject: verify TTS synthesis + playback
   - steer: verify system prompt modification

7. **Config** — test load_settings() with dual transport config:
   - `phone.adb` present → ADBTransport registered
   - `phone.twilio` present → TwilioTransport registered
   - Both present → both registered
   - Env var override: VA_PHONE__TWILIO__ACCOUNT_SID

### Integration tests (when GPUs return)

1. Real Twilio calls through full pipeline (reuse existing test harness)
2. Concurrent call stress test (2-4 simultaneous Twilio calls)
3. ADB + Twilio simultaneous (one ADB call + one Twilio call)
4. ASR WER comparison: 8kHz mulaw vs 16kHz VoLTE
5. LLM latency under concurrent load (max-num-seqs=4)

## Edge Cases and Mitigations

| Edge Case | Severity | Mitigation |
|---|---|---|
| KV cache exhaustion with 4 concurrent 8192-token contexts | Critical | Reduce max-model-len to 4096 for phone mode |
| Provider instances leak httpx connections on crash | Critical | Explicit provider.close() in end_call finally block |
| Twilio WebSocket drops mid-call | High | is_healthy checks WS state + 5s media timeout → fires on_disconnect |
| Two webhooks within 100ms both pass capacity check | High | asyncio.Lock in _handle_incoming before capacity check |
| Twilio 15s webhook timeout | High | Return TwiML immediately, fire callback as background task |
| mulaw 8kHz loses sibilants vs 16kHz VoLTE | Medium | Accept for now, test WER delta, fine-tune ASR if needed |
| Tunnel drops kill ALL active Twilio calls | Medium | Production: static public IP, not tunnels |
| Orphaned Futures from abandoned callers | Medium | Twilio status callback cleans up; periodic sweep as fallback |
| Wait queue drain fails (transport died) | Medium | try/except in drain, log and discard (caller has likely abandoned) |
| Model servers down during call arrival | Low | ModelManager.ensure_ready() blocks until healthy or times out |
| Webhook signature spoofing | Low | validate_signatures=true, Twilio RequestValidator middleware |
```
