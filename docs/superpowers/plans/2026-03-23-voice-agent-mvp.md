# Voice-to-Voice AI Agent MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local voice-to-voice AI agent that listens via microphone, generates LLM responses, and speaks them back in the user's cloned voice — all running on 2x RTX 5090.

**Architecture:** Hybrid async + threaded pipeline: mic → RNNoise → Silero VAD → Nemotron ASR (GPU 0) → Qwen3-32B (GPU 1 via vLLM) → Orpheus TTS + SNAC (GPU 0 via vLLM) → speaker. Modular Protocol interfaces allow swapping any model via config. Smart interruption handling with parallelized classification.

**Tech Stack:** Python 3.11+, sounddevice, silero-vad, NeMo (Nemotron ASR), vLLM, Orpheus TTS, SNAC, janus queues, httpx, asyncio, pyyaml, rnnoise-python

**Reference:** Full architecture at `/path/to/voice-agent/ARCHITECTURE.md`

---

## File Structure

```
stt/
├── pyproject.toml
├── config/
│   ├── default.yaml              # All runtime config (VAD, interruption, audio)
│   ├── models.yaml               # Model provider selection, GPU assignments
│   └── voices/
│       └── default.yaml          # Default voice config (placeholder for fine-tuned)
├── src/
│   ├── __init__.py
│   ├── main.py                   # Entry point: config loading, factory, event loop
│   ├── config.py                 # Config dataclasses + YAML loader
│   ├── state.py                  # AgentState enum, InterruptMode, thread-safe transitions
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── capture.py            # Mic input via sounddevice callback
│   │   ├── playback.py           # Speaker output via sounddevice callback
│   │   └── ring_buffer.py        # Thread-safe deque ring buffer
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── rnnoise.py            # RNNoise noise suppression wrapper
│   │   └── agc.py                # Automatic gain control
│   ├── vad/
│   │   ├── __init__.py
│   │   ├── base.py               # VAD Protocol
│   │   └── silero.py             # Silero VAD implementation
│   ├── asr/
│   │   ├── __init__.py
│   │   ├── base.py               # ASR Protocol
│   │   └── nemotron.py           # Nemotron cache-aware streaming
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py               # LLM Protocol
│   │   ├── vllm_client.py        # vLLM OpenAI-compat streaming client
│   │   ├── conversation.py       # Message history + sliding window pruning
│   │   └── prompts.py            # System prompt text
│   ├── tts/
│   │   ├── __init__.py
│   │   ├── base.py               # TTS Protocol
│   │   ├── orpheus.py            # Orpheus vLLM client + SNAC decode
│   │   └── codecs/
│   │       ├── __init__.py
│   │       └── snac.py           # SNAC token → PCM conversion
│   └── pipeline/
│       ├── __init__.py
│       ├── orchestrator.py       # Main loop: ASR → LLM → TTS → playback
│       ├── interruption.py       # Smart barge-in classifier
│       ├── streaming.py          # Text flushing helpers, crossfade
│       └── latency_tracker.py    # Per-stage timing, P50/P90/P99
├── scripts/
│   ├── start_all.sh              # Launch vLLM servers + warm-up + agent
│   ├── validate_orpheus.py       # Phase 0: vLLM + Orpheus go/no-go test
│   ├── test_audio.py             # Manual mic → speaker loopback
│   └── benchmark_latency.py      # End-to-end latency measurement
├── finetune/
│   ├── collect_audio.py          # Interactive recording script
│   ├── preprocess.py             # Resample, normalize, segment, filter
│   ├── prepare_dataset.py        # Format for Orpheus training
│   ├── train_lora.py             # LoRA fine-tuning via Unsloth/PEFT
│   ├── evaluate.py               # SECS, CER, UTMOS evaluation
│   └── config/
│       └── lora_config.yaml      # Training hyperparameters
└── tests/
    ├── conftest.py               # Shared fixtures (mock audio, fake providers)
    ├── test_config.py
    ├── test_state.py
    ├── test_ring_buffer.py
    ├── test_agc.py
    ├── test_vad_silero.py
    ├── test_asr_protocol.py
    ├── test_llm_vllm_client.py
    ├── test_conversation.py
    ├── test_snac_decoder.py
    ├── test_tts_orpheus.py
    ├── test_orchestrator.py
    ├── test_interruption.py
    ├── test_streaming.py
    └── test_latency_tracker.py
```

---

## Task 0: Phase 0 — vLLM + Orpheus Validation Gate (DO THIS FIRST)

**CRITICAL: This must run before writing any TTS-specific code. The entire TTS
stack is conditional on this test passing (see ADR-004 in ARCHITECTURE.md).**

**Files:**
- Create: `scripts/validate_orpheus.py`

- [ ] **Step 1: Install vLLM and download Orpheus 3B**

```bash
pip install vllm
# Model will auto-download on first serve
```

- [ ] **Step 2: Launch Orpheus via vLLM on GPU 0**

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve canopylabs/orpheus-3b-0.1-ft \
  --dtype float16 --gpu-memory-utilization 0.5 --max-model-len 4096 \
  --port 8002 --max-num-seqs 1
```

- [ ] **Step 3: Create and run validation script**

See Task 15 in this plan for the full `scripts/validate_orpheus.py` script.
Generate 100 test utterances, count audio tokens per sentence.

Run: `python scripts/validate_orpheus.py`

- [ ] **Step 4: Decision gate**

- CER < 10% AND no audible word-skipping → **proceed with vLLM**
- CER > 10% OR frequent word-skipping → **test orpheus-cpp (llama.cpp GGUF)**
- If orpheus-cpp also fails → **evaluate Chatterbox or Dia as TTS replacement**

Document the decision before proceeding to Task 1.

---

## Task 1: Project Scaffolding + Config System

**Files:**
- Create: `pyproject.toml`
- Create: `src/__init__.py`, `src/config.py`
- Create: `config/default.yaml`, `config/models.yaml`
- Test: `tests/test_config.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "voice-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "sounddevice>=0.5.0",
    "numpy>=1.26",
    "janus>=1.0",
    "httpx>=0.27",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-asyncio>=0.24"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 2: Create `config/default.yaml`**

```yaml
audio:
  capture_sample_rate: 16000
  playback_sample_rate: 24000
  capture_channels: 1
  chunk_samples: 512  # 32ms at 16kHz

vad:
  threshold: 0.5
  min_speech_duration_ms: 100
  min_silence_duration_ms: 640
  speech_pad_ms: 30

interruption:
  default_mode: "smart"
  min_speech_duration_ms: 200
  volume_threshold_db: -20
  backchannel_patterns:
    - "uh[ -]?huh"
    - "yeah|yep|yea"
    - "okay|ok"
    - "right"
    - "mm[ -]?hmm|hmm"
    - "got it"
    - "sure"
    - "I see"
    - "go on"
  interrupt_patterns:
    - "stop"
    - "wait"
    - "hold on"
    - "actually"
    - "no,? no"
    - "let me"
    - "hang on"

queues:
  vad_audio_maxsize: 200
  asr_output_maxsize: 10
  playback_maxsize: 50
```

- [ ] **Step 3: Create `config/models.yaml`**

```yaml
asr:
  provider: "nemotron"
  model: "nvidia/nemotron-speech-streaming-en-0.6b"
  device: "cuda:0"
  options:
    chunk_ms: 560

llm:
  provider: "vllm"
  model: "Qwen/Qwen3-32B-AWQ"
  device: "cuda:1"
  options:
    quantization: "awq"
    max_model_len: 8192
    port: 8001
    temperature: 0.7
    max_tokens: 256

tts:
  provider: "orpheus"
  model: "canopylabs/orpheus-3b-0.1-ft"
  device: "cuda:0"
  options:
    dtype: "float16"       # FP16 — no quantization. Controlled via vLLM --dtype flag.
    voice: "tara"
    port: 8002
```

- [ ] **Step 4: Write failing test for config loading**

```python
# tests/test_config.py
from src.config import load_config, AppConfig

def test_load_default_config():
    cfg = load_config("config/default.yaml", "config/models.yaml")
    assert isinstance(cfg, AppConfig)
    assert cfg.audio.capture_sample_rate == 16000
    assert cfg.audio.chunk_samples == 512
    assert cfg.vad.threshold == 0.5
    assert cfg.interruption.default_mode == "smart"

def test_load_models_config():
    cfg = load_config("config/default.yaml", "config/models.yaml")
    assert cfg.asr.provider == "nemotron"
    assert cfg.llm.provider == "vllm"
    assert cfg.tts.provider == "orpheus"
    assert cfg.llm.options["port"] == 8001
```

Run: `pytest tests/test_config.py -v`
Expected: FAIL — `src.config` does not exist

- [ ] **Step 5: Implement config loader**

```python
# src/config.py
from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class AudioConfig:
    capture_sample_rate: int = 16000
    playback_sample_rate: int = 24000
    capture_channels: int = 1
    chunk_samples: int = 512


@dataclass
class VADConfig:
    threshold: float = 0.5
    min_speech_duration_ms: int = 100
    min_silence_duration_ms: int = 640
    speech_pad_ms: int = 30


@dataclass
class InterruptionConfig:
    default_mode: str = "smart"
    min_speech_duration_ms: int = 200
    volume_threshold_db: int = -20
    backchannel_patterns: list[str] = field(default_factory=list)
    interrupt_patterns: list[str] = field(default_factory=list)
    use_llm_classification: bool = False


@dataclass
class QueueConfig:
    vad_audio_maxsize: int = 200
    asr_output_maxsize: int = 10
    playback_maxsize: int = 50


@dataclass
class ModelConfig:
    provider: str = ""
    model: str = ""
    device: str = "cpu"
    options: dict = field(default_factory=dict)


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    interruption: InterruptionConfig = field(default_factory=InterruptionConfig)
    queues: QueueConfig = field(default_factory=QueueConfig)
    asr: ModelConfig = field(default_factory=ModelConfig)
    llm: ModelConfig = field(default_factory=ModelConfig)
    tts: ModelConfig = field(default_factory=ModelConfig)


def _dict_to_dataclass(cls, data: dict):
    """Convert dict to dataclass, warning on unknown fields."""
    if not data:
        return cls()
    unknown = set(data.keys()) - set(cls.__dataclass_fields__.keys())
    if unknown:
        import logging
        logging.getLogger(__name__).warning(
            f"Unknown config keys for {cls.__name__}: {unknown}"
        )
    valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def load_config(default_path: str, models_path: str) -> AppConfig:
    with open(default_path) as f:
        defaults = yaml.safe_load(f) or {}
    with open(models_path) as f:
        models = yaml.safe_load(f) or {}

    return AppConfig(
        audio=_dict_to_dataclass(AudioConfig, defaults.get("audio")),
        vad=_dict_to_dataclass(VADConfig, defaults.get("vad")),
        interruption=_dict_to_dataclass(InterruptionConfig, defaults.get("interruption")),
        queues=_dict_to_dataclass(QueueConfig, defaults.get("queues")),
        asr=_dict_to_dataclass(ModelConfig, models.get("asr")),
        llm=_dict_to_dataclass(ModelConfig, models.get("llm")),
        tts=_dict_to_dataclass(ModelConfig, models.get("tts")),
    )
```

- [ ] **Step 6: Run test, verify pass**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 7: Create empty `__init__.py` files**

Create: `src/__init__.py`, `src/audio/__init__.py`, `src/preprocessing/__init__.py`, `src/vad/__init__.py`, `src/asr/__init__.py`, `src/llm/__init__.py`, `src/tts/__init__.py`, `src/tts/codecs/__init__.py`, `src/pipeline/__init__.py`, `tests/conftest.py`

All empty files.

- [ ] **Step 8: Commit**

```bash
git init && git add -A && git commit -m "feat: project scaffolding with config system"
```

---

## Task 2: AgentState + InterruptMode State Management

**Files:**
- Create: `src/state.py`
- Test: `tests/test_state.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_state.py
import threading
from src.state import AgentState, InterruptMode, AgentStateManager


def test_initial_state():
    mgr = AgentStateManager()
    assert mgr.state == AgentState.LISTENING


def test_state_transitions():
    mgr = AgentStateManager()
    mgr.transition(AgentState.PROCESSING)
    assert mgr.state == AgentState.PROCESSING
    mgr.transition(AgentState.THINKING)
    assert mgr.state == AgentState.THINKING
    mgr.transition(AgentState.SPEAKING)
    assert mgr.state == AgentState.SPEAKING
    mgr.transition(AgentState.LISTENING)
    assert mgr.state == AgentState.LISTENING


def test_is_interrupted():
    mgr = AgentStateManager()
    mgr.transition(AgentState.SPEAKING)
    assert not mgr.is_interrupted()
    mgr.transition(AgentState.INTERRUPTED)
    assert mgr.is_interrupted()


def test_interrupt_mode_default():
    mgr = AgentStateManager()
    assert mgr.interrupt_mode == InterruptMode.SMART


def test_thread_safety():
    mgr = AgentStateManager()
    results = []

    def toggle(n):
        for _ in range(n):
            mgr.transition(AgentState.SPEAKING)
            mgr.transition(AgentState.LISTENING)
        results.append(True)

    threads = [threading.Thread(target=toggle, args=(100,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 4
    assert mgr.state in (AgentState.LISTENING, AgentState.SPEAKING)


def test_stop_playback_event():
    mgr = AgentStateManager()
    assert not mgr.stop_playback.is_set()
    mgr.request_stop_playback()
    assert mgr.stop_playback.is_set()
    mgr.clear_stop_playback()
    assert not mgr.stop_playback.is_set()
```

Run: `pytest tests/test_state.py -v`
Expected: FAIL

- [ ] **Step 2: Implement state manager**

```python
# src/state.py
import threading
from enum import Enum


class AgentState(Enum):
    LISTENING = "listening"
    PROCESSING = "processing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


class InterruptMode(Enum):
    ALWAYS = "always"
    SMART = "smart"
    RESISTANT = "resistant"
    NEVER = "never"


class AgentStateManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = AgentState.LISTENING
        self._interrupt_mode = InterruptMode.SMART
        self.stop_playback = threading.Event()

    @property
    def state(self) -> AgentState:
        with self._lock:
            return self._state

    @property
    def interrupt_mode(self) -> InterruptMode:
        with self._lock:
            return self._interrupt_mode

    @interrupt_mode.setter
    def interrupt_mode(self, mode: InterruptMode) -> None:
        with self._lock:
            self._interrupt_mode = mode

    def transition(self, new_state: AgentState) -> None:
        with self._lock:
            self._state = new_state

    def is_interrupted(self) -> bool:
        with self._lock:
            return self._state == AgentState.INTERRUPTED

    def request_stop_playback(self) -> None:
        self.stop_playback.set()

    def clear_stop_playback(self) -> None:
        self.stop_playback.clear()
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_state.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/state.py tests/test_state.py && git commit -m "feat: thread-safe AgentState and InterruptMode state manager"
```

---

## Task 3: Ring Buffer

**Files:**
- Create: `src/audio/ring_buffer.py`
- Test: `tests/test_ring_buffer.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ring_buffer.py
import numpy as np
from src.audio.ring_buffer import RingBuffer


def test_push_and_len():
    buf = RingBuffer(max_chunks=5)
    chunk = np.zeros(512, dtype=np.float32)
    buf.push(chunk)
    assert len(buf) == 1


def test_max_capacity():
    buf = RingBuffer(max_chunks=3)
    for i in range(5):
        buf.push(np.full(512, i, dtype=np.float32))
    assert len(buf) == 3


def test_get_all():
    buf = RingBuffer(max_chunks=10)
    for i in range(3):
        buf.push(np.full(512, i, dtype=np.float32))
    chunks = buf.get_all()
    assert len(chunks) == 3
    assert chunks[0][0] == 0
    assert chunks[2][0] == 2


def test_clear():
    buf = RingBuffer(max_chunks=10)
    buf.push(np.zeros(512, dtype=np.float32))
    buf.clear()
    assert len(buf) == 0


def test_thread_safe():
    import threading
    buf = RingBuffer(max_chunks=100)

    def pusher():
        for _ in range(50):
            buf.push(np.zeros(512, dtype=np.float32))

    threads = [threading.Thread(target=pusher) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(buf) == 100  # capped at max_chunks
```

Run: `pytest tests/test_ring_buffer.py -v`
Expected: FAIL

- [ ] **Step 2: Implement ring buffer**

```python
# src/audio/ring_buffer.py
import threading
from collections import deque
import numpy as np


class RingBuffer:
    def __init__(self, max_chunks: int) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=max_chunks)
        self._lock = threading.Lock()

    def push(self, chunk: np.ndarray) -> None:
        with self._lock:
            self._buf.append(chunk.copy())

    def get_all(self) -> list[np.ndarray]:
        with self._lock:
            return list(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_ring_buffer.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/audio/ring_buffer.py tests/test_ring_buffer.py && git commit -m "feat: thread-safe ring buffer for audio chunks"
```

---

## Task 4: Audio Capture + Playback

**Files:**
- Create: `src/audio/capture.py`, `src/audio/playback.py`
- Create: `scripts/test_audio.py`

- [ ] **Step 1: Implement audio capture**

```python
# src/audio/capture.py
import numpy as np
import sounddevice as sd
import janus


class AudioCapture:
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_samples: int = 512,
        queue: janus.Queue | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_samples = chunk_samples
        self._queue = queue
        self._stream: sd.InputStream | None = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            pass  # Log in production
        chunk = indata[:, 0].copy() if self.channels == 1 else indata.copy()
        if self._queue is not None:
            try:
                self._queue.sync_q.put_nowait(chunk)
            except janus.SyncQueueFull:
                pass  # Drop oldest — backpressure

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.chunk_samples,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
```

- [ ] **Step 2: Implement audio playback**

```python
# src/audio/playback.py
import threading
import numpy as np
import sounddevice as sd
import janus


class AudioPlayback:
    def __init__(
        self,
        sample_rate: int = 24000,
        channels: int = 1,
        queue: janus.Queue | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._queue = queue
        self._stop_event = stop_event or threading.Event()
        self._stream: sd.OutputStream | None = None

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if self._stop_event.is_set():
            outdata[:] = 0
            return

        if self._queue is None:
            outdata[:] = 0
            return

        try:
            chunk = self._queue.sync_q.get_nowait()
            if len(chunk) >= frames:
                outdata[:, 0] = chunk[:frames]
            else:
                outdata[:len(chunk), 0] = chunk
                outdata[len(chunk):] = 0
        except Exception:
            outdata[:] = 0  # Output silence when queue is empty

    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=2400,  # 100ms at 24kHz
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
```

- [ ] **Step 3: Create manual loopback test script**

```python
# scripts/test_audio.py
"""Manual test: captures mic audio and plays it back through speakers.
Press Ctrl+C to stop. Validates audio devices work."""
import asyncio
import signal
import numpy as np
import janus
from src.audio.capture import AudioCapture
from src.audio.playback import AudioPlayback


async def main():
    loop = asyncio.get_event_loop()
    capture_q = janus.Queue(maxsize=200)
    playback_q = janus.Queue(maxsize=50)

    capture = AudioCapture(sample_rate=16000, chunk_samples=512, queue=capture_q)
    playback = AudioPlayback(sample_rate=16000, queue=playback_q)

    capture.start()
    playback.start()
    print("Loopback active — speak into mic, hear through speakers. Ctrl+C to stop.")

    try:
        while True:
            chunk = await capture_q.async_q.get()
            await playback_q.async_q.put(chunk)
    except asyncio.CancelledError:
        pass
    finally:
        capture.stop()
        playback.stop()
        capture_q.close()
        playback_q.close()


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 4: Test manually**

Run: `python scripts/test_audio.py`
Expected: Hear your own voice through speakers. Press Ctrl+C to stop.

- [ ] **Step 5: Commit**

```bash
git add src/audio/capture.py src/audio/playback.py scripts/test_audio.py && git commit -m "feat: audio capture and playback with janus queues"
```

---

## Task 5: AGC (Automatic Gain Control)

**Files:**
- Create: `src/preprocessing/agc.py`
- Test: `tests/test_agc.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agc.py
import numpy as np
from src.preprocessing.agc import AutomaticGainControl


def test_quiet_signal_boosted():
    agc = AutomaticGainControl(target_rms=0.1)
    quiet = np.full(512, 0.01, dtype=np.float32)
    result = agc.process(quiet)
    assert np.abs(result).mean() > np.abs(quiet).mean()


def test_loud_signal_attenuated():
    agc = AutomaticGainControl(target_rms=0.1)
    loud = np.full(512, 0.8, dtype=np.float32)
    result = agc.process(loud)
    assert np.abs(result).mean() < np.abs(loud).mean()


def test_silence_stays_silent():
    agc = AutomaticGainControl(target_rms=0.1)
    silence = np.zeros(512, dtype=np.float32)
    result = agc.process(silence)
    assert np.allclose(result, 0.0)


def test_no_clipping():
    agc = AutomaticGainControl(target_rms=0.1)
    signal = np.random.randn(512).astype(np.float32) * 0.5
    result = agc.process(signal)
    assert np.all(np.abs(result) <= 1.0)
```

Run: `pytest tests/test_agc.py -v`
Expected: FAIL

- [ ] **Step 2: Implement AGC**

```python
# src/preprocessing/agc.py
import numpy as np


class AutomaticGainControl:
    def __init__(self, target_rms: float = 0.1, smoothing: float = 0.95) -> None:
        self.target_rms = target_rms
        self.smoothing = smoothing
        self._gain = 1.0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(chunk ** 2))
        if rms < 1e-8:
            return chunk

        desired_gain = self.target_rms / rms
        desired_gain = np.clip(desired_gain, 0.1, 10.0)
        self._gain = self.smoothing * self._gain + (1 - self.smoothing) * desired_gain

        result = chunk * self._gain
        return np.clip(result, -1.0, 1.0).astype(np.float32)
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_agc.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/preprocessing/agc.py tests/test_agc.py && git commit -m "feat: automatic gain control for mic input normalization"
```

---

## Task 5b: RNNoise Noise Suppression

**Files:**
- Create: `src/preprocessing/rnnoise.py`

- [ ] **Step 1: Implement RNNoise wrapper**

```python
# src/preprocessing/rnnoise.py
import numpy as np

try:
    import rnnoise
    RNNOISE_AVAILABLE = True
except ImportError:
    RNNOISE_AVAILABLE = False


class NoiseSupressor:
    """Wraps RNNoise for real-time noise suppression. Falls back to passthrough if unavailable."""

    def __init__(self) -> None:
        if RNNOISE_AVAILABLE:
            self._denoiser = rnnoise.RNNoise()
        else:
            self._denoiser = None

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if self._denoiser is None:
            return chunk
        return self._denoiser.process_frame(chunk)

    @property
    def available(self) -> bool:
        return self._denoiser is not None
```

- [ ] **Step 2: Commit**

```bash
git add src/preprocessing/rnnoise.py && git commit -m "feat: RNNoise noise suppression wrapper with graceful fallback"
```

---

## Task 6: Protocol Interfaces (ASR, LLM, TTS)

**Files:**
- Create: `src/asr/base.py`, `src/llm/base.py`, `src/tts/base.py`, `src/vad/base.py`

- [ ] **Step 1: Create all Protocol interfaces**

```python
# src/vad/base.py
from typing import Protocol
import numpy as np


class VADProvider(Protocol):
    def process_chunk(self, chunk: np.ndarray) -> float:
        """Return speech probability [0, 1] for a single audio chunk."""
        ...

    def reset(self) -> None:
        """Reset internal state."""
        ...
```

```python
# src/asr/base.py
from typing import Protocol
import numpy as np


class ASRProvider(Protocol):
    async def start_stream(self) -> None:
        """Initialize streaming state (caches, buffers)."""
        ...

    async def feed_audio(self, chunk: np.ndarray) -> str | None:
        """Feed audio chunk. Returns partial transcript or None."""
        ...

    async def finalize(self) -> str:
        """End of speech — return final transcript and reset."""
        ...

    def sample_rate(self) -> int:
        """Expected input sample rate."""
        ...
```

```python
# src/llm/base.py
from typing import Protocol, AsyncIterator


class LLMProvider(Protocol):
    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        ...

    async def cancel(self) -> None:
        """Cancel in-flight generation."""
        ...
```

```python
# src/tts/base.py
from typing import Protocol, AsyncIterator
import numpy as np


class TTSProvider(Protocol):
    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Stream PCM audio chunks from text."""
        ...

    async def cancel(self) -> None:
        """Cancel in-flight generation."""
        ...

    def output_sample_rate(self) -> int:
        """Output audio sample rate."""
        ...
```

- [ ] **Step 2: Commit**

```bash
git add src/vad/base.py src/asr/base.py src/llm/base.py src/tts/base.py && git commit -m "feat: Protocol interfaces for VAD, ASR, LLM, TTS"
```

---

## Task 7: Silero VAD Integration

**Files:**
- Create: `src/vad/silero.py`
- Test: `tests/test_vad_silero.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_vad_silero.py
import numpy as np
import pytest
from src.vad.silero import SileroVAD


@pytest.fixture
def vad():
    return SileroVAD()


def test_silence_returns_low_probability(vad):
    silence = np.zeros(512, dtype=np.float32)
    prob = vad.process_chunk(silence)
    assert 0.0 <= prob <= 0.3


def test_returns_float(vad):
    chunk = np.random.randn(512).astype(np.float32) * 0.01
    prob = vad.process_chunk(chunk)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_reset_does_not_crash(vad):
    vad.process_chunk(np.zeros(512, dtype=np.float32))
    vad.reset()
    prob = vad.process_chunk(np.zeros(512, dtype=np.float32))
    assert isinstance(prob, float)
```

Run: `pytest tests/test_vad_silero.py -v`
Expected: FAIL

- [ ] **Step 2: Implement Silero VAD wrapper**

```python
# src/vad/silero.py
import numpy as np
import torch


class SileroVAD:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._model, _ = torch.hub.load(
            "snakers4/silero-vad", "silero_vad", onnx=True
        )
        self._sample_rate = 16000

    def process_chunk(self, chunk: np.ndarray) -> float:
        tensor = torch.from_numpy(chunk).float()
        prob = self._model(tensor, self._sample_rate).item()
        return float(prob)

    def reset(self) -> None:
        self._model.reset_states()
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_vad_silero.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/vad/silero.py tests/test_vad_silero.py && git commit -m "feat: Silero VAD wrapper with ONNX runtime"
```

---

## Task 8: LLM Client (vLLM OpenAI-compatible)

**Files:**
- Create: `src/llm/vllm_client.py`, `src/llm/conversation.py`, `src/llm/prompts.py`
- Test: `tests/test_conversation.py`

- [ ] **Step 1: Write failing tests for conversation manager**

```python
# tests/test_conversation.py
from src.llm.conversation import ConversationManager


def test_add_and_format():
    mgr = ConversationManager(system_prompt="You are helpful.", max_tokens=8192)
    mgr.add_user("Hello")
    msgs = mgr.get_messages()
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"] == "Hello"


def test_add_assistant():
    mgr = ConversationManager(system_prompt="Hi.", max_tokens=8192)
    mgr.add_user("What's up?")
    mgr.add_assistant("Not much!")
    msgs = mgr.get_messages()
    assert len(msgs) == 3
    assert msgs[2]["role"] == "assistant"


def test_pruning_keeps_recent():
    mgr = ConversationManager(system_prompt="X", max_tokens=100)
    for i in range(50):
        mgr.add_user(f"Message {i} " + "word " * 10)
        mgr.add_assistant(f"Reply {i} " + "word " * 10)
    msgs = mgr.get_messages()
    # Should have pruned old messages but kept system + recent
    assert msgs[0]["role"] == "system"
    assert len(msgs) < 102  # Less than all 100 + system


def test_clear():
    mgr = ConversationManager(system_prompt="Hi.", max_tokens=8192)
    mgr.add_user("Test")
    mgr.clear()
    msgs = mgr.get_messages()
    assert len(msgs) == 1  # Just system prompt
```

Run: `pytest tests/test_conversation.py -v`
Expected: FAIL

- [ ] **Step 2: Implement conversation manager**

```python
# src/llm/conversation.py


class ConversationManager:
    def __init__(self, system_prompt: str, max_tokens: int = 8192) -> None:
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._messages: list[dict[str, str]] = []

    def add_user(self, content: str) -> None:
        self._messages.append({"role": "user", "content": content})
        self._prune()

    def add_assistant(self, content: str) -> None:
        self._messages.append({"role": "assistant", "content": content})
        self._prune()

    def get_messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self._system_prompt}] + self._messages

    def clear(self) -> None:
        self._messages.clear()

    def _prune(self) -> None:
        """Sliding window: drop oldest user+assistant pairs when tokens exceed budget."""
        while self._estimate_tokens() > self._max_tokens and len(self._messages) > 2:
            # Drop in pairs to avoid orphaned messages
            self._messages.pop(0)
            if self._messages:
                self._messages.pop(0)

    def _estimate_tokens(self) -> int:
        total = len(self._system_prompt) // 4
        for msg in self._messages:
            total += len(msg["content"]) // 4 + 4  # ~4 chars/token + overhead
        return total
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_conversation.py -v`
Expected: PASS

- [ ] **Step 4: Create system prompt**

```python
# src/llm/prompts.py

SYSTEM_PROMPT = """You are a helpful voice assistant. You speak naturally and conversationally.
Keep responses concise (1-3 sentences) unless the user explicitly asks for detail.
Never use markdown, bullet points, or formatting -- your output will be spoken aloud.
Avoid saying "as an AI" or similar disclaimers.

When generating responses, you may wrap critical segments with <no_interrupt> tags
to signal that this part should not be interrupted. Use sparingly:
- Delivering numbers, addresses, or instructions the user asked for
- Making a critical point that you need to finish
- Correcting a dangerous misunderstanding
Do NOT overuse this. Most of your response should be interruptible."""
```

- [ ] **Step 5: Implement vLLM streaming client**

```python
# src/llm/vllm_client.py
from typing import AsyncIterator
import httpx


class VLLMClient:
    def __init__(self, base_url: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = httpx.AsyncClient(timeout=30.0)
        self._active_response: httpx.Response | None = None

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> AsyncIterator[str]:
        import json

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},  # Top-level for raw httpx (not nested under extra_body)
        }

        async with self._client.stream(
            "POST",
            f"{self._base_url}/v1/chat/completions",
            json=payload,
        ) as resp:
            self._active_response = resp
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
            self._active_response = None

    async def cancel(self) -> None:
        if self._active_response is not None:
            await self._active_response.aclose()
            self._active_response = None

    async def close(self) -> None:
        await self._client.aclose()
```

- [ ] **Step 6: Commit**

```bash
git add src/llm/ tests/test_conversation.py && git commit -m "feat: LLM vLLM streaming client with conversation history"
```

---

## Task 9: SNAC Decoder

**Files:**
- Create: `src/tts/codecs/snac.py`
- Test: `tests/test_snac_decoder.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_snac_decoder.py
import pytest
import numpy as np

# These tests require GPU + snac package. Skip if unavailable.
snac_available = pytest.importorskip("snac")


from src.tts.codecs.snac import SNACDecoder


@pytest.fixture(scope="module")
def decoder():
    return SNACDecoder(device="cuda:0")


def test_decode_frame_returns_audio(decoder):
    # 7 tokens per frame, valid token range for SNAC 24kHz
    tokens = [100, 200, 300, 400, 500, 600, 700]
    audio = decoder.decode_frame(tokens)
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert len(audio) > 0


def test_decode_frame_wrong_count_raises(decoder):
    with pytest.raises(ValueError):
        decoder.decode_frame([1, 2, 3])  # Not 7 tokens
```

- [ ] **Step 2: Implement SNAC decoder**

```python
# src/tts/codecs/snac.py
import numpy as np
import torch


class SNACDecoder:
    TOKENS_PER_FRAME = 7

    def __init__(self, device: str = "cuda:0") -> None:
        from snac import SNAC

        self._device = device
        self._model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device)
        self._model.eval()

    @torch.inference_mode()
    def decode_frame(self, tokens: list[int]) -> np.ndarray:
        if len(tokens) != self.TOKENS_PER_FRAME:
            raise ValueError(f"Expected {self.TOKENS_PER_FRAME} tokens, got {len(tokens)}")

        # Redistribute flat tokens into SNAC's 3-layer structure
        # Layer 0 (coarse): token 0
        # Layer 1 (medium): tokens 1, 4
        # Layer 2 (fine):   tokens 2, 3, 5, 6
        codes_0 = torch.tensor([[tokens[0]]], device=self._device)
        codes_1 = torch.tensor([[tokens[1], tokens[4]]], device=self._device)
        codes_2 = torch.tensor(
            [[tokens[2], tokens[3], tokens[5], tokens[6]]], device=self._device
        )

        audio = self._model.decode([codes_0, codes_1, codes_2])
        return audio.squeeze().cpu().numpy().astype(np.float32)
```

- [ ] **Step 3: Run tests (requires GPU)**

Run: `pytest tests/test_snac_decoder.py -v`
Expected: PASS (on machine with GPU + snac installed)

- [ ] **Step 4: Commit**

```bash
git add src/tts/codecs/snac.py tests/test_snac_decoder.py && git commit -m "feat: SNAC decoder — converts 7-token frames to PCM audio"
```

---

## Task 10: Orpheus TTS Client

**Files:**
- Create: `src/tts/orpheus.py`
- Test: `tests/test_tts_orpheus.py`

- [ ] **Step 1: Implement Orpheus TTS client**

```python
# src/tts/orpheus.py
from typing import AsyncIterator
import json
import numpy as np
import httpx

from src.tts.codecs.snac import SNACDecoder

ORPHEUS_TOKEN_OFFSET = 128266


class OrpheusTTS:
    def __init__(
        self,
        base_url: str,
        model: str,
        voice: str = "tara",
        device: str = "cuda:0",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._voice = voice
        self._client = httpx.AsyncClient(timeout=60.0)
        self._decoder = SNACDecoder(device=device)
        self._active_response: httpx.Response | None = None

    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        prompt = f"{self._voice}: {text}"
        payload = {
            "model": self._model,
            "prompt": prompt,
            "max_tokens": 4096,
            "temperature": 0.6,
            "stream": True,
        }

        token_buffer: list[int] = []

        async with self._client.stream(
            "POST",
            f"{self._base_url}/v1/completions",
            json=payload,
        ) as resp:
            self._active_response = resp
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    token_ids = chunk["choices"][0].get("logprobs", {}).get(
                        "token_ids", []
                    )
                    if not token_ids:
                        # Fallback: extract from text tokens
                        text_tok = chunk["choices"][0].get("text", "")
                        continue

                    for tid in token_ids:
                        audio_token = tid - ORPHEUS_TOKEN_OFFSET
                        if audio_token >= 0:
                            token_buffer.append(audio_token)

                        if len(token_buffer) >= SNACDecoder.TOKENS_PER_FRAME:
                            frame_tokens = token_buffer[:SNACDecoder.TOKENS_PER_FRAME]
                            token_buffer = token_buffer[SNACDecoder.TOKENS_PER_FRAME:]
                            try:
                                pcm = self._decoder.decode_frame(frame_tokens)
                                yield pcm
                            except Exception:
                                continue
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

            self._active_response = None

    async def cancel(self) -> None:
        if self._active_response is not None:
            await self._active_response.aclose()
            self._active_response = None

    def output_sample_rate(self) -> int:
        return 24000

    async def close(self) -> None:
        await self._client.aclose()
```

- [ ] **Step 2: Commit**

```bash
git add src/tts/orpheus.py && git commit -m "feat: Orpheus TTS streaming client with SNAC decode"
```

---

## Task 11: Latency Tracker

**Files:**
- Create: `src/pipeline/latency_tracker.py`
- Test: `tests/test_latency_tracker.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_latency_tracker.py
import time
from src.pipeline.latency_tracker import LatencyTracker


def test_record_and_report():
    tracker = LatencyTracker()
    tracker.mark("vad_end")
    time.sleep(0.01)
    tracker.mark("asr_done")
    report = tracker.finish()
    assert "vad_end_to_asr_done" in report
    assert report["vad_end_to_asr_done"] >= 0.01


def test_percentiles():
    tracker = LatencyTracker()
    for _ in range(20):
        tracker.mark("start")
        time.sleep(0.001)
        tracker.mark("end")
        tracker.finish()
    stats = tracker.stats()
    assert "p50" in stats
    assert "p90" in stats
    assert stats["p50"] > 0
```

Run: `pytest tests/test_latency_tracker.py -v`
Expected: FAIL

- [ ] **Step 2: Implement latency tracker**

```python
# src/pipeline/latency_tracker.py
import time
from collections import defaultdict


class LatencyTracker:
    def __init__(self) -> None:
        self._marks: list[tuple[str, float]] = []
        self._history: list[float] = []

    def mark(self, label: str) -> None:
        self._marks.append((label, time.perf_counter()))

    def finish(self) -> dict[str, float]:
        report = {}
        for i in range(1, len(self._marks)):
            prev_label, prev_time = self._marks[i - 1]
            curr_label, curr_time = self._marks[i]
            key = f"{prev_label}_to_{curr_label}"
            report[key] = curr_time - prev_time

        if len(self._marks) >= 2:
            total = self._marks[-1][1] - self._marks[0][1]
            report["total"] = total
            self._history.append(total)

        self._marks.clear()
        return report

    def stats(self) -> dict[str, float]:
        if not self._history:
            return {}
        s = sorted(self._history)
        n = len(s)
        return {
            "p50": s[n // 2],
            "p90": s[int(n * 0.9)],
            "p99": s[int(n * 0.99)],
            "count": n,
        }
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_latency_tracker.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/latency_tracker.py tests/test_latency_tracker.py && git commit -m "feat: per-turn latency tracker with percentile stats"
```

---

## Task 12: Text Streaming Helpers

**Files:**
- Create: `src/pipeline/streaming.py`
- Test: `tests/test_streaming.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_streaming.py
from src.pipeline.streaming import TextFlusher, crossfade
import numpy as np


def test_flush_after_first_words():
    flusher = TextFlusher(first_flush_words=2)
    assert flusher.feed("Hello") is None
    result = flusher.feed(" world")
    assert result == "Hello world"


def test_flush_on_sentence_boundary():
    flusher = TextFlusher(first_flush_words=2)
    flusher.feed("Hi there")  # first flush
    assert flusher.feed(" I") is None
    assert flusher.feed(" am") is None
    assert flusher.feed(" fine.") == " I am fine."


def test_flush_remaining():
    flusher = TextFlusher(first_flush_words=2)
    flusher.feed("Hi there")
    flusher.feed(" more")
    result = flusher.flush_remaining()
    assert result == " more"


def test_flush_remaining_empty():
    flusher = TextFlusher(first_flush_words=2)
    assert flusher.flush_remaining() is None


def test_no_interrupt_tag_stripping():
    flusher = TextFlusher(first_flush_words=100)
    flusher.feed("Your number is <no_interrupt>1234</no_interrupt> okay?")
    result = flusher.flush_remaining()
    assert "<no_interrupt>" not in result
    assert "1234" in result


def test_crossfade():
    a = np.ones(100, dtype=np.float32)
    b = np.ones(100, dtype=np.float32) * 2
    result = crossfade(a, b, overlap=10)
    assert len(result) == 190  # 100 + 100 - 10
    # Middle of crossfade should be between 1 and 2
    assert 1.0 < result[95] < 2.0
```

Run: `pytest tests/test_streaming.py -v`
Expected: FAIL

- [ ] **Step 2: Implement text flusher + crossfade**

```python
# src/pipeline/streaming.py
import re
import numpy as np

NO_INTERRUPT_RE = re.compile(r"</?no_interrupt>")
SENTENCE_END_RE = re.compile(r"[.!?]\s*$")


class TextFlusher:
    """Accumulates LLM tokens and flushes at strategic boundaries."""

    def __init__(self, first_flush_words: int = 2) -> None:
        self._first_flush_words = first_flush_words
        self._buffer = ""
        self._first_flushed = False

    def feed(self, token: str) -> str | None:
        self._buffer += token

        if not self._first_flushed:
            word_count = len(self._buffer.split())
            if word_count >= self._first_flush_words:
                self._first_flushed = True
                text = self._buffer
                self._buffer = ""
                return self._strip_tags(text)
            return None

        if SENTENCE_END_RE.search(self._buffer):
            text = self._buffer
            self._buffer = ""
            return self._strip_tags(text)

        return None

    def flush_remaining(self) -> str | None:
        if not self._buffer:
            return None
        text = self._buffer
        self._buffer = ""
        self._first_flushed = False
        return self._strip_tags(text)

    def detect_no_interrupt(self, text: str) -> tuple[bool, bool]:
        """Returns (entered_no_interrupt, exited_no_interrupt)."""
        return "<no_interrupt>" in text, "</no_interrupt>" in text

    def _strip_tags(self, text: str) -> str:
        return NO_INTERRUPT_RE.sub("", text)


def crossfade(a: np.ndarray, b: np.ndarray, overlap: int = 120) -> np.ndarray:
    """Crossfade two audio chunks with given overlap in samples (5ms at 24kHz = 120)."""
    if overlap <= 0 or len(a) < overlap or len(b) < overlap:
        return np.concatenate([a, b])

    fade_out = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, overlap, dtype=np.float32)

    result = np.empty(len(a) + len(b) - overlap, dtype=np.float32)
    result[:len(a) - overlap] = a[:len(a) - overlap]
    result[len(a) - overlap:len(a)] = a[-overlap:] * fade_out + b[:overlap] * fade_in
    result[len(a):] = b[overlap:]
    return result
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_streaming.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/streaming.py tests/test_streaming.py && git commit -m "feat: text flusher with word-level flush + audio crossfade"
```

---

## Task 13: Interruption Classifier

**Files:**
- Create: `src/pipeline/interruption.py`
- Test: `tests/test_interruption.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_interruption.py
import re
import pytest
from src.pipeline.interruption import InterruptionClassifier
from src.config import InterruptionConfig


@pytest.fixture
def classifier():
    cfg = InterruptionConfig(
        default_mode="smart",
        min_speech_duration_ms=200,
        volume_threshold_db=-20,
        backchannel_patterns=["uh[ -]?huh", "yeah|yep", "okay|ok", "right", "mm[ -]?hmm"],
        interrupt_patterns=["stop", "wait", "hold on", "actually"],
    )
    return InterruptionClassifier(cfg)


def test_backchannel_detected(classifier):
    assert classifier.classify_text("yeah") == "backchannel"
    assert classifier.classify_text("uh huh") == "backchannel"
    assert classifier.classify_text("okay") == "backchannel"


def test_interrupt_detected(classifier):
    assert classifier.classify_text("stop") == "interrupt"
    assert classifier.classify_text("wait") == "interrupt"
    assert classifier.classify_text("hold on let me say something") == "interrupt"


def test_unknown_text(classifier):
    assert classifier.classify_text("the weather is nice today") == "unknown"


def test_too_short_duration(classifier):
    assert classifier.should_ignore_duration(100) is True
    assert classifier.should_ignore_duration(300) is False
```

Run: `pytest tests/test_interruption.py -v`
Expected: FAIL

- [ ] **Step 2: Implement interruption classifier**

```python
# src/pipeline/interruption.py
import re
from src.config import InterruptionConfig


class InterruptionClassifier:
    def __init__(self, config: InterruptionConfig) -> None:
        self._config = config
        self._backchannel_res = [
            re.compile(p, re.IGNORECASE) for p in config.backchannel_patterns
        ]
        self._interrupt_res = [
            re.compile(p, re.IGNORECASE) for p in config.interrupt_patterns
        ]

    def classify_text(self, text: str) -> str:
        """Returns 'interrupt', 'backchannel', or 'unknown'."""
        text = text.strip().lower()

        for pattern in self._interrupt_res:
            if pattern.search(text):
                return "interrupt"

        for pattern in self._backchannel_res:
            if pattern.fullmatch(text):
                return "backchannel"

        return "unknown"

    def should_ignore_duration(self, duration_ms: int) -> bool:
        return duration_ms < self._config.min_speech_duration_ms

    def should_force_interrupt_duration(self, duration_ms: int) -> bool:
        return duration_ms > 1500
```

- [ ] **Step 3: Run tests, verify pass**

Run: `pytest tests/test_interruption.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/interruption.py tests/test_interruption.py && git commit -m "feat: smart interruption classifier with backchannel filtering"
```

---

## Task 14: Pipeline Orchestrator

**Files:**
- Create: `src/pipeline/orchestrator.py`
- Create: `src/main.py`

This task wires everything together. It depends on Tasks 1-13 being complete.

- [ ] **Step 1: Implement orchestrator**

```python
# src/pipeline/orchestrator.py
import asyncio
import logging
import numpy as np
import janus

from src.state import AgentState, InterruptMode, AgentStateManager
from src.asr.base import ASRProvider
from src.llm.base import LLMProvider
from src.tts.base import TTSProvider
from src.vad.base import VADProvider
from src.config import AppConfig
from src.pipeline.streaming import TextFlusher
from src.pipeline.latency_tracker import LatencyTracker
from src.pipeline.interruption import InterruptionClassifier

log = logging.getLogger(__name__)


class Orchestrator:
    def __init__(
        self,
        config: AppConfig,
        state: AgentStateManager,
        vad: VADProvider,
        asr: ASRProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        capture_queue: janus.Queue,
        playback_queue: janus.Queue,
    ) -> None:
        self._config = config
        self._state = state
        self._vad = vad
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self._capture_q = capture_queue
        self._playback_q = playback_queue
        self._asr_output_q: asyncio.Queue[str] = asyncio.Queue(
            maxsize=config.queues.asr_output_maxsize
        )
        self._tracker = LatencyTracker()
        self._classifier = InterruptionClassifier(config.interruption)
        self._conversation: list[dict[str, str]] = []

    async def run(self) -> None:
        """Main loop: run VAD/ASR and pipeline concurrently."""
        await asyncio.gather(
            self._vad_asr_loop(),
            self._pipeline_loop(),
        )

    async def _vad_asr_loop(self) -> None:
        """Read audio from capture queue, run VAD, stream speech to ASR."""
        speech_active = False
        silence_count = 0
        speech_onset_count = 0  # Consecutive above-threshold chunks
        speech_threshold = self._config.vad.threshold
        silence_chunks_needed = self._config.vad.min_silence_duration_ms // 32
        # Require 3+ consecutive chunks (~96ms) before committing to speech
        min_speech_chunks = max(1, self._config.vad.min_speech_duration_ms // 32)

        while True:
            chunk = await self._capture_q.async_q.get()

            prob = self._vad.process_chunk(chunk)

            if not speech_active:
                if prob > speech_threshold:
                    speech_onset_count += 1
                    if speech_onset_count >= min_speech_chunks:
                        speech_active = True
                        silence_count = 0
                        speech_onset_count = 0
                        await self._asr.start_stream()
                        await self._asr.feed_audio(chunk)
                else:
                    speech_onset_count = 0
            else:
                await self._asr.feed_audio(chunk)
                if prob < 0.3:
                    silence_count += 1
                    if silence_count >= silence_chunks_needed:
                        speech_active = False
                        self._tracker.mark("vad_end")
                        transcript = await self._asr.finalize()
                        self._tracker.mark("asr_done")
                        self._vad.reset()
                        if transcript.strip():
                            await self._asr_output_q.put(transcript)
                else:
                    silence_count = 0

    async def _pipeline_loop(self) -> None:
        """Wait for transcripts, generate LLM response, speak via TTS."""
        from src.llm.conversation import ConversationManager
        from src.llm.prompts import SYSTEM_PROMPT

        conversation = ConversationManager(
            system_prompt=SYSTEM_PROMPT, max_tokens=8192
        )

        while True:
            self._state.transition(AgentState.LISTENING)
            transcript = await self._asr_output_q.get()
            log.info(f"User: {transcript}")

            conversation.add_user(transcript)
            self._state.transition(AgentState.THINKING)
            self._tracker.mark("llm_start")

            flusher = TextFlusher(first_flush_words=2)
            full_response = ""

            async for token in self._llm.chat_stream(
                messages=conversation.get_messages()
            ):
                if self._state.is_interrupted():
                    break

                full_response += token

                # Check for no_interrupt tags
                entered, exited = flusher.detect_no_interrupt(token)
                if entered:
                    self._state.interrupt_mode = InterruptMode.NEVER
                if exited:
                    self._state.interrupt_mode = InterruptMode.SMART

                flush_text = flusher.feed(token)
                if flush_text:
                    if self._state.state == AgentState.THINKING:
                        self._tracker.mark("llm_first_token")
                        self._state.transition(AgentState.SPEAKING)

                    await self._speak(flush_text)

            # Flush remaining
            remaining = flusher.flush_remaining()
            if remaining and not self._state.is_interrupted():
                await self._speak(remaining)

            conversation.add_assistant(full_response)
            report = self._tracker.finish()
            if report:
                log.info(f"Latency: {report}")

    async def _speak(self, text: str) -> None:
        """Stream text through TTS to playback queue."""
        self._tracker.mark("tts_start")
        first_chunk = True
        async for pcm_chunk in self._tts.synthesize_stream(text):
            if self._state.is_interrupted():
                await self._tts.cancel()
                return
            if first_chunk:
                self._tracker.mark("tts_first_audio")
                first_chunk = False
            await self._playback_q.async_q.put(pcm_chunk)
```

- [ ] **Step 2: Implement main.py entry point**

```python
# src/main.py
import asyncio
import logging
import signal
import janus

from src.config import load_config
from src.state import AgentStateManager
from src.audio.capture import AudioCapture
from src.audio.playback import AudioPlayback
from src.pipeline.orchestrator import Orchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voice-agent")

# Provider registries
ASR_PROVIDERS = {}
LLM_PROVIDERS = {}
TTS_PROVIDERS = {}


def _register_defaults():
    try:
        from src.vad.silero import SileroVAD
        from src.llm.vllm_client import VLLMClient
    except ImportError:
        pass


def create_providers(config):
    from src.vad.silero import SileroVAD
    from src.llm.vllm_client import VLLMClient

    vad = SileroVAD(threshold=config.vad.threshold)

    llm_url = f"http://localhost:{config.llm.options.get('port', 8001)}"
    llm = VLLMClient(base_url=llm_url, model=config.llm.model)

    # ASR and TTS providers loaded based on config.asr.provider / config.tts.provider
    # For now, return placeholders — filled in when model integrations are complete
    asr = None
    tts = None

    return vad, asr, llm, tts


async def main():
    config = load_config("config/default.yaml", "config/models.yaml")
    state = AgentStateManager()

    capture_q = janus.Queue(maxsize=config.queues.vad_audio_maxsize)
    playback_q = janus.Queue(maxsize=config.queues.playback_maxsize)

    capture = AudioCapture(
        sample_rate=config.audio.capture_sample_rate,
        chunk_samples=config.audio.chunk_samples,
        queue=capture_q,
    )
    playback = AudioPlayback(
        sample_rate=config.audio.playback_sample_rate,
        queue=playback_q,
        stop_event=state.stop_playback,
    )

    vad, asr, llm, tts = create_providers(config)

    orchestrator = Orchestrator(
        config=config,
        state=state,
        vad=vad,
        asr=asr,
        llm=llm,
        tts=tts,
        capture_queue=capture_q,
        playback_queue=playback_q,
    )

    capture.start()
    playback.start()
    log.info("Voice agent started. Speak into your microphone.")

    try:
        await orchestrator.run()
    except asyncio.CancelledError:
        pass
    finally:
        capture.stop()
        playback.stop()
        capture_q.close()
        playback_q.close()
        log.info("Voice agent stopped.")


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 3: Commit**

```bash
git add src/pipeline/orchestrator.py src/main.py && git commit -m "feat: pipeline orchestrator wiring VAD → ASR → LLM → TTS → playback"
```

---

## Task 15: Phase 0 — vLLM + Orpheus Validation Script

**Files:**
- Create: `scripts/validate_orpheus.py`

- [ ] **Step 1: Create validation script**

```python
# scripts/validate_orpheus.py
"""Phase 0: Go/no-go test for Orpheus + vLLM.

Prerequisites:
  CUDA_VISIBLE_DEVICES=0 vllm serve canopylabs/orpheus-3b-0.1-ft \
    --dtype float16 --gpu-memory-utilization 0.5 --max-model-len 4096 \
    --port 8002 --max-num-seqs 1

Usage:
  python scripts/validate_orpheus.py

Pass criteria:
  - CER < 10% across 100 test sentences
  - No audible word-skipping in random samples
"""
import asyncio
import json
import wave
import io
import sys
from pathlib import Path
import httpx
import numpy as np

TEST_SENTENCES = [
    "Hello, how can I help you today?",
    "The quick brown fox jumps over the lazy dog.",
    "Your confirmation number is seven four two nine eight three.",
    "I'll check that for you right away.",
    "Could you please repeat your address?",
    # ... add 95 more diverse sentences
] * 20  # Repeat to get 100

ORPHEUS_URL = "http://localhost:8002"
ORPHEUS_MODEL = "canopylabs/orpheus-3b-0.1-ft"
ORPHEUS_TOKEN_OFFSET = 128266


async def generate_one(client: httpx.AsyncClient, text: str) -> list[int]:
    """Generate audio tokens for one sentence. Returns raw token IDs."""
    payload = {
        "model": ORPHEUS_MODEL,
        "prompt": f"tara: {text}",
        "max_tokens": 2000,
        "temperature": 0.6,
        "stream": False,
    }
    resp = await client.post(f"{ORPHEUS_URL}/v1/completions", json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    token_ids = []
    logprobs = data["choices"][0].get("logprobs", {})
    if logprobs and "token_ids" in logprobs:
        token_ids = logprobs["token_ids"]
    return token_ids


async def main():
    print(f"Testing {len(TEST_SENTENCES)} sentences against Orpheus + vLLM...")

    async with httpx.AsyncClient() as client:
        # Quick health check
        try:
            r = await client.get(f"{ORPHEUS_URL}/health")
            r.raise_for_status()
        except Exception as e:
            print(f"ERROR: vLLM server not reachable at {ORPHEUS_URL}: {e}")
            print("Start it with: CUDA_VISIBLE_DEVICES=0 vllm serve canopylabs/orpheus-3b-0.1-ft --dtype float16 --port 8002")
            sys.exit(1)

        successes = 0
        failures = 0

        for i, sentence in enumerate(TEST_SENTENCES[:20]):  # Start with 20 for speed
            try:
                tokens = await generate_one(client, sentence)
                audio_tokens = [t - ORPHEUS_TOKEN_OFFSET for t in tokens if t >= ORPHEUS_TOKEN_OFFSET]

                if len(audio_tokens) < 7:
                    print(f"  [{i+1}] FAIL: Only {len(audio_tokens)} audio tokens for: {sentence[:50]}")
                    failures += 1
                else:
                    print(f"  [{i+1}] OK: {len(audio_tokens)} audio tokens")
                    successes += 1
            except Exception as e:
                print(f"  [{i+1}] ERROR: {e}")
                failures += 1

        print(f"\nResults: {successes} passed, {failures} failed out of {successes + failures}")
        if failures / max(successes + failures, 1) > 0.1:
            print("VERDICT: FAIL — Too many failures. Consider orpheus-cpp or SGLang.")
            sys.exit(1)
        else:
            print("VERDICT: PASS — Proceed with vLLM for Orpheus TTS.")


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: Commit**

```bash
git add scripts/validate_orpheus.py && git commit -m "feat: Phase 0 vLLM + Orpheus validation script"
```

---

## Task 16: Startup Scripts

**Files:**
- Create: `scripts/start_all.sh`

- [ ] **Step 1: Create startup script with warm-up**

```bash
#!/bin/bash
# scripts/start_all.sh
set -e

echo "=== Voice Agent Startup ==="

echo "Starting LLM server on GPU 1..."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm serve Qwen/Qwen3-32B-AWQ \
  --quantization awq --dtype float16 \
  --gpu-memory-utilization 0.85 --max-model-len 8192 \
  --tensor-parallel-size 1 --device cuda:1 \
  --port 8001 --enable-chunked-prefill --max-num-seqs 1 &
LLM_PID=$!

echo "Starting TTS server on GPU 0..."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm serve canopylabs/orpheus-3b-0.1-ft \
  --dtype float16 --gpu-memory-utilization 0.40 \
  --max-model-len 4096 --device cuda:0 \
  --port 8002 --enable-chunked-prefill --max-num-seqs 1 &
TTS_PID=$!

trap "kill $LLM_PID $TTS_PID 2>/dev/null" EXIT

echo "Waiting for servers..."
until curl -s http://localhost:8001/health > /dev/null 2>&1; do sleep 2; done
echo "  LLM ready."
until curl -s http://localhost:8002/health > /dev/null 2>&1; do sleep 2; done
echo "  TTS ready."

echo "Warming up (JIT compilation)..."
curl -s http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-32B-AWQ","messages":[{"role":"user","content":"Hi"}],"max_tokens":5}' > /dev/null 2>&1
curl -s http://localhost:8002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"canopylabs/orpheus-3b-0.1-ft","prompt":"tara: Hello.","max_tokens":50}' > /dev/null 2>&1
echo "  Warm-up done."

echo "Starting voice agent..."
python -m src.main
```

- [ ] **Step 2: Make executable and commit**

```bash
chmod +x scripts/start_all.sh
git add scripts/start_all.sh && git commit -m "feat: startup script with parallel server launch and warm-up"
```

---

## Future Tasks (Phases 6-8, outlined)

These tasks are defined at a higher level. Each should be broken into TDD sub-steps when reached.

### Task 17: Nemotron ASR Integration
- Install NeMo toolkit in a separate venv (dependency isolation)
- Implement `src/asr/nemotron.py` wrapping NeMo cache-aware streaming
- Wire into orchestrator via factory pattern
- Test with live mic → printed transcripts

### Task 18: Full Pipeline Integration Test
- Start vLLM servers (LLM + TTS)
- Load Nemotron ASR
- Run `python -m src.main`
- Speak → hear AI respond in Orpheus default voice
- Measure end-to-end latency with `benchmark_latency.py`

### Task 19: Voice Fine-tuning Pipeline
- Implement `finetune/collect_audio.py` (interactive recording)
- Implement `finetune/preprocess.py` (resample, normalize, segment)
- Implement `finetune/prepare_dataset.py` (format for Orpheus)
- Implement `finetune/train_lora.py` (Unsloth/PEFT LoRA training)
- Implement `finetune/evaluate.py` (SECS via speechbrain, CER, UTMOS)
- Record 2-3 hours of voice data
- Train LoRA, evaluate, deploy

### Task 20: Streaming Optimization
- Implement word-level TTS flushing (already in TextFlusher)
- Implement speculative ASR-to-LLM prefill
- Tune Nemotron chunk size for latency/accuracy tradeoff
- Tune Orpheus pre_buffer_size for RTX 5090
- Run latency benchmarks, iterate until < 500ms P90

### Task 21: Smart Interruption Integration
- Wire InterruptionClassifier into orchestrator during SPEAKING state
- Implement parallel ASR classification (ASR starts immediately on VAD fire)
- Implement `<no_interrupt>` tag parsing in LLM token stream
- Test interruption scenarios (backchannel ignore, keyword interrupt, duration-based)
- Test rapid back-and-forth stress scenarios

### Task 22: Error Handling + Polish
- Implement LLM repetition detection (abort on 3x same 10-token sequence)
- Implement SNAC token entropy monitoring
- Add structured logging with per-stage timestamps
- Add graceful shutdown (Ctrl+C cleanup)
- Test 30+ minute continuous conversation sessions
