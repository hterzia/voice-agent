"""Application configuration — Pydantic Settings with YAML + env var support.

Priority chain (highest to lowest):
    1. Env vars with VA_ prefix (e.g., VA_VAD__THRESHOLD=0.65)
    2. YAML file values
    3. Field defaults

Loading:
    load_settings("config/settings.yaml")
    load_settings("config/settings.yaml", include_phone=True)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config sections
# ---------------------------------------------------------------------------


class AudioConfig(BaseModel):
    capture_sample_rate: int = 16000
    playback_sample_rate: int = 24000
    capture_channels: int = 1
    chunk_samples: int = 512


class VADConfig(BaseModel):
    provider: str = "silero"
    threshold: float = 0.5
    min_speech_duration_ms: int = 100
    min_silence_duration_ms: int = 640
    speech_pad_ms: int = 30


class InterruptionConfig(BaseModel):
    default_mode: str = "smart"
    min_speech_duration_ms: int = 200
    volume_threshold_db: int = -20
    backchannel_patterns: list[str] = Field(default_factory=list)
    interrupt_patterns: list[str] = Field(default_factory=list)
    use_llm_classification: bool = False


class QueueConfig(BaseModel):
    vad_audio_maxsize: int = 200
    asr_output_maxsize: int = 10
    playback_maxsize: int = 0


class StreamingConfig(BaseModel):
    first_flush_words: int = 8


class RagConfig(BaseModel):
    """Retrieval (RAG) config — nested under :class:`ToolsConfig` as ``tools.rag``.

    It nests here, not at the top level, because the tool factory only ever
    receives the ``tools`` sub-model (via ``build_registry``); a separate
    top-level ``rag:`` block would have no path to reach the
    ``lookup_fridge_guide`` tool. ``min_score`` and ``query_prefix`` are
    calibrated empirically (see ``python -m src.rag query``), not guessed.
    """

    corpus_path: str = "data/knowledge/refrigerator-troubleshooting.md"
    index_dir: str = "data/knowledge/index"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    device: str = "cpu"
    top_k: int = 4
    #: Minimum cosine score for a hit to count. Recalibrated for bge-base +
    #: contextualized chunks: mid-gap between the strongest off-corpus top-1
    #: (~0.531) and the lowest on-corpus top-1 (~0.626). See scripts/rag_eval.py.
    min_score: float = 0.57
    #: Prepended to queries only when non-empty. Calibrated to "" (off): the bge
    #: s2p instruction is net-neutral-to-harmful on this short-chunk corpus.
    query_prefix: str = ""


class ToolsConfig(BaseModel):
    """Tool-calling capability config.

    Opt-in: when ``enabled`` is False (the default) the LLM is left untouched and
    behavior is identical to before. When True, :func:`src.providers.create_providers`
    wraps the LLM with a tool-calling layer exposing the tools named in ``names``.
    Both products (Orb + phone) inherit it through that single seam.
    """

    enabled: bool = False
    names: list[str] = Field(default_factory=lambda: ["weather", "web_search"])
    max_tool_calls: int = 3
    request_timeout_s: float = 8.0
    max_search_results: int = 3
    #: Cap (never raise) the LLM temperature during the tool-augmented exchange.
    #: Structured TOOL_CALL output is far more reliable at low temperature.
    #: Set null to disable the cap.
    temperature_cap: float | None = 0.3
    #: Firecrawl key for web_search; falls back to ``FIRECRAWL_API_KEY`` env and
    #: the Firecrawl CLI credentials when blank. Leave blank to use those.
    firecrawl_api_key: str = ""
    #: Optional short phrase spoken once per tool turn to cover the second
    #: LLM round-trip (e.g. "Let me check the guide…"). Empty = filler off.
    tool_call_filler: str = ""
    #: Retrieval config for the knowledge-base tool (see :class:`RagConfig`).
    rag: RagConfig = Field(default_factory=RagConfig)


# ---------------------------------------------------------------------------
# Typed model configs — one per inference stage
# ---------------------------------------------------------------------------


class ASRConfig(BaseModel):
    provider: str = "qwen3"
    model: str = "Qwen/Qwen3-ASR-1.7B"
    device: str = "cuda:0"
    url: str = "http://localhost:8003"
    max_tokens: int = 512
    english_only: bool = True


class LLMConfig(BaseModel):
    provider: str = "vllm"
    model: str = "gemma-4-e4b"
    device: str = "cuda:1"
    url: str = "http://localhost:8012"
    temperature: float = 0.7
    max_tokens: int = 256


class TTSConfig(BaseModel):
    provider: str = "qwen3-tts"
    model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    device: str = "cuda:0"
    url: str = "http://localhost:8013"
    stock_url: str = "http://localhost:8014"
    voice: str = "hrag"
    language: str = "English"
    speed: float = 1.0
    temperature: float = 0.6
    max_tokens: int = 3800
    repetition_penalty: float = 1.1
    top_p: float = 0.9


class TwilioTransportConfig(BaseModel):
    """Twilio Media Streams transport configuration."""

    account_sid: str = ""
    auth_token: str = ""
    phone_number: str = ""
    public_url: str = ""
    tunnel_provider: str = "ngrok"  # "ngrok" | "cloudflare" | "none"
    tunnel_domain: str | None = None
    validate_signatures: bool = True
    max_concurrent_calls: int = 10


class PhoneConfig(BaseModel):
    vad_threshold: float = 0.50
    min_silence_duration_ms: int = 1200
    mute_capture_during_playback: bool = True
    # Comfort noise: a low-level continuous background sent between turns so the
    # phone line never drops to dead digital silence (which makes the call feel
    # like it toggles on/off). comfort_noise_level is the tuning knob (gaussian
    # std on the -1..1 signal before mulaw): higher = more audible hiss.
    comfort_noise: bool = True
    comfort_noise_level: float = 0.004
    max_call_duration_s: int = 900
    idle_timeout_s: int = 60
    loop_detection_window: int = 6
    llm_temperature: float = 0.2
    llm_max_tokens: int = 512
    recording_enabled: bool = True
    recording_dir: str = "recordings"
    #: Inbound persona selecting the system prompt: "default" (the general
    #: INBOUND_PROMPT) or "fridge_support" (the RAG troubleshooting agent).
    inbound_persona: str = "default"
    # Multi-transport settings
    max_concurrent_calls: int = 4
    default_outbound_transport: str = "twilio"
    twilio: TwilioTransportConfig | None = None


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------


class AppConfig(BaseSettings):
    """Root configuration. Env vars: VA_LLM__TEMPERATURE=0.5, VA_TTS__URL=http://..."""

    model_config = SettingsConfigDict(
        env_prefix="VA_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    interruption: InterruptionConfig = Field(default_factory=InterruptionConfig)
    queues: QueueConfig = Field(default_factory=QueueConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    phone: PhoneConfig | None = None


# TTS presets for --tts CLI flag
TTS_PRESETS: dict[str, dict[str, Any]] = {
    "kokoro": {"provider": "kokoro", "url": "http://localhost:8012", "voice": "af_heart"},
    "qwen3-tts": {"provider": "qwen3-tts", "url": "http://localhost:8013", "voice": "hrag"},
}

# Voices that require the LoRA server (tts.url). All others use tts.stock_url.
LORA_VOICES: set[str] = {"hrag"}

# Built-in English speakers on the stock CustomVoice model.
# Only aiden and ryan are English-native.  Chinese (serena, vivian,
# uncle_fu, dylan, eric), Japanese (ono_anna), and Korean (sohee)
# speakers hallucinate their native language on short/streaming chunks.
STOCK_VOICES: list[str] = ["aiden", "ryan"]


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------


def _safe_load_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        log.warning("Config file not found: %s", p)
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


def _env_overrides() -> dict:
    """Extract VA_* env vars into a nested dict matching config structure."""
    import os

    prefix = "VA_"
    delimiter = "__"
    result: dict = {}
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix) :].lower().split(delimiter)
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return result


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (override wins). Mutates+returns base.

    Used so nested overrides (a local overlay, ``VA_*`` env vars) replace only the
    leaf they target — ``VA_PHONE__TWILIO__AUTH_TOKEN`` must not wipe the rest of
    ``phone`` (which a shallow ``{**base, **override}`` would do).
    """
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def _build_from_yaml(yaml_data: dict) -> AppConfig:
    """Build AppConfig from YAML data with env vars taking priority."""
    known_keys = set(AppConfig.model_fields.keys())
    filtered = {k: v for k, v in yaml_data.items() if k in known_keys}
    return AppConfig.model_validate(_deep_merge(filtered, _env_overrides()))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_settings(
    settings_path: str = "config/settings.yaml",
    *,
    include_phone: bool = False,
    tts_preset: str | None = None,
) -> AppConfig:
    """Load from unified settings.yaml.

    Parameters
    ----------
    settings_path:
        Path to the YAML settings file.
    include_phone:
        Whether to load the phone section.
    tts_preset:
        Override TTS config with a preset ("kokoro", "qwen3-tts").
    """
    data = _safe_load_yaml(settings_path)

    # Optional gitignored overlay for machine-local values — live secrets (e.g.
    # Twilio creds) live here, deep-merged over the tracked settings so they never
    # enter git. Precedence: settings.yaml < settings.local.yaml < VA_* env vars.
    p = Path(settings_path)
    local = p.with_name(p.stem + ".local" + p.suffix)
    if local.exists():
        _deep_merge(data, _safe_load_yaml(local))

    if not include_phone:
        data.pop("phone", None)

    # Apply TTS preset override
    if tts_preset and tts_preset in TTS_PRESETS:
        tts_data = data.get("tts", {})
        tts_data.update(TTS_PRESETS[tts_preset])
        data["tts"] = tts_data

    return _build_from_yaml(data)
