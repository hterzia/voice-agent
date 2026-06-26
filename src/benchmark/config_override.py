"""Dot-notation config override with type coercion and whitelist validation."""

from __future__ import annotations

from typing import Any

from src.config import AppConfig

TUNABLE_PARAMS = {
    "vad.threshold",
    "vad.min_speech_duration_ms",
    "vad.min_silence_duration_ms",
    "asr.max_tokens",
    "llm.temperature",
    "llm.max_tokens",
    "tts.temperature",
    "tts.max_tokens",
    "tts.repetition_penalty",
    "tts.top_p",
    "streaming.first_flush_words",
    "queues.vad_audio_maxsize",
    "queues.asr_output_maxsize",
    "queues.playback_maxsize",
}


def apply_overrides(config: AppConfig, overrides: dict[str, Any]) -> AppConfig:
    data = config.model_dump()
    for key, value in overrides.items():
        if key not in TUNABLE_PARAMS:
            raise ValueError(f"Parameter '{key}' is not tunable. Allowed: {sorted(TUNABLE_PARAMS)}")
        parts = key.split(".")
        if len(parts) != 2:
            raise ValueError(f"Invalid config path (expected section.field): {key}")
        section, field = parts
        if section not in data or not isinstance(data[section], dict):
            raise ValueError(f"Invalid config section: {section}")
        if field not in data[section]:
            raise ValueError(f"Invalid config field: {key}")
        existing = data[section][field]
        if existing is not None and not isinstance(value, type(existing)):
            try:
                value = type(existing)(value)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Cannot coerce '{value}' to {type(existing).__name__} for {key}: {e}"
                ) from e
        data[section][field] = value
    return AppConfig.model_validate(data)
