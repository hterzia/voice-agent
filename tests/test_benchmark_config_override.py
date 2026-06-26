import pytest

from src.benchmark.config_override import apply_overrides
from src.config import load_settings


@pytest.fixture
def config():
    return load_settings()


def test_override_vad_threshold(config):
    updated = apply_overrides(config, {"vad.threshold": 0.3})
    assert updated.vad.threshold == 0.3
    assert config.vad.threshold == 0.65


def test_override_llm_temperature(config):
    updated = apply_overrides(config, {"llm.temperature": 0.9})
    assert updated.llm.temperature == 0.9


def test_override_streaming(config):
    updated = apply_overrides(config, {"streaming.first_flush_words": 1})
    assert updated.streaming.first_flush_words == 1


def test_type_coercion_string_to_int(config):
    updated = apply_overrides(config, {"vad.min_silence_duration_ms": "400"})
    assert updated.vad.min_silence_duration_ms == 400
    assert isinstance(updated.vad.min_silence_duration_ms, int)


def test_type_coercion_string_to_float(config):
    updated = apply_overrides(config, {"vad.threshold": "0.3"})
    assert updated.vad.threshold == 0.3
    assert isinstance(updated.vad.threshold, float)


def test_invalid_path_raises():
    config = load_settings()
    with pytest.raises(ValueError, match="not tunable"):
        apply_overrides(config, {"audio.capture_sample_rate": 44100})


def test_nonexistent_path_raises():
    config = load_settings()
    with pytest.raises(ValueError):
        apply_overrides(config, {"vad.nonexistent_field": 42})


def test_multiple_overrides(config):
    updated = apply_overrides(
        config,
        {
            "vad.threshold": 0.4,
            "vad.min_silence_duration_ms": 400,
            "streaming.first_flush_words": 1,
        },
    )
    assert updated.vad.threshold == 0.4
    assert updated.vad.min_silence_duration_ms == 400
    assert updated.streaming.first_flush_words == 1
