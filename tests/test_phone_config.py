from src.config import load_settings


def test_load_config_with_phone():
    config = load_settings(include_phone=True)
    assert config.phone is not None
    assert config.phone.vad_threshold == 0.50
    assert config.phone.default_outbound_transport == "twilio"


def test_load_config_without_phone():
    config = load_settings()
    assert config.phone is None


def test_phone_config_defaults():
    config = load_settings(include_phone=True)
    assert config.phone.mute_capture_during_playback is True
    assert config.phone.recording_enabled is True
