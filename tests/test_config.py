from src.config import AppConfig, load_settings


def test_load_settings():
    cfg = load_settings()
    assert isinstance(cfg, AppConfig)
    assert cfg.audio.capture_sample_rate == 16000
    assert cfg.audio.chunk_samples == 512
    assert cfg.vad.threshold == 0.65
    assert cfg.interruption.default_mode == "smart"


def test_model_configs():
    cfg = load_settings()
    assert cfg.asr.provider == "qwen3"
    assert cfg.asr.url == "http://localhost:8003"
    assert cfg.llm.provider == "vllm"
    assert cfg.llm.url == "http://localhost:8012"
    assert cfg.llm.model == "gemma-4-e4b"
    assert cfg.tts.provider == "qwen3-tts"
    assert cfg.tts.url == "http://localhost:8013"


def test_interruption_patterns_loaded():
    cfg = load_settings()
    assert len(cfg.interruption.backchannel_patterns) > 0
    assert len(cfg.interruption.interrupt_patterns) > 0
    assert cfg.interruption.use_llm_classification is False


def test_queue_defaults():
    cfg = load_settings()
    assert cfg.queues.vad_audio_maxsize == 200
    assert cfg.queues.asr_output_maxsize == 10
    assert cfg.queues.playback_maxsize == 0  # unbounded — prevents deadlock


def test_streaming_config_loads():
    cfg = load_settings()
    assert cfg.streaming.first_flush_words == 8


def test_tts_preset():
    cfg = load_settings(tts_preset="kokoro")
    assert cfg.tts.provider == "kokoro"
    assert cfg.tts.url == "http://localhost:8012"
    assert cfg.tts.voice == "af_heart"


def test_phone_config():
    cfg = load_settings(include_phone=True)
    assert cfg.phone is not None
    assert cfg.phone.llm_temperature == 0.1


def test_typed_fields():
    cfg = load_settings()
    assert cfg.llm.temperature == 0.7
    assert cfg.llm.max_tokens == 256
    assert cfg.tts.voice == "hrag"  # deployed custom voice (served at LoRA scale 0.5)
    assert cfg.tts.repetition_penalty == 1.1
    assert cfg.asr.max_tokens == 512
    assert cfg.asr.english_only is True


def test_phone_config_has_transport_fields():
    from src.config import PhoneConfig

    pc = PhoneConfig()
    assert pc.max_concurrent_calls == 4
    assert pc.default_outbound_transport == "twilio"


def test_phone_config_twilio_section():
    from src.config import PhoneConfig, TwilioTransportConfig

    tc = TwilioTransportConfig(
        account_sid="ACtest",
        auth_token="token123",
        phone_number="+15551234567",
    )
    pc = PhoneConfig(twilio=tc)
    assert pc.twilio.account_sid == "ACtest"
    assert pc.twilio.phone_number == "+15551234567"


def test_phone_config_twilio_defaults():
    from src.config import TwilioTransportConfig

    tc = TwilioTransportConfig()
    assert tc.account_sid == ""
    assert tc.tunnel_provider == "ngrok"
    assert tc.validate_signatures is True
    assert tc.max_concurrent_calls == 10


def test_local_overlay_and_env_deep_merge(tmp_path, monkeypatch):
    """settings.local.yaml deep-merges over settings.yaml without clobbering
    siblings; VA_* env wins over both. Guards the secret-scrub mechanism."""
    base = tmp_path / "settings.yaml"
    base.write_text(
        "phone:\n"
        "  max_call_duration_s: 900\n"
        "  twilio:\n"
        '    account_sid: ""\n'
        '    auth_token: ""\n'
        '    phone_number: "+15550000000"\n',
        encoding="utf-8",
    )
    # Overlay sets only the two secrets — must NOT wipe phone_number / duration.
    (tmp_path / "settings.local.yaml").write_text(
        'phone:\n  twilio:\n    account_sid: "ACreal"\n    auth_token: "tok_from_overlay"\n',
        encoding="utf-8",
    )
    cfg = load_settings(str(base), include_phone=True)
    assert cfg.phone.twilio.account_sid == "ACreal"
    assert cfg.phone.twilio.auth_token == "tok_from_overlay"
    assert cfg.phone.twilio.phone_number == "+15550000000"  # sibling preserved
    assert cfg.phone.max_call_duration_s == 900  # sibling preserved

    # env override beats the overlay and still doesn't clobber siblings.
    monkeypatch.setenv("VA_PHONE__TWILIO__AUTH_TOKEN", "tok_from_env")
    cfg2 = load_settings(str(base), include_phone=True)
    assert cfg2.phone.twilio.auth_token == "tok_from_env"
    assert cfg2.phone.twilio.account_sid == "ACreal"  # overlay value still intact
