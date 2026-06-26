"""Tests for src.benchmark.twilio_config — YAML loading, env overrides, validation."""

import pytest
import yaml

from src.benchmark.twilio_config import TwilioConfig, load_twilio_config

# ---------------------------------------------------------------------------
# load_twilio_config
# ---------------------------------------------------------------------------


def test_load_from_yaml(tmp_path):
    """YAML file is read and all fields populate the config."""
    cfg_yaml = {
        "twilio": {
            "account_sid": "AC" + "a" * 30,
            "auth_token": "t" * 32,
            "phone_number": "+15551234567",
            "target_phone": "+15559876543",
            "webhook_port": 9999,
            "tunnel_domain": "my-tunnel.example.com",
        }
    }
    yaml_file = tmp_path / "twilio.yaml"
    yaml_file.write_text(yaml.dump(cfg_yaml))

    cfg = load_twilio_config(str(yaml_file))

    assert cfg.account_sid == cfg_yaml["twilio"]["account_sid"]
    assert cfg.auth_token == cfg_yaml["twilio"]["auth_token"]
    assert cfg.phone_number == "+15551234567"
    assert cfg.target_phone == "+15559876543"
    assert cfg.webhook_port == 9999
    assert cfg.tunnel_domain == "my-tunnel.example.com"


def test_env_var_override(tmp_path, monkeypatch):
    """Environment variables take priority over YAML values."""
    cfg_yaml = {
        "twilio": {
            "account_sid": "ACyaml_sid_placeholder_pad_30",
            "auth_token": "yaml_token_placeholder_pad__32",
            "phone_number": "+10000000000",
            "target_phone": "+19999999999",
        }
    }
    yaml_file = tmp_path / "twilio.yaml"
    yaml_file.write_text(yaml.dump(cfg_yaml))

    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACenv_override_sid_placeholder__")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "env_override_token_padded______")
    monkeypatch.setenv("TWILIO_PHONE_NUMBER", "+12222222222")

    cfg = load_twilio_config(str(yaml_file))

    assert cfg.account_sid == "ACenv_override_sid_placeholder__"
    assert cfg.auth_token == "env_override_token_padded______"
    assert cfg.phone_number == "+12222222222"
    # target_phone has no env var mapping, so it stays from YAML
    assert cfg.target_phone == "+19999999999"


def test_load_missing_yaml(tmp_path, monkeypatch):
    """When YAML doesn't exist, env vars are the only source."""
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACenv_only_sid_padded_to_32ch")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "env_only_token_padded_to32char")
    monkeypatch.setenv("TWILIO_PHONE_NUMBER", "+13333333333")

    cfg = load_twilio_config(str(tmp_path / "does_not_exist.yaml"))

    assert cfg.account_sid == "ACenv_only_sid_padded_to_32ch"
    assert cfg.auth_token == "env_only_token_padded_to32char"
    assert cfg.phone_number == "+13333333333"
    # Fields without env mapping get empty defaults
    assert cfg.target_phone == ""
    assert cfg.webhook_port == 8765
    assert cfg.tunnel_domain is None


# ---------------------------------------------------------------------------
# TwilioConfig.validate
# ---------------------------------------------------------------------------


def _good_config(**overrides) -> TwilioConfig:
    defaults = dict(
        account_sid="AC" + "x" * 30,
        auth_token="a" * 32,
        phone_number="+15551234567",
        target_phone="+15559876543",
    )
    defaults.update(overrides)
    return TwilioConfig(**defaults)


def test_validate_good_config():
    """A fully valid config passes without error."""
    _good_config().validate()  # should not raise


def test_validate_bad_account_sid():
    """account_sid must start with 'AC'."""
    with pytest.raises(ValueError, match="TWILIO_ACCOUNT_SID"):
        _good_config(account_sid="XX" + "x" * 30).validate()


def test_validate_bad_account_sid_empty():
    """Empty account_sid must also fail."""
    with pytest.raises(ValueError, match="TWILIO_ACCOUNT_SID"):
        _good_config(account_sid="").validate()


def test_validate_bad_auth_token():
    """auth_token shorter than 20 chars raises."""
    with pytest.raises(ValueError, match="TWILIO_AUTH_TOKEN"):
        _good_config(auth_token="short").validate()


def test_validate_bad_auth_token_empty():
    """Empty auth_token must fail."""
    with pytest.raises(ValueError, match="TWILIO_AUTH_TOKEN"):
        _good_config(auth_token="").validate()


def test_validate_bad_phone_format():
    """phone_number without '+' prefix raises."""
    with pytest.raises(ValueError, match="phone_number"):
        _good_config(phone_number="15551234567").validate()


def test_validate_bad_target_format():
    """target_phone without '+' prefix raises."""
    with pytest.raises(ValueError, match="target_phone"):
        _good_config(target_phone="15559876543").validate()
