"""Twilio configuration loader. Env vars override YAML values."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class TwilioConfig:
    account_sid: str
    auth_token: str
    phone_number: str  # Twilio number (the "robot caller")
    target_phone: str  # Phone under test (the AI phone)
    webhook_port: int = 8765
    tunnel_domain: str | None = None

    def validate(self) -> None:
        if not self.account_sid or not self.account_sid.startswith("AC"):
            raise ValueError("Invalid TWILIO_ACCOUNT_SID")
        if not self.auth_token or len(self.auth_token) < 20:
            raise ValueError("Invalid TWILIO_AUTH_TOKEN")
        if not self.phone_number.startswith("+"):
            raise ValueError("Twilio phone_number must be E.164 format (+1...)")
        if not self.target_phone.startswith("+"):
            raise ValueError("target_phone must be E.164 format (+1...)")


def load_twilio_config(
    yaml_path: str = "config/twilio.yaml",
) -> TwilioConfig:
    """Load Twilio config from YAML, with env var overrides."""
    data: dict = {}

    path = Path(yaml_path)
    if path.exists():
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
            data = raw.get("twilio", raw)

    # Env vars override YAML
    config = TwilioConfig(
        account_sid=os.environ.get("TWILIO_ACCOUNT_SID", data.get("account_sid", "")),
        auth_token=os.environ.get("TWILIO_AUTH_TOKEN", data.get("auth_token", "")),
        phone_number=os.environ.get("TWILIO_PHONE_NUMBER", data.get("phone_number", "")),
        target_phone=data.get("target_phone", ""),
        webhook_port=int(data.get("webhook_port", 8765)),
        tunnel_domain=data.get("tunnel_domain"),
    )
    return config
