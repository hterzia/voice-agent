"""TTS provider factory.

Single source of truth for creating TTS provider instances. Replaces the
duplicated if/elif chains in main.py and api.py.
"""

from __future__ import annotations

from src.tts.base import TTSProvider


def resolve_tts_url(voice: str, base_url: str, stock_url: str = "") -> str:
    """Pick the correct TTS server URL based on voice name.

    LoRA voices (e.g. "hrag") go to *base_url* (the LoRA-merged server).
    All other voices go to *stock_url* (the CustomVoice server).
    Falls back to *base_url* if *stock_url* is not configured.
    """
    from src.config import LORA_VOICES

    if not stock_url or voice in LORA_VOICES:
        return base_url
    return stock_url


def create_tts_provider(
    provider_type: str,
    base_url: str,
    *,
    voice: str = "",
    # Kokoro-specific
    speed: float = 1.0,
    # Qwen3-TTS-specific
    language: str = "English",
    stock_url: str = "",
) -> TTSProvider:
    """Create a TTS provider by type name.

    Parameters
    ----------
    provider_type:
        One of "kokoro" or "qwen3-tts".
    base_url:
        HTTP base URL of the TTS server (LoRA voice).
    voice:
        Voice preset name.
    stock_url:
        HTTP base URL of the stock CustomVoice TTS server.
        For qwen3-tts, voice name determines which URL is used.

    Returns
    -------
    TTSProvider
        A configured TTS provider instance.
    """
    if provider_type == "kokoro":
        from src.tts.kokoro import KokoroTTS

        return KokoroTTS(
            base_url=base_url,
            voice=voice or "af_heart",
            speed=speed,
        )
    else:
        # Default: Qwen3-TTS — route to LoRA or stock server based on voice
        from src.tts.qwen3_tts import Qwen3TTS

        effective_voice = voice or "Chelsie"
        url = resolve_tts_url(effective_voice, base_url, stock_url)
        return Qwen3TTS(
            base_url=url,
            voice=effective_voice,
            language=language,
        )
