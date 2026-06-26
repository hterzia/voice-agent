"""ASR provider registry + factory.

Implementations register themselves at import time via `register_asr(name, cls)`.
`create_asr(config)` looks up the provider by `config.provider` and instantiates it
with the config's fields as kwargs.
"""

from __future__ import annotations

from collections.abc import Callable

from src.asr.base import ASRProvider

ASRFactory = Callable[..., ASRProvider]

_REGISTRY: dict[str, ASRFactory] = {}


def register_asr(name: str, factory: ASRFactory) -> None:
    """Register *factory* under *name*. Later registrations override earlier ones.

    Convention: implementation modules call this at import time.
    """
    _REGISTRY[name] = factory


def create_asr(config) -> ASRProvider:
    """Instantiate the ASR provider named by `config.provider`.

    Raises:
        KeyError: if no provider is registered under that name.
    """
    name = config.provider
    if name not in _REGISTRY:
        raise KeyError(
            f"No ASR provider registered for {name!r}. "
            f"Known providers: {sorted(_REGISTRY)}. "
            f"Ensure the implementation module has been imported to self-register."
        )
    factory = _REGISTRY[name]
    return factory(
        base_url=config.url,
        model=config.model,
        max_tokens=config.max_tokens,
    )
