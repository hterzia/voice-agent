"""VAD provider registry + factory.

Implementations register themselves at import time via `register_vad(name, cls)`.
`create_vad(config)` looks up the provider by `config.provider` and instantiates it
with the config's fields as kwargs.
"""

from __future__ import annotations

from collections.abc import Callable

from src.vad.base import VADProvider

VADFactory = Callable[..., VADProvider]

_REGISTRY: dict[str, VADFactory] = {}


def register_vad(name: str, factory: VADFactory) -> None:
    """Register *factory* under *name*. Later registrations override earlier ones.

    Convention: implementation modules call this at import time.
    """
    _REGISTRY[name] = factory


def create_vad(config) -> VADProvider:
    """Instantiate the VAD provider named by `config.provider`.

    Raises:
        KeyError: if no provider is registered under that name.
    """
    name = config.provider
    if name not in _REGISTRY:
        raise KeyError(
            f"No VAD provider registered for {name!r}. "
            f"Known providers: {sorted(_REGISTRY)}. "
            f"Ensure the implementation module has been imported to self-register."
        )
    factory = _REGISTRY[name]
    return factory(threshold=config.threshold)
