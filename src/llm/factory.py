"""LLM provider registry + factory.

Implementations register themselves at import time via `register_llm(name, cls)`.
`create_llm(config)` looks up the provider by `config.provider` and instantiates it
with the config's fields as kwargs.
"""

from __future__ import annotations

from collections.abc import Callable

from src.llm.base import LLMProvider

LLMFactory = Callable[..., LLMProvider]

_REGISTRY: dict[str, LLMFactory] = {}


def register_llm(name: str, factory: LLMFactory) -> None:
    """Register *factory* under *name*. Later registrations override earlier ones.

    Convention: implementation modules call this at import time.
    """
    _REGISTRY[name] = factory


def create_llm(config) -> LLMProvider:
    """Instantiate the LLM provider named by `config.provider`.

    Raises:
        KeyError: if no provider is registered under that name.
    """
    name = config.provider
    if name not in _REGISTRY:
        raise KeyError(
            f"No LLM provider registered for {name!r}. "
            f"Known providers: {sorted(_REGISTRY)}. "
            f"Ensure the implementation module has been imported to self-register."
        )
    factory = _REGISTRY[name]
    return factory(base_url=config.url, model=config.model)
