"""LLM layer: providers, registry and API key rotation."""

from .provider import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    LLMProvider,
    OpenAICompatibleProvider,
)
from .registry import (
    PROVIDERS,
    ProviderSpec,
    default_model,
    has_api_key,
    make_llm,
    spec_for_model,
)
from .rotator import TokenRotator
from .speed import SpeedTracker
from .usage import UsageTracker

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "PROVIDERS",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "ProviderSpec",
    "SpeedTracker",
    "TokenRotator",
    "UsageTracker",
    "default_model",
    "has_api_key",
    "make_llm",
    "spec_for_model",
]
