from pydantic import BaseModel


class LLMResult(BaseModel):
    """Result of a single LLM completion call."""

    text: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0  # input tokens served from the provider's cache
    latency_ms: float
    model_name: str = ""
    api_url: str = ""
    # x-ratelimit-* headers: {"tokens-minute": (remaining, reset seconds)}
    rate_limits: dict[str, tuple[int, float | None]] = {}
