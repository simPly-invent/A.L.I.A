"""Agent loop configuration."""

from .contract_model import LLMProtocol, SandboxProtocol
from .tools.limits import (
    CHAT_MAX_INPUT_TOKENS,
    CHAT_MAX_ITERATIONS,
    CHAT_MAX_OUTPUT_TOKENS,
    CHAT_MAX_WALL_TIME_SECONDS,
)
from .tools.prompts import SYSTEM_PROMPT


class AgentLoopConf:
    """AgentLoop settings; the default limits are the chat ones."""

    def __init__(
            self,
            llm: LLMProtocol | None = None,
            sandbox: SandboxProtocol | None = None,
            system_prompt: str = SYSTEM_PROMPT,
            max_iterations: int | None = CHAT_MAX_ITERATIONS,
            max_input_tokens: int | None = CHAT_MAX_INPUT_TOKENS,
            max_output_tokens: int | None = CHAT_MAX_OUTPUT_TOKENS,
            max_wall_time_seconds: float | None = CHAT_MAX_WALL_TIME_SECONDS,
            api_url: str | None = None,
            api_url_override: str | None = None,
    ):
        from llm import default_model, make_llm
        from src.sandbox import Sandbox

        self.llm: LLMProtocol = (llm if llm is not None
                                 else make_llm(default_model()))
        self.model_name: str = self.llm.model
        self.api_url: str = api_url or self.llm.api_url
        self.api_url_override: str | None = api_url_override
        self.sandbox: SandboxProtocol = (sandbox if sandbox is not None
                                         else Sandbox())
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_wall_time_seconds = max_wall_time_seconds
