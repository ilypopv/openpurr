"""Abstract base class for LLM providers.

Defines the common interface that all openpurr providers must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator


class ProviderError(RuntimeError):
    """Base exception raised when an LLM provider request fails."""


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers.

    Subclasses must implement text generation via both non-streaming and
    streaming APIs while honoring the same parameter contract.
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = "5m",
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate a complete completion.

        Args:
            prompt: User prompt, typically a git diff.
            system_prompt: System prompt that controls output style.
            temperature: Sampling temperature. 0.0 is deterministic.
            keep_alive: Ollama VRAM keep-alive hint. Ignored by other
                providers. ``None`` lets the server decide.
            max_output_tokens: Optional cap on generated tokens. ``None``
                uses the provider default.

        Returns:
            Generated text stripped of any provider envelope.

        Raises:
            NotImplementedError: If the subclass does not implement the method.
        """
        raise NotImplementedError

    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = "5m",
        max_output_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """Generate a streaming completion.

        Args:
            prompt: User prompt, typically a git diff.
            system_prompt: System prompt that controls output style.
            temperature: Sampling temperature. 0.0 is deterministic.
            keep_alive: Ollama VRAM keep-alive hint. Ignored by other
                providers.
            max_output_tokens: Optional cap on generated tokens. ``None``
                uses the provider default.

        Yields:
            Successive text chunks as produced by the underlying model.

        Raises:
            NotImplementedError: If the subclass does not implement the method.
        """
        raise NotImplementedError
