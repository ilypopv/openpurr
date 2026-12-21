"""Anthropic Claude LLM provider."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import httpx

from openpurr.providers.base import BaseLLMProvider, ProviderError


class AnthropicError(ProviderError):
    """Raised when the Anthropic API returns an error."""


class AnthropicProvider(BaseLLMProvider):
    """LLM provider for Anthropic Claude models.

    Attributes:
        model: Model identifier (e.g. ``claude-sonnet-4-0``).
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 300.0,
        proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize the provider.

        Args:
            api_key: Anthropic API key.
            model: Model identifier to request.
            timeout: HTTP request timeout in seconds.
            proxy: Optional HTTP/HTTPS/SOCKS proxy URL.
            custom_headers: Optional extra HTTP headers.
        """
        self.model = model
        self._api_key = api_key
        self._timeout = timeout
        self._proxy = proxy
        self._custom_headers = dict(custom_headers) if custom_headers else {}

    def _client(self):
        """Create an Anthropic client.

        Returns:
            An ``anthropic.Anthropic`` client instance.

        Raises:
            AnthropicError: If the ``anthropic`` package is not installed.
        """
        try:
            import anthropic
        except ImportError as exc:
            raise AnthropicError(
                "anthropic package is not installed. Run: uv add anthropic"
            ) from exc
        kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": self._timeout,
        }
        if self._custom_headers:
            kwargs["default_headers"] = self._custom_headers
        if self._proxy:
            kwargs["http_client"] = httpx.Client(
                proxy=self._proxy, timeout=self._timeout
            )
        return anthropic.Anthropic(**kwargs)

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate a complete completion via Anthropic.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: Ignored for this provider; present for interface
                compatibility.
            max_output_tokens: Optional cap on generated tokens. Defaults to
                ``4096`` when ``None`` or non-positive.

        Returns:
            Concatenated text from the response content blocks.

        Raises:
            AnthropicError: If the API call fails.
        """
        max_tokens = (
            max_output_tokens
            if max_output_tokens is not None and max_output_tokens > 0
            else 4096
        )
        try:
            message = self._client().messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            return "".join(
                block.text for block in message.content if block.type == "text"
            )
        except Exception as exc:
            raise AnthropicError(str(exc)) from exc

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """Generate a streaming completion via Anthropic.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: Ignored for this provider.
            max_output_tokens: Optional cap on generated tokens. Defaults to
                ``4096`` when ``None`` or non-positive.

        Yields:
            Text chunks from the streaming response.

        Raises:
            AnthropicError: If the API call fails.
        """
        max_tokens = (
            max_output_tokens
            if max_output_tokens is not None and max_output_tokens > 0
            else 4096
        )
        try:
            with self._client().messages.stream(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            ) as stream:
                yield from stream.text_stream
        except Exception as exc:
            raise AnthropicError(str(exc)) from exc
