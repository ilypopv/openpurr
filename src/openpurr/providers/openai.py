"""OpenAI-compatible LLM provider.

Covers OpenAI, Gemini (via OpenAI compat endpoint), OpenRouter, DeepSeek,
llama.cpp and MLX behind the OpenAI Python SDK.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import httpx

from openpurr.providers.base import BaseLLMProvider, ProviderError


class OpenAIError(ProviderError):
    """Raised when the OpenAI-compatible API returns an error."""


def _rejects_param(exc: Exception, param: str) -> bool:
    """Check whether the exception signals rejection of a request parameter.

    Args:
        exc: Exception raised by the OpenAI SDK.
        param: Parameter name to check (e.g. ``"temperature"``,
            ``"reasoning_effort"``, ``"max_completion_tokens"``).

    Returns:
        True if the error indicates ``param`` is unsupported or invalid for
        the target model/endpoint, False otherwise.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and (body.get("error") or {}).get("param") == param:
        return True
    text = str(exc).lower()
    return param.lower() in text and (
        "unsupported" in text
        or "not supported" in text
        or "unknown" in text
        or "unrecognized" in text
    )


def _rejects_temperature(exc: Exception) -> bool:
    """Check whether the exception signals a temperature rejection.

    Some reasoning-tier models (o1, o3, o4-mini and successors) reject any
    explicit ``temperature`` parameter instead of ignoring it.

    Args:
        exc: Exception raised by the OpenAI SDK.

    Returns:
        True if the error is about an unsupported ``temperature`` parameter,
        False otherwise.
    """
    return _rejects_param(exc, "temperature")


class OpenAICompatibleProvider(BaseLLMProvider):
    """LLM provider using the OpenAI Python SDK for any compatible endpoint.

    Supports OpenAI, Gemini, OpenRouter, DeepSeek, llama.cpp, MLX, and
    Ollama's ``/v1`` OpenAI-compatible endpoint.

    Attributes:
        model: Model identifier to request.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 300.0,
        proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize the provider.

        Args:
            api_key: API key for the remote service. ``"not-needed"`` is
                substituted for local servers that require no auth.
            model: Model identifier.
            base_url: Optional base URL override (e.g. provider-specific
                endpoint). When ``None``, the SDK default is used.
            reasoning_effort: Optional ``reasoning_effort`` level (e.g.
                ``"none"``, ``"low"``, ``"medium"``, ``"high"``).
            timeout: HTTP request timeout in seconds.
            proxy: Optional HTTP/HTTPS/SOCKS proxy URL.
            custom_headers: Optional extra HTTP headers.
        """
        self.model = model
        self._api_key = api_key
        self._base_url = base_url
        self._reasoning_effort = reasoning_effort
        self._timeout = timeout
        self._proxy = proxy
        self._custom_headers = dict(custom_headers) if custom_headers else {}

    def _client(self):
        """Create an OpenAI client for the configured endpoint.

        Returns:
            An ``openai.OpenAI`` client instance.

        Raises:
            OpenAIError: If the ``openai`` package is not installed.
        """
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise OpenAIError(
                "openai package is not installed. Run: uv add openai"
            ) from exc
        kwargs: dict[str, Any] = {
            "api_key": self._api_key or "not-needed",
            "base_url": self._base_url or None,
            "timeout": self._timeout,
        }
        if self._custom_headers:
            kwargs["default_headers"] = self._custom_headers
        if self._proxy:
            kwargs["http_client"] = httpx.Client(
                proxy=self._proxy, timeout=self._timeout
            )
        return OpenAI(**kwargs)

    def _messages(self, prompt: str, system_prompt: str) -> list[dict[str, str]]:
        """Build the chat message list for the API call.

        Args:
            prompt: User prompt (git diff).
            system_prompt: System prompt.

        Returns:
            List of ``{"role": ..., "content": ...}`` messages.
        """
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

    def _complete(
        self,
        client,
        messages: list[dict[str, str]],
        temperature: float,
        stream: bool,
        max_output_tokens: int | None = None,
    ):
        """Call the chat completions endpoint with parameter fallbacks.

        Retries without ``temperature`` or ``reasoning_effort`` if the model
        rejects them, and falls back from ``max_completion_tokens`` to
        ``max_tokens`` for older OpenAI-compatible servers.

        Args:
            client: OpenAI client instance.
            messages: Chat messages as produced by :meth:`_messages`.
            temperature: Sampling temperature.
            stream: Whether to request a streaming response.
            max_output_tokens: Optional cap on generated tokens.

        Returns:
            The SDK response object (or streaming iterable).
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        if max_output_tokens is not None and max_output_tokens > 0:
            kwargs["max_completion_tokens"] = max_output_tokens

        for _ in range(4):
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as exc:
                if "temperature" in kwargs and _rejects_param(exc, "temperature"):
                    kwargs.pop("temperature")
                    continue
                if "reasoning_effort" in kwargs and _rejects_param(
                    exc, "reasoning_effort"
                ):
                    kwargs.pop("reasoning_effort")
                    continue
                if "max_completion_tokens" in kwargs and _rejects_param(
                    exc, "max_completion_tokens"
                ):
                    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
                    continue
                raise
        return client.chat.completions.create(**kwargs)

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate a complete completion.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: Ignored for this provider; present for interface
                compatibility.
            max_output_tokens: Optional cap on generated tokens.

        Returns:
            Generated text, or empty string if the choice has no content.

        Raises:
            OpenAIError: If the API call fails.
        """
        try:
            response = self._complete(
                self._client(),
                self._messages(prompt, system_prompt),
                temperature,
                stream=False,
                max_output_tokens=max_output_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise OpenAIError(str(exc)) from exc

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """Generate a streaming completion.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: Ignored for this provider.
            max_output_tokens: Optional cap on generated tokens.

        Yields:
            Text deltas as they arrive from the model.

        Raises:
            OpenAIError: If the API call fails.
        """
        try:
            stream = self._complete(
                self._client(),
                self._messages(prompt, system_prompt),
                temperature,
                stream=True,
                max_output_tokens=max_output_tokens,
            )
            for chunk in stream:
                text = chunk.choices[0].delta.content
                if text:
                    yield text
        except Exception as exc:
            raise OpenAIError(str(exc)) from exc
