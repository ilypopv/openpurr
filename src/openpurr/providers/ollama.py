"""Ollama LLM provider.

Implements :class:`openpurr.providers.base.BaseLLMProvider` for a local
Ollama server via its ``/api/generate`` HTTP endpoint.
"""

from __future__ import annotations

import json
from collections.abc import Generator

import httpx

from openpurr.providers.base import BaseLLMProvider, ProviderError


class OllamaError(ProviderError):
    """Raised when the Ollama API returns an error or is unreachable."""


class OllamaProvider(BaseLLMProvider):
    """LLM provider backed by a local Ollama server.

    Attributes:
        host: Base URL of the Ollama server, without trailing slash.
        model: Model name as known to Ollama (e.g. ``gemma3:27b``).
        timeout: HTTP timeout in seconds for generate calls.
        think: Native Ollama ``think`` parameter (``bool``, effort string, or
            ``None`` to omit).
        proxy: Optional proxy URL for HTTP requests.
        custom_headers: Optional extra HTTP headers sent with requests.
    """

    def __init__(
        self,
        host: str,
        model: str,
        timeout: float = 300.0,
        think: bool | str | None = False,
        proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize the provider.

        Args:
            host: Base URL of the Ollama server.
            model: Model name to query.
            timeout: HTTP timeout in seconds.
            think: Ollama ``think`` value (``False``, ``True``, ``"low"``,
                ``"medium"``, ``"high"``, or ``None`` to omit the field).
            proxy: Optional HTTP/HTTPS/SOCKS proxy URL.
            custom_headers: Optional extra HTTP headers.
        """
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.think = think
        self.proxy = proxy
        self.custom_headers = dict(custom_headers) if custom_headers else {}

    def _payload(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float,
        keep_alive: str | None,
        stream: bool,
        max_output_tokens: int | None = None,
    ) -> dict:
        """Build the JSON payload for ``/api/generate``.

        Args:
            prompt: User prompt (git diff).
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: Ollama ``keep_alive`` hint.
            stream: Whether to request streaming.
            max_output_tokens: Optional cap on generated tokens
                (mapped to ``options.num_predict``).

        Returns:
            Dictionary suitable for json-encoding as the POST body.
        """
        options: dict[str, float | int] = {"temperature": temperature}
        if max_output_tokens is not None and max_output_tokens > 0:
            options["num_predict"] = max_output_tokens
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": stream,
            "keep_alive": keep_alive,
            "options": options,
        }
        if self.think is not None:
            payload["think"] = self.think
        return payload

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = "5m",
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate a complete completion via Ollama.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: VRAM keep-alive duration (e.g. ``"5m"``, ``"0s"``).
            max_output_tokens: Optional cap on generated tokens.

        Returns:
            Generated text; empty string if the response has no ``response`` key.

        Raises:
            OllamaError: If the server is unreachable or returns an HTTP error.
        """
        payload = self._payload(
            prompt,
            system_prompt,
            temperature,
            keep_alive,
            stream=False,
            max_output_tokens=max_output_tokens,
        )
        url = f"{self.host}/api/generate"
        req_kwargs: dict = {"json": payload, "timeout": self.timeout}
        if self.custom_headers:
            req_kwargs["headers"] = self.custom_headers
        try:
            if self.proxy:
                with httpx.Client(proxy=self.proxy, timeout=self.timeout) as client:
                    response = client.post(url, **req_kwargs)
            else:
                response = httpx.post(url, **req_kwargs)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Unable to connect to Ollama at {self.host}. Ensure the server is running."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(f"Ollama API error: {exc}") from exc
        return response.json().get("response", "")

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        keep_alive: str | None = "5m",
        max_output_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """Generate a streaming completion via Ollama.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            temperature: Sampling temperature.
            keep_alive: VRAM keep-alive duration.
            max_output_tokens: Optional cap on generated tokens.

        Yields:
            Text chunks as they arrive from the streaming endpoint.

        Raises:
            OllamaError: If the server is unreachable or returns an HTTP error.
        """
        payload = self._payload(
            prompt,
            system_prompt,
            temperature,
            keep_alive,
            stream=True,
            max_output_tokens=max_output_tokens,
        )
        url = f"{self.host}/api/generate"
        req_kwargs: dict = {"json": payload, "timeout": self.timeout}
        if self.custom_headers:
            req_kwargs["headers"] = self.custom_headers
        try:
            if self.proxy:
                with (
                    httpx.Client(proxy=self.proxy, timeout=self.timeout) as client,
                    client.stream("POST", url, **req_kwargs) as response,
                ):
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        text = chunk.get("response", "")
                        if text:
                            yield text
                        if chunk.get("done"):
                            break
            else:
                with httpx.stream("POST", url, **req_kwargs) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        text = chunk.get("response", "")
                        if text:
                            yield text
                        if chunk.get("done"):
                            break
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Unable to connect to Ollama at {self.host}. Ensure the server is running."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(f"Ollama API error: {exc}") from exc
