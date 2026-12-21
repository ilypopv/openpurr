"""Live model discovery per provider.

No model names are hardcoded here — every provider exposes some form of a
models-list endpoint, and we query it directly so the tool never goes stale
when a provider ships a new model. Every branch swallows its own errors and
returns an empty list on failure; callers fall back to letting the user type
a model name manually.
"""

from __future__ import annotations

import httpx

from openpurr.config import PROVIDER_BASE_URLS, resolve_base_url

# Substrings that mark an OpenAI model id as non-chat (embeddings, audio,
# image, moderation, legacy completion families) — a heuristic filter, not a
# pinned model list.
_NON_CHAT_DENYLIST = (
    "embedding",
    "whisper",
    "tts",
    "dall-e",
    "moderation",
    "davinci",
    "babbage",
    "audio",
    "transcribe",
    "image",
)


def _list_ollama(
    host: str | None,
    proxy: str | None = None,
    custom_headers: dict[str, str] | None = None,
) -> list[str]:
    """List models available on an Ollama server.

    Args:
        host: Base URL of the Ollama server. Defaults to
            ``http://localhost:11434`` when ``None``.
        proxy: Optional proxy URL for the HTTP request.
        custom_headers: Optional extra HTTP headers.

    Returns:
        List of model names. Empty list on any error or if the server is
        unreachable.
    """
    base = host or "http://localhost:11434"
    url = f"{base.rstrip('/')}/api/tags"
    req_kwargs: dict = {"timeout": 5.0}
    if custom_headers:
        req_kwargs["headers"] = custom_headers
    try:
        if proxy:
            with httpx.Client(proxy=proxy, timeout=5.0) as client:
                r = client.get(url, **req_kwargs)
        else:
            r = httpx.get(url, **req_kwargs)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:  # noqa: BLE001 - never block callers on a flaky provider
        return []


def _list_openai_compatible(
    provider: str,
    api_key: str,
    host: str | None,
    proxy: str | None = None,
    custom_headers: dict[str, str] | None = None,
) -> list[str]:
    """List models for an OpenAI-compatible provider.

    Args:
        provider: Provider key (``"openai"``, ``"gemini"``, ``"deepseek"``,
            ``"llamacpp"``, ``"mlx"``).
        api_key: API key for the provider. ``"not-needed"`` is substituted
            when empty.
        host: Optional base URL override.
        proxy: Optional proxy URL for the HTTP request.
        custom_headers: Optional extra HTTP headers.

    Returns:
        List of model identifiers sorted by creation time descending, filtered
        for chat models when the provider is ``openai`` or ``gemini``. Empty
        list on any error.
    """
    try:
        from openai import OpenAI

        base_url = resolve_base_url(provider, host)
        kwargs: dict = {
            "api_key": api_key or "not-needed",
            "base_url": base_url,
        }
        if custom_headers:
            kwargs["default_headers"] = custom_headers
        if proxy:
            kwargs["http_client"] = httpx.Client(proxy=proxy, timeout=10.0)
        client = OpenAI(**kwargs)
        models = list(client.models.list())
    except Exception:  # noqa: BLE001 - never block callers on a flaky provider
        return []

    models.sort(key=lambda m: getattr(m, "created", 0) or 0, reverse=True)
    names = [m.id for m in models]
    if provider in ("openai", "gemini"):
        names = [
            n for n in names if not any(bad in n.lower() for bad in _NON_CHAT_DENYLIST)
        ]
    return names


def _list_anthropic(
    api_key: str,
    proxy: str | None = None,
    custom_headers: dict[str, str] | None = None,
) -> list[str]:
    """List models available via the Anthropic API.

    Args:
        api_key: Anthropic API key.
        proxy: Optional proxy URL for the HTTP request.
        custom_headers: Optional extra HTTP headers.

    Returns:
        List of model identifiers sorted by creation time descending. Empty
        list on any error.
    """
    try:
        import anthropic

        kwargs: dict = {"api_key": api_key}
        if custom_headers:
            kwargs["default_headers"] = custom_headers
        if proxy:
            kwargs["http_client"] = httpx.Client(proxy=proxy, timeout=10.0)
        client = anthropic.Anthropic(**kwargs)
        models = list(client.models.list())
    except Exception:  # noqa: BLE001 - never block callers on a flaky provider
        return []

    models.sort(key=lambda m: getattr(m, "created_at", None) or "", reverse=True)
    return [m.id for m in models]


def _list_openrouter(
    proxy: str | None = None,
    custom_headers: dict[str, str] | None = None,
) -> list[str]:
    """List models available via the OpenRouter API.

    Args:
        proxy: Optional proxy URL for the HTTP request.
        custom_headers: Optional extra HTTP headers.

    Returns:
        List of model identifiers sorted by creation time descending. Empty
        list on any error.
    """
    url = f"{PROVIDER_BASE_URLS['openrouter']}/models"
    req_kwargs: dict = {"timeout": 5.0}
    if custom_headers:
        req_kwargs["headers"] = custom_headers
    try:
        if proxy:
            with httpx.Client(proxy=proxy, timeout=5.0) as client:
                r = client.get(url, **req_kwargs)
        else:
            r = httpx.get(url, **req_kwargs)
        r.raise_for_status()
        entries = r.json().get("data", [])
    except Exception:  # noqa: BLE001 - never block callers on a flaky provider
        return []

    entries.sort(key=lambda m: m.get("created", 0) or 0, reverse=True)
    return [m["id"] for m in entries if "id" in m]


def list_models(
    provider: str,
    api_key: str = "",
    host: str | None = None,
    proxy: str | None = None,
    custom_headers: dict[str, str] | None = None,
) -> list[str]:
    """Fetch the live list of model names for a provider.

    This function never raises; all provider errors are swallowed and result
    in an empty list.

    Args:
        provider: Provider key (``"ollama"``, ``"anthropic"``,
            ``"openrouter"``, ``"openai"``, ``"gemini"``, ``"deepseek"``,
            ``"llamacpp"``, ``"mlx"``).
        api_key: API key for authenticated providers. Ignored for local
            providers.
        host: Optional base URL / host override.
        proxy: Optional proxy URL for HTTP requests.
        custom_headers: Optional extra HTTP headers.

    Returns:
        List of model names/identifiers. Empty list if the provider is
        unknown or the request fails.
    """
    if provider == "ollama":
        return _list_ollama(host, proxy=proxy, custom_headers=custom_headers)
    if provider == "anthropic":
        return _list_anthropic(api_key, proxy=proxy, custom_headers=custom_headers)
    if provider == "openrouter":
        return _list_openrouter(proxy=proxy, custom_headers=custom_headers)
    if provider in ("openai", "gemini", "deepseek", "llamacpp", "mlx"):
        return _list_openai_compatible(
            provider, api_key, host, proxy=proxy, custom_headers=custom_headers
        )
    return []
