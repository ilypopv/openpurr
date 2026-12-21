"""Configuration loader and writer for openpurr (~/.openpurr).

Storage format is flat ``OPO_KEY=value`` lines (no sections, no quoting) —
dotenv-style rather than TOML. Everything after a
line containing only ``---`` is a free-text area for custom system prompt
overrides (see :data:`PROMPT_HEADERS`), kept out of the ``OPO_KEY=value``
parsing entirely so prompt text can contain ``=``, brackets, anything.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

CONFIG_PATH = Path.home() / ".openpurr"
LOCAL_CONFIG_NAME = ".openpurr"

OLLAMA_THINK_LEVELS = frozenset({"low", "medium", "high"})
REASONING_EFFORT_LEVELS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh"}
)

DEFAULT_CONFIG: dict[str, str] = {
    "OPO_PROVIDER": "ollama",
    "OPO_MODEL": "",
    "OPO_API_KEY": "",
    "OPO_HOST": "http://localhost:11434",
    "OPO_TEMPERATURE": "0.0",
    "OPO_KEEP_ALIVE": "5m",
    "OPO_OLLAMA_THINK": "false",
    "OPO_REASONING_EFFORT": "",
    "OPO_TOKENS_MAX_INPUT": "0",
    "OPO_TOKENS_MAX_OUTPUT": "0",
    "OPO_TIMEOUT": "300",
    "OPO_PROXY": "",
    "OPO_API_CUSTOM_HEADERS": "",
    "OPO_BASE": "main",
    "OPO_LANGUAGE": "en",
    "OPO_TITLE_TEMPLATE": "$title",
    "OPO_PR_TEMPLATE": "auto",
}

# Short CLI keys → OPO_* env keys
SHORT_KEY_MAP: dict[str, str] = {
    "provider": "OPO_PROVIDER",
    "model": "OPO_MODEL",
    "api_key": "OPO_API_KEY",
    "host": "OPO_HOST",
    "temperature": "OPO_TEMPERATURE",
    "keep_alive": "OPO_KEEP_ALIVE",
    "ollama_think": "OPO_OLLAMA_THINK",
    "reasoning_effort": "OPO_REASONING_EFFORT",
    "tokens_max_input": "OPO_TOKENS_MAX_INPUT",
    "tokens_max_output": "OPO_TOKENS_MAX_OUTPUT",
    "timeout": "OPO_TIMEOUT",
    "proxy": "OPO_PROXY",
    "api_custom_headers": "OPO_API_CUSTOM_HEADERS",
    "base": "OPO_BASE",
    "language": "OPO_LANGUAGE",
    "title_template": "OPO_TITLE_TEMPLATE",
    "pr_template": "OPO_PR_TEMPLATE",
}

CONFIG_DESCRIPTIONS: dict[str, str] = {
    "provider": "LLM provider — ollama | openai | anthropic | gemini | openrouter | deepseek | llamacpp | mlx",
    "model": "Model name (fetched live per-provider via `opo models`)",
    "api_key": "API key for cloud providers (not required for ollama / llamacpp / mlx)",
    "host": "Base URL — Ollama default is http://localhost:11434; custom endpoint for other providers",
    "temperature": "Sampling temperature: 0.0 = deterministic",
    "keep_alive": "Ollama VRAM keep-alive duration — 0s = unload immediately, 5m = keep 5 min",
    "ollama_think": "Ollama native /api/generate thinking mode — false | true | low | medium | high | auto (empty = omit)",
    "reasoning_effort": "OpenAI-compatible reasoning_effort (incl. Ollama /v1) — empty (omit) | none | minimal | low | medium | high | xhigh",
    "tokens_max_input": "Approximate max input tokens for diff (0 = unlimited)",
    "tokens_max_output": "Max output tokens for completions (0 = provider default)",
    "timeout": "HTTP request timeout in seconds (> 0, default 300)",
    "proxy": "Optional HTTP/HTTPS/SOCKS proxy URL for LLM API requests",
    "api_custom_headers": "Optional JSON object of extra HTTP headers for LLM API requests",
    "base": "Default base branch to diff against (main, master, …)",
    "language": "Output language for generated PR text (ISO 639-1 code, e.g. en, ru, es, fr, de, ja, zh)",
    "title_template": "PR title template — $title is replaced by the generated title (e.g. '[PROJ-1] $title')",
    "pr_template": "Repo PR template for the description — auto (detect pull_request_template.md) | off | path to a template file",
}

# ISO 639-1 code → English name, used to phrase the language instruction in the
# default system prompts. Not exhaustive — unknown codes pass through as-is,
# so any code the LLM understands works even if it isn't listed here.
LANGUAGES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "uk": "Ukrainian",
    "pl": "Polish",
    "nl": "Dutch",
    "tr": "Turkish",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ar": "Arabic",
    "hi": "Hindi",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "cs": "Czech",
    "sv": "Swedish",
}


def language_name(code: str) -> str:
    """Return a human-readable language name for a prompt instruction.

    Unknown codes are returned unchanged so any code the LLM understands
    works even if not listed in :data:`LANGUAGES`.

    Args:
        code: ISO 639-1 code, case-insensitive, possibly with whitespace.

    Returns:
        English language name if known, otherwise the original code as-is.
    """
    return LANGUAGES.get(code.strip().lower(), code)


PROMPT_DELIMITER = "---"

# Free-text section headers (case-insensitive) → the Config property key they fill.
PROMPT_HEADERS: dict[str, str] = {
    "INIT PROMPT:": "init",
    "REVIEW PROMPT:": "review",
}

PROVIDER_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "llamacpp": "http://localhost:8080/v1",
    "mlx": "http://localhost:8080/v1",
}


def resolve_base_url(provider: str, host: str | None) -> str | None:
    """Resolve the effective base URL for a provider.

    An explicit non-default ``host`` wins over provider defaults. The default
    ``OPO_HOST`` (``http://localhost:11434``) does not count as custom and
    falls back to the provider's own default.

    Args:
        provider: Provider key (e.g. ``"gemini"``, ``"openai"``).
        host: Configured host value, or ``None`` if unset.

    Returns:
        Effective base URL string, or ``None`` if no override applies
        (used for providers that rely on SDK defaults like OpenAI).
    """
    if host and host != DEFAULT_CONFIG["OPO_HOST"]:
        return host
    return PROVIDER_BASE_URLS.get(provider)


def parse_ollama_think(raw: str) -> bool | str | None:
    """Parse ``OPO_OLLAMA_THINK`` into a value for Ollama's ``think`` field.

    Args:
        raw: Raw configuration string.

    Returns:
        ``False`` or ``True`` for boolean toggles, ``"low"``/``"medium"``/
        ``"high"`` for effort-capable models, or ``None`` when empty/``auto``
        (meaning omit the ``think`` field and let Ollama use the model default).

    Raises:
        ValueError: If ``raw`` is not a recognized thinking mode.
    """
    value = raw.strip().lower()
    if value in ("", "auto"):
        return None
    if value in ("false", "0", "no", "off"):
        return False
    if value in ("true", "1", "yes", "on"):
        return True
    if value in OLLAMA_THINK_LEVELS:
        return value
    raise ValueError(
        f"Invalid OPO_OLLAMA_THINK value {raw!r}. "
        "Expected: false, true, low, medium, high, or auto (empty)."
    )


def parse_reasoning_effort(raw: str) -> str | None:
    """Parse ``OPO_REASONING_EFFORT`` for OpenAI-compatible endpoints.

    Args:
        raw: Raw configuration string.

    Returns:
        Normalized lowercase effort string (``none``, ``minimal``, ``low``,
        ``medium``, ``high``, ``xhigh``), or ``None`` if unset/empty.

    Raises:
        ValueError: If ``raw`` is not empty and not a supported effort level.
    """
    value = raw.strip().lower()
    if not value:
        return None
    if value in REASONING_EFFORT_LEVELS:
        return value
    raise ValueError(
        f"Invalid OPO_REASONING_EFFORT value {raw!r}. "
        f"Expected empty or one of: {', '.join(sorted(REASONING_EFFORT_LEVELS))}."
    )


def parse_custom_headers(raw: str) -> dict[str, str]:
    """Parse ``OPO_API_CUSTOM_HEADERS`` from a JSON object string.

    Args:
        raw: Raw configuration string; empty string yields an empty dict.

    Returns:
        Dictionary mapping header names to string values.

    Raises:
        ValueError: If ``raw`` is not valid JSON or does not decode to a
            JSON object.
    """
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid OPO_API_CUSTOM_HEADERS JSON: {exc.msg}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError(  # noqa: TRY004
            "OPO_API_CUSTOM_HEADERS must be a JSON object."
        )
    return {str(k): str(v) for k, v in parsed.items()}


def validate_config_value(env_key: str, value: str) -> None:
    """Validate a single configuration value before persisting it.

    Args:
        env_key: Qualified ``OPO_*`` configuration key.
        value: Raw string value to validate.

    Raises:
        ValueError: If ``value`` is invalid for ``env_key``.
    """
    if env_key == "OPO_OLLAMA_THINK":
        parse_ollama_think(value)
    elif env_key == "OPO_REASONING_EFFORT":
        parse_reasoning_effort(value)
    elif env_key == "OPO_API_CUSTOM_HEADERS":
        parse_custom_headers(value)
    elif env_key == "OPO_TEMPERATURE":
        try:
            float(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid OPO_TEMPERATURE value {value!r}: expected a number."
            ) from exc
    elif env_key == "OPO_TIMEOUT":
        try:
            parsed = float(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid OPO_TIMEOUT value {value!r}: expected a positive number."
            ) from exc
        if parsed <= 0:
            raise ValueError(
                f"Invalid OPO_TIMEOUT value {value!r}: must be greater than 0."
            )
    elif env_key in ("OPO_TOKENS_MAX_INPUT", "OPO_TOKENS_MAX_OUTPUT"):
        try:
            parsed_int = int(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {env_key} value {value!r}: expected a non-negative integer."
            ) from exc
        if parsed_int < 0:
            raise ValueError(
                f"Invalid {env_key} value {value!r}: must be >= 0."
            )


def _target_local_config_path() -> Path:
    """Return the path where a repository-local ``.openpurr`` file lives.

    Uses the git repository root when inside a git repo, otherwise falls
    back to the current working directory.

    Returns:
        Absolute :class:`pathlib.Path` to ``.openpurr`` in the repo or cwd.
    """
    from openpurr.utils import git

    try:
        root = Path(git.get_repo_root())
    except git.GitError:
        root = Path.cwd()
    return root / LOCAL_CONFIG_NAME


def _find_local_config_path() -> Path | None:
    """Locate an existing repository-local ``.openpurr`` file if distinct from global.

    Returns:
        Path to the local ``.openpurr`` file if it exists and is not the same
        file as :data:`CONFIG_PATH`, otherwise ``None``.
    """
    candidate = _target_local_config_path()
    if not candidate.is_file():
        return None
    try:
        if candidate.resolve() == CONFIG_PATH.resolve():
            return None
    except OSError:
        return None
    return candidate


def _load_file_config(path: Path) -> dict[str, str]:
    """Load only the flat key-value pairs from a single config file.

    Args:
        path: Path to the config file.

    Returns:
        Parsed ``OPO_*`` key-value dict, or empty dict if file is absent.
    """
    if not path.exists():
        return {}
    flat_text, _ = _split_config_text(path.read_text())
    return _parse_env(flat_text)


def _load_file_prompts(path: Path) -> dict[str, str]:
    """Load only the custom prompt overrides from a single config file.

    Args:
        path: Path to the config file.

    Returns:
        Mapping with optional ``"init"`` and ``"review"`` keys, or empty dict
        if the file is absent or has no prompt section.
    """
    if not path.exists():
        return {}
    _, prompt_text = _split_config_text(path.read_text())
    return _parse_prompts(prompt_text)


def is_first_run() -> bool:
    """Check whether openpurr has been configured before.

    Returns ``False`` if the global config exists, a local repository
    ``.openpurr`` exists, or ``OPO_MODEL`` is supplied via environment
    variables (supporting headless CI/CD runs).

    Returns:
        True if no configuration source is present, False otherwise.
    """
    if CONFIG_PATH.exists():
        return False
    if _find_local_config_path() is not None:
        return False
    return not bool(os.environ.get("OPO_MODEL", "").strip())


def _parse_env(text: str) -> dict[str, str]:
    """Parse flat ``KEY=value`` lines.

    Blank lines, comments (``#``), and lines without ``=`` are ignored.
    An inline comment (whitespace followed by ``#``) is cut from the value,
    like dotenv does; a ``#`` glued to the value stays.
    Whitespace around keys and values is stripped. No quoting or escaping
    is performed.

    Args:
        text: Raw config file content (flat part only).

    Returns:
        Dictionary of parsed key-value pairs.
    """
    data: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = re.split(r"\s#", value, maxsplit=1)[0]
        data[key.strip()] = value.strip()
    return data


def _render_env(data: dict[str, str]) -> str:
    """Render a config dictionary to flat ``KEY=value`` text.

    Args:
        data: Mapping of ``OPO_*`` keys to values.

    Returns:
        Newline-terminated string with one ``KEY=value`` per line.
    """
    return "\n".join(f"{key}={value}" for key, value in data.items()) + "\n"


def _split_config_text(text: str) -> tuple[str, str]:
    """Split raw file text at the ``---`` delimiter.

    Args:
        text: Full content of the config file.

    Returns:
        Tuple ``(flat_part, prompt_part)``. If no delimiter is present,
        ``prompt_part`` is an empty string.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == PROMPT_DELIMITER:
            return "\n".join(lines[:i]), "\n".join(lines[i + 1 :])
    return "\n".join(lines), ""


def _parse_prompts(text: str) -> dict[str, str]:
    """Parse custom prompt overrides from the free-text section.

    Recognizes ``INIT PROMPT:`` and ``REVIEW PROMPT:`` headers
    case-insensitively via :data:`PROMPT_HEADERS`.

    Args:
        text: Prompt section text (content after ``---``).

    Returns:
        Mapping with optional keys ``"init"`` and ``"review"`` to their
        stripped prompt bodies.
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        key = PROMPT_HEADERS.get(line.strip().upper())
        if key is not None:
            current = key
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)
    return {key: "\n".join(lines).strip() for key, lines in sections.items()}


def _render_prompts(prompts: dict[str, str]) -> str:
    """Render prompt overrides to the delimited free-text format.

    Args:
        prompts: Mapping with optional ``"init"`` and ``"review"`` keys.

    Returns:
        String starting with ``---`` followed by present prompt sections.
    """
    headers = {v: k for k, v in PROMPT_HEADERS.items()}
    parts = [PROMPT_DELIMITER]
    for key in ("init", "review"):
        if prompts.get(key):
            parts.extend([headers[key], prompts[key], ""])
    return "\n".join(parts).rstrip() + "\n"


def write_config(data: dict[str, str], path: Path | None = None) -> None:
    """Write config data to disk, preserving existing prompt overrides.

    Reads current prompts from the target file and re-appends them after
    the flat ``KEY=value`` section.

    Args:
        data: Mapping of ``OPO_*`` keys to values to persist.
        path: Target file path. Defaults to :data:`CONFIG_PATH`.
    """
    target = path or CONFIG_PATH
    text = _render_env(data)
    prompts = _load_file_prompts(target)
    if prompts:
        text = text.rstrip("\n") + "\n\n" + _render_prompts(prompts)
    target.write_text(text)


def load_config(
    include_env: bool = True, include_local: bool = True
) -> dict[str, str]:
    """Load config with layered precedence.

    Precedence (lowest to highest): :data:`DEFAULT_CONFIG`, global
    ``~/.openpurr``, repository-local ``.openpurr``, and ``OPO_*`` process
    environment variables.

    Args:
        include_env: When True, overlay ``OPO_*`` keys from ``os.environ``.
        include_local: When True, overlay repository-local ``.openpurr``.

    Returns:
        Merged dictionary of ``OPO_*`` keys to string values.
    """
    merged = dict(DEFAULT_CONFIG)
    merged.update(_load_file_config(CONFIG_PATH))
    if include_local:
        local_path = _find_local_config_path()
        if local_path is not None:
            merged.update(_load_file_config(local_path))
    if include_env:
        for key in DEFAULT_CONFIG:
            if key in os.environ:
                merged[key] = os.environ[key]
    return merged


def load_config_sources() -> dict[str, str]:
    """Return the winning source layer for each configuration key.

    Returns:
        Mapping of ``OPO_*`` keys to one of ``"default"``, ``"global"``,
        ``"local"``, or ``"env"``.
    """
    sources = {key: "default" for key in DEFAULT_CONFIG}
    for key in _load_file_config(CONFIG_PATH):
        if key in sources:
            sources[key] = "global"
    local_path = _find_local_config_path()
    if local_path is not None:
        for key in _load_file_config(local_path):
            if key in sources:
                sources[key] = "local"
    for key in DEFAULT_CONFIG:
        if key in os.environ:
            sources[key] = "env"
    return sources


def load_prompts(include_local: bool = True) -> dict[str, str]:
    """Load custom system prompt overrides from disk.

    Local repository prompts override global prompts per section key.

    Args:
        include_local: When True, overlay prompts from a repository-local
            ``.openpurr`` file.

    Returns:
        Mapping with optional ``"init"`` and ``"review"`` keys. Empty dict
        if no config file exists or none has a delimited section.
    """
    prompts = _load_file_prompts(CONFIG_PATH)
    if include_local:
        local_path = _find_local_config_path()
        if local_path is not None:
            prompts.update(_load_file_prompts(local_path))
    return prompts


def _resolve_key(key: str) -> str:
    """Resolve a short CLI key to its ``OPO_*`` env form.

    Args:
        key: Short key (e.g. ``"model"``) or already-qualified ``"OPO_MODEL"``.

    Returns:
        Qualified ``OPO_*`` key. Unknown short keys are returned unchanged
        and will be rejected by the caller.
    """
    return SHORT_KEY_MAP.get(key, key)


def set_config_value(key: str, value: str, *, local: bool = False) -> Path:
    """Set a single config value and persist to disk.

    Reads only the target file (never environment variables or other layers)
    so transient overrides are never accidentally written to disk.

    Args:
        key: Short key (``"provider"``, ``"model"``, etc.) or ``"OPO_*"``.
        value: Value to store as a string.
        local: When True, write to repository-local ``.openpurr`` instead of
            global ``~/.openpurr``.

    Returns:
        Path to the config file that was updated.

    Raises:
        ValueError: If ``key`` is unknown or ``value`` fails validation.
    """
    env_key = _resolve_key(key)
    if env_key not in DEFAULT_CONFIG:
        raise ValueError(f"Unknown key {key!r}. Valid keys: {', '.join(SHORT_KEY_MAP)}")
    validate_config_value(env_key, value)
    target = _target_local_config_path() if local else CONFIG_PATH
    if local:
        data = _load_file_config(target)
    else:
        data = {**DEFAULT_CONFIG, **_load_file_config(target)}
    data[env_key] = value
    write_config(data, path=target)
    return target


def get_config_value(key: str) -> Any:
    """Get a single config value.

    Args:
        key: Short key (``"provider"``, ``"model"``, etc.) or ``"OPO_*"``.

    Returns:
        Stored value for the key, or the default if not set.

    Raises:
        ValueError: If ``key`` is not a known config key.
    """
    env_key = _resolve_key(key)
    if env_key not in DEFAULT_CONFIG:
        raise ValueError(f"Unknown key {key!r}. Valid keys: {', '.join(SHORT_KEY_MAP)}")
    return load_config()[env_key]


class Config:
    """Resolved openpurr configuration.

    Wraps the flat ``OPO_*`` dict and prompt overrides with typed accessors.
    When instantiated without arguments, loads from disk; when ``data`` is
    provided explicitly, it never touches the filesystem unless ``prompts``
    are also passed.

    Attributes:
        llm_provider: Provider key (``"ollama"``, ``"openai"``, etc.).
        llm_model: Model identifier.
        llm_api_key: API key for cloud providers.
        llm_host: Base URL / host string.
        llm_temperature: Sampling temperature as float.
        llm_keep_alive: Ollama VRAM keep-alive string.
        llm_ollama_think: Parsed Ollama ``think`` setting (bool, effort str, or None).
        llm_reasoning_effort: OpenAI-compatible ``reasoning_effort`` level or None.
        tokens_max_input: Approximate max input tokens (0 = unlimited).
        tokens_max_output: Max output tokens (0 = provider default).
        llm_timeout: HTTP request timeout in seconds.
        llm_proxy: Optional HTTP/HTTPS/SOCKS proxy URL or None.
        llm_custom_headers: Extra HTTP headers parsed from JSON.
        pr_default_base: Default base branch for PR diffs.
        llm_language: ISO 639-1 language code.
        pr_title_template: Template for the generated PR title.
        pr_template: PR description template source (``auto``/``off``/path).
        custom_init_prompt: Override for the init system prompt.
        custom_review_prompt: Override for the review system prompt.
    """

    def __init__(
        self,
        data: dict[str, str] | None = None,
        prompts: dict[str, str] | None = None,
    ) -> None:
        """Initialize configuration.

        Args:
            data: Optional flat config dict. If ``None``, loads from disk via
                :func:`load_config`.
            prompts: Optional prompt overrides. If ``None`` and ``data`` is
                ``None``, loads from disk via :func:`load_prompts`;
                otherwise defaults to empty dict to avoid filesystem access.
        """
        self._data = data if data is not None else load_config()
        if prompts is not None:
            self._prompts = prompts
        else:
            # Only auto-load from disk alongside auto-loaded data — an explicit
            # `data` dict (tests, one-off trial configs) must never touch the
            # filesystem unless prompts are explicitly passed too.
            self._prompts = load_prompts() if data is None else {}

    @property
    def llm_provider(self) -> str:
        """LLM provider key."""
        return self._data.get("OPO_PROVIDER", DEFAULT_CONFIG["OPO_PROVIDER"])

    @property
    def llm_model(self) -> str:
        """Model identifier."""
        return self._data.get("OPO_MODEL", DEFAULT_CONFIG["OPO_MODEL"])

    @property
    def llm_api_key(self) -> str:
        """API key for cloud providers."""
        return self._data.get("OPO_API_KEY", "")

    @property
    def llm_host(self) -> str:
        """Base URL / host for the provider."""
        return self._data.get("OPO_HOST", DEFAULT_CONFIG["OPO_HOST"])

    @property
    def llm_temperature(self) -> float:
        """Sampling temperature as float."""
        return float(
            self._data.get("OPO_TEMPERATURE", DEFAULT_CONFIG["OPO_TEMPERATURE"])
        )

    @property
    def llm_keep_alive(self) -> str:
        """Ollama VRAM keep-alive duration string."""
        return self._data.get("OPO_KEEP_ALIVE", DEFAULT_CONFIG["OPO_KEEP_ALIVE"])

    @property
    def llm_ollama_think(self) -> bool | str | None:
        """Parsed Ollama native ``think`` setting (bool, effort str, or None)."""
        return parse_ollama_think(
            self._data.get("OPO_OLLAMA_THINK", DEFAULT_CONFIG["OPO_OLLAMA_THINK"])
        )

    @property
    def llm_reasoning_effort(self) -> str | None:
        """OpenAI-compatible ``reasoning_effort`` value, or ``None`` if unset."""
        return parse_reasoning_effort(
            self._data.get(
                "OPO_REASONING_EFFORT", DEFAULT_CONFIG["OPO_REASONING_EFFORT"]
            )
        )

    @property
    def tokens_max_input(self) -> int:
        """Approximate max input tokens for diffs (0 = unlimited)."""
        return int(
            self._data.get(
                "OPO_TOKENS_MAX_INPUT", DEFAULT_CONFIG["OPO_TOKENS_MAX_INPUT"]
            )
        )

    @property
    def tokens_max_output(self) -> int:
        """Max output tokens for completions (0 = provider default)."""
        return int(
            self._data.get(
                "OPO_TOKENS_MAX_OUTPUT", DEFAULT_CONFIG["OPO_TOKENS_MAX_OUTPUT"]
            )
        )

    @property
    def llm_timeout(self) -> float:
        """HTTP request timeout in seconds."""
        return float(self._data.get("OPO_TIMEOUT", DEFAULT_CONFIG["OPO_TIMEOUT"]))

    @property
    def llm_proxy(self) -> str | None:
        """Optional proxy URL for LLM requests, or ``None`` if unset."""
        proxy = self._data.get("OPO_PROXY", DEFAULT_CONFIG["OPO_PROXY"]).strip()
        return proxy or None

    @property
    def llm_custom_headers(self) -> dict[str, str]:
        """Extra HTTP headers parsed from ``OPO_API_CUSTOM_HEADERS``."""
        return parse_custom_headers(
            self._data.get(
                "OPO_API_CUSTOM_HEADERS", DEFAULT_CONFIG["OPO_API_CUSTOM_HEADERS"]
            )
        )

    @property
    def pr_default_base(self) -> str:
        """Default base branch to diff against."""
        return self._data.get("OPO_BASE", DEFAULT_CONFIG["OPO_BASE"])

    @property
    def llm_language(self) -> str:
        """Output language code (ISO 639-1)."""
        return self._data.get("OPO_LANGUAGE", DEFAULT_CONFIG["OPO_LANGUAGE"])

    @property
    def pr_title_template(self) -> str:
        """PR title template; ``$title`` is replaced by the generated title."""
        return self._data.get(
            "OPO_TITLE_TEMPLATE", DEFAULT_CONFIG["OPO_TITLE_TEMPLATE"]
        )

    @property
    def pr_template(self) -> str:
        """PR description template source: ``auto``, ``off`` or a file path."""
        return self._data.get("OPO_PR_TEMPLATE", DEFAULT_CONFIG["OPO_PR_TEMPLATE"])

    @property
    def custom_init_prompt(self) -> str:
        """Custom system prompt for ``opo`` (init)."""
        return self._prompts.get("init", "")

    @property
    def custom_review_prompt(self) -> str:
        """Custom system prompt for ``opo review``."""
        return self._prompts.get("review", "")
