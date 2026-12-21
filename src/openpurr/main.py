"""CLI entrypoint for openpurr (command: opo)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version

import typer
from rich.console import Console
from rich.table import Table

from openpurr import model_catalog
from openpurr import pr as pr_module
from openpurr.config import (
    CONFIG_DESCRIPTIONS,
    CONFIG_PATH,
    SHORT_KEY_MAP,
    Config,
    get_config_value,
    is_first_run,
    load_config,
    load_config_sources,
    load_prompts,
    set_config_value,
)

console = Console()

app = typer.Typer(
    name="opo",
    help="Generate PR title & description, or a post-review changes summary.",
    no_args_is_help=False,
    invoke_without_command=True,
)

config_app = typer.Typer(
    name="config",
    help="Get, set, or describe openpurr configuration.",
    invoke_without_command=True,
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _config() -> Config:
    """Load and return the current configuration.

    Returns:
        Resolved :class:`openpurr.config.Config` from disk.
    """
    return Config()


def _ensure_config() -> None:
    """Ensure a config file exists, running the setup wizard if needed.

    Raises:
        SystemExit: If the user aborts the setup wizard.
    """
    if is_first_run():
        console.print(
            "[yellow]No configuration found — running setup wizard.[/yellow]\n"
        )
        from openpurr.setup_wizard import run_setup

        if not run_setup():
            raise SystemExit(1)


def _version_callback(show_version: bool) -> None:
    """Print the installed openpurr version and exit.

    Args:
        show_version: Flag passed by Typer when ``--version`` / ``-V`` is used.

    Raises:
        typer.Exit: Always exits cleanly after printing the version.
    """
    if not show_version:
        return
    try:
        ver = pkg_version("openpurr")
    except PackageNotFoundError:
        ver = "dev"
    console.print(f"openpurr {ver}")
    raise typer.Exit()


# ─── Default action: generate PR description ─────────────────────────────────


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    base: str | None = typer.Option(
        None, "--base", "-b", help="Base branch to diff against."
    ),
    template: str | None = typer.Option(
        None,
        "--template",
        "-t",
        help="PR template: auto, off, a file path, or a repo template name.",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show openpurr version and exit.",
    ),
) -> None:
    """Generate PR title and description from the current diff.

    This is the default command when ``opo`` is invoked without a subcommand.
    It delegates to :func:`openpurr.pr.run_init`.

    Args:
        ctx: Typer context used to detect subcommand invocation.
        base: Optional base branch to diff against. Defaults to the
            configured ``base``.
        template: Optional PR template spec overriding the configured
            ``pr_template``.
        version: Eager flag that prints the version and exits.
    """
    if ctx.invoked_subcommand is not None:
        return
    _ensure_config()
    pr_module.run_init(base=base, config=_config(), template=template)


# ─── opo review ──────────────────────────────────────────────────────────────


@app.command("review")
def review(
    commits: int = typer.Option(
        1, "--commits", "-c", help="Number of recent commits to summarize."
    ),
) -> None:
    """Generate a post-review changes summary.

    Args:
        commits: Number of recent commits to summarize. Corresponds to
            ``HEAD~N..HEAD``.
    """
    _ensure_config()
    pr_module.run_review(commits=commits, config=_config())


# ─── opo setup ───────────────────────────────────────────────────────────────


@app.command("setup")
def setup() -> None:
    """Run the interactive setup wizard to (re)configure ~/.openpurr.

    Raises:
        SystemExit: If the user aborts the wizard.
    """
    from openpurr.setup_wizard import run_setup

    if not run_setup():
        raise SystemExit(1)


# ─── opo models ──────────────────────────────────────────────────────────────


@app.command("models")
def models(
    provider: str | None = typer.Option(
        None, "--provider", "-p", help="Provider to list models for."
    ),
) -> None:
    """List available models for a provider.

    Args:
        provider: Provider key to query. If ``None``, the configured
            provider is used.
    """
    cfg = _config()
    target = provider or cfg.llm_provider

    names = model_catalog.list_models(
        target,
        api_key=cfg.llm_api_key,
        host=cfg.llm_host,
        proxy=cfg.llm_proxy,
        custom_headers=cfg.llm_custom_headers,
    )
    if not names:
        console.print(
            f"[yellow]No models found for '{target}'. "
            "Check connectivity/API key, or set one directly with:[/yellow] "
            "[bold cyan]opo config set model <name>[/bold cyan]"
        )
        return

    console.print(f"[bold]Models available for {target}:[/bold]")
    for name in names:
        marker = "[bold cyan]*[/bold cyan] " if name == cfg.llm_model else "  "
        console.print(f"{marker}{name}")


# ─── opo config describe ─────────────────────────────────────────────────────


@config_app.command("describe")
def config_describe() -> None:
    """Show all configuration keys with descriptions and current values.

    Renders a table of short keys, current values (masked for ``api_key``),
    active source layers, and descriptions, plus any active custom prompt
    overrides.
    """
    data = load_config()
    sources = load_config_sources()
    table = Table(
        title="openpurr configuration", show_header=True, header_style="bold cyan"
    )
    table.add_column("Key", style="bold", no_wrap=True)
    table.add_column("Current Value", style="green")
    table.add_column("Source", style="dim", no_wrap=True)
    table.add_column("Description")

    for short_key, description in CONFIG_DESCRIPTIONS.items():
        env_key = SHORT_KEY_MAP[short_key]
        value = str(data.get(env_key, ""))
        if short_key == "api_key" and value:
            value = value[:4] + "…" + value[-4:] if len(value) > 8 else "****"
        table.add_row(short_key, value, sources.get(env_key, "default"), description)

    console.print(table)

    prompts = load_prompts()
    if prompts:
        overridden = ", ".join(sorted(prompts))
        console.print(f"\n[dim]Custom prompt overrides active: {overridden}[/dim]")
    else:
        console.print(
            "\n[dim]No custom prompt overrides. Add an `INIT PROMPT:` and/or "
            "`REVIEW PROMPT:` section after a `---` line in "
            f"{CONFIG_PATH} to override the built-in prompts.[/dim]"
        )


# ─── opo config get ───────────────────────────────────────────────────────────


@config_app.command("get")
def config_get(
    key: str = typer.Argument(..., help="Config key, e.g. model"),
) -> None:
    """Print the current value of a configuration key.

    Args:
        key: Short config key (e.g. ``"model"``, ``"provider"``).

    Raises:
        SystemExit: If the key is unknown.
    """
    try:
        value = get_config_value(key)
        console.print(str(value))
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1)


# ─── opo config set ───────────────────────────────────────────────────────────


@config_app.command("set")
def config_set(
    key: str = typer.Argument(
        ..., help="Config key (e.g. model) or KEY=VALUE pair."
    ),
    value: str | None = typer.Argument(
        None, help="New value to set (omit when using KEY=VALUE)."
    ),
    local: bool = typer.Option(
        False,
        "--local",
        "-l",
        help="Write to repository-local .openpurr instead of ~/.openpurr.",
    ),
) -> None:
    """Update a configuration key in ~/.openpurr (or repo-local .openpurr).

    Supports both ``opo config set key value`` and ``opo config set KEY=VALUE``.

    Args:
        key: Short config key (e.g. ``"model"``), ``OPO_*`` key, or a
            ``KEY=VALUE`` pair.
        value: New value to persist. When omitted, ``key`` must contain ``=``.
        local: When True, persist to the repository-local ``.openpurr`` file.

    Raises:
        SystemExit: If the key is unknown, value is missing, or validation fails.
    """
    if value is None:
        if "=" not in key:
            console.print(
                "[red]Missing value. Use 'opo config set <key> <value>' "
                "or 'opo config set <key>=<value>'.[/red]"
            )
            raise SystemExit(1)
        key, _, value = key.partition("=")
    key = key.strip()
    try:
        target = set_config_value(key, value, local=local)
        scope = f" ({target})" if local else ""
        console.print(f"[green]Set[/green] [bold]{key}[/bold] = {value}{scope}")
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1)


if __name__ == "__main__":
    app()
