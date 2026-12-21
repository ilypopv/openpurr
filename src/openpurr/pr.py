"""PR text generation: init (title + description) and review (changes summary)."""

from __future__ import annotations

import re
from pathlib import Path

from rich.console import Console

from openpurr.config import Config, language_name
from openpurr.llm import build_provider
from openpurr.providers.base import ProviderError
from openpurr.utils import git

console = Console()

_THINK_BLOCK_RE = re.compile(
    r"(?<!`)<(?:think|thought|thinking|reasoning)[^>]*>.*?</(?:think|thought|thinking|reasoning)>(?!`)",
    re.IGNORECASE | re.DOTALL,
)

_PR_MARKER = "## 📝 Summary"
_REVIEW_MARKER = "## 🔄 Changes since last review"
# Conventional Commit title anywhere in text (bare or inside backticks /
# "Title: `feat(...): ...`" preamble). Uses word boundary so `*   Title:
# `feat(x): ...`` is found inside the backticks, and `handles `feat(x):`
# is also found. Multiline not needed — we search the whole pre-marker
# chunk and pick the last occurrence.
_CONVENTIONAL_TITLE_RE = re.compile(
    r"\b(?:feat|fix|chore|docs|style|refactor|perf|test|build|ci|revert)"
    r"(?:\([^)]+\))?!?:\s+[^\n]+",
    re.IGNORECASE,
)


def _strip_thinking(text: str, anchor_on_title: bool = False) -> str:
    """Remove leaked reasoning and extract the valid PR/review template.

    Reasoning models often leak chain-of-thought either as tagged blocks
    (``<think>``/``<thought>``/``<thinking>``/``<reasoning>``) or as
    untagged markdown preamble before the real answer. This helper
    performs two phases:

    1.  Strip any tagged thinking blocks that are **not** inside inline
        code (`` `<tag>` ``). Inline examples in the legitimate PR body
        like `` `<thought>` `` are preserved via a negative lookaround
        for backticks.
    2.  Anchor on the required Markdown template markers
        (``## 📝 Summary`` for PRs, ``## 🔄 Changes since last review`` for
        reviews) and, for PRs, walk back to the last Conventional Commit
        title before that marker (found anywhere, even inside
        `` `feat(...): ...` ``). Everything before the title is discarded
        as leaked reasoning.

    Tagged stripping alone is not enough because recent models emit
    untagged bullet-point reasoning that still confuses the user.

    Args:
        text: Raw model output, possibly containing thinking tags and
            untagged preamble.
        anchor_on_title: If True and no built-in marker is found (custom repo
            template), drop everything before the first Conventional Commit
            title.

    Returns:
        Cleaned text containing only the valid PR/review output, stripped
        of tags and preamble.
    """
    # Phase 1: strip tagged blocks.
    text = _THINK_BLOCK_RE.sub("", text)

    # Phase 2: template-anchored extraction. Prefer PR marker, fallback to
    # review marker. If neither is found, return tag-stripped text.
    pr_idx = text.find(_PR_MARKER)
    if pr_idx != -1:
        before = text[:pr_idx]
        last_match = None
        for match in _CONVENTIONAL_TITLE_RE.finditer(before):
            last_match = match
        if last_match is not None:
            cleaned = text[last_match.start() :].strip()
            # First line may still carry surrounding backticks/quotes from
            # preamble like "Title: `feat(x): ...`" or "handles `feat(x):".
            # Strip them so the title is bare per the required template.
            lines = cleaned.splitlines()
            if lines:
                # Remove common wrappers around the title line only.
                first = lines[0].strip()
                # If the title was found inside backticks, the match itself
                # excludes them, but a trailing ` may have been consumed as
                # part of .+ — trim it.
                first = first.strip("`'\"")
                # Also handle stray leading "Title:" prefix if the regex
                # started after it (should not happen, but be defensive).
                lines[0] = first
                cleaned = "\n".join(lines)
            return cleaned.strip()
        return text[pr_idx:].strip()

    review_idx = text.find(_REVIEW_MARKER)
    if review_idx != -1:
        return text[review_idx:].strip()

    if anchor_on_title:
        match = _CONVENTIONAL_TITLE_RE.search(text)
        if match is not None:
            return text[match.start() :].strip()

    return text.strip()


def _apply_title_template(text: str, template: str) -> str:
    """Wrap the first line (the PR title) of generated text in a template.

    Args:
        text: Generated PR text whose first line is the title.
        template: Template containing the ``$title`` placeholder. A template
            without the placeholder leaves the text unchanged.

    Returns:
        Text with the title line replaced by the rendered template.
    """
    if "$title" not in template or not text:
        return text
    title, sep, rest = text.partition("\n")
    return template.replace("$title", title.strip()) + sep + rest


_DEFAULT_STRUCTURE_RULE = "Description MUST strictly follow this Markdown structure."

_REPO_TEMPLATE_RULE = (
    "Description MUST strictly follow the repository's PR template given below: "
    "keep its headings, order and wording. HTML comments (<!-- -->) are hints for "
    "the author — never print them. For checklists, mark applicable items [x] and "
    "leave the rest [ ]. If a section needs information that cannot be derived "
    "from the diff (tickets, screenshots, links), write N/A instead of inventing it."
)

_DEFAULT_TEMPLATE_BODY = """\
## 📝 Summary
[2-3 sentences summarizing the core changes]

## 🛠 Type of Change
[Plain bullet list of every type that applies, chosen from: Bug fix, New feature, Documentation, Refactoring, Breaking change. A PR can be more than one type — list all that fit. Do NOT use checkboxes or brackets like "- [ ]", just "- Bug fix".]

## 🔍 Key Changes
- [Bullet points of technical details]

## 🧪 How Has This Been Tested?
- [Testing details derived from diff or code]
"""

MAX_TEMPLATE_CHARS = 8000


def _init_system_prompt(language: str, repo_template: str | None = None) -> str:
    """Build the system prompt for PR title and description generation.

    Args:
        language: ISO 639-1 language code for the output.
        repo_template: Content of the repository's PR template. If ``None``,
            the built-in description structure is used.

    Returns:
        System prompt string that instructs the LLM to follow the PR
        template in the requested language.
    """
    if repo_template is None:
        structure_rule = _DEFAULT_STRUCTURE_RULE
        template_body = _DEFAULT_TEMPLATE_BODY
    else:
        structure_rule = _REPO_TEMPLATE_RULE
        template_body = repo_template.strip() + "\n"
    return f"""\
You are a Senior Principal Engineer. Based on the provided git diff, generate a Pull Request Title and Description.

The git diff is in unified format:
- Lines starting with '-' were REMOVED/deleted.
- Lines starting with '+' were ADDED.
- Lines starting with ' ' (space) are unchanged context.
- Headers like 'diff --git', '--- a/', '+++ b/', '@@' and 'rename from'/'rename to' are metadata.
You MUST use the +/- prefixes to distinguish what was deleted vs added. A deleted comment or deleted validation text means documentation was simplified/removed — do NOT describe deleted text as if it were newly added functionality. Only describe code and behaviour that is actually added or that replaces deleted code.

CRITICAL RULES:
1. Output ONLY the exact template below, filled in — nothing before, after, or between its parts. No preamble, reasoning, analysis, or commentary. Do not think out loud; if you reason internally, never print that reasoning. The Title is REQUIRED and is the first line of output — it is not preamble.
2. Language: Write entirely in {language_name(language)}.
3. Title MUST strictly follow Conventional Commits (e.g., feat(auth): add JWT refresh endpoint).
4. {structure_rule}
5. Diff semantics: pay close attention to '-' vs '+' prefixes; never treat the whole diff as plain text.

TEMPLATE (replace the placeholders, keep everything else verbatim):

<title as plain text, Conventional Commits format>

{template_body}"""


def _review_system_prompt(language: str) -> str:
    """Build the system prompt for review summary generation.

    Args:
        language: ISO 639-1 language code for the output.

    Returns:
        System prompt string that instructs the LLM to summarize changes
        since the last review in the requested language.
    """
    return f"""\
You are a Senior Principal Engineer. Based on the git diff of changes made during code review, write a concise summary for the reviewer.

The git diff is in unified format:
- Lines starting with '-' were REMOVED/deleted.
- Lines starting with '+' were ADDED.
- Lines starting with ' ' are unchanged context.
- Headers like 'diff --git', '--- a/', '+++ b/', '@@' and 'rename from'/'rename to' are metadata.
You MUST use the +/- prefixes to distinguish what was deleted vs added. A deleted comment means documentation was simplified/removed — do NOT describe deleted text as if it were newly added.

CRITICAL RULES:
1. Output ONLY the content below — no preamble, reasoning, analysis, or commentary of any kind. Do not think out loud; if you reason internally, never print that reasoning.
2. Language: Write entirely in {language_name(language)}.
3. Follow this structure strictly:
4. Diff semantics: pay close attention to '-' vs '+' prefixes; never treat the whole diff as plain text.

## 🔄 Changes since last review
- [Bullet points describing fixes and requested updates]
"""


# Default (English) renderings — kept as module-level constants so callers that
# want the built-in prompt without a Config instance (e.g. tests) still have a
# stable name to import; actual generation always resolves via config.llm_language.
INIT_SYSTEM_PROMPT = _init_system_prompt("en")
REVIEW_SYSTEM_PROMPT = _review_system_prompt("en")


def estimate_tokens(text: str) -> int:
    """Estimate token count for a text string using a ~4 chars/token heuristic.

    Args:
        text: Input string to estimate.

    Returns:
        Approximate token count (0 for empty text, otherwise at least 1).
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def _truncate_diff(
    diff: str, max_input_tokens: int, system_prompt: str
) -> tuple[str, bool]:
    """Truncate a git diff to fit within ``max_input_tokens`` if configured.

    Args:
        diff: Raw unified diff text.
        max_input_tokens: Configured input token budget. ``<= 0`` disables
            truncation.
        system_prompt: System prompt text whose estimated tokens are reserved
            from the budget.

    Returns:
        Tuple ``(diff_text, was_truncated)``.
    """
    if max_input_tokens <= 0:
        return diff, False
    budget_tokens = max(1, max_input_tokens - estimate_tokens(system_prompt))
    if estimate_tokens(diff) <= budget_tokens:
        return diff, False
    max_chars = budget_tokens * 4
    cut = diff[:max_chars]
    last_nl = cut.rfind("\n")
    if last_nl > max_chars // 2:
        cut = cut[:last_nl]
    notice = (
        f"\n\n[... diff truncated to fit ~{max_input_tokens} input tokens; "
        "raise OPO_TOKENS_MAX_INPUT or add noisy files to .openpurrignore ...]"
    )
    return cut + notice, True


def _format_diff_prompt(diff: str) -> str:
    """Wrap a raw unified diff with an explicit legend for the LLM.

    The diff itself is already in unified format, but models often treat it
    as plain text and ignore the ``+/-`` semantics. Adding a short legend
    makes deletions vs additions unambiguous without altering the diff.

    Args:
        diff: Raw unified diff text as produced by ``git diff``.

    Returns:
        Diff text prefixed with a legend that explains ``-``/``+``.
    """
    return f"Git diff (unified format; '-' = removed/deleted, '+' = added):\n{diff}"


def _require_model(config: Config) -> None:
    """Ensure a model is configured, exiting with a hint otherwise.

    Args:
        config: Resolved openpurr configuration.

    Raises:
        SystemExit: If ``config.llm_model`` is empty, after printing a hint.
    """
    if not config.llm_model:
        console.print(
            "[bold red]No model configured.[/bold red] Run [bold cyan]opo setup[/bold cyan] "
            "or [bold cyan]opo config set model <name>[/bold cyan]."
        )
        raise SystemExit(1)


def _resolve_template(spec: str) -> tuple[str, str] | None:
    """Resolve a template spec to a readable PR template file.

    Args:
        spec: ``"off"`` (disabled), ``"auto"`` (best match in the repo), a
            file path (absolute, repo-relative or cwd-relative), or the name
            of one of the repo's templates (file name or stem).

    Returns:
        ``(display_path, content)``, or ``None`` if disabled or ``auto``
        found nothing.

    Raises:
        SystemExit: If an explicit ``spec`` matches no file.
    """
    spec = spec.strip()
    if spec.lower() == "off":
        return None
    try:
        found = git.find_pr_templates()
        root = Path(git.get_repo_root())
    except git.GitError:
        found, root = [], Path.cwd()

    if spec.lower() == "auto":
        if not found:
            return None
        path = root / found[0]
        display = found[0]
    else:
        candidates = [Path(spec).expanduser(), root / spec]
        by_name = [
            f for f in found if spec.lower() in (Path(f).name.lower(), Path(f).stem.lower())
        ]
        if by_name:
            candidates.append(root / by_name[0])
        path = next((c for c in candidates if c.is_file()), None)
        if path is None:
            hint = f" Available: {', '.join(found)}." if found else ""
            console.print(f"[bold red]PR template not found:[/bold red] {spec}.{hint}")
            raise SystemExit(1)
        display = spec

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        console.print(f"[bold red]Cannot read PR template:[/bold red] {exc}")
        raise SystemExit(1) from exc
    if not content.strip():
        return None
    return display, content


def run_init(
    base: str | None, config: Config, template: str | None = None
) -> None:
    """Generate and print a PR title and description from the git diff.

    Extracts the diff against ``base`` (or the configured default), checks
    for empty diffs, and delegates generation to the configured LLM provider.
    The result is printed to the console after stripping any thinking blocks.

    Args:
        base: Base branch to diff against. If ``None``, the value from
            ``config.pr_default_base`` is used.
        config: Resolved openpurr configuration.
        template: PR template spec overriding ``config.pr_template``
            (``auto``, ``off``, a path, or a repo template name).

    Raises:
        SystemExit: If no model is configured, no changes are detected, a
            git error occurs, or an explicit template cannot be found.
    """
    _require_model(config)
    base_ref = base or config.pr_default_base
    console.print(f"[bold cyan]Extracting diff against '{base_ref}'...[/bold cyan]")

    try:
        diff_result = git.get_diff(base_ref)
    except git.GitError as exc:
        console.print(f"[bold red]Git error:[/bold red] {exc}")
        raise SystemExit(1) from exc

    if not diff_result.diff.strip():
        console.print("[yellow]No changes detected against the base branch.[/yellow]")
        raise SystemExit(0)

    console.print(f"[dim]{len(diff_result.changed_files)} file(s) changed.[/dim]")

    repo_template: str | None = None
    if not config.custom_init_prompt:
        resolved = _resolve_template(template or config.pr_template)
        if resolved is not None:
            display, repo_template = resolved
            console.print(f"[dim]Using PR template: {display}[/dim]")
            if len(repo_template) > MAX_TEMPLATE_CHARS:
                console.print(
                    f"[yellow]Template is longer than {MAX_TEMPLATE_CHARS} chars — truncated.[/yellow]"
                )
                repo_template = repo_template[:MAX_TEMPLATE_CHARS]

    system_prompt = config.custom_init_prompt or _init_system_prompt(
        config.llm_language, repo_template
    )
    diff_text, was_truncated = _truncate_diff(
        diff_result.diff, config.tokens_max_input, system_prompt
    )
    if was_truncated:
        console.print(
            f"[yellow]Diff exceeded OPO_TOKENS_MAX_INPUT ({config.tokens_max_input}) "
            "— truncated. Adjust tokens_max_input or add patterns to .openpurrignore.[/yellow]"
        )

    try:
        provider = build_provider(config)
        with console.status(
            "[bold green]Generating PR title and description...[/bold green]"
        ):
            output = provider.generate(
                prompt=_format_diff_prompt(diff_text),
                system_prompt=system_prompt,
                temperature=config.llm_temperature,
                keep_alive=config.llm_keep_alive,
                max_output_tokens=config.tokens_max_output or None,
            )
    except (ProviderError, ValueError) as exc:
        console.print(f"[bold red]Provider error:[/bold red] {exc}")
        raise SystemExit(1) from exc

    console.print()
    console.print(
        _apply_title_template(
            _strip_thinking(output, anchor_on_title=repo_template is not None),
            config.pr_title_template,
        )
    )


def run_review(commits: int, config: Config) -> None:
    """Generate and print a post-review changes summary.

    Extracts the diff for the last ``commits`` commits and delegates
    generation to the configured LLM provider.

    Args:
        commits: Number of recent commits to summarize (``HEAD~N..HEAD``).
        config: Resolved openpurr configuration.

    Raises:
        SystemExit: If no model is configured, no changes are detected, or a
            git error occurs.
    """
    _require_model(config)
    console.print(
        f"[bold cyan]Extracting diff for the last {commits} commit(s)...[/bold cyan]"
    )

    try:
        diff_result = git.get_recent_commits_diff(commits)
    except git.GitError as exc:
        console.print(f"[bold red]Git error:[/bold red] {exc}")
        raise SystemExit(1) from exc

    if not diff_result.diff.strip():
        console.print(
            "[yellow]No changes detected in the specified commit range.[/yellow]"
        )
        raise SystemExit(0)

    console.print(f"[dim]{len(diff_result.changed_files)} file(s) changed.[/dim]")

    system_prompt = config.custom_review_prompt or _review_system_prompt(
        config.llm_language
    )
    diff_text, was_truncated = _truncate_diff(
        diff_result.diff, config.tokens_max_input, system_prompt
    )
    if was_truncated:
        console.print(
            f"[yellow]Diff exceeded OPO_TOKENS_MAX_INPUT ({config.tokens_max_input}) "
            "— truncated. Adjust tokens_max_input or add patterns to .openpurrignore.[/yellow]"
        )

    try:
        provider = build_provider(config)
        with console.status("[bold green]Generating review summary...[/bold green]"):
            output = provider.generate(
                prompt=_format_diff_prompt(diff_text),
                system_prompt=system_prompt,
                temperature=config.llm_temperature,
                keep_alive=config.llm_keep_alive,
                max_output_tokens=config.tokens_max_output or None,
            )
    except (ProviderError, ValueError) as exc:
        console.print(f"[bold red]Provider error:[/bold red] {exc}")
        raise SystemExit(1) from exc

    console.print()
    console.print(_strip_thinking(output))
