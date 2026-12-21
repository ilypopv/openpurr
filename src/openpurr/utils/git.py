"""Git diff extraction and noise filtering.

Collects diffs for PR generation while filtering noisy files and preserving
rename detection via ``git diff --name-status``.
"""

from __future__ import annotations

import fnmatch
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

GLOBAL_IGNORE_PATH = Path.home() / ".openpurrignore"
LOCAL_IGNORE_NAME = ".openpurrignore"

EXCLUDED_PATTERNS: tuple[str, ...] = (
    ".lock",
    "lock.json",
    "pnpm-lock.yaml",
    "package-lock.json",
    "yarn.lock",
    ".min.js",
    ".svg",
    ".map",
)


class GitError(RuntimeError):
    """Raised when a git command fails or the repository state is invalid."""


@dataclass
class GitDiffResult:
    """Result of a git diff extraction.

    Attributes:
        diff: Unified diff text, possibly empty if nothing changed or all
            files were filtered.
        changed_files: Display list of changed file paths (new name for
            renames).
    """

    diff: str
    changed_files: list[str]


def _run_git(args: list[str]) -> str:
    """Run a git command and return its stdout.

    Args:
        args: Arguments to pass to ``git`` (without the leading ``git``).

    Returns:
        Standard output of the git command as a string.

    Raises:
        GitError: If the ``git`` executable is not found or the command
            returns a non-zero exit status.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout
    except FileNotFoundError as exc:
        raise GitError("git executable not found.") from exc
    except subprocess.CalledProcessError as exc:
        raise GitError(f"git command failed: {' '.join(args)}\n{exc.stderr}") from exc


def _read_ignore_file(path: Path) -> list[str]:
    """Read non-empty, non-comment patterns from an ignore file.

    Args:
        path: Path to a ``.openpurrignore`` file.

    Returns:
        List of stripped pattern strings; empty list if the file does not
        exist or cannot be read.
    """
    try:
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [
        stripped
        for line in lines
        if (stripped := line.strip()) and not stripped.startswith("#")
    ]


def load_ignore_patterns(repo_root: Path | None = None) -> list[str]:
    """Load ignore patterns from global and repository ``.openpurrignore`` files.

    Global patterns from ``~/.openpurrignore`` are combined with repository
    patterns from ``<repo-root>/.openpurrignore``.

    Args:
        repo_root: Optional repository root path. If ``None``, resolved via
            :func:`get_repo_root` (ignoring :class:`GitError`).

    Returns:
        Combined list of ignore patterns.
    """
    patterns = _read_ignore_file(GLOBAL_IGNORE_PATH)
    root = repo_root
    if root is None:
        try:
            root = Path(get_repo_root())
        except GitError:
            root = None
    if root is not None:
        local_ignore = root / LOCAL_IGNORE_NAME
        try:
            same_file = local_ignore.resolve() == GLOBAL_IGNORE_PATH.resolve()
        except OSError:
            same_file = False
        if not same_file:
            patterns.extend(_read_ignore_file(local_ignore))
    return patterns


def _matches_ignore_pattern(path: str, pattern: str) -> bool:
    """Check whether a repo-relative path matches a single ignore pattern.

    Supports gitignore-style comments, directory prefixes (``dist/``),
    root-anchored paths (``/docs/api/``), leading ``**/``, and shell globs
    (``*.generated.ts``).

    Args:
        path: Repo-relative file path using forward slashes.
        pattern: Pattern line from ``.openpurrignore``.

    Returns:
        True if ``path`` matches ``pattern``, False otherwise.
    """
    pat = pattern.strip()
    if not pat or pat.startswith("#"):
        return False
    norm_path = path.replace("\\", "/").lstrip("./")
    anchored = pat.startswith("/")
    if anchored:
        pat = pat.lstrip("/")
    else:
        pat = pat.removeprefix("./")

    if pat.endswith("/"):
        dir_pat = pat.rstrip("/")
        if not dir_pat:
            return False
        if anchored:
            return norm_path == dir_pat or norm_path.startswith(f"{dir_pat}/")
        return (
            norm_path == dir_pat
            or norm_path.startswith(f"{dir_pat}/")
            or f"/{dir_pat}/" in f"/{norm_path}"
        )

    if pat.startswith("**/"):
        sub = pat[3:]
        parts = norm_path.split("/")
        return any(
            fnmatch.fnmatch("/".join(parts[i:]), sub) for i in range(len(parts))
        )

    if "/" not in pat and not anchored:
        name = PurePosixPath(norm_path).name
        return fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(norm_path, pat)

    if fnmatch.fnmatch(norm_path, pat):
        return True
    if not anchored:
        parts = norm_path.split("/")
        return any(
            fnmatch.fnmatch("/".join(parts[i:]), pat) for i in range(1, len(parts))
        )
    return False


def _is_excluded(path: str, ignore_patterns: Sequence[str] = ()) -> bool:
    """Check whether a path should be excluded from diffs.

    Checks built-in :data:`EXCLUDED_PATTERNS` (substring match) as well as
    any custom patterns loaded from ``.openpurrignore``.

    Args:
        path: File path to test.
        ignore_patterns: Optional extra glob/path patterns from
            ``.openpurrignore``.

    Returns:
        True if the path matches any excluded pattern, False otherwise.
    """
    if any(p in path for p in EXCLUDED_PATTERNS):
        return True
    return any(_matches_ignore_pattern(path, pat) for pat in ignore_patterns)


def _parse_name_status(
    output: str, ignore_patterns: Sequence[str] = ()
) -> tuple[list[str], list[str]]:
    """Parse ``git diff --name-status`` output.

    Preserves rename detection: for ``R``/``C`` entries both old and new
    paths are kept for the subsequent ``git diff -- <paths>`` call, while
    the display list keeps only the new name.

    Args:
        output: Raw stdout from ``git diff --name-status``.
        ignore_patterns: Optional extra ignore patterns from
            ``.openpurrignore``.

    Returns:
        A tuple ``(changed_files, diff_paths)`` where ``changed_files`` is
        the de-duplicated display list (new name for renames) and
        ``diff_paths`` is every path that must be passed to
        ``git diff -- <paths>`` to preserve rename detection.
    """
    changed_files: list[str] = []
    diff_paths: list[str] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        # Real --name-status uses tab separation: "M\tpath" or "R100\told\tnew".
        # Fall back to treating a bare path as "M\tpath" for test compat.
        if "\t" not in line:
            paths = [line.strip()]
        else:
            parts = line.split("\t")
            # parts[0] is status like "M", "A", "R100", "C75"; remaining are paths
            paths = parts[1:] if len(parts) > 1 else []
        filtered = [p for p in paths if p and not _is_excluded(p, ignore_patterns)]
        if not filtered:
            continue
        diff_paths.extend(filtered)
        # For renames/copies the last path is the new name — that's what
        # users expect in the "1 file(s) changed" summary. For normal
        # entries filtered has exactly one element.
        changed_files.append(filtered[-1])
    return changed_files, diff_paths


def get_diff(
    base: str, ignore_patterns: Sequence[str] | None = None
) -> GitDiffResult:
    """Get the diff between a base branch and HEAD.

    Uses three-dot ``base...HEAD`` semantics and filters excluded files.
    Rename-aware: preserves ``rename from``/``rename to`` headers by passing
    both old and new paths to the diff command.

    Args:
        base: Base branch or ref to diff against (e.g. ``"main"``).
        ignore_patterns: Optional custom ignore patterns. If ``None``,
            automatically loaded via :func:`load_ignore_patterns`.

    Returns:
        A :class:`GitDiffResult` with the filtered diff and file list.

    Raises:
        GitError: If any git command fails.
    """
    patterns = (
        load_ignore_patterns() if ignore_patterns is None else list(ignore_patterns)
    )
    output = _run_git(["diff", "--name-status", f"{base}...HEAD"])
    changed_files, diff_paths = _parse_name_status(output, patterns)
    if not changed_files:
        return GitDiffResult(diff="", changed_files=[])
    diff = _run_git(["diff", f"{base}...HEAD", "--", *diff_paths])
    return GitDiffResult(diff=diff, changed_files=changed_files)


def get_recent_commits_diff(
    commits: int, ignore_patterns: Sequence[str] | None = None
) -> GitDiffResult:
    """Get the diff for the last N commits.

    Args:
        commits: Number of recent commits to include (HEAD~N..HEAD).
        ignore_patterns: Optional custom ignore patterns. If ``None``,
            automatically loaded via :func:`load_ignore_patterns`.

    Returns:
        A :class:`GitDiffResult` with the filtered diff and file list.

    Raises:
        GitError: If any git command fails.
        ValueError: If ``commits`` is not a positive integer (propagated
            from git as a :class:`GitError`).
    """
    patterns = (
        load_ignore_patterns() if ignore_patterns is None else list(ignore_patterns)
    )
    ref = f"HEAD~{commits}"
    output = _run_git(["diff", "--name-status", ref, "HEAD"])
    changed_files, diff_paths = _parse_name_status(output, patterns)
    if not changed_files:
        return GitDiffResult(diff="", changed_files=[])
    diff = _run_git(["diff", ref, "HEAD", "--", *diff_paths])
    return GitDiffResult(diff=diff, changed_files=changed_files)


def get_current_branch() -> str:
    """Get the name of the current git branch.

    Returns:
        Current branch name, stripped of whitespace.

    Raises:
        GitError: If the git command fails or the repository is not a git repo.
    """
    return _run_git(["rev-parse", "--abbrev-ref", "HEAD"]).strip()


_SINGLE_TEMPLATE_NAMES = ("pull_request_template.md", "pull_request_template.markdown")
_GITHUB_TEMPLATE_DIR = ".github/pull_request_template/"
_GITLAB_TEMPLATE_DIR = ".gitlab/merge_request_templates/"


def _template_rank(path: str) -> tuple[int, int, str] | None:
    """Rank a repo-relative path as a PR template candidate.

    Args:
        path: Repo-relative path with forward slashes.

    Returns:
        A sort key ``(group, depth, path)`` (lower wins), or ``None`` if the
        path is not a PR/MR template. Groups: ``.github/`` single file, repo
        root, ``docs/``, any other location, ``.github/PULL_REQUEST_TEMPLATE/``
        directory, GitLab merge request templates.
    """
    lower = path.lower()
    depth = lower.count("/")
    if lower.startswith(_GITHUB_TEMPLATE_DIR) and lower.endswith(".md"):
        return (4, depth, lower)
    if lower.startswith(_GITLAB_TEMPLATE_DIR) and lower.endswith(".md"):
        return (5, depth, lower)
    if lower.rsplit("/", 1)[-1] not in _SINGLE_TEMPLATE_NAMES:
        return None
    if lower.startswith(".github/") and depth == 1:
        return (0, depth, lower)
    if depth == 0:
        return (1, depth, lower)
    if lower.startswith("docs/") and depth == 1:
        return (2, depth, lower)
    return (3, depth, lower)


def find_pr_templates() -> list[str]:
    """Find PR/MR template files in the repository.

    Considers tracked and untracked-but-not-ignored files. Matching is
    case-insensitive.

    Returns:
        Repo-relative paths ordered by priority (best first); empty if the
        repository has no template.

    Raises:
        GitError: If the git command fails or this is not a git repository.
    """
    output = _run_git(
        ["ls-files", "--cached", "--others", "--exclude-standard", "--full-name"]
    )
    ranked = [
        (rank, path)
        for path in output.splitlines()
        if (rank := _template_rank(path)) is not None
    ]
    return [path for _, path in sorted(ranked)]


def get_repo_root() -> str:
    """Get the absolute path of the repository root.

    Returns:
        Absolute path of the top-level directory of the working tree.

    Raises:
        GitError: If the git command fails or this is not a git repository.
    """
    return _run_git(["rev-parse", "--show-toplevel"]).strip()
