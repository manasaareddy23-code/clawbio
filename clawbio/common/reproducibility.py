"""Reproducibility helpers for ClawBio skills.

This module provides helpers for writing reproducibility artefacts into
``<output_dir>/reproducibility/``.

Two command-writing APIs are currently supported:

- ``write_commands_sh()``: legacy helper that writes a command string verbatim.
- ``write_portable_commands_sh()``: structured helper that emits a portable
  wrapper script anchored to the reproducibility bundle.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from clawbio.common.checksums import sha256_file


PathAnchor = Literal["repo_root", "output_dir", "external"]


@dataclass(frozen=True)
class ReproPath:
    """Structured path argument for portable reproducibility commands.

    Attributes:
        value: Path-like value captured at bundle generation time.
        anchor: How the path should be rendered in ``commands.sh``.
            - ``repo_root``: resolve relative to the ClawBio checkout root.
            - ``output_dir``: resolve relative to the generated bundle output dir.
            - ``external``: preserve as an external path captured at generation time.
        must_exist: Whether the path is expected to exist at generation time.
            This flag is currently informational and reserved for future validation.
    """

    value: Path | str
    anchor: PathAnchor
    must_exist: bool = False


@dataclass(frozen=True)
class ReproCommand:
    """Structured reproducibility command rendered by ``write_portable_commands_sh``.

    Attributes:
        script_path: Absolute or repo-root-relative path to the Python skill script.
        args: Ordered CLI tokens. Plain strings are rendered as literal CLI tokens.
            ``ReproPath`` entries are rendered relative to their declared anchor.
        comment: Optional human-readable comment inserted near the top of the script.
        preflight: Optional shell commands to run before the replay command, typically
            version probes such as ``multiqc --version || true``.
    """

    script_path: Path
    args: tuple[str | ReproPath, ...]
    comment: str | None = None
    preflight: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        # Coerce mutable sequences to tuples so the frozen guarantee is meaningful.
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(self, "preflight", tuple(self.preflight))


def write_checksums(
    paths: list[Path | str],
    output_dir: Path | str,
    anchor: Path | str | None = None,
) -> Path:
    """Write sha256sum-compatible checksums for output files.

    Each line: '<sha256>  <label>'
    - If anchor is None, label is the bare filename.
    - If anchor is given, label is the path relative to anchor.

    Files that do not exist are silently skipped.
    Creates reproducibility/ if it doesn't exist.
    Returns the path of the written checksums.sha256 file.
    """
    output_dir = Path(output_dir)
    repro_dir = output_dir / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)

    anchor_path = Path(anchor) if anchor is not None else None
    lines: list[str] = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        if anchor_path is not None:
            try:
                label = str(p.relative_to(anchor_path))
            except ValueError:
                label = p.name
        else:
            label = p.name
        lines.append(f"{sha256_file(p)}  {label}")

    checksum_path = repro_dir / "checksums.sha256"
    checksum_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return checksum_path


def write_environment_yml(
    output_dir: Path | str,
    env_name: str,
    pip_deps: list[str],
    conda_deps: list[str] | None = None,
    python_version: str = "3.10",
) -> Path:
    """Write reproducibility/environment.yml for a ClawBio skill.

    Args:
        output_dir:     Skill output directory.
        env_name:       Conda environment name (e.g. 'clawbio-cell-detection').
        pip_deps:       Packages to install via pip (e.g. ['cellpose>=4.0']).
        conda_deps:     Extra conda packages beyond python (e.g. ['numpy', 'scipy']).
                        Do not include 'python=X.Y' here — use python_version instead.
        python_version: Python version string (default '3.10').

    Returns the path of the written environment.yml file.
    """
    output_dir = Path(output_dir)
    repro_dir = output_dir / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)

    # Strip any python= entries from conda_deps to avoid duplicating the python line.
    filtered_conda = [d for d in (conda_deps or []) if not d.lower().startswith("python=")]
    conda_lines = "\n".join(f"  - {dep}" for dep in filtered_conda)
    conda_block = f"\n{conda_lines}" if conda_lines else ""

    # Only emit the pip block when there are pip deps — empty pip: is invalid YAML for conda.
    if pip_deps:
        pip_lines = "\n".join(f"      - {dep}" for dep in pip_deps)
        pip_block = f"  - pip:\n{pip_lines}\n"
    else:
        pip_block = ""

    content = f"""name: {env_name}
channels:
  - conda-forge
dependencies:
  - python={python_version}{conda_block}
  - pip
{pip_block}"""
    path = repro_dir / "environment.yml"
    path.write_text(content)
    return path


def write_commands_sh(output_dir: Path | str, command: str) -> Path:
    """Write reproducibility/commands.sh containing an exact command string.

    Args:
        output_dir: Skill output directory.
        command:    The full CLI command string (may be multi-line with continuations).

    This is the legacy helper and writes the command verbatim. Prefer
    ``write_portable_commands_sh()`` for new code so the generated script can
    locate the repository and output directory more robustly.

    Creates reproducibility/ if it doesn't exist.
    Returns the path of the written commands.sh file.
    """
    output_dir = Path(output_dir)
    repro_dir = output_dir / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)

    content = f"#!/usr/bin/env bash\n{command}\n"
    path = repro_dir / "commands.sh"
    path.write_text(content)
    path.chmod(path.stat().st_mode | 0o111)
    return path


def _shell_quote(token: str) -> str:
    """Quote a shell token unless it is an intentional wrapped shell expression."""
    if token.startswith("${") and token.endswith("}"):
        return token
    return shlex.quote(token)


def _portable_relpath(path: Path, anchor: Path) -> Path | None:
    """Return ``path`` relative to ``anchor`` when possible."""
    try:
        return path.relative_to(anchor)
    except ValueError:
        return None


def _render_repro_path(value: ReproPath, *, output_dir: Path, repo_root: Path) -> tuple[str, bool]:
    """Render a structured path token into a shell-safe token.

    Returns a tuple of ``(rendered_token, is_external)``.
    """
    raw_path = Path(value.value)

    if value.anchor == "output_dir":
        rel = _portable_relpath(raw_path, output_dir)
        rendered = '"$OUTPUT_DIR"' if rel in (None, Path(".")) else f'"$OUTPUT_DIR/{rel.as_posix()}"'
        return rendered, False

    if value.anchor == "repo_root":
        if raw_path.is_absolute():
            rel = _portable_relpath(raw_path.resolve(), repo_root.resolve())
            if rel is None:
                raise ValueError(
                    f"Path {str(raw_path)!r} is declared as anchor='repo_root' "
                    f"but is not inside repo_root ({repo_root}). "
                    "Use anchor='external' for paths outside the repository."
                )
        else:
            rel = raw_path
        rendered = f'"$REPO_ROOT/{rel.as_posix()}"'
        return rendered, False

    # If the external path lives inside the repo, render it as $REPO_ROOT/...
    # so the bundle is portable across checkouts.
    # Relative paths are resolved against repo_root (they come from CLI invocations
    # run from the repo root, e.g. --input skills/foo/data/file.csv).
    # Use os.path.normpath-style resolution via Path.resolve() so that ".." segments
    # are expanded before we test containment — otherwise "../data/file" would
    # incorrectly appear to be a child of repo_root via pathlib's relative_to().
    if raw_path.is_absolute():
        resolved = raw_path.resolve()
        display = raw_path
    else:
        resolved = (repo_root / raw_path).resolve()
        display = raw_path  # preserve original relative form for external renders
    rel = _portable_relpath(resolved, repo_root.resolve())
    if rel is not None:
        return f'"$REPO_ROOT/{rel.as_posix()}"', False
    return shlex.quote(str(display)), True


def _render_portable_command(command: ReproCommand, *, output_dir: Path, repo_root: Path) -> tuple[str, list[str]]:
    """Render a structured command plus any warning comments for external paths."""
    script_path = command.script_path
    if not script_path.is_absolute():
        script_path = repo_root / script_path

    script_rel = _portable_relpath(script_path, repo_root)
    if script_rel is None:
        raise ValueError(f"script_path must be inside repo_root: {script_path}")

    tokens: list[str] = ['"${CLAWBIO_PYTHON:-python3}"', f'"$REPO_ROOT/{script_rel.as_posix()}"']
    external_warnings: list[str] = []

    for arg in command.args:
        if isinstance(arg, ReproPath):
            rendered, is_external = _render_repro_path(arg, output_dir=output_dir, repo_root=repo_root)
            tokens.append(rendered)
            if is_external:
                external_warnings.append(
                    f"# NOTE: external path captured at bundle generation time: {arg.value}"
                )
        else:
            tokens.append(_shell_quote(str(arg)))

    return " \\\n  ".join(tokens), external_warnings


def _portable_wrapper_header(comment: str | None) -> list[str]:
    """Return the standard portable commands.sh wrapper header."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
    ]
    if comment:
        lines.extend([f"# {comment}", ""])
    lines.extend(
        [
            "# Resolve symlinks portably so OUTPUT_DIR is correct even when this",
            "# script is run via a symlink (works on macOS and Linux without GNU coreutils).",
            "_clawbio_resolve_script() {",
            '  local f="$1"',
            "  while [ -L \"$f\" ]; do",
            '    local d l',
            '    d="$(cd "$(dirname "$f")" && pwd)"',
            '    l="$(readlink "$f")"',
            '    case "$l" in /*) f="$l" ;; *) f="$d/$l" ;; esac',
            "  done",
            '  printf \'%s\\n\' "$f"',
            "}",
            'SCRIPT_DIR="$(cd "$(dirname "$(_clawbio_resolve_script "${BASH_SOURCE[0]}")")" && pwd)"',
            'OUTPUT_DIR="${CLAWBIO_OUTPUT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"',
            "",
            "is_repo_root() {",
            '  local dir="$1"',
            '  [ -f "$dir/clawbio.py" ] && [ -d "$dir/skills" ]',
            "}",
            "",
            "find_repo_root() {",
            '  local dir="$1"',
            '  while [ "$dir" != "/" ]; do',
            '    if is_repo_root "$dir"; then',
            '      printf \'%s\\n\' "$dir"',
            "      return 0",
            "    fi",
            '    dir="$(dirname "$dir")"',
            "  done",
            "  return 1",
            "}",
            "",
            "find_repo_root_nearby() {",
            '  local dir="$1"',
            '  while [ "$dir" != "/" ]; do',
            '    local child',
            '    for child in "$dir"/*; do',
            '      if [ -d "$child" ] && is_repo_root "$child"; then',
            '        printf \'%s\\n\' "$child"',
            "        return 0",
            "      fi",
            "    done",
            '    dir="$(dirname "$dir")"',
            "  done",
            "  return 1",
            "}",
            "",
            'REPO_ROOT="${CLAWBIO_REPO_ROOT:-$(find_repo_root "$OUTPUT_DIR" || find_repo_root_nearby "$OUTPUT_DIR" || find_repo_root "$PWD" || find_repo_root_nearby "$PWD" || true)}"',
            'if [ -z "${REPO_ROOT:-}" ]; then',
            '  echo "Could not locate ClawBio repository root. Set CLAWBIO_REPO_ROOT." >&2',
            "  exit 1",
            "fi",
        ]
    )
    return lines


def write_portable_commands_sh(
    output_dir: Path | str,
    command: ReproCommand,
    *,
    repo_root: Path | str,
) -> Path:
    """Write a portable reproducibility/commands.sh wrapper and REPLAY.md.

    Writes two files into ``<output_dir>/reproducibility/``:

    - ``commands.sh``: executable replay script that derives ``OUTPUT_DIR``
      from the bundle's own location, resolves the ClawBio checkout root
      dynamically, invokes the target skill via ``$REPO_ROOT/...``, and
      renders structured path arguments relative to ``REPO_ROOT`` or
      ``OUTPUT_DIR``.
    - ``REPLAY.md``: human-readable instructions for replaying the run in
      three scenarios: inside the repo, from an external location using
      ``CLAWBIO_REPO_ROOT``, and redirected to a fresh directory using
      ``CLAWBIO_OUTPUT_DIR``.

    Args:
        output_dir: Skill output directory containing the ``reproducibility/`` bundle.
        command: Structured reproducibility command description.
        repo_root: Absolute path to the ClawBio repository root at generation time.

    Returns the path of the written ``commands.sh`` file.
    """
    output_dir = Path(output_dir)
    repo_root = Path(repo_root)
    repro_dir = output_dir / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)

    rendered_command, external_warnings = _render_portable_command(
        command,
        output_dir=output_dir,
        repo_root=repo_root,
    )

    lines = _portable_wrapper_header(command.comment)

    if command.preflight:
        lines.extend(["", "# Preflight"])
        lines.extend(command.preflight)

    if external_warnings:
        lines.extend(["", "# External paths"])
        lines.extend(dict.fromkeys(external_warnings))

    lines.extend(["", "# Run replay command", rendered_command, ""])

    path = repro_dir / "commands.sh"
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o111)

    _write_replay_md(repro_dir)

    return path


_REPLAY_MD = """\
# Reproducing this ClawBio run

This bundle contains everything needed to replay the analysis that generated it.

## Quick start (bundle inside the ClawBio repository)

If this bundle lives inside a ClawBio checkout, just run:

```bash
bash reproducibility/commands.sh
```

The script auto-detects the repository root by walking up from its own location.

## Replay to a fresh output directory

To avoid overwriting the original outputs, point `CLAWBIO_OUTPUT_DIR` at a new
empty directory before running:

```bash
CLAWBIO_OUTPUT_DIR=/path/to/fresh/dir bash reproducibility/commands.sh
```

## Replay from outside the repository (e.g. after copying the bundle)

If the bundle has been moved off-machine or the repository is not on the default
path, tell the script where to find it:

```bash
CLAWBIO_REPO_ROOT=/path/to/clawbio bash reproducibility/commands.sh
```

You can combine both overrides:

```bash
CLAWBIO_REPO_ROOT=/path/to/clawbio \\
CLAWBIO_OUTPUT_DIR=/path/to/fresh/dir \\
bash reproducibility/commands.sh
```

## Files in this bundle

| File | Present | Purpose |
|------|---------|---------|
| `commands.sh` | Always | Executable replay script |
| `environment.yml` | If generated | Conda environment specification |
| `checksums.sha256` | If generated | SHA-256 checksums of output files |
| `REPLAY.md` | Always | This file |

## Verifying outputs

```bash
# From the output directory:
sha256sum --check reproducibility/checksums.sha256
```
"""


def _write_replay_md(repro_dir: Path) -> None:
    """Write REPLAY.md into an existing reproducibility/ directory."""
    (repro_dir / "REPLAY.md").write_text(_REPLAY_MD, encoding="utf-8")
