"""Tests for clawbio.common.reproducibility helpers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from clawbio.common.checksums import sha256_file
from clawbio.common.reproducibility import (
    ReproCommand,
    ReproPath,
    write_checksums,
    write_commands_sh,
    write_environment_yml,
    write_portable_commands_sh,
)


# ---------------------------------------------------------------------------
# TestWriteChecksums
# ---------------------------------------------------------------------------


class TestWriteChecksums:
    def test_creates_checksums_file(self, tmp_path):
        """write_checksums creates reproducibility/checksums.sha256."""
        f = tmp_path / "out.csv"
        f.write_bytes(b"data")
        write_checksums([f], tmp_path)
        assert (tmp_path / "reproducibility" / "checksums.sha256").exists()

    def test_returns_path(self, tmp_path):
        """Returns the path of the written checksums file."""
        f = tmp_path / "out.csv"
        f.write_bytes(b"data")
        result = write_checksums([f], tmp_path)
        assert result == tmp_path / "reproducibility" / "checksums.sha256"

    def test_creates_reproducibility_dir_if_missing(self, tmp_path):
        """reproducibility/ is created automatically."""
        f = tmp_path / "out.csv"
        f.write_bytes(b"data")
        assert not (tmp_path / "reproducibility").exists()
        write_checksums([f], tmp_path)
        assert (tmp_path / "reproducibility").exists()

    def test_format_filename_only_by_default(self, tmp_path):
        """Default (no anchor): line is '<hash>  <filename>'."""
        f = tmp_path / "masks.tif"
        f.write_bytes(b"pixels")
        write_checksums([f], tmp_path)
        line = (tmp_path / "reproducibility" / "checksums.sha256").read_text().splitlines()[0]
        assert line == f"{sha256_file(f)}  {f.name}"

    def test_format_relative_path_with_anchor(self, tmp_path):
        """With anchor, line uses path relative to anchor."""
        sub = tmp_path / "figures"
        sub.mkdir()
        f = sub / "plot.png"
        f.write_bytes(b"png")
        write_checksums([f], tmp_path, anchor=tmp_path)
        line = (tmp_path / "reproducibility" / "checksums.sha256").read_text().splitlines()[0]
        assert line == f"{sha256_file(f)}  figures/plot.png"

    def test_multiple_files_produce_multiple_lines(self, tmp_path):
        """Each file gets its own line."""
        paths = []
        for name in ("a.tif", "b.csv", "c.npy"):
            p = tmp_path / name
            p.write_bytes(name.encode())
            paths.append(p)
        write_checksums(paths, tmp_path)
        lines = (tmp_path / "reproducibility" / "checksums.sha256").read_text().splitlines()
        assert len(lines) == 3

    def test_skips_missing_files(self, tmp_path):
        """Files that don't exist are silently skipped."""
        real = tmp_path / "real.csv"
        real.write_bytes(b"x")
        ghost = tmp_path / "ghost.tif"
        write_checksums([real, ghost], tmp_path)
        text = (tmp_path / "reproducibility" / "checksums.sha256").read_text()
        assert "real.csv" in text
        assert "ghost.tif" not in text

    def test_digest_matches_sha256_file(self, tmp_path):
        """Digest written matches sha256_file from commons."""
        f = tmp_path / "verify.bin"
        f.write_bytes(b"clawbio")
        write_checksums([f], tmp_path)
        written = (tmp_path / "reproducibility" / "checksums.sha256").read_text().strip()
        assert written.split("  ")[0] == sha256_file(f)

    def test_empty_list_produces_empty_file(self, tmp_path):
        """Empty path list writes an empty checksums file without error."""
        write_checksums([], tmp_path)
        assert (tmp_path / "reproducibility" / "checksums.sha256").read_text() == ""


# ---------------------------------------------------------------------------
# TestWriteEnvironmentYml
# ---------------------------------------------------------------------------


class TestWriteEnvironmentYml:
    def test_creates_environment_yml(self, tmp_path):
        """write_environment_yml creates reproducibility/environment.yml."""
        write_environment_yml(tmp_path, "clawbio-test", ["numpy", "scipy"])
        assert (tmp_path / "reproducibility" / "environment.yml").exists()

    def test_returns_path(self, tmp_path):
        """Returns the path of the written environment.yml."""
        result = write_environment_yml(tmp_path, "clawbio-test", ["numpy"])
        assert result == tmp_path / "reproducibility" / "environment.yml"

    def test_creates_reproducibility_dir_if_missing(self, tmp_path):
        """reproducibility/ is created automatically."""
        assert not (tmp_path / "reproducibility").exists()
        write_environment_yml(tmp_path, "clawbio-test", ["numpy"])
        assert (tmp_path / "reproducibility").exists()

    def test_name_appears_in_file(self, tmp_path):
        """The env name is written as 'name: <env_name>'."""
        write_environment_yml(tmp_path, "clawbio-cell-detection", ["numpy"])
        text = (tmp_path / "reproducibility" / "environment.yml").read_text()
        assert "name: clawbio-cell-detection" in text

    def test_pip_deps_appear_in_file(self, tmp_path):
        """Each pip dependency appears in the file."""
        write_environment_yml(tmp_path, "clawbio-test", ["cellpose>=4.0", "tifffile"])
        text = (tmp_path / "reproducibility" / "environment.yml").read_text()
        assert "cellpose>=4.0" in text
        assert "tifffile" in text

    def test_channels_present(self, tmp_path):
        """Standard conda channels are included."""
        write_environment_yml(tmp_path, "clawbio-test", ["numpy"])
        text = (tmp_path / "reproducibility" / "environment.yml").read_text()
        assert "conda-forge" in text

    def test_conda_deps_separate_from_pip(self, tmp_path):
        """conda_deps kwarg lists packages outside the pip block."""
        write_environment_yml(tmp_path, "clawbio-test", ["cellpose>=4.0"],
                              conda_deps=["numpy"])
        text = (tmp_path / "reproducibility" / "environment.yml").read_text()
        assert "numpy" in text

    def test_empty_pip_deps_produces_valid_yaml(self, tmp_path):
        """Empty pip_deps must not emit 'pip: null' — should omit the pip block."""
        import yaml
        write_environment_yml(tmp_path, "clawbio-test", pip_deps=[])
        text = (tmp_path / "reproducibility" / "environment.yml").read_text()
        parsed = yaml.safe_load(text)
        deps = parsed["dependencies"]
        for item in deps:
            if isinstance(item, dict):
                assert item.get("pip") is not None, "pip key must not be null"

    def test_python_version_not_duplicated_when_in_conda_deps(self, tmp_path):
        """python= in conda_deps must not produce a duplicate python= line."""
        write_environment_yml(tmp_path, "clawbio-test", ["cellpose"],
                              conda_deps=["python=3.11", "numpy"],
                              python_version="3.11")
        text = (tmp_path / "reproducibility" / "environment.yml").read_text()
        assert text.count("python=3.11") == 1


# ---------------------------------------------------------------------------
# TestWriteCommandsSh
# ---------------------------------------------------------------------------


class TestWriteCommandsSh:
    def test_creates_commands_sh(self, tmp_path):
        """write_commands_sh creates reproducibility/commands.sh."""
        write_commands_sh(tmp_path, "python skill.py --demo")
        assert (tmp_path / "reproducibility" / "commands.sh").exists()

    def test_returns_path(self, tmp_path):
        """Returns the path of the written commands.sh."""
        result = write_commands_sh(tmp_path, "python skill.py --demo")
        assert result == tmp_path / "reproducibility" / "commands.sh"

    def test_creates_reproducibility_dir_if_missing(self, tmp_path):
        """reproducibility/ is created automatically."""
        assert not (tmp_path / "reproducibility").exists()
        write_commands_sh(tmp_path, "python skill.py")
        assert (tmp_path / "reproducibility").exists()

    def test_command_appears_in_file(self, tmp_path):
        """The command string appears verbatim in the file."""
        cmd = "python skills/cell-detection/cell_detection.py --demo --output /tmp/out"
        write_commands_sh(tmp_path, cmd)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert cmd in text

    def test_has_shebang(self, tmp_path):
        """File starts with a bash shebang."""
        write_commands_sh(tmp_path, "python skill.py")
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert text.startswith("#!/")

    def test_is_executable_bash(self, tmp_path):
        """Shebang targets bash or env bash."""
        write_commands_sh(tmp_path, "python skill.py")
        first_line = (tmp_path / "reproducibility" / "commands.sh").read_text().splitlines()[0]
        assert "bash" in first_line

    def test_multiline_command(self, tmp_path):
        """Multi-line commands are written intact."""
        cmd = "python skill.py \\\n  --input data.csv \\\n  --output /tmp/out"
        write_commands_sh(tmp_path, cmd)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert cmd in text

    def test_file_is_executable(self, tmp_path):
        """commands.sh must have the executable bit set."""
        import stat
        write_commands_sh(tmp_path, "python skill.py")
        mode = (tmp_path / "reproducibility" / "commands.sh").stat().st_mode
        assert mode & stat.S_IXUSR, "owner execute bit not set"


# ---------------------------------------------------------------------------
# TestWritePortableCommandsSh
# ---------------------------------------------------------------------------


class TestWritePortableCommandsSh:
    def test_creates_commands_sh(self, tmp_path):
        """write_portable_commands_sh creates reproducibility/commands.sh."""
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=tmp_path)
        assert (tmp_path / "reproducibility" / "commands.sh").exists()

    def test_returns_path(self, tmp_path):
        """Returns the path of the written commands.sh."""
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        result = write_portable_commands_sh(tmp_path, command, repo_root=tmp_path)
        assert result == tmp_path / "reproducibility" / "commands.sh"

    def test_creates_reproducibility_dir_if_missing(self, tmp_path):
        """reproducibility/ is created automatically."""
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        assert not (tmp_path / "reproducibility").exists()
        write_portable_commands_sh(tmp_path, command, repo_root=tmp_path)
        assert (tmp_path / "reproducibility").exists()

    def test_contains_portable_wrapper_variables(self, tmp_path):
        """Portable commands.sh defines SCRIPT_DIR, OUTPUT_DIR, and REPO_ROOT."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "cell-detection").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=repo_root / "skills" / "cell-detection" / "cell_detection.py",
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '_clawbio_resolve_script' in text
        assert 'SCRIPT_DIR="$(cd "$(dirname "$(_clawbio_resolve_script "${BASH_SOURCE[0]}")")" && pwd)"' in text
        assert 'OUTPUT_DIR="${CLAWBIO_OUTPUT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"' in text
        assert 'REPO_ROOT="${CLAWBIO_REPO_ROOT:-$(' in text
        assert 'find_repo_root "$OUTPUT_DIR"' in text
        assert 'find_repo_root_nearby "$OUTPUT_DIR"' in text
        assert 'find_repo_root "$PWD"' in text
        assert 'find_repo_root_nearby "$PWD"' in text

    def test_renders_script_via_repo_root(self, tmp_path):
        """Skill script path is rendered through $REPO_ROOT."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "cell-detection").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '"${CLAWBIO_PYTHON:-python3}" \\\n  "$REPO_ROOT/skills/cell-detection/cell_detection.py"' in text

    def test_renders_output_dir_via_output_dir_variable(self, tmp_path):
        """Output arguments are rendered through $OUTPUT_DIR."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "cell-detection").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        output_dir = tmp_path / "run"
        output_dir.mkdir()
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--output", ReproPath(output_dir, anchor="output_dir")],
        )
        write_portable_commands_sh(output_dir, command, repo_root=repo_root)
        text = (output_dir / "reproducibility" / "commands.sh").read_text()
        assert '--output \\\n  "$OUTPUT_DIR"' in text
        assert str(output_dir) not in text

    def test_quotes_literal_arguments_with_spaces(self, tmp_path):
        """Literal arguments containing spaces are shell-quoted safely."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "lit-synthesizer").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/lit-synthesizer/lit_synthesizer.py"),
            args=["--query", "type 2 diabetes", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "'type 2 diabetes'" in text

    def test_renders_repo_root_anchored_input(self, tmp_path):
        """Inputs inside the repo are rendered relative to $REPO_ROOT."""
        repo_root = tmp_path / "repo"
        input_path = repo_root / "examples" / "demo.fastq.gz"
        input_path.parent.mkdir(parents=True)
        input_path.write_text("demo")
        (repo_root / "skills" / "seq-wrangler").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/seq-wrangler/seq_wrangler.py"),
            args=["--input", ReproPath(input_path, anchor="repo_root"), "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '"$REPO_ROOT/examples/demo.fastq.gz"' in text

    def test_preserves_external_paths_and_adds_warning(self, tmp_path):
        """External paths are preserved and documented explicitly."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "cell-detection").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--input", ReproPath("/tmp/input file.tif", anchor="external"), "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "# External paths" in text
        assert "# NOTE: external path captured at bundle generation time: /tmp/input file.tif" in text
        assert "'/tmp/input file.tif'" in text

    def test_preserves_relative_external_paths_verbatim(self, tmp_path):
        """Relative external paths must not be rebound to repo_root."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "cell-detection").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--input", ReproPath("../data/input file.tif", anchor="external")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '"$REPO_ROOT/../data/input file.tif"' not in text
        assert "'../data/input file.tif'" in text

    def test_accepts_repo_root_relative_paths(self, tmp_path):
        """Relative repo_root-anchored paths are kept relative to $REPO_ROOT."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "protocols-io").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/protocols-io/protocols_io.py"),
            args=["--input", ReproPath("examples/demo.txt", anchor="repo_root"), "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '"$REPO_ROOT/examples/demo.txt"' in text

    def test_rejects_repo_root_anchored_path_outside_repo(self, tmp_path):
        """Absolute repo_root-anchored paths outside the repo raise ValueError."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "cell-detection").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--input", ReproPath("/tmp/outside.fastq.gz", anchor="repo_root")],
        )
        with pytest.raises(ValueError, match="anchor='repo_root'"):
            write_portable_commands_sh(tmp_path, command, repo_root=repo_root)

    def test_rejects_script_path_outside_repo(self, tmp_path):
        """Skill script paths outside repo_root raise ValueError."""
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        with pytest.raises(ValueError, match="script_path must be inside repo_root"):
            write_portable_commands_sh(
                tmp_path,
                ReproCommand(script_path=Path("/tmp/not-in-repo.py"), args=[]),
                repo_root=repo_root,
            )

    def test_file_is_executable(self, tmp_path):
        """write_portable_commands_sh must set the owner execute bit."""
        import stat
        command = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        p = write_portable_commands_sh(tmp_path, command, repo_root=tmp_path)
        mode = p.stat().st_mode
        assert mode & stat.S_IXUSR, "owner execute bit not set on portable commands.sh"

    def test_args_coerced_to_tuple(self, tmp_path):
        """ReproCommand coerces list args to tuple for true immutability."""
        cmd = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo"],
        )
        assert isinstance(cmd.args, tuple), "args must be a tuple, not a list"
        # Confirm the tuple is immutable
        with pytest.raises(AttributeError):
            cmd.args += ("extra",)  # type: ignore[misc]

    def test_preflight_coerced_to_tuple(self, tmp_path):
        """ReproCommand coerces list preflight to tuple for true immutability."""
        cmd = ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=[],
            preflight=["python3 --version || true"],
        )
        assert isinstance(cmd.preflight, tuple), "preflight must be a tuple, not a list"

    def test_python3_used_in_replay_command(self, tmp_path):
        """commands.sh uses python3 (via CLAWBIO_PYTHON default) not bare 'python'."""
        command = ReproCommand(
            script_path=Path("skills/ukb-navigator/ukb_navigator.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=tmp_path)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "python3" in text or "CLAWBIO_PYTHON" in text
        # Must not use bare 'python ' as the interpreter token
        import re
        assert not re.search(r"^\bpython\b", text, re.MULTILINE), (
            "commands.sh should not use bare 'python' as interpreter"
        )

    def test_writes_preflight_and_comment(self, tmp_path):
        """Comment and preflight commands are included in the wrapper."""
        repo_root = tmp_path / "repo"
        (repo_root / "skills" / "multiqc-reporter").mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("")
        command = ReproCommand(
            script_path=Path("skills/multiqc-reporter/multiqc_reporter.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
            comment="Reproduce this bundle",
            preflight=["python --version || true", "multiqc --version || true"],
        )
        write_portable_commands_sh(tmp_path, command, repo_root=repo_root)
        text = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "# Reproduce this bundle" in text
        assert "# Preflight" in text
        assert "python --version || true" in text
        assert "multiqc --version || true" in text

    def test_executes_from_different_working_directory_with_repo_override(self, tmp_path):
        """Generated wrapper runs correctly from another cwd when CLAWBIO_REPO_ROOT is set."""
        repo_root = tmp_path / "repo"
        script_dir = repo_root / "skills" / "demo-skill"
        script_dir.mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("", encoding="utf-8")

        input_path = repo_root / "examples" / "demo input.txt"
        input_path.parent.mkdir(parents=True)
        input_path.write_text("demo", encoding="utf-8")

        script_path = script_dir / "demo.py"
        script_path.write_text(
            "\n".join(
                [
                    "from __future__ import annotations",
                    "",
                    "import argparse",
                    "import json",
                    "from pathlib import Path",
                    "",
                    "parser = argparse.ArgumentParser()",
                    'parser.add_argument("--message", required=True)',
                    'parser.add_argument("--input", required=True)',
                    'parser.add_argument("--output", required=True)',
                    "args = parser.parse_args()",
                    "",
                    "output_dir = Path(args.output)",
                    "output_dir.mkdir(parents=True, exist_ok=True)",
                    '(output_dir / "result.json").write_text(',
                    "    json.dumps(",
                    "        {",
                    '            "message": args.message,',
                    '            "input": args.input,',
                    '            "output": args.output,',
                    '            "cwd": str(Path.cwd()),',
                    "        },",
                    "        indent=2,",
                    "    ),",
                    '    encoding="utf-8",',
                    ")",
                ]
            ),
            encoding="utf-8",
        )

        output_dir = tmp_path / "portable bundle"
        output_dir.mkdir()
        command = ReproCommand(
            script_path=Path("skills/demo-skill/demo.py"),
            args=[
                "--message",
                "hello world",
                "--input",
                ReproPath(input_path, anchor="repo_root"),
                "--output",
                ReproPath(output_dir, anchor="output_dir"),
            ],
        )
        commands_path = write_portable_commands_sh(output_dir, command, repo_root=repo_root)

        run_cwd = tmp_path / "somewhere else"
        run_cwd.mkdir()
        env = os.environ.copy()
        env["CLAWBIO_REPO_ROOT"] = str(repo_root)
        subprocess.run(
            ["bash", str(commands_path)],
            cwd=run_cwd,
            env=env,
            check=True,
        )

        result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
        assert result["message"] == "hello world"
        assert result["input"] == str(input_path)
        assert result["output"] == str(output_dir)
        assert result["cwd"] == str(run_cwd)

    def test_executes_from_different_working_directory_without_repo_override(self, tmp_path):
        """Generated wrapper can discover the repo from the caller cwd when bundle lives outside the repo."""
        repo_root = tmp_path / "repo"
        script_dir = repo_root / "skills" / "demo-skill"
        script_dir.mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("", encoding="utf-8")

        script_path = script_dir / "demo.py"
        script_path.write_text(
            "\n".join(
                [
                    "from __future__ import annotations",
                    "",
                    "import argparse",
                    "from pathlib import Path",
                    "",
                    "parser = argparse.ArgumentParser()",
                    'parser.add_argument("--output", required=True)',
                    "args = parser.parse_args()",
                    "output_dir = Path(args.output)",
                    "output_dir.mkdir(parents=True, exist_ok=True)",
                    '(output_dir / "ok.txt").write_text("ok", encoding="utf-8")',
                ]
            ),
            encoding="utf-8",
        )

        output_dir = tmp_path / "outside-repo-output"
        output_dir.mkdir()
        commands_path = write_portable_commands_sh(
            output_dir,
            ReproCommand(
                script_path=Path("skills/demo-skill/demo.py"),
                args=["--output", ReproPath(output_dir, anchor="output_dir")],
            ),
            repo_root=repo_root,
        )

        subprocess.run(
            ["bash", str(commands_path)],
            cwd=repo_root,
            env=os.environ.copy(),
            check=True,
        )

        assert (output_dir / "ok.txt").read_text(encoding="utf-8") == "ok"

    def test_executes_from_external_bundle_with_sibling_repo_clone(self, tmp_path):
        """Wrapper discovers a nearby sibling ClawBio clone when bundle and cwd are both external."""
        workspace_root = tmp_path / "workspace"
        repo_root = workspace_root / "ClawBio"
        script_dir = repo_root / "skills" / "demo-skill"
        script_dir.mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("", encoding="utf-8")

        script_path = script_dir / "demo.py"
        script_path.write_text(
            "\n".join(
                [
                    "from __future__ import annotations",
                    "",
                    "import argparse",
                    "from pathlib import Path",
                    "",
                    "parser = argparse.ArgumentParser()",
                    'parser.add_argument("--output", required=True)',
                    "args = parser.parse_args()",
                    "output_dir = Path(args.output)",
                    "output_dir.mkdir(parents=True, exist_ok=True)",
                    '(output_dir / "ok.txt").write_text("ok", encoding="utf-8")',
                ]
            ),
            encoding="utf-8",
        )

        output_dir = workspace_root / "Drafts" / "outside-repo-output"
        output_dir.mkdir(parents=True)
        commands_path = write_portable_commands_sh(
            output_dir,
            ReproCommand(
                script_path=Path("skills/demo-skill/demo.py"),
                args=["--output", ReproPath(output_dir, anchor="output_dir")],
            ),
            repo_root=repo_root,
        )

        run_cwd = workspace_root / "Drafts" / "replay-cwd"
        run_cwd.mkdir(parents=True)
        subprocess.run(
            ["bash", str(commands_path)],
            cwd=run_cwd,
            env=os.environ.copy(),
            check=True,
        )

        assert (output_dir / "ok.txt").read_text(encoding="utf-8") == "ok"

    def test_executes_correctly_when_run_via_symlink(self, tmp_path):
        """Wrapper resolves symlinks so OUTPUT_DIR points to the real bundle, not the symlink location."""
        repo_root = tmp_path / "repo"
        script_dir = repo_root / "skills" / "demo-skill"
        script_dir.mkdir(parents=True)
        (repo_root / "clawbio.py").write_text("", encoding="utf-8")

        script_path = script_dir / "demo.py"
        script_path.write_text(
            "\n".join(
                [
                    "import argparse",
                    "from pathlib import Path",
                    "p = argparse.ArgumentParser()",
                    'p.add_argument("--output")',
                    "args = p.parse_args()",
                    "Path(args.output).mkdir(parents=True, exist_ok=True)",
                    '(Path(args.output) / "ok.txt").write_text("ok", encoding="utf-8")',
                ]
            ),
            encoding="utf-8",
        )

        output_dir = tmp_path / "bundle output"
        output_dir.mkdir()
        commands_path = write_portable_commands_sh(
            output_dir,
            ReproCommand(
                script_path=Path("skills/demo-skill/demo.py"),
                args=["--output", ReproPath(output_dir, anchor="output_dir")],
            ),
            repo_root=repo_root,
        )

        # Symlink the script to a completely different directory
        symlink_dir = tmp_path / "somewhere else"
        symlink_dir.mkdir()
        symlink_path = symlink_dir / "run.sh"
        symlink_path.symlink_to(commands_path)

        env = os.environ.copy()
        env["CLAWBIO_REPO_ROOT"] = str(repo_root)
        subprocess.run(
            ["bash", str(symlink_path)],
            cwd="/tmp",
            env=env,
            check=True,
        )

        # Output must land in the real bundle dir, not the symlink's directory
        assert (output_dir / "ok.txt").read_text(encoding="utf-8") == "ok"
        assert not (symlink_dir / "ok.txt").exists(), "output landed in symlink dir instead of bundle"


class TestWriteReplayMd:
    def _make_command(self, tmp_path):
        return ReproCommand(
            script_path=Path("skills/cell-detection/cell_detection.py"),
            args=["--demo", "--output", ReproPath(tmp_path, anchor="output_dir")],
        )

    def test_creates_replay_md(self, tmp_path):
        write_portable_commands_sh(tmp_path, self._make_command(tmp_path), repo_root=tmp_path)
        assert (tmp_path / "reproducibility" / "REPLAY.md").exists()

    def test_replay_md_contains_clawbio_repo_root(self, tmp_path):
        write_portable_commands_sh(tmp_path, self._make_command(tmp_path), repo_root=tmp_path)
        text = (tmp_path / "reproducibility" / "REPLAY.md").read_text()
        assert "CLAWBIO_REPO_ROOT" in text

    def test_replay_md_contains_clawbio_output_dir(self, tmp_path):
        write_portable_commands_sh(tmp_path, self._make_command(tmp_path), repo_root=tmp_path)
        text = (tmp_path / "reproducibility" / "REPLAY.md").read_text()
        assert "CLAWBIO_OUTPUT_DIR" in text

    def test_replay_md_contains_commands_sh_reference(self, tmp_path):
        write_portable_commands_sh(tmp_path, self._make_command(tmp_path), repo_root=tmp_path)
        text = (tmp_path / "reproducibility" / "REPLAY.md").read_text()
        assert "commands.sh" in text
