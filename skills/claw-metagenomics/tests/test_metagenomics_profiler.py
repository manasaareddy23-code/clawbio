"""
test_metagenomics_profiler.py — Reproducibility bundle tests for the Metagenomics Profiler
============================================================================================
Tests verify that write_reproducibility_bundle() and repro_command_for_bundle()
produce a portable commands.sh that does not embed absolute paths and correctly
uses $REPO_ROOT / $OUTPUT_DIR anchors.

All tests run offline — no bioinformatics tools required.
"""

from __future__ import annotations

import argparse
import stat
import sys
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_DIR))

import metagenomics_profiler  # noqa: E402
from metagenomics_profiler import (  # noqa: E402
    DEFAULT_READ_LENGTH,
    repro_command_for_bundle,
    write_reproducibility_bundle,
)
from clawbio.common.reproducibility import ReproPath  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _demo_args() -> argparse.Namespace:
    return argparse.Namespace(demo=True)


def _full_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        r1=str(tmp_path / "sample_R1.fastq.gz"),
        r2=str(tmp_path / "sample_R2.fastq.gz"),
        input=None,
        skip_functional=False,
        kraken2_db=str(tmp_path / "kraken2_db"),
        humann_db=None,
        read_length=DEFAULT_READ_LENGTH,
        demo=False,
    )


# ---------------------------------------------------------------------------
# repro_command_for_bundle
# ---------------------------------------------------------------------------


class TestReproCommandForBundle:
    def test_script_path_is_repo_relative(self, tmp_path):
        """script_path points to the metagenomics skill, repo-relative."""
        cmd = repro_command_for_bundle(tmp_path / "out", args=_demo_args(), is_demo=True)
        assert cmd.script_path == Path("skills/claw-metagenomics/metagenomics_profiler.py")

    def test_demo_mode_includes_demo_flag(self, tmp_path):
        """Demo mode emits --demo and no file-based flags."""
        cmd = repro_command_for_bundle(tmp_path / "out", args=_demo_args(), is_demo=True)
        assert "--demo" in cmd.args
        assert "--r1" not in cmd.args
        assert "--r2" not in cmd.args
        assert "--input" not in cmd.args

    def test_demo_mode_output_is_output_dir_anchored(self, tmp_path):
        """--output token is a ReproPath with anchor='output_dir'."""
        out = tmp_path / "out"
        cmd = repro_command_for_bundle(out, args=_demo_args(), is_demo=True)
        output_arg = cmd.args[-1]
        assert isinstance(output_arg, ReproPath)
        assert output_arg.anchor == "output_dir"

    def test_r1_r2_are_external_anchored(self, tmp_path):
        """r1 and r2 file paths are marked as anchor='external'."""
        cmd = repro_command_for_bundle(
            tmp_path / "out", args=_full_args(tmp_path), is_demo=False
        )
        r1_idx = cmd.args.index("--r1") + 1
        r2_idx = cmd.args.index("--r2") + 1
        assert isinstance(cmd.args[r1_idx], ReproPath)
        assert cmd.args[r1_idx].anchor == "external"
        assert isinstance(cmd.args[r2_idx], ReproPath)
        assert cmd.args[r2_idx].anchor == "external"

    def test_kraken2_db_is_external_anchored(self, tmp_path):
        """--kraken2-db path is marked as anchor='external'."""
        cmd = repro_command_for_bundle(
            tmp_path / "out", args=_full_args(tmp_path), is_demo=False
        )
        db_idx = cmd.args.index("--kraken2-db") + 1
        assert isinstance(cmd.args[db_idx], ReproPath)
        assert cmd.args[db_idx].anchor == "external"

    def test_skip_functional_flag_included(self, tmp_path):
        """--skip-functional is emitted when the flag is set."""
        args = argparse.Namespace(
            r1=None, r2=None, input=None,
            skip_functional=True,
            kraken2_db=None, humann_db=None,
            read_length=DEFAULT_READ_LENGTH,
            demo=False,
        )
        cmd = repro_command_for_bundle(tmp_path / "out", args=args, is_demo=False)
        assert "--skip-functional" in cmd.args

    def test_non_default_read_length_included(self, tmp_path):
        """--read-length is emitted only when it differs from the default."""
        args = argparse.Namespace(
            r1=None, r2=None, input=None,
            skip_functional=False,
            kraken2_db=None, humann_db=None,
            read_length=75,
            demo=False,
        )
        cmd = repro_command_for_bundle(tmp_path / "out", args=args, is_demo=False)
        assert "--read-length" in cmd.args
        assert "75" in cmd.args

    def test_default_read_length_omitted(self, tmp_path):
        """--read-length is omitted when it equals the default."""
        cmd = repro_command_for_bundle(
            tmp_path / "out", args=_full_args(tmp_path), is_demo=False
        )
        assert "--read-length" not in cmd.args

    def test_preflight_contains_all_tool_checks(self, tmp_path):
        """preflight includes version checks for all four pipeline tools."""
        cmd = repro_command_for_bundle(tmp_path / "out", args=_demo_args(), is_demo=True)
        combined = "\n".join(cmd.preflight)
        assert "kraken2" in combined
        assert "bracken" in combined
        assert "rgi" in combined
        assert "humann" in combined

    def test_comment_is_set(self, tmp_path):
        """The ReproCommand carries a human-readable comment."""
        cmd = repro_command_for_bundle(tmp_path / "out", args=_demo_args(), is_demo=True)
        assert cmd.comment is not None
        assert len(cmd.comment) > 0


# ---------------------------------------------------------------------------
# write_reproducibility_bundle — commands.sh
# ---------------------------------------------------------------------------


class TestWriteReproducibilityBundleCommands:
    def _write_demo(self, tmp_path: Path) -> Path:
        out = tmp_path / "run"
        out.mkdir()
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        return out / "reproducibility" / "commands.sh"

    def test_creates_commands_sh(self, tmp_path):
        """write_reproducibility_bundle creates commands.sh."""
        cmd_path = self._write_demo(tmp_path)
        assert cmd_path.exists()

    def test_commands_sh_is_executable(self, tmp_path):
        """commands.sh is marked executable."""
        cmd_path = self._write_demo(tmp_path)
        assert cmd_path.stat().st_mode & stat.S_IXUSR

    def test_script_invoked_via_repo_root(self, tmp_path):
        """The skill script is invoked as $REPO_ROOT/... not a bare name."""
        cmd = self._write_demo(tmp_path).read_text()
        assert '"$REPO_ROOT/skills/claw-metagenomics/metagenomics_profiler.py"' in cmd
        assert "python metagenomics_profiler.py" not in cmd

    def test_portable_header_script_dir(self, tmp_path):
        """commands.sh derives SCRIPT_DIR from BASH_SOURCE."""
        cmd = self._write_demo(tmp_path).read_text()
        assert '_clawbio_resolve_script' in cmd

    def test_portable_header_output_dir(self, tmp_path):
        """commands.sh derives OUTPUT_DIR from SCRIPT_DIR."""
        cmd = self._write_demo(tmp_path).read_text()
        assert 'OUTPUT_DIR="${CLAWBIO_OUTPUT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"' in cmd

    def test_portable_header_repo_root(self, tmp_path):
        """commands.sh sets REPO_ROOT with CLAWBIO_REPO_ROOT override support."""
        cmd = self._write_demo(tmp_path).read_text()
        assert 'REPO_ROOT="${CLAWBIO_REPO_ROOT:-$(' in cmd
        assert 'find_repo_root "$OUTPUT_DIR"' in cmd
        assert 'find_repo_root "$PWD"' in cmd

    def test_output_rendered_as_output_dir(self, tmp_path):
        """--output is rendered as "$OUTPUT_DIR", not an absolute path."""
        out = tmp_path / "run"
        out.mkdir()
        cmd_text = (out / "reproducibility" / "commands.sh") if False else None
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert '"$OUTPUT_DIR"' in cmd
        assert str(out.resolve()) not in cmd

    def test_demo_flag_present_in_commands(self, tmp_path):
        """Demo mode emits --demo in commands.sh."""
        cmd = self._write_demo(tmp_path).read_text()
        assert "--demo" in cmd
        assert "--r1" not in cmd

    def test_external_inputs_annotated(self, tmp_path):
        """External input paths trigger a NOTE comment in commands.sh."""
        out = tmp_path / "run"
        out.mkdir()
        args = argparse.Namespace(
            r1=str(tmp_path / "sample_R1.fastq.gz"),
            r2=None, input=None,
            skip_functional=False,
            kraken2_db=None, humann_db=None,
            read_length=DEFAULT_READ_LENGTH,
            demo=False,
        )
        write_reproducibility_bundle(out, input_files=[], args=args, is_demo=False)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert "# NOTE: external path" in cmd
        assert str(tmp_path / "sample_R1.fastq.gz") in cmd

    def test_preflight_tool_checks_in_commands(self, tmp_path):
        """commands.sh includes preflight version checks for pipeline tools."""
        cmd = self._write_demo(tmp_path).read_text()
        assert "kraken2" in cmd
        assert "bracken" in cmd
        assert "rgi" in cmd
        assert "humann" in cmd

    def test_no_hardcoded_timestamp_path(self, tmp_path):
        """commands.sh must not embed a hardcoded generation timestamp path."""
        cmd = self._write_demo(tmp_path).read_text()
        assert "Generated:" not in cmd


# ---------------------------------------------------------------------------
# write_reproducibility_bundle — environment.yml and checksums
# ---------------------------------------------------------------------------


class TestWriteReproducibilityBundleArtifacts:
    def test_creates_environment_yml(self, tmp_path):
        """Bundle writes environment.yml alongside commands.sh."""
        out = tmp_path / "run"
        out.mkdir()
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        assert (out / "reproducibility" / "environment.yml").exists()

    def test_environment_yml_has_bioconda_channel(self, tmp_path):
        """environment.yml declares bioconda as a required channel."""
        out = tmp_path / "run"
        out.mkdir()
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        env = (out / "reproducibility" / "environment.yml").read_text()
        assert "bioconda" in env
        assert "clawbio-metagenomics" in env

    def test_environment_yml_lists_core_tools(self, tmp_path):
        """environment.yml includes kraken2, bracken, rgi, and humann."""
        out = tmp_path / "run"
        out.mkdir()
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        env = (out / "reproducibility" / "environment.yml").read_text()
        assert "kraken2" in env
        assert "bracken" in env
        assert "rgi" in env
        assert "humann" in env

    def test_creates_checksums_file(self, tmp_path):
        """Bundle writes checksums.sha256."""
        out = tmp_path / "run"
        out.mkdir()
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        assert (out / "reproducibility" / "checksums.sha256").exists()

    def test_checksums_includes_existing_output_files(self, tmp_path):
        """Output files that exist are checksummed."""
        out = tmp_path / "run"
        out.mkdir()
        report = out / "report.md"
        report.write_text("# Demo report\n")
        write_reproducibility_bundle(out, input_files=[], args=_demo_args(), is_demo=True)
        chk = (out / "reproducibility" / "checksums.sha256").read_text()
        assert "report.md" in chk

    def test_checksums_demo_input_annotated(self, tmp_path):
        """Non-existent demo input files appear as a comment in checksums."""
        out = tmp_path / "run"
        out.mkdir()
        missing = tmp_path / "sample_R1.fastq.gz"
        write_reproducibility_bundle(
            out, input_files=[missing], args=_demo_args(), is_demo=True
        )
        chk = (out / "reproducibility" / "checksums.sha256").read_text()
        assert "sample_R1.fastq.gz" in chk
