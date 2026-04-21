import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyaging")

sys.path.insert(0, str(Path(__file__).parent.parent))

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from methylation_clock import (
    DEFAULT_CLOCKS,
    parse_clock_list,
    repro_command_for_bundle,
    run_analysis,
    write_reproducibility,
)
from clawbio.common.reproducibility import ReproPath


SKILL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SKILL_DIR.parents[1]
FIXTURE = SKILL_DIR / "data" / "GSE139307_small.csv.gz"


def test_parse_clock_list_defaults():
    clocks = parse_clock_list(None)
    assert clocks == DEFAULT_CLOCKS


def test_run_analysis_with_fixture(tmp_path):
    out_dir = tmp_path / "methylation_report"
    result = run_analysis(
        output_dir=out_dir,
        clocks=["Horvath2013"],
        metadata_cols=["gender", "tissue_type", "dataset"],
        imputer_strategy="mean",
        verbose=False,
        input_path=FIXTURE,
        geo_id=None,
    )

    assert result["n_samples"] >= 1
    assert (out_dir / "report.md").exists()
    assert (out_dir / "tables" / "predictions.csv").exists()
    assert (out_dir / "tables" / "prediction_summary.csv").exists()
    assert (out_dir / "tables" / "missing_features.csv").exists()

    predictions = pd.read_csv(out_dir / "tables" / "predictions.csv")
    assert "sample_id" in predictions.columns
    assert any(col.lower() == "horvath2013" for col in predictions.columns)

    report_text = (out_dir / "report.md").read_text()
    assert "ClawBio is a research and educational tool" in report_text


def test_cli_smoke_with_fixture(tmp_path):
    out_dir = tmp_path / "methylation_cli"
    script = SKILL_DIR / "methylation_clock.py"

    cmd = [
        sys.executable,
        str(script),
        "--input",
        str(FIXTURE),
        "--output",
        str(out_dir),
        "--clocks",
        "Horvath2013",
        "--imputer-strategy",
        "mean",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["n_samples"] >= 1
    assert (out_dir / "tables" / "predictions.csv").exists()
    assert (out_dir / "reproducibility" / "checksums.sha256").exists()


# ---------------------------------------------------------------------------
# Reproducibility bundle
# ---------------------------------------------------------------------------

_DEFAULT_REPRO_KWARGS = dict(
    input_path=None,
    geo_id=None,
    demo=True,
    clocks=["Horvath2013"],
    metadata_cols=["gender", "tissue_type"],
    imputer_strategy="knn",
    skip_epicv2_aggregation=False,
)


class TestReproCommandForBundle:
    def test_script_path_is_repo_relative(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", **_DEFAULT_REPRO_KWARGS)
        assert cmd.script_path == Path("skills/methylation-clock/methylation_clock.py")

    def test_demo_mode_uses_demo_flag(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", **_DEFAULT_REPRO_KWARGS)
        assert "--demo" in cmd.args

    def test_demo_mode_no_input_flag(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", **_DEFAULT_REPRO_KWARGS)
        assert "--input" not in cmd.args

    def test_input_is_external_anchored(self, tmp_path):
        kw = {**_DEFAULT_REPRO_KWARGS, "demo": False, "input_path": tmp_path / "data.csv.gz"}
        cmd = repro_command_for_bundle(tmp_path / "out", **kw)
        idx = cmd.args.index("--input") + 1
        assert isinstance(cmd.args[idx], ReproPath)
        assert cmd.args[idx].anchor == "external"

    def test_output_is_output_dir_anchored(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", **_DEFAULT_REPRO_KWARGS)
        idx = cmd.args.index("--output") + 1
        assert isinstance(cmd.args[idx], ReproPath)
        assert cmd.args[idx].anchor == "output_dir"

    def test_clocks_flag_present(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", **_DEFAULT_REPRO_KWARGS)
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert "--clocks" in flat

    def test_skip_flag_absent_by_default(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", **_DEFAULT_REPRO_KWARGS)
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert "--skip-epicv2-aggregation" not in flat

    def test_skip_flag_present_when_set(self, tmp_path):
        kw = {**_DEFAULT_REPRO_KWARGS, "skip_epicv2_aggregation": True}
        cmd = repro_command_for_bundle(tmp_path / "out", **kw)
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert "--skip-epicv2-aggregation" in flat


class TestWriteReproducibility:
    def _write(self, tmp_path):
        out = tmp_path / "run"
        out.mkdir()
        (out / "tables").mkdir()
        (out / "figures").mkdir()
        write_reproducibility(out, **_DEFAULT_REPRO_KWARGS)
        return out

    def test_creates_commands_sh(self, tmp_path):
        out = self._write(tmp_path)
        assert (out / "reproducibility" / "commands.sh").exists()

    def test_commands_sh_is_executable(self, tmp_path):
        import stat
        out = self._write(tmp_path)
        path = out / "reproducibility" / "commands.sh"
        assert path.stat().st_mode & stat.S_IXUSR

    def test_script_invoked_via_repo_root(self, tmp_path):
        out = self._write(tmp_path)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert '"$REPO_ROOT/skills/methylation-clock/methylation_clock.py"' in cmd
        assert "python skills/methylation-clock/methylation_clock.py" not in cmd

    def test_portable_header_variables(self, tmp_path):
        out = self._write(tmp_path)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert '_clawbio_resolve_script' in cmd
        assert 'REPO_ROOT="${CLAWBIO_REPO_ROOT:-$(' in cmd
        assert 'find_repo_root "$OUTPUT_DIR"' in cmd
        assert 'find_repo_root "$PWD"' in cmd

    def test_output_uses_output_dir_variable(self, tmp_path):
        out = self._write(tmp_path)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert '"$OUTPUT_DIR"' in cmd
        assert str(out.resolve()) not in cmd

    def test_creates_environment_yml(self, tmp_path):
        out = self._write(tmp_path)
        assert (out / "reproducibility" / "environment.yml").exists()

    def test_creates_checksums_sha256(self, tmp_path):
        out = self._write(tmp_path)
        assert (out / "reproducibility" / "checksums.sha256").exists()

    def test_external_input_annotated(self, tmp_path):
        out = tmp_path / "run"
        out.mkdir()
        (out / "tables").mkdir()
        (out / "figures").mkdir()
        input_file = tmp_path / "data.csv.gz"
        input_file.write_bytes(b"")
        kw = {**_DEFAULT_REPRO_KWARGS, "demo": False, "input_path": input_file}
        write_reproducibility(out, **kw)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert "# NOTE: external path" in cmd
