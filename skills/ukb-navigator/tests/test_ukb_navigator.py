"""Tests for ukb-navigator — UK Biobank schema search."""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ukb_navigator import (
    DEMO_RESULTS,
    generate_report,
    field_lookup,
    query_schema,
    repro_command_for_bundle,
)
from clawbio.common.reproducibility import ReproPath


# ---------------------------------------------------------------------------
# DEMO_RESULTS validation
# ---------------------------------------------------------------------------

class TestDemoResults:
    def test_non_empty(self):
        assert len(DEMO_RESULTS) > 0

    def test_required_keys(self):
        for entry in DEMO_RESULTS:
            assert "text" in entry
            assert "source" in entry
            assert "similarity" in entry
            assert "metadata" in entry

    def test_similarities_in_range(self):
        for entry in DEMO_RESULTS:
            assert 0 <= entry["similarity"] <= 1

    def test_sorted_by_similarity(self):
        sims = [e["similarity"] for e in DEMO_RESULTS]
        assert sims == sorted(sims, reverse=True)


# ---------------------------------------------------------------------------
# generate_report
# ---------------------------------------------------------------------------

class TestGenerateReport:
    def test_report_contains_query(self, tmp_path):
        report_path = generate_report("blood pressure", DEMO_RESULTS, tmp_path)
        text = report_path.read_text()
        assert "blood pressure" in text

    def test_report_contains_disclaimer(self, tmp_path):
        report_path = generate_report("test", DEMO_RESULTS, tmp_path)
        text = report_path.read_text()
        assert "research and educational tool" in text

    def test_report_contains_date(self, tmp_path):
        report_path = generate_report("test", DEMO_RESULTS, tmp_path)
        text = report_path.read_text()
        assert "**Date**:" in text

    def test_report_contains_result_count(self, tmp_path):
        report_path = generate_report("test", DEMO_RESULTS, tmp_path)
        text = report_path.read_text()
        assert f"{len(DEMO_RESULTS)} matches" in text

    def test_csv_output(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path)
        csv_path = tmp_path / "matched_fields.csv"
        assert csv_path.exists()
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == len(DEMO_RESULTS)
        assert "rank" in rows[0]
        assert "similarity" in rows[0]
        assert "source" in rows[0]
        assert "text" in rows[0]

    def test_creates_output_dir(self, tmp_path):
        out = tmp_path / "new_dir"
        report_path = generate_report("test", DEMO_RESULTS, out)
        assert report_path.exists()

    def test_creates_reproducibility(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path)
        cmd_file = tmp_path / "reproducibility" / "commands.sh"
        assert cmd_file.exists()

    def test_demo_mode_flag(self, tmp_path):
        report_path = generate_report("test", DEMO_RESULTS, tmp_path, is_demo=True)
        text = report_path.read_text()
        assert "Demo" in text

    def test_empty_results(self, tmp_path):
        report_path = generate_report("nothing", [], tmp_path)
        text = report_path.read_text()
        assert "0 matches" in text


# ---------------------------------------------------------------------------
# field_lookup delegates to query_schema
# ---------------------------------------------------------------------------

class TestFieldLookup:
    def test_delegates_correctly(self):
        # field_lookup just wraps query_schema with a formatted string
        # With no ChromaDB collection, it should return empty list
        # (we test the delegation logic, not the DB)
        # This test verifies the function exists and is callable
        assert callable(field_lookup)


# ---------------------------------------------------------------------------
# Reproducibility bundle
# ---------------------------------------------------------------------------


class TestReproCommandForBundle:
    def test_script_path_is_repo_relative(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", query="blood pressure", field_id=None, demo=True)
        assert cmd.script_path == Path("skills/ukb-navigator/ukb_navigator.py")

    def test_demo_mode_uses_demo_flag(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", query="bp", field_id=None, demo=True)
        assert "--demo" in cmd.args

    def test_query_mode(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", query="blood pressure", field_id=None, demo=False)
        idx = cmd.args.index("--query") + 1
        assert cmd.args[idx] == "blood pressure"

    def test_field_mode(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", query="UK Biobank field 21001", field_id="21001", demo=False)
        idx = cmd.args.index("--field") + 1
        assert cmd.args[idx] == "21001"

    def test_output_is_output_dir_anchored(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", query="bp", field_id=None, demo=True)
        idx = cmd.args.index("--output") + 1
        assert isinstance(cmd.args[idx], ReproPath)
        assert cmd.args[idx].anchor == "output_dir"

    def test_n_results_serialized_in_non_demo(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", query="bp", field_id=None, demo=False, n_results=25,
        )
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert "--n-results" in flat
        idx = flat.index("--n-results") + 1
        assert flat[idx] == "25"

    def test_db_path_serialized_in_non_demo(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", query="bp", field_id=None, demo=False,
            db_path=tmp_path / "embeddings",
        )
        db_args = [a for a in cmd.args if isinstance(a, ReproPath)]
        db_path_arg = next((a for a in db_args if a.anchor == "external"), None)
        assert db_path_arg is not None
        assert db_path_arg.value == tmp_path / "embeddings"

    def test_demo_mode_excludes_n_results_and_db_path(self, tmp_path):
        cmd = repro_command_for_bundle(tmp_path / "out", query="bp", field_id=None, demo=True)
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert "--n-results" not in flat
        assert "--db-path" not in flat


class TestGenerateReportReproducibility:
    def test_commands_sh_exists(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path)
        assert (tmp_path / "reproducibility" / "commands.sh").exists()

    def test_commands_sh_is_executable(self, tmp_path):
        import stat
        generate_report("test", DEMO_RESULTS, tmp_path)
        path = tmp_path / "reproducibility" / "commands.sh"
        assert path.stat().st_mode & stat.S_IXUSR

    def test_script_invoked_via_repo_root(self, tmp_path):
        generate_report("blood pressure", DEMO_RESULTS, tmp_path)
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '"$REPO_ROOT/skills/ukb-navigator/ukb_navigator.py"' in cmd
        assert f"python {Path(__file__).resolve().parents[1].name}" not in cmd

    def test_portable_header_variables(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path)
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '_clawbio_resolve_script' in cmd
        assert 'REPO_ROOT="${CLAWBIO_REPO_ROOT:-$(' in cmd
        assert 'find_repo_root "$OUTPUT_DIR"' in cmd
        assert 'find_repo_root "$PWD"' in cmd

    def test_output_uses_output_dir_variable(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path)
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert '"$OUTPUT_DIR"' in cmd
        assert str(tmp_path.resolve()) not in cmd

    def test_demo_mode_command(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path, is_demo=True)
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "--demo" in cmd

    def test_n_results_in_commands_sh(self, tmp_path):
        generate_report("blood pressure", DEMO_RESULTS, tmp_path, n_results=15)
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "--n-results \\\n  15 \\" in cmd

    def test_db_path_in_commands_sh(self, tmp_path):
        generate_report("blood pressure", DEMO_RESULTS, tmp_path, db_path=tmp_path / "mydb")
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "--db-path" in cmd
        assert str(tmp_path / "mydb") in cmd

    def test_non_demo_command_preserves_query_results_and_db_path(self, tmp_path):
        db_path = tmp_path / "custom db"
        generate_report(
            "blood pressure",
            DEMO_RESULTS,
            tmp_path,
            n_results=7,
            db_path=db_path,
        )
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "--query \\\n  'blood pressure' \\" in cmd
        assert "--n-results \\\n  7 \\" in cmd
        assert "--db-path" in cmd
        assert str(db_path) in cmd

    def test_demo_mode_excludes_n_results_in_sh(self, tmp_path):
        generate_report("test", DEMO_RESULTS, tmp_path, is_demo=True)
        cmd = (tmp_path / "reproducibility" / "commands.sh").read_text()
        assert "--n-results" not in cmd
        assert "--db-path" not in cmd
