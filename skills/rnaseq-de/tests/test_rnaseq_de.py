import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from rnaseq_de import (
    align_and_validate,
    compute_qc,
    de_simple,
    filter_low_counts,
    load_counts,
    load_metadata,
    parse_contrast,
    parse_formula_terms,
    run_analysis,
    repro_command_for_bundle,
    write_repro_files,
)
from clawbio.common.reproducibility import ReproPath


HERE = Path(__file__).resolve().parent.parent
DEMO_COUNTS = HERE / "examples" / "demo_counts.csv"
DEMO_META = HERE / "examples" / "demo_metadata.csv"
PSEUDO_COUNTS = HERE / "tests" / "fixtures" / "pseudobulk_counts.csv"
PSEUDO_META = HERE / "tests" / "fixtures" / "pseudobulk_metadata.csv"


def test_formula_parsing():
    terms = parse_formula_terms("~ batch + condition")
    assert terms == ["batch", "condition"]


def test_contrast_parsing():
    factor, numerator, denominator = parse_contrast("condition,treated,control")
    assert factor == "condition"
    assert numerator == "treated"
    assert denominator == "control"


def test_loaders_and_alignment():
    counts = load_counts(DEMO_COUNTS)
    metadata = load_metadata(DEMO_META)
    counts, metadata = align_and_validate(
        counts,
        metadata,
        formula_terms=["batch", "condition"],
        factor="condition",
        numerator="treated",
        denominator="control",
    )
    assert counts.shape == (10, 6)
    assert metadata.shape[0] == 6


def test_qc_and_filtering():
    counts = load_counts(DEMO_COUNTS)
    qc = compute_qc(counts)
    assert {"sample_id", "library_size", "detected_genes"}.issubset(set(qc.columns))
    filtered = filter_low_counts(counts, min_count=10, min_samples=2)
    assert filtered.shape[0] <= counts.shape[0]
    assert filtered.shape[0] >= 2


def test_de_simple_detects_direction():
    counts = load_counts(DEMO_COUNTS)
    metadata = load_metadata(DEMO_META)
    results = de_simple(
        counts,
        metadata,
        factor="condition",
        numerator="treated",
        denominator="control",
    )
    by_gene = results.set_index("gene")
    assert by_gene.loc["GeneA", "log2FoldChange"] > 1.0
    assert by_gene.loc["GeneB", "log2FoldChange"] < -1.0


def test_run_analysis_writes_outputs(tmp_path):
    out_dir = tmp_path / "rnaseq_demo"
    result = run_analysis(
        counts_path=DEMO_COUNTS,
        metadata_path=DEMO_META,
        formula="~ batch + condition",
        contrast="condition,treated,control",
        output_dir=out_dir,
        backend="simple",
    )
    assert result["samples"] == 6
    assert (out_dir / "report.md").exists()
    assert (out_dir / "tables" / "de_results.csv").exists()
    assert (out_dir / "figures" / "pca.png").exists()
    assert (out_dir / "figures" / "volcano.png").exists()
    assert (out_dir / "reproducibility" / "checksums.sha256").exists()
    assert (out_dir / "result.json").exists()


def test_run_analysis_pseudobulk_fixture(tmp_path):
    out_dir = tmp_path / "rnaseq_pseudobulk"
    result = run_analysis(
        counts_path=PSEUDO_COUNTS,
        metadata_path=PSEUDO_META,
        formula="~ cell_type + condition",
        contrast="condition,treated,control",
        output_dir=out_dir,
        backend="simple",
    )
    de_df = pd.read_csv(out_dir / "tables" / "de_results.csv")
    assert result["samples"] == 8
    assert result["genes_post"] >= 2
    assert (out_dir / "figures" / "pca.png").exists()
    assert (out_dir / "tables" / "de_results.csv").exists()
    assert {"gene", "log2FoldChange", "padj"}.issubset(set(de_df.columns))
    assert de_df.shape[0] >= 2


def test_result_json_contains_summary(tmp_path):
    out_dir = tmp_path / "rnaseq_result_json"
    run_analysis(
        counts_path=DEMO_COUNTS,
        metadata_path=DEMO_META,
        formula="~ batch + condition",
        contrast="condition,treated,control",
        output_dir=out_dir,
        backend="simple",
    )
    result_data = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result_data["skill"] == "rnaseq"
    assert result_data["summary"]["samples"] == 6
    assert result_data["summary"]["contrast"] == "condition,treated,control"


def test_pydeseq2_reports_lfc_shrinkage(tmp_path):
    pytest.importorskip("pydeseq2")
    out_dir = tmp_path / "rnaseq_pydeseq2"
    run_analysis(
        counts_path=DEMO_COUNTS,
        metadata_path=DEMO_META,
        formula="~ batch + condition",
        contrast="condition,treated,control",
        output_dir=out_dir,
        backend="pydeseq2",
    )
    result_data = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result_data["summary"]["backend_used"] == "pydeseq2"
    assert result_data["summary"]["lfc_shrinkage_applied"] is True
    assert result_data["summary"]["lfc_shrinkage_coeff"].startswith("condition[")


# ---------------------------------------------------------------------------
# Reproducibility bundle
# ---------------------------------------------------------------------------


class TestReproCommandForBundle:
    def test_script_path_is_repo_relative(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", tmp_path / "counts.csv", tmp_path / "meta.csv",
            "~ condition", "condition,treated,control", "auto",
        )
        assert cmd.script_path == Path("skills/rnaseq-de/rnaseq_de.py")

    def test_counts_is_external_anchored(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", tmp_path / "counts.csv", tmp_path / "meta.csv",
            "~ condition", "condition,treated,control", "auto",
        )
        idx = cmd.args.index("--counts") + 1
        assert isinstance(cmd.args[idx], ReproPath)
        assert cmd.args[idx].anchor == "external"

    def test_metadata_is_external_anchored(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", tmp_path / "counts.csv", tmp_path / "meta.csv",
            "~ condition", "condition,treated,control", "auto",
        )
        idx = cmd.args.index("--metadata") + 1
        assert isinstance(cmd.args[idx], ReproPath)
        assert cmd.args[idx].anchor == "external"

    def test_output_is_output_dir_anchored(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", tmp_path / "counts.csv", tmp_path / "meta.csv",
            "~ condition", "condition,treated,control", "auto",
        )
        idx = cmd.args.index("--output") + 1
        assert isinstance(cmd.args[idx], ReproPath)
        assert cmd.args[idx].anchor == "output_dir"

    def test_non_default_filtering_params_are_serialized(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", tmp_path / "counts.csv", tmp_path / "meta.csv",
            "~ condition", "condition,treated,control", "auto",
            min_count=25, min_samples=4,
        )
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert flat[flat.index("--min-count") + 1] == "25"
        assert flat[flat.index("--min-samples") + 1] == "4"


class TestWriteReproFiles:
    def _write(self, tmp_path):
        out = tmp_path / "run"
        out.mkdir()
        (tmp_path / "counts.csv").write_text("gene,s1\nTP53,10\n")
        (tmp_path / "meta.csv").write_text("sample,condition\ns1,treated\n")
        write_repro_files(
            out, tmp_path / "counts.csv", tmp_path / "meta.csv",
            "~ condition", "condition,treated,control", "auto",
        )
        return out

    def test_creates_commands_sh(self, tmp_path):
        out = self._write(tmp_path)
        assert (out / "reproducibility" / "commands.sh").exists()

    def test_script_invoked_via_repo_root(self, tmp_path):
        out = self._write(tmp_path)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert '"$REPO_ROOT/skills/rnaseq-de/rnaseq_de.py"' in cmd
        assert "python rnaseq_de.py" not in cmd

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

    def test_external_inputs_annotated(self, tmp_path):
        out = self._write(tmp_path)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert "# NOTE: external path" in cmd

    def test_non_default_filtering_params_written(self, tmp_path):
        out = tmp_path / "run"
        out.mkdir()
        (tmp_path / "counts.csv").write_text("gene,s1\nTP53,10\n")
        (tmp_path / "meta.csv").write_text("sample,condition\ns1,treated\n")
        write_repro_files(
            out,
            tmp_path / "counts.csv",
            tmp_path / "meta.csv",
            "~ condition",
            "condition,treated,control",
            "auto",
            min_count=25,
            min_samples=4,
        )
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert "--min-count \\\n  25 \\" in cmd
        assert "--min-samples \\\n  4 \\" in cmd

    def test_demo_mode_uses_demo_flag(self, tmp_path):
        out = tmp_path / "run"
        out.mkdir()
        write_repro_files(out, None, None, "", "", "auto", demo=True)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert "--demo" in cmd

    def test_demo_mode_no_hardcoded_paths(self, tmp_path):
        out = tmp_path / "run"
        out.mkdir()
        write_repro_files(out, None, None, "", "", "auto", demo=True)
        cmd = (out / "reproducibility" / "commands.sh").read_text()
        assert "--counts" not in cmd
        assert "--metadata" not in cmd

    def test_checksums_do_not_embed_absolute_input_paths(self, tmp_path):
        out = self._write(tmp_path)
        text = (out / "reproducibility" / "checksums.sha256").read_text()
        counts_path = tmp_path / "counts.csv"
        metadata_path = tmp_path / "meta.csv"
        assert str(counts_path.resolve()) not in text
        assert str(metadata_path.resolve()) not in text
        assert f"external/{counts_path.name}" in text
        assert f"external/{metadata_path.name}" in text


class TestReproCommandForBundleDemo:
    def test_demo_flag_present(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", None, None, "", "", "auto", demo=True,
        )
        assert "--demo" in cmd.args

    def test_demo_no_counts_metadata(self, tmp_path):
        cmd = repro_command_for_bundle(
            tmp_path / "out", None, None, "", "", "auto", demo=True,
        )
        flat = [a for a in cmd.args if isinstance(a, str)]
        assert "--counts" not in flat
        assert "--metadata" not in flat
