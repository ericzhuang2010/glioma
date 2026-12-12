"""Try the scripts with fake data and check a few things that could go wrong."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from glioma_regulatory.benchmark import evaluate
from glioma_regulatory.matrix import build_from_get, build_from_records
from glioma_regulatory.paired import compare, load_cube

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def demo(tmp_path):
    output = tmp_path / "demo"
    subprocess.run([sys.executable, str(ROOT / "examples/make_demo.py"), "--output", str(output)], check=True)
    return output


def test_selected_focus_reduction_and_invalid_genes(demo, tmp_path):
    output = tmp_path / "matrix.npz"
    build_from_records(demo / "records.npz", output)
    with np.load(output) as matrix, np.load(demo / "records.npz") as records:
        expected = np.abs(records["jacobian"][:, 100, :-1] * records["model_input"][:, 100, :-1])
        np.testing.assert_allclose(matrix["regulatory_strength"][:2], expected, rtol=1e-6)
        assert np.isnan(matrix["regulatory_strength"][2]).all()
        np.testing.assert_array_equal(matrix["gene_valid"], [True, True, False])
    with pytest.raises(FileExistsError):
        build_from_records(demo / "records.npz", output)


def test_get_batches(demo, tmp_path):
    torch = pytest.importorskip("torch")

    class FakeGET:
        # Just enough of GET to check the matrix code without loading a model.
        training = False

        def interpret_transient_step(self, batch, focus, strands):
            assert focus == 100
            assert strands.tolist() == [0, 1]
            return {"input": torch.ones((2, 200, 3)), "jacobian": torch.full((2, 200, 3), -2.0),
                    "prediction": torch.ones(2), "observation": torch.ones(2)}

    batch = {"gene_id": ["g1", "g2"], "strand": torch.tensor([0, 1])}
    output = tmp_path / "direct.npz"
    build_from_get(FakeGET(), [batch], ["g1", "g2", "g3"], ["m1", "m2", "Accessibility"], output)
    with np.load(output) as matrix:
        np.testing.assert_array_equal(matrix["regulatory_strength"][:2], np.full((2, 2), 2))
        assert not matrix["gene_valid"][2]
    with pytest.raises(ValueError, match="more than one"):
        build_from_get(FakeGET(), [batch, batch], ["g1", "g2"], ["m1", "m2", "Accessibility"], tmp_path / "bad.npz")


def test_pairing_missing_gene_and_axis_rejection(demo, tmp_path):
    first = demo / "demo_0_Malignant.npz"
    with np.load(first) as matrix:
        fields = dict(matrix)
    fields["regulatory_strength"][0] = np.nan
    fields["gene_valid"][0] = False
    # This gene now has only 4 pairs, so it should get left out.
    np.savez(first, **fields)
    output = tmp_path / "paired"
    compare(demo / "views.tsv", "Malignant", "Oligodendrocyte", output)
    coverage = pd.read_csv(output / "coverage.tsv", sep="\t")
    assert coverage.loc[0, "n_complete_pairs"] == 4
    assert not coverage.loc[0, "included"]
    result = pd.read_csv(output / "results.tsv.gz", sep="\t")
    assert len(result) == 159 * 6
    assert (result.n_complete_pairs == 5).all()
    fields["motif_names"] = fields["motif_names"][::-1]
    np.savez(first, **fields)
    with pytest.raises(ValueError, match="ordered"):
        load_cube(demo / "views.tsv", "Malignant", "Oligodendrocyte")


def test_benchmark_shared_panel_and_paired_bootstrap(demo, tmp_path):
    source = demo / "benchmark.tsv"
    frame = pd.read_csv(source, sep="\t")
    # Identical predictions should give a difference of zero on every draw.
    frame["scarlink_prediction_mean"] = frame["get_prediction_primary"]
    frame.loc[0, "archr_gene_score"] = np.nan
    frame.to_csv(source, sep="\t", index=False)
    output = tmp_path / "benchmark"
    evaluate(source, output, replicates=30, seed=7)
    metrics = pd.read_csv(output / "metrics.tsv", sep="\t")
    assert (metrics.n_genes == 159).all()
    intervals = pd.read_csv(output / "bootstrap_intervals.tsv", sep="\t").set_index("quantity")
    assert intervals.loc["GET_minus_SCARlink", ["estimate", "lower_95", "upper_95"]].eq(0).all()
    assert json.loads((output / "analysis.json").read_text())["excluded_genes"] == 1
    frame["get_prediction_primary"] = 1
    frame.to_csv(source, sep="\t", index=False)
    evaluate(source, tmp_path / "constant", methods=["GET", "ArchR"], replicates=3)
    constant = pd.read_csv(tmp_path / "constant/bootstrap_intervals.tsv", sep="\t").set_index("quantity")
    assert constant.loc["GET_spearman", "finite_replicates"] == 0


def test_edger_direction_and_fractional_count_rejection(demo, tmp_path):
    if not shutil.which("Rscript"):
        pytest.skip("Rscript unavailable")
    check = subprocess.run(["Rscript", "--vanilla", "-e",
                            'quit(status=if(requireNamespace("edgeR",quietly=TRUE) && requireNamespace("statmod",quietly=TRUE)) 0 else 1)'])
    if check.returncode:
        pytest.skip("edgeR/statmod unavailable")
    command = ["Rscript", "--vanilla", str(ROOT / "deg.R"), str(demo / "counts.tsv"), str(demo / "samples.tsv")]
    forward = tmp_path / "forward"
    reverse = tmp_path / "reverse"
    subprocess.run([*command, str(forward), "Malignant", "Oligodendrocyte"], check=True, capture_output=True)
    subprocess.run([*command, str(reverse), "Oligodendrocyte", "Malignant"], check=True, capture_output=True)
    a = pd.read_csv(forward / "deg.tsv", sep="\t").set_index("gene_id")
    b = pd.read_csv(reverse / "deg.tsv", sep="\t").set_index("gene_id").loc[a.index]
    # Swapping the cell types should flip logFC but keep the same p-values.
    np.testing.assert_allclose(a.logFC, -b.logFC, atol=1e-8)
    np.testing.assert_allclose(a.PValue, b.PValue, atol=1e-8)
    assert a.loc[[f"demo_gene_{i:03d}" for i in range(40)], "logFC"].median() > 0
    counts = pd.read_csv(demo / "counts.tsv", sep="\t")
    counts[counts.columns[1]] = counts[counts.columns[1]].astype(float)
    counts.iloc[0, 1] = 1.5
    counts.to_csv(demo / "counts.tsv", sep="\t", index=False)
    process = subprocess.run([*command, str(tmp_path / "bad"), "Malignant", "Oligodendrocyte"], capture_output=True, text=True)
    assert process.returncode != 0 and "integers" in process.stderr
