"""Compare the two cell types, matching samples from the same patient."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .matrix import string_axis
from .statistics import (
    MODERATED_STATUS_LABELS, STATUS_LABELS, global_bh, normalize_complete_pairs,
    paired_test_statistics, run_moderated_tests,
)


def load_cube(manifest_path, tested, reference):
    path = Path(manifest_path).resolve()
    manifest = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"patient_id", "cell_type", "matrix"}
    if not required <= set(manifest) or manifest.empty:
        raise ValueError(f"Manifest requires {sorted(required)} and at least one pair")
    if any(manifest[column].str.strip().eq("").any() for column in required):
        raise ValueError("Manifest fields must be nonempty")
    if tested == reference or set(manifest.cell_type) != {tested, reference}:
        raise ValueError("Manifest must contain exactly the tested and reference cell types")
    if manifest.duplicated(["patient_id", "cell_type"]).any():
        raise ValueError("Duplicate patient/cell-type view")
    patients = sorted(manifest.patient_id.unique())
    if not 5 <= len(patients) <= 10 or len(manifest) != 2 * len(patients):
        raise ValueError("Expected 5..10 patients, with exactly two matched views per patient")
    resolved = [(path.parent / value).resolve() for value in manifest.matrix]
    if len(set(resolved)) != len(resolved):
        raise ValueError("A matrix file may appear only once in the manifest")
    genes = motifs = raw = None
    patient_index = {patient: i for i, patient in enumerate(patients)}
    for row, matrix_path in zip(manifest.itertuples(index=False), resolved):
        with np.load(matrix_path, allow_pickle=False) as matrix:
            current_genes = string_axis(matrix["gene_ids"], "gene_ids")
            current_motifs = string_axis(matrix["motif_names"], "motif_names")
            if genes is None:
                genes, motifs = current_genes, current_motifs
                # order here is gene, cell type, patient, motif
                raw = np.full((len(genes), 2, len(patients), len(motifs)), np.nan)
            if not np.array_equal(genes, current_genes) or not np.array_equal(motifs, current_motifs):
                raise ValueError("All matrices must use the same ordered gene and motif axes")
            values = np.asarray(matrix["regulatory_strength"], dtype=float)
            valid = np.asarray(matrix["gene_valid"])
            if values.shape != (len(genes), len(motifs)) or valid.shape != (len(genes),) or valid.dtype != bool:
                raise ValueError("Invalid matrix or gene_valid shape/type")
            if not np.isfinite(values[valid]).all() or np.any(values[valid] < 0) or not np.isnan(values[~valid]).all():
                raise ValueError("Valid rows must be finite nonnegative; invalid rows must be all NaN")
            raw[:, 0 if row.cell_type == tested else 1, patient_index[row.patient_id], :] = values
    complete = np.isfinite(raw).all(axis=(1, 3))
    return genes, motifs, patients, raw, complete


def compare(manifest, tested, reference, output, minimum_pairs=5, exact_pairs=None,
            moderated=False, minimum_prior_genes=100, rscript="Rscript"):
    genes, motifs, patients, raw, complete = load_cube(manifest, tested, reference)
    if not 5 <= minimum_pairs <= len(patients):
        raise ValueError("minimum_pairs must be between five and the cohort size")
    if exact_pairs is not None and not minimum_pairs <= exact_pairs <= len(patients):
        raise ValueError("exact_pairs must be within the requested pair-count range")
    # A gene with 8 pairs still uses all 8 when the cutoff is 5.
    eligible = complete.sum(axis=1) >= minimum_pairs
    if exact_pairs is not None:
        eligible &= complete.sum(axis=1) == exact_pairs
    selected = np.flatnonzero(eligible)
    if not len(selected):
        raise ValueError("No genes meet the complete-pair threshold")
    normalized = normalize_complete_pairs(raw[selected], complete[selected])
    differences = normalized[:, 0] - normalized[:, 1]
    results = paired_test_statistics(differences, complete[selected], minimum_pairs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "differences.npy", differences)
    pd.DataFrame({"gene_id": genes, "n_complete_pairs": complete.sum(axis=1),
                  "included": eligible}).to_csv(output / "coverage.tsv", sep="\t", index=False)
    if moderated:
        paths = run_moderated_tests(differences, np.arange(len(selected)), output / "moderated",
                                    minimum_prior_genes=minimum_prior_genes, rscript=rscript)
        results.update({field: np.load(path) for field, path in paths.items() if path.suffix == ".npy"})
    columns = {
        "gene_id": np.repeat(genes[selected], len(motifs)),
        "motif": np.tile(motifs, len(selected)),
    }
    for method in ("wilcoxon", "paired_t", "moderated"):
        # seperate BH correction for each test
        if f"{method}_p" in results:
            results[f"{method}_q"], _ = global_bh(results[f"{method}_p"])
    for field, values in results.items():
        if field.endswith("_status"):
            labels = MODERATED_STATUS_LABELS if field == "moderated_status" else STATUS_LABELS
            columns[field] = [labels[int(value)] for value in values.ravel()]
        else:
            columns[field] = values.ravel()
    pd.DataFrame(columns).to_csv(output / "results.tsv.gz", sep="\t", index=False)
    import json
    (output / "analysis.json").write_text(json.dumps({
        "contrast": f"{tested} - {reference}", "patients": patients,
        "minimum_pairs": minimum_pairs, "exact_pairs": exact_pairs,
        "genes": len(selected), "motifs": len(motifs), "moderated": moderated,
        "bh_family": "all retained genes x motifs, separately for each method and threshold",
        "normalization": "joint per-gene quantile normalization across all complete views",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--tested", default="Malignant")
    parser.add_argument("--reference", default="Oligodendrocyte")
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-pairs", type=int, default=5)
    parser.add_argument("--exact-pairs", type=int)
    parser.add_argument("--moderated", action="store_true", help="Also run limma (needs R and statmod)")
    parser.add_argument("--minimum-prior-genes", type=int, default=100)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    compare(**vars(args))


if __name__ == "__main__":
    main()
