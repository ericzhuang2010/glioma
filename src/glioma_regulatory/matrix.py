"""Put GET scores into a matrix: genes are rows, motifs are columns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .reducers import GeneMatrix, gradient_times_input, reduce_records


def string_axis(values, name):
    axis = np.asarray(values)
    if axis.ndim != 1 or not len(axis) or axis.dtype.kind not in "US":
        raise ValueError(f"{name} should be a nonempty 1D string array")
    axis = axis.astype(str)
    if np.any(np.char.strip(axis) == "") or len(set(axis)) != len(axis):
        raise ValueError(f"{name} has empty or duplicate entries")
    return axis


def validate_features(feature_names):
    features = string_axis(feature_names, "feature_names")
    if len(features) < 2 or features[-1] != "Accessibility":
        raise ValueError("Last feature must be named Accessibility, after all motifs")
    return features


def write_matrix(output, gene_ids, features, matrix):
    arrays = matrix.arrays()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # "x" makes this stop if the file is already there
    with output.open("xb") as handle:
        np.savez_compressed(
            handle, schema_version=np.array(1), gene_ids=gene_ids,
            motif_names=features[:-1], focus_index=np.array(100), **arrays,
        )


def build_from_records(records_path, output):
    """Read the NPZ after choosing one record per gene."""
    with np.load(records_path, allow_pickle=False) as records:
        genes = string_axis(records["gene_ids"], "gene_ids")
        features = validate_features(records["feature_names"])
        record_genes = string_axis(records["record_gene_ids"], "record_gene_ids")
        inputs, jacobian = records["model_input"], records["jacobian"]
        expected = (len(record_genes), 200, len(features))
        if inputs.shape != expected or jacobian.shape != expected:
            raise ValueError(f"Expected input and selected-output Jacobian shape {expected}")
        if not np.isfinite(inputs).all() or not np.isfinite(jacobian).all():
            raise ValueError("Inputs and Jacobians must be finite")
        lookup = {gene: index for index, gene in enumerate(genes)}
        if not set(record_genes) <= set(genes):
            raise ValueError("Some record gene IDs are missing from gene_ids")
        vectors = reduce_records(gradient_times_input(jacobian, inputs))
        matrix = GeneMatrix(len(genes), len(features) - 1)
        matrix.update(
            [lookup[gene] for gene in record_genes], vectors,
            records["prediction"], records["observation"],
        )
        write_matrix(output, genes, features, matrix)


def build_from_get(model, batches, gene_ids, feature_names, output):
    """Run GET on batches that use the same TSS/peak choices.

    Load the model weights and call model.eval() first. The batches also need
    to be on the right device, with gene_id and strand added to the GET inputs.
    """
    import torch

    genes = string_axis(gene_ids, "gene_ids")
    features = validate_features(feature_names)
    lookup = {gene: index for index, gene in enumerate(genes)}
    matrix = GeneMatrix(len(genes), len(features) - 1)
    if model.training:
        raise ValueError("Call model.eval() before attribution")
    for batch in batches:
        record_genes = string_axis(batch["gene_id"], "batch gene_id")
        if not set(record_genes) <= set(genes):
            raise ValueError("Some batch gene IDs are missing from gene_ids")
        with torch.enable_grad():
            interpreted = model.interpret_transient_step(
                batch, focus=100, strands=batch["strand"].long(),
            )
            expected = (len(record_genes), 200, len(features))
            if tuple(interpreted["input"].shape) != expected:
                raise ValueError(f"Expected GET model input shape {expected}")
            if not all(torch.isfinite(interpreted[key]).all() for key in ("input", "jacobian")):
                raise ValueError("GET returned nonfinite input/Jacobian values")
            vectors = reduce_records(
                gradient_times_input(interpreted["jacobian"], interpreted["input"]),
            ).detach().cpu().numpy()
        matrix.update(
            [lookup[gene] for gene in record_genes], vectors,
            interpreted["prediction"].detach().cpu().numpy(),
            interpreted["observation"].detach().cpu().numpy(),
        )
        del interpreted, vectors
    write_matrix(output, genes, features, matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, help="GET NPZ with one chosen record per gene")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    build_from_records(args.records, args.output)


if __name__ == "__main__":
    main()
