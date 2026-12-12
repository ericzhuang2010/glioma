"""Check GET, SCARlink and ArchR scores against RNA from held-out cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .matrix import string_axis

MODEL_COLUMNS = {
    "GET": "get_prediction_primary",
    "SCARlink": "scarlink_prediction_mean",
    "ArchR": "archr_gene_score",
}


def correlation(x, y, metric):
    # Correlation isn't defined if every value is the same.
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    function = stats.spearmanr if metric == "spearman" else stats.pearsonr
    return float(function(x, y).statistic)


def evaluate(table, output, methods=("GET", "SCARlink", "ArchR"), replicates=1000, seed=0):
    methods = list(methods)
    if methods.count("GET") != 1 or len(methods) < 2 or len(set(methods)) != len(methods):
        raise ValueError("Select GET and at least one distinct baseline")
    if any(method not in MODEL_COLUMNS for method in methods) or replicates < 1:
        raise ValueError("Unknown method or nonpositive bootstrap replicate count")
    frame = pd.read_csv(table, sep="\t", dtype={"gene_id": str}, keep_default_na=False)
    string_axis(frame["gene_id"].to_numpy(dtype=str), "gene_id")
    columns = ["rna_log10_cpm1", *[MODEL_COLUMNS[method] for method in methods]]
    # Keep genes with data for all the methods so it's a fair comparison.
    numeric = frame[columns].replace({"": np.nan, "NA": np.nan}).astype(float)
    finite = np.isfinite(numeric)
    panel = frame.loc[finite.all(axis=1)].copy()
    if len(panel) < 3:
        raise ValueError("Fewer than three genes are finite in every selected method and truth")
    values = numeric.loc[panel.index].to_numpy()
    truth = values[:, 0]
    estimates = {method: correlation(values[:, i + 1], truth, "spearman")
                 for i, method in enumerate(methods)}
    metrics = []
    for i, method in enumerate(methods):
        for metric in ("spearman", "pearson"):
            metrics.append({"model": method, "metric": metric,
                            "value": correlation(values[:, i + 1], truth, metric),
                            "n_genes": len(panel)})
    rng = np.random.default_rng(seed)
    draws = np.full((replicates, len(methods)), np.nan)
    for replicate in range(replicates):
        # use the same sampled genes for each method in this draw
        index = rng.integers(0, len(panel), len(panel))
        for i, method in enumerate(methods):
            draws[replicate, i] = correlation(values[index, i + 1], truth[index], "spearman")
    intervals = []
    quantities = [(f"{method}_spearman", estimates[method], draws[:, i]) for i, method in enumerate(methods)]
    get_index = methods.index("GET")
    for i, method in enumerate(methods):
        if method != "GET":
            quantities.append((f"GET_minus_{method}", estimates["GET"] - estimates[method],
                               draws[:, get_index] - draws[:, i]))
    for name, estimate, samples in quantities:
        valid = samples[np.isfinite(samples)]
        low, high = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        intervals.append({"quantity": name, "estimate": estimate, "lower_95": low,
                          "upper_95": high, "finite_replicates": len(valid),
                          "requested_replicates": replicates})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    panel.to_csv(output / "common_genes.tsv", sep="\t", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.tsv", sep="\t", index=False)
    pd.DataFrame(intervals).to_csv(output / "bootstrap_intervals.tsv", sep="\t", index=False)
    pd.DataFrame(draws, columns=methods).to_csv(output / "bootstrap_replicates.tsv.gz", sep="\t", index=False)
    (output / "analysis.json").write_text(json.dumps({
        "input_genes": len(frame), "common_genes": len(panel), "seed": seed, "methods": methods,
        "excluded_genes": len(frame) - len(panel),
        "nonfinite_by_column": {column: int((~finite[column]).sum()) for column in columns},
        "bootstrap_unit": "gene; same resampled indices for every method",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", choices=list(MODEL_COLUMNS), default=list(MODEL_COLUMNS))
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
