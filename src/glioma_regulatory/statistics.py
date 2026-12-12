"""Stats for comparing the two cell types within each patient.

The normalized differences stay the same when the pair cutoff changes.
The limma prior needs to be fitted again for each motif and cutoff though.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import stats


STATUS_LABELS = {0: "ok", 1: "all_zero", 2: "zero_variance", 3: "insufficient_pairs"}
MODERATED_STATUS_LABELS = {
    0: "ok", 1: "all_zero", 2: "zero_variance", 3: "prior_insufficient",
    4: "fit_failed", 5: "invalid_fit",
}
MODERATED_FIELDS = (
    "mean_paired_difference", "moderated_se", "moderated_statistic",
    "moderated_df_residual", "moderated_df_prior", "moderated_df_total",
    "moderated_variance_residual", "moderated_variance_prior",
    "moderated_variance_posterior", "moderated_p", "moderated_ci_low",
    "moderated_ci_high", "moderated_status", "moderated_pool_member",
)


def quantile_normalize_one_matrix(values: np.ndarray) -> np.ndarray:
    """Quantile normalize the columns. Ties get the mean of their reference values."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Quantile-normalization input must be a finite 2D matrix")
    rows, columns = matrix.shape
    if not rows or not columns:
        raise ValueError("Quantile normalization requires nonempty axes")
    order = np.argsort(matrix, axis=0, kind="stable")
    sorted_values = np.take_along_axis(matrix, order, axis=0)
    reference = sorted_values.mean(axis=1, dtype=np.float64)
    output = np.empty_like(matrix)
    # Give tied scores the same value. Use the mean directly here because
    # the reference values can be very different sizes (rounding matters).
    for column in range(columns):
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_values[:, column])) + 1, rows]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            output[order[start:end, column], column] = reference[start:end].mean()
    return output


def normalize_complete_pairs(raw_values: np.ndarray, paired_valid: np.ndarray) -> np.ndarray:
    """Normalize one gene at a time, with both cell types together.

    raw_values has shape [genes, 2, patients, motifs]. Use all complete pairs
    and leave the missing ones as NaN. A score of zero still counts as data.
    """
    raw = np.asarray(raw_values)
    mask = np.asarray(paired_valid, dtype=bool)
    if raw.ndim != 4 or raw.shape[1] != 2 or mask.shape != (raw.shape[0], raw.shape[2]):
        raise ValueError("Expected raw [genes,2,patients,motifs] and mask [genes,patients]")
    output = np.full(raw.shape, np.nan, dtype=np.float64)
    for gene in range(raw.shape[0]):
        n_pairs = int(mask[gene].sum())
        if n_pairs:
            matrix = raw[gene][:, mask[gene], :].reshape(2 * n_pairs, raw.shape[3]).T
            transformed = quantile_normalize_one_matrix(matrix)
            output[gene][:, mask[gene], :] = transformed.T.reshape(2, n_pairs, raw.shape[3])
    return output


@lru_cache(maxsize=4096)
def _signed_rank_cdf(sorted_nonzero_ranks2: tuple[int, ...]) -> np.ndarray:
    """Null CDF for a set of ranks. The ranks are doubled to keep them integers."""
    sums = np.asarray([0], dtype=np.int16)
    for rank in sorted_nonzero_ranks2:
        sums = np.r_[sums, sums + rank]
    total = sum(sorted_nonzero_ranks2)
    minimum = np.minimum(sums, total - sums)
    return np.cumsum(np.bincount(minimum, minlength=total // 2 + 1)) / sums.size


def exact_signed_rank_rows(rows: np.ndarray) -> dict[str, np.ndarray]:
    """Exact Wilcoxon tests with ties, skipping zeros and missing pairs.

    With at most 10 patients we can just try all 2**k sign combinations.
    Reuse the null distribution if another row has the same ranks.
    """
    values = np.asarray(rows, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] > 10 or np.isinf(values).any():
        raise ValueError("Expected finite/NaN edges x at most ten patients")
    nonzero = np.isfinite(values) & (values != 0)
    ranked = stats.rankdata(np.where(nonzero, np.abs(values), np.nan),
                            method="average", axis=1, nan_policy="omit")
    ranks2 = np.where(nonzero, np.nan_to_num(ranked) * 2, 0).astype(np.int16)
    wplus2 = np.where(values > 0, ranks2, 0).sum(axis=1)
    wminus2 = np.where(values < 0, ranks2, 0).sum(axis=1)
    minimum2 = np.minimum(wplus2, wminus2)
    patterns, pattern_index = np.unique(np.sort(ranks2, axis=1), axis=0, return_inverse=True)
    pvalues = np.ones(len(values), dtype=np.float64)
    for index, pattern in enumerate(patterns):
        selected = pattern_index == index
        ranks = tuple(int(value) for value in pattern if value)
        pvalues[selected] = _signed_rank_cdf(ranks)[minimum2[selected]]
    return {
        "wilcoxon_w_plus": wplus2 / 2.0,
        "wilcoxon_w_minus": wminus2 / 2.0,
        "wilcoxon_statistic": minimum2 / 2.0,
        "wilcoxon_p": pvalues,
    }


def paired_test_statistics(differences: np.ndarray, complete_pairs: np.ndarray,
                           minimum_pairs: int = 5) -> dict[str, np.ndarray]:
    """Run the t-test and Wilcoxon using the same patient differences."""
    values = np.asarray(differences, dtype=np.float64)
    mask = np.asarray(complete_pairs, dtype=bool)
    if values.ndim != 3 or mask.shape != values.shape[:2] or values.shape[1] > 10:
        raise ValueError("Expected differences [genes,patients<=10,motifs] and pair mask")
    if not np.isfinite(values[np.broadcast_to(mask[:, :, None], values.shape)]).all():
        raise ValueError("Nonfinite difference in a declared complete patient pair")
    observed = np.where(mask[:, :, None], values, np.nan)
    rows = observed.transpose(0, 2, 1).reshape(-1, values.shape[1])
    shape = values.shape[0], values.shape[2]
    n = np.isfinite(rows).sum(axis=1)
    nonzero = np.isfinite(rows) & (rows != 0)
    positive = (rows > 0).sum(axis=1)
    negative = (rows < 0).sum(axis=1)
    sums = np.nansum(rows, axis=1)
    mean = np.divide(sums, n, out=np.full(len(rows), np.nan), where=n > 0)
    row_min = np.min(np.where(np.isfinite(rows), rows, np.inf), axis=1)
    row_max = np.max(np.where(np.isfinite(rows), rows, -np.inf), axis=1)
    constant = (n > 0) & (row_min == row_max)
    mean[constant] = row_min[constant]
    centered = rows - mean[:, None]
    variance = np.divide(np.nansum(centered ** 2, axis=1), n - 1,
                         out=np.full(len(rows), np.nan), where=n > 1)
    # Even a row of all 0.1s can get a tiny variance from rounding.
    # Set it to zero so we don't get a huge t-statistic for a constant row.
    variance[constant & (n > 1)] = 0
    sd = np.sqrt(variance)
    se = sd / np.sqrt(np.maximum(n, 1))
    eligible = n >= minimum_pairs
    all_zero = ~nonzero.any(axis=1)
    positive_variance = eligible & ~constant & (variance > 0) & np.isfinite(variance)
    t_statistic = np.divide(mean, se, out=np.full(len(rows), np.nan), where=positive_variance)
    pvalue = np.full(len(rows), np.nan)
    pvalue[positive_variance] = 2 * stats.t.sf(np.abs(t_statistic[positive_variance]), n[positive_variance] - 1)
    pvalue[eligible & all_zero] = 1.0
    critical = stats.t.ppf(0.975, np.maximum(n - 1, 1))
    low = np.where(positive_variance, mean - critical * se, np.nan)
    high = np.where(positive_variance, mean + critical * se, np.nan)
    status = np.full(len(rows), 3, dtype=np.int8)
    status[eligible] = 2
    status[positive_variance] = 0
    status[eligible & all_zero] = 1
    wilcoxon = exact_signed_rank_rows(rows)
    wilcoxon["wilcoxon_p"][~eligible] = np.nan
    wilcoxon_status = np.where(eligible, np.where(all_zero, 1, 0), 3).astype(np.int8)
    rank_sum = wilcoxon["wilcoxon_w_plus"] + wilcoxon["wilcoxon_w_minus"]
    median = np.full(len(rows), np.nan)
    present = n > 0
    median[present] = np.nanmedian(rows[present], axis=1)
    result = {
        **wilcoxon, "wilcoxon_status": wilcoxon_status,
        "paired_t_p": pvalue, "paired_t_statistic": t_statistic,
        "paired_t_df": (n - 1).astype(np.int16), "paired_t_se": se,
        "paired_t_ci_low": low, "paired_t_ci_high": high, "paired_t_status": status,
        "mean_paired_difference": mean, "median_paired_difference": median,
        "sd_paired_difference": sd, "residual_variance": variance,
        "n_complete_pairs": n.astype(np.int16),
        "n_nonzero_differences": nonzero.sum(axis=1).astype(np.int16),
        "n_positive": positive.astype(np.int16), "n_negative": negative.astype(np.int16),
        "n_zero": (n - nonzero.sum(axis=1)).astype(np.int16),
        "near_constant": positive_variance & (sd <= np.sqrt(np.finfo(np.float64).eps) * np.nanmax(np.abs(np.where(np.isfinite(rows), rows, 0)), axis=1)),
        "matched_pairs_rank_biserial": np.divide(wilcoxon["wilcoxon_w_plus"] - wilcoxon["wilcoxon_w_minus"], rank_sum,
                                                   out=np.zeros(len(rows)), where=rank_sum > 0),
    }
    return {key: value.reshape(shape) for key, value in result.items()}


def global_bh(pvalues: np.ndarray, estimable: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """BH correction over all genes x motifs. Count undefined tests as p=1.

    Return the q-values and the p-values used in the correction. This doesn't
    change the original p-values. Run it for each method and cutoff separately.
    """
    raw = np.asarray(pvalues, dtype=np.float64)
    finite = np.isfinite(raw)
    if np.isinf(raw).any() or np.any((raw[finite] < 0) | (raw[finite] > 1)):
        raise ValueError("P-values must be NA or finite values within [0,1]")
    if estimable is not None:
        declared = np.asarray(estimable, dtype=bool)
        if declared.shape != raw.shape or np.any(declared & ~finite):
            raise ValueError("Estimable mask must align and refer to finite p-values")
        finite &= declared
    bookkeeping = np.where(finite, raw, 1.0)
    flattened = bookkeeping.ravel()
    order = np.argsort(flattened, kind="stable")
    adjusted = flattened[order] * len(flattened) / np.arange(1, len(flattened) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1)
    return output.reshape(raw.shape), bookkeeping


def _array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode())
    digest.update(contiguous.dtype.str.encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def run_moderated_tests(differences: str | Path | np.ndarray,
                        eligible_gene_indices: np.ndarray, output_dir: str | Path,
                        minimum_prior_genes: int = 100, rscript: str = "Rscript") -> dict[str, Path]:
    """Send the differences to R for robust limma, one motif at a time.

    Input shape: [genes, patients, motifs]. A .npy path lets us read parts of
    the array without loading it all at once. Output is [selected genes, motifs].
    If the run is already done, check the hashes before using those results.
    """
    values = np.load(differences, mmap_mode="r") if isinstance(differences, (str, Path)) else np.asarray(differences)
    selected = np.asarray(eligible_gene_indices, dtype=np.int64)
    if values.ndim != 3 or not len(selected) or selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= values.shape[0]) or len(np.unique(selected)) != len(selected):
        raise ValueError("Invalid differences cube or eligible gene indices")
    if minimum_prior_genes < 2:
        raise ValueError("Moderation support requires at least two genes")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("moderated_gene_id.R")
    version_check = subprocess.run([rscript, "--vanilla", "-e", 'stopifnot(requireNamespace("limma",quietly=TRUE),requireNamespace("statmod",quietly=TRUE));cat(R.version.string,"\\n",as.character(packageVersion("limma")),"\\n",as.character(packageVersion("statmod")),"\\n",sep="")'], capture_output=True, text=True)
    if version_check.returncode:
        raise RuntimeError("Install the R packages limma and statmod to run moderated tests: " + version_check.stderr)
    versions = version_check.stdout.strip().splitlines()
    # Same filename doesn't always mean same data, so hash the values too.
    data_hash = hashlib.sha256()
    for motif in range(values.shape[2]):
        data_hash.update(np.ascontiguousarray(values[selected, :, motif], dtype="<f8").tobytes())
    fingerprint = {"shape": [len(selected), values.shape[1], values.shape[2]],
                   "eligible_indices_sha256": _array_digest(selected),
                   "differences_sha256": data_hash.hexdigest(),
                   "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
                   "python_core_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "minimum_prior_genes": minimum_prior_genes,
                   "robust": True, "trend": False, "winsor_tail_p": [0.05, 0.10],
                   "R": versions[0], "limma": versions[1], "statmod": versions[2]}
    completed = output / "moderation_complete.json"
    paths = {field: output / f"{field}.npy" for field in MODERATED_FIELDS}
    paths.update(diagnostics=output / "motif_prior_diagnostics.tsv", versions=output / "versions.json")
    if completed.exists():
        previous = json.loads(completed.read_text())
        if previous.get("fingerprint") != fingerprint:
            raise ValueError("Moderation inputs or settings differ from this run; use a new output directory")
        if not all(path.exists() for path in paths.values()):
            raise ValueError("Completed moderation output is missing a required file")
        return paths
    temporary = output / "binary_exchange"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    binary_input = temporary / "differences.f64"
    with binary_input.open("wb") as handle:
        for motif in range(values.shape[2]):
            matrix = np.asarray(values[selected, :, motif], dtype="<f8")
            if np.isinf(matrix).any() or np.any(np.isfinite(matrix).sum(axis=1) < 5):
                raise ValueError("Moderation eligible genes require >=5 finite complete differences")
            matrix.tofile(handle)
    command = [rscript, "--vanilla", str(worker), str(binary_input), str(temporary),
               str(len(selected)), str(values.shape[1]), str(values.shape[2]), str(minimum_prior_genes)]
    with (output / "R_worker.log").open("w") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    if process.returncode:
        raise RuntimeError(f"limma worker failed with exit {process.returncode}; see {output / 'R_worker.log'}")
    for field in MODERATED_FIELDS:
        source = np.memmap(temporary / f"{field}.f64", dtype="<f8", mode="r", shape=(values.shape[2], len(selected)))
        dtype = np.int8 if field in ("moderated_status", "moderated_pool_member") else np.float64
        destination = np.lib.format.open_memmap(paths[field], mode="w+", dtype=dtype, shape=(len(selected), values.shape[2]))
        for motif in range(values.shape[2]):
            destination[:, motif] = source[motif]
        destination.flush()
        del destination, source
    shutil.copyfile(temporary / "motif_prior_diagnostics.tsv", paths["diagnostics"])
    paths["versions"].write_text(json.dumps(fingerprint, indent=2, sort_keys=True) + "\n")
    completed.write_text(json.dumps({"status": "PASS", "fingerprint": fingerprint,
                                     "status_labels": MODERATED_STATUS_LABELS,
                                     "outputs": {key: str(path) for key, path in paths.items()}}, indent=2, sort_keys=True) + "\n")
    shutil.rmtree(temporary)
    return paths
