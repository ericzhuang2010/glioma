"""Small examples to check the stats, plus comparisons with scipy and limma."""
from __future__ import annotations

import itertools
import json
import shutil
import subprocess

import numpy as np
import pytest
from scipy import stats

from glioma_regulatory import statistics as core


def has_limma():
    return shutil.which("Rscript") is not None and subprocess.run(
        ["Rscript", "--vanilla", "-e",
         'quit(status=if(requireNamespace("limma",quietly=TRUE) && requireNamespace("statmod",quietly=TRUE)) 0 else 1)'],
        capture_output=True,
    ).returncode == 0


HAS_LIMMA = has_limma()


def independent_exact(row):
    values = np.asarray(row)
    values = values[np.isfinite(values) & (values != 0)]
    if not len(values):
        return 1.0
    ranks = stats.rankdata(np.abs(values))
    observed = min(ranks[values > 0].sum(), ranks[values < 0].sum())
    null = []
    for signs in itertools.product((False, True), repeat=len(values)):
        total = ranks[np.asarray(signs)].sum()
        null.append(min(total, ranks.sum() - total))
    return np.mean(np.asarray(null) <= observed)


def test_quantile_ties_and_missing_pairs_use_all_valid_views():
    raw = np.zeros((2, 2, 3, 4), dtype=np.float32)
    raw[0] = [[[0, 0, 2, 4], [1, 4, 7, 10], [2, 3, 9, 11]],
              [[0, 2, 2, 8], [2, 5, 6, 13], [3, 4, 10, 15]]]
    raw[1] = raw[0]
    mask = np.asarray([[True, False, True], [True, True, True]])
    actual = core.normalize_complete_pairs(raw, mask)
    assert actual.dtype == np.float64
    assert np.isnan(actual[0, :, 1]).all()
    assert actual[0, 0, 0, 0] == actual[0, 0, 0, 1]  # these were both zero before normalization
    assert actual[0, 0, 0, 0] > 0  # zero scores aren't missing data
    matrix = raw[0][:, mask[0], :].reshape(4, 4).T.astype(float)
    reference = np.sort(matrix, axis=0).mean(axis=1)
    expected = np.empty_like(matrix)
    for column in range(4):
        for value in np.unique(matrix[:, column]):
            tied_rows = np.flatnonzero(np.sort(matrix[:, column]) == value)
            expected[matrix[:, column] == value, column] = reference[tied_rows].mean()
    np.testing.assert_array_equal(actual[0][:, mask[0], :].reshape(4, 4).T, expected)
    assert not np.array_equal(actual[0, :, 0], actual[1, :, 0])


def test_nonfinite_complete_pair_rejected_but_missing_payload_ignored():
    raw = np.ones((1, 2, 5, 3))
    raw[0, 0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        core.normalize_complete_pairs(raw, np.ones((1, 5), dtype=bool))
    mask = np.ones((1, 5), dtype=bool)
    mask[0, 1] = False
    assert np.isnan(core.normalize_complete_pairs(raw, mask)[0, :, 1]).all()


def test_exact_signed_ranks_ties_zeros_and_five_pair_floor():
    rows = np.asarray([[1, 1, -2, 0, 3, np.nan, np.nan, np.nan, np.nan, np.nan],
                       [1, 2, 3, 4, 5, np.nan, np.nan, np.nan, np.nan, np.nan],
                       [0] * 10,
                       [1, -1, -1, 1, 2, -2, 3, -3, 4, 4]], dtype=float)
    actual = core.exact_signed_rank_rows(rows)
    for row, pvalue in zip(rows, actual["wilcoxon_p"]):
        assert pvalue == independent_exact(row)
    assert actual["wilcoxon_p"][1] == 0.0625
    assert actual["wilcoxon_p"][2] == 1


def test_paired_t_matches_independent_scipy_with_variable_missingness():
    rng = np.random.default_rng(7)
    D = rng.normal(size=(8, 10, 3))
    mask = np.ones((8, 10), dtype=bool)
    for gene in range(6):
        mask[gene, 5 + gene:] = False
    result = core.paired_test_statistics(D, mask)
    for gene, motif in itertools.product(range(8), range(3)):
        row = D[gene, mask[gene], motif]
        reference = stats.ttest_1samp(row, 0)
        np.testing.assert_allclose(result["paired_t_statistic"][gene, motif], reference.statistic, rtol=1e-13)
        np.testing.assert_allclose(result["paired_t_p"][gene, motif], reference.pvalue, rtol=1e-13)
        interval = reference.confidence_interval()
        np.testing.assert_allclose(result["paired_t_ci_low"][gene, motif], interval.low, rtol=1e-13)
        np.testing.assert_allclose(result["paired_t_ci_high"][gene, motif], interval.high, rtol=1e-13)
        assert result["paired_t_df"][gene, motif] == len(row) - 1


def test_constant_and_zero_differences():
    D = np.asarray([[0] * 10, [2] * 10, [0, 1, 0, 0, 2, -1, 0, -2, 0, 0]], dtype=float)[:, :, None]
    result = core.paired_test_statistics(D, np.ones((3, 10), dtype=bool))
    assert result["paired_t_p"][0, 0] == 1
    assert result["paired_t_status"][0, 0] == 1
    assert np.isnan(result["paired_t_statistic"][0, 0])
    assert np.isnan(result["paired_t_ci_low"][0, 0])
    assert np.isnan(result["paired_t_p"][1, 0])
    assert result["paired_t_status"][1, 0] == 2
    assert result["wilcoxon_p"][1, 0] == 2 / 1024
    assert result["n_complete_pairs"][2, 0] == 10
    assert result["n_nonzero_differences"][2, 0] == 4
    assert result["paired_t_status"][2, 0] == 0


def test_bh_keeps_not_estimable_edges_in_full_denominator():
    raw = np.asarray([0.01, 0.02, np.nan, 0.5])
    adjusted, bookkeeping = core.global_bh(raw)
    np.testing.assert_allclose(adjusted, [0.04, 0.04, 1, 2 / 3])
    np.testing.assert_array_equal(bookkeeping, [0.01, 0.02, 1, 0.5])
    assert np.isnan(raw[2])
    reduced, _ = core.global_bh(raw[:2])
    assert np.all(reduced < adjusted[:2])


def test_exact_nonbinary_constants_are_not_rounded_into_tiny_positive_variance():
    differences = np.full((6, 10, 2), 0.1)
    mask = np.zeros((6, 10), dtype=bool)
    for index, count in enumerate(range(5, 11)):
        mask[index, :count] = True
        # motif 2 is very close to constant, but not exactly
        differences[index, 0, 1] = np.nextafter(0.1, 1)
    result = core.paired_test_statistics(differences, mask)
    assert np.all(result["paired_t_status"][:, 0] == 2)
    assert np.isnan(result["paired_t_p"][:, 0]).all()
    assert np.all(result["residual_variance"][:, 0] == 0)
    assert np.all(result["paired_t_status"][:, 1] == 0)
    assert np.isfinite(result["paired_t_p"][:, 1]).all()
    assert np.all(result["near_constant"][:, 1])


@pytest.mark.skipif(not HAS_LIMMA, reason="R limma/statmod are unavailable")
def test_real_limma_variable_degrees_and_constant_statuses(tmp_path):
    rng = np.random.default_rng(43)
    D = rng.normal(loc=0.15, scale=np.linspace(0.4, 1.5, 124)[:, None, None], size=(124, 10, 2))
    D[:12, 5:] = np.nan
    D[-2] = 0
    D[-1] = 0.1
    D[-1, 6:] = np.nan
    source = tmp_path / "D.npy"
    np.save(source, D)
    result = core.run_moderated_tests(source, np.arange(len(D)), tmp_path / "fit")
    status = np.load(result["moderated_status"])
    assert np.all(status[:-2] == 0)
    assert np.all(status[-2] == 1)
    assert np.all(status[-1] == 2)
    np.testing.assert_allclose(np.load(result["mean_paired_difference"]), np.nanmean(D, axis=1))
    df = np.load(result["moderated_df_residual"])
    np.testing.assert_array_equal(df[:12], np.full((12, 2), 4))
    np.testing.assert_array_equal(df[12:-1], np.full((111, 2), 9))
    np.testing.assert_array_equal(df[-1], np.full(2, 5))
    p = np.load(result["moderated_p"])
    assert np.isfinite(p[:-1]).all()
    assert np.isnan(p[-1]).all()
    assert np.all(p[-2] == 1)
    prior = np.load(result["moderated_variance_prior"])
    posterior = np.load(result["moderated_variance_posterior"])
    assert np.all(prior[:-2] > 0) and np.all(posterior[:-2] > 0)
    # Work out the p-values again from limma's variance and degrees of freedom.
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(posterior / np.isfinite(D).sum(axis=1))
        t = np.nanmean(D, axis=1) / se
    expected = 2 * stats.t.sf(np.abs(t), np.load(result["moderated_df_total"]))
    np.testing.assert_allclose(p[:-2], expected[:-2], rtol=1e-10)
    reused = core.run_moderated_tests(source, np.arange(len(D)), tmp_path / "fit")
    assert reused == result
    with pytest.raises(ValueError, match="differ"):
        core.run_moderated_tests(source, np.arange(len(D) - 1), tmp_path / "fit")
    versions = json.loads(result["versions"].read_text())
    assert versions["robust"] and not versions["trend"]


@pytest.mark.skipif(not HAS_LIMMA, reason="R limma/statmod are unavailable")
def test_unsupported_prior_does_not_substitute_a_t_test(tmp_path):
    D = np.random.default_rng(3).normal(size=(12, 10, 1))
    D[-1] = 0
    result = core.run_moderated_tests(D, np.arange(12), tmp_path)
    status = np.load(result["moderated_status"])
    assert np.all(status[:-1] == 3)
    assert status[-1, 0] == 1
    p = np.load(result["moderated_p"])
    assert np.isnan(p[:-1]).all()
    assert p[-1, 0] == 1
