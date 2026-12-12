# Glioma regulatory analysis

This is the code for comparing GET motif scores and gene expression in glioma.
It makes a gene-by-motif matrix, compares cell types from the same patient, and
runs pseudobulk DEG. There is also a script to compare GET with SCARlink and ArchR.
The regulatory tests use stable gene IDs, following the November analysis.

You need prepared GET records or exported scores to start. Training the models
and processing the raw data happen before this part. The model weights aren't
included here either. To try things out without those files, use the fake data
in the demo below.

## Getting started

You'll need Python 3.10 or newer. This runs the demo and the Python tests:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
python examples/make_demo.py --output data/demo

glioma-matrix --records data/demo/records.npz --output results/matrix.npz
glioma-paired --manifest data/demo/views.tsv --output results/paired
glioma-benchmark --table data/demo/benchmark.tsv --output results/benchmark
pytest
```

For DEG and the moderated tests, you'll also need R and these packages:

```r
install.packages(c("BiocManager", "statmod"))
BiocManager::install(c("edgeR", "limma"))
```

```bash
Rscript deg.R data/demo/counts.tsv data/demo/samples.tsv results/deg Malignant Oligodendrocyte
glioma-paired --manifest data/demo/views.tsv --moderated --output results/paired_moderated
```

Use a fresh output path each time you run these commands. The scripts stop if
the output is already there. The demo is just for checking that things run;
its results don't say anything about real glioma samples.

## Making the motif matrix

The score is `abs(input * Jacobian)` at row 100. Drop the last feature
(`Accessibility`) so only motif scores are left. Each chosen gene record gives
one row of the matrix. GET inputs here have 200 regions, and the research model
used 282 motifs plus Accessibility. Smaller motif arrays also work, which helps
when testing with fake data.

`glioma-matrix` reads an NPZ with these fields:

| Field | Contents |
| --- | --- |
| `gene_ids` | Full list of unique stable gene IDs |
| `feature_names` | Motifs in model order, then `Accessibility` |
| `record_gene_ids` | Gene ID for each selected record, with no duplicates |
| `model_input`, `jacobian` | Arrays shaped `[records, 200, features]` |
| `prediction`, `observation` | One value per record |

The Jacobian needs to be for the chosen gene and strand output. Save the IDs as
NumPy string arrays, since the loader doesn't allow pickled objects.
`examples/make_demo.py` shows how to make the file. The saved matrix contains
`gene_ids`, `motif_names`, `regulatory_strength`,
`gene_valid`, `focus_record_count`, `prediction`, `observation`, `focus_index`, and
`schema_version=1`. A gene with no valid record gets a NaN row. Zero would mean
it had a measured score of zero, which is different.

Pick the records before running the script. The November mapping uses GENCODE
transcript windows of `[TSS-300, TSS+300)`. If peaks overlap, pick the one with
the lowest start, then end, then global peak index. For GTF coordinates, the TSS
is start minus one on `+` and end on `-`.

Keep the same chosen peak for every view (a patient and cell type). If that peak
is missing in a view, mark the gene missing there. Don't pick a replacement.
Also check the strand, chromosome boundaries and placement at row 100 while
making the inputs. This script can only check the arrays it gets.

You can also run directly from GET. Install GET and PyTorch separately, load the
model, and make batches using the same peak choices:

```python
from glioma_regulatory.matrix import build_from_get

model.eval()
build_from_get(model, selected_batches, gene_ids, feature_names, "results/view.npz")
```

Batches need `gene_id`, `strand`, and the usual GET inputs, already moved to the
right device. The code calls `model.interpret_transient_step` to get `input`,
`jacobian`, `prediction`, and `observation`. If your GET version doesn't have
that method, use an NPZ file instead. You'll need to handle model loading and
input preparation separately.

Use the same checkpoint, features and peak choices for all views. The research
settings were quantitative Accessibility, motif scaler 1.0, expression/ATAC
cutoff 0.05, fixed zero shift, and removal of zero-aTPM peaks. These scores are
unsigned scores from the model. They don't tell us whether a motif activates or
represses a gene, and they don't prove a causal interaction.

## Comparing the two cell types

List the views in a TSV with columns `patient_id`, `cell_type`, and `matrix`.
Matrix paths are relative to that TSV. The script expects 5-10 patients, with
one matrix for each cell type for each patient. The gene and motif lists must
be in the same order in every matrix. Each patient counts as one replicate;
extra cells or repeated model runs don't add more replicates.

For each gene, use patients that have valid data in both cell types. Quantile
normalize the motif-by-view array with both cell types and all complete pairs
together. Tied values get the average of their reference quantiles. Then subtract
reference from tested, which defaults to Malignant minus Oligodendrocyte.
This compares relative motif profiles after normalization. Keep the raw matrices
too if you want to look at the absolute scores.

```bash
glioma-paired --manifest views.tsv --minimum-pairs 5 --moderated --output results/min5
glioma-paired --manifest views.tsv --minimum-pairs 6 --moderated --output results/min6
glioma-paired --manifest views.tsv --exact-pairs 10 --moderated --output results/exact10
```

The November cutoffs are at least 5, 6, 7, 8, 9, and exactly 10 pairs. These pick
which genes to include. For example, a gene with 8 pairs still uses all 8 when
the cutoff is 5. Its normalization doesn't change with the cutoff either.

Wilcoxon tries all sign combinations, drops zero differences and averages tied
ranks. The paired t-test uses the same patient differences. Adding `--moderated`
also runs limma, fitting an intercept to those differences for each motif and
cutoff. The settings are `robust=TRUE`, `trend=FALSE`, and Winsor tails
`(0.05, 0.10)`. By default, the prior needs at least 100 nonconstant genes.
If there aren't enough genes or a fit fails, the output has a status label.

Some details that matter when reading the results:

- All-zero differences get p=1. A constant nonzero difference has an undefined
  t-test p-value.
- BH correction covers all included genes x motifs. Undefined tests count as
  p=1 for this step, but the saved raw p-values stay as they were.
- Each method and cutoff gets its own correction. This doesn't account for
  trying several methods or cutoffs and picking the best-looking result.
- Exact Wilcoxon has limited power with this few pairs and millions of tests.

The main outputs are `results.tsv.gz`, `coverage.tsv`, `differences.npy`, and
settings in `analysis.json`. With limma there are also diagnostics and package
versions. This Python script loads the matrices into memory, so keep that in
mind for large inputs. The full research dataset used a distributed runner.

## DEG

`deg.R` uses raw RNA pseudobulk counts. The first column is `gene_id`, followed
by one column of integer counts per sample. The sample TSV needs `sample_id`,
`patient_id`, and `cell_type`, with one sample per patient and cell type.
Sum the raw counts before normalizing. Include the full RNA feature list so
the library totals are calculated from all the counts.

The edgeR model is `~ patient_id + condition`. It uses TMM normalization and
robust dispersion and quasi-likelihood fitting. Filtering is grouped by condition,
with `min.count=10`, `min.total.count=15`, `large.n=10`, and `min.prop=0.7`.
Positive logFC means higher expression in the tested cell type. BH correction
uses the genes left after expression filtering. The script also saves which
genes passed the filter, normalization factors, the design matrix and R session info.

This version keeps stable IDs. The older DEG code combined genes with the same
symbol, so it can test a different set of genes and give different results.
To try leaving samples out or checking sensitivity, make a separate sample table.

## Comparing GET with SCARlink and ArchR

Make one TSV with unique `gene_id` values and these columns:

- `rna_log10_cpm1`: observed held-out `log10(CPM + 1)`
- `get_prediction_primary`: GET prediction, averaged over unique selected TSS records
- `scarlink_prediction_mean`: mean prediction for the same held-out cell population
- `archr_gene_score`: gene score aggregated over that same population

Fit the models and export the scores first. Use the same train/test split, RNA
truth, gene IDs and way of combining scores. If you pick a gene panel based on
training expression, do that before looking at held-out RNA. Match genes by
their IDs rather than just their symbols.

```bash
glioma-benchmark --table scores.tsv --methods GET SCARlink ArchR --output results/benchmark
glioma-benchmark --table scores.tsv --methods GET ArchR --seed 17 --output results/archr
```

All methods use the same genes with finite values. The script calculates Pearson
and Spearman correlations. It also resamples genes to get 95% bootstrap intervals
for Spearman and for the difference between GET and each other method. Each
bootstrap draw uses the same sampled genes for all methods.

Adding a method can reduce the shared gene list, so the other results can change
too. If all scores in a vector are the same, its correlation stays missing. The
output records how many bootstrap draws were usable. These intervals describe
variation across the gene panel, not uncertainty across patients.

This part compares expression predictions and gene-score rankings. It doesn't
compare motif-strength matrices from the three tools.

## Where the code came from

`PROVENANCE.json` lists the original source files and their hashes. The matrix
reduction, paired tests and R limma code came from the GET glioma analysis, with
simpler scripts around them here. The DEG and benchmark scripts use the same
analysis methods. Data, checkpoints, internal notes and copies of third-party
source trees aren't included.

GET's package metadata lists CC BY-NC 4.0. Putting the code here doesn't change
its license; GET and the other tools still have their own terms.
