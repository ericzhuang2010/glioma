# Glioma regulatory analysis

Code for the GET glioma analysis: gene-by-motif regulatory strength, paired
comparisons, pseudobulk DEG, and expression comparisons with SCARlink and ArchR.
The regulatory tests follow the November analysis with stable gene IDs.

This repo starts from prepared GET records or exported scores. It doesn't include
training, raw-data processing, model weights, or SCARlink/ArchR fitting. The demo
makes fake data so you can try the scripts first.

## Setup

Use Python 3.10 or newer:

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

For DEG and moderated tests, install these packages in R:

```r
install.packages(c("BiocManager", "statmod"))
BiocManager::install(c("edgeR", "limma"))
```

```bash
Rscript deg.R data/demo/counts.tsv data/demo/samples.tsv results/deg Malignant Oligodendrocyte
glioma-paired --manifest data/demo/views.tsv --moderated --output results/paired_moderated
```

Use a new output path for each run. The scripts stop if the output already
exists. Demo results aren't biological results.

## Building the regulatory matrix

The calculation is `abs(input * Jacobian)` at input row 100, after dropping the
last feature, Accessibility. Each selected gene record becomes one motif vector.
The GET inputs here have 200 regions; the research model used 282 motifs plus
Accessibility. Small motif arrays work too, which is useful for checking the code.

`glioma-matrix` reads an NPZ with these fields:

| Field | Contents |
| --- | --- |
| `gene_ids` | Full list of unique stable gene IDs |
| `feature_names` | Motifs in model order, then `Accessibility` |
| `record_gene_ids` | Gene ID for each selected record, with no duplicates |
| `model_input`, `jacobian` | Arrays shaped `[records, 200, features]` |
| `prediction`, `observation` | One value per record |

The Jacobian must be for the selected gene and strand output. Store ID arrays as
NumPy string arrays, not pickled objects. See `examples/make_demo.py` for a file
example. The saved matrix has `gene_ids`, `motif_names`, `regulatory_strength`,
`gene_valid`, `focus_record_count`, `prediction`, `observation`, `focus_index`, and
`schema_version=1`. Genes without a valid record keep NaN rows, not zeros.

Choose records before running this script. For the November analysis, the shared
mapping uses GENCODE transcript `[TSS-300, TSS+300)` windows. Among overlapping
peaks, choose the lowest start, then end, then global peak index. GTF TSS positions
are start minus one on `+` and end on `-`. Keep that same peak choice across all
views. If it is missing in one view, mark the gene missing instead of picking a
replacement. Check strand, chromosome boundaries, and row-100 placement when
building the inputs; this script only checks the arrays it receives.

To run directly from GET, install GET and PyTorch separately, load your model,
and pass batches made from that selected peak mapping:

```python
from glioma_regulatory.matrix import build_from_get

model.eval()
build_from_get(model, selected_batches, gene_ids, feature_names, "results/view.npz")
```

Batches need `gene_id`, `strand`, and GET's usual inputs, already on the right
device. This uses `model.interpret_transient_step`, returning `input`, `jacobian`,
`prediction`, and `observation`. If your GET version doesn't have that method,
use the NPZ route. Model loading and input preparation stay outside this repo.

Use the same checkpoint, features and peak mapping for all views. The research
settings were quantitative Accessibility, motif scaler 1.0, expression/ATAC
cutoff 0.05, fixed zero shift, and removal of zero-aTPM peaks. These scores are
unsigned model attributions; they don't tell you activation versus repression
or prove a causal interaction.

## Comparing patient pairs

The view table is a TSV with `patient_id`, `cell_type`, and `matrix`. Matrix paths
are relative to the table. Use 5-10 patients with one matrix per cell type per
patient. Every matrix needs the same ordered gene and motif lists. The patient
is the replicate, not a cell or a repeated model run.

For each gene, keep patients with valid data in both cell types. Quantile-normalize
its motif-by-view array using both cell types and all complete pairs together,
averaging tied quantiles. Subtract reference from tested (default: Malignant
minus Oligodendrocyte). This tests relative motif profiles after normalization;
keep the raw matrices if you also want to inspect absolute magnitudes.

```bash
glioma-paired --manifest views.tsv --minimum-pairs 5 --moderated --output results/min5
glioma-paired --manifest views.tsv --minimum-pairs 6 --moderated --output results/min6
glioma-paired --manifest views.tsv --exact-pairs 10 --moderated --output results/exact10
```

The November cutoffs are at least 5, 6, 7, 8, 9, and exactly 10 pairs. A cutoff
selects genes; it doesn't truncate their patients or change their normalization.

Wilcoxon uses all sign assignments, drops zero differences, and averages tied
ranks. The paired t-test uses the same patient differences. With `--moderated`,
limma fits an intercept to those differences, separately for each motif and
cutoff: `robust=TRUE`, `trend=FALSE`, Winsor tails `(0.05, 0.10)`. Its prior needs
100 nonconstant genes by default. Failed or unsupported fits get status labels.

All-zero differences get p=1. Constant nonzero differences have undefined t-test
p-values. BH includes all retained genes x motifs, counting undefined tests as
p=1 without changing the raw p-values. Each method and cutoff is corrected
separately, so this doesn't correct for choosing a favorable method or cutoff.
Exact Wilcoxon has limited power with so few pairs and millions of tests.

Outputs are `results.tsv.gz`, `coverage.tsv`, `differences.npy`, settings, and
optional limma diagnostics and versions. The Python runner loads matrices into
memory; it isn't the distributed runner used for the full research dataset.

## DEG

`deg.R` takes raw RNA pseudobulk counts: first column `gene_id`, then one integer
count column per sample. The sample TSV needs `sample_id`, `patient_id`, and
`cell_type`, with one sample per patient and cell type. Sum raw counts before
normalizing and include the full RNA feature list so library totals are right.

The edgeR model is `~ patient_id + condition`, with TMM and robust dispersion/QL
fitting. Filtering uses `min.count=10`, `min.total.count=15`, `large.n=10`, and
`min.prop=0.7`, grouped by condition. Positive logFC means higher in the tested
cell type. BH covers the expression-filtered genes. Results include the filter,
normalization factors, design matrix, and R session info.

This version keeps stable IDs. The older DEG code collapsed gene symbols, so the
tested genes and results can differ. To run an exclusion or sensitivity analysis,
make a separate sample table.

## Comparing GET with SCARlink and ArchR

Prepare one TSV with unique `gene_id` and:

- `rna_log10_cpm1`: observed held-out `log10(CPM + 1)`
- `get_prediction_primary`: GET prediction, averaged over unique selected TSS records
- `scarlink_prediction_mean`: mean prediction for the same held-out cell population
- `archr_gene_score`: gene score aggregated over that same population

Fit the models and export these scores separately. Keep the train/test split,
RNA truth, gene IDs, and aggregation consistent. Choose any training-expression
gene panel before looking at held-out RNA; don't join genes just by symbol.

```bash
glioma-benchmark --table scores.tsv --methods GET SCARlink ArchR --output results/benchmark
glioma-benchmark --table scores.tsv --methods GET ArchR --seed 17 --output results/archr
```

Every method uses the same finite genes. The script reports Pearson/Spearman
correlations and paired gene-bootstrap 95% intervals, including GET-minus-baseline
differences. Adding another method can shrink the shared panel and change the
results. Constant-vector correlations stay missing, and the number of usable
bootstrap draws is saved. These intervals describe variation across the gene
panel, not uncertainty across patients.

This compares expression predictions and gene-score rankings, not motif-strength
matrices from all three tools.

## Source

`PROVENANCE.json` lists the source files and their original hashes. The reduction,
paired tests, and R limma code come from the GET glioma analysis, with simpler
wrappers here. DEG and benchmark scripts use the same analysis methods. No data,
checkpoints, internal notes, or third-party source trees are included.

GET's package metadata lists CC BY-NC 4.0. This repo doesn't relicense the source
code; GET and the other tools keep their own terms.
