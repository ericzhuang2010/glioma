#!/usr/bin/env Rscript
# DEG using the summed RNA counts for each patient and cell type.
# positive logFC = higher in the tested cell type
suppressPackageStartupMessages(library(edgeR))
if (!requireNamespace("statmod", quietly = TRUE)) stop("Install statmod for robust fitting")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5L) {
    stop("Usage: Rscript deg.R counts.tsv samples.tsv output_dir tested reference")
}
read_table <- function(path) read.delim(path, check.names = FALSE, quote = "", comment.char = "",
                                      colClasses = "character", na.strings = c("", "NA"))
counts_frame <- read_table(args[[1L]])
samples <- read_table(args[[2L]])
tested <- args[[4L]]
reference <- args[[5L]]
required <- c("sample_id", "patient_id", "cell_type")
if (!all(required %in% names(samples)) || !nrow(samples) || anyNA(samples[, required])) {
    stop("Manifest requires nonmissing sample_id, patient_id and cell_type")
}
if (tested == reference || !setequal(samples$cell_type, c(tested, reference))) {
    stop("Manifest must contain exactly the tested and reference cell types")
}
if (anyDuplicated(samples$sample_id) || anyDuplicated(samples[, c("patient_id", "cell_type")])) {
    stop("Sample IDs and patient/cell-type pairs must be unique")
}
pair_table <- table(samples$patient_id, samples$cell_type)
if (nrow(pair_table) < 2L || any(pair_table != 1L)) stop("Require >=2 patients with complete pairs")
if (names(counts_frame)[[1L]] != "gene_id" || !nrow(counts_frame) ||
    anyNA(counts_frame$gene_id) || anyDuplicated(counts_frame$gene_id) ||
    anyDuplicated(names(counts_frame)) ||
    !setequal(names(counts_frame)[-1L], samples$sample_id)) {
    stop("Require unique gene IDs and exact count-column/manifest sample agreement")
}
if (any(!nzchar(trimws(counts_frame$gene_id))) ||
    any(vapply(samples[, required], function(x) any(!nzchar(trimws(x))), logical(1L)))) {
    stop("Identifiers must be nonempty")
}
# Put count columns in the same order as the sample table.
counts <- as.matrix(counts_frame[, samples$sample_id, drop = FALSE])
suppressWarnings(storage.mode(counts) <- "double")
if (any(!is.finite(counts)) || any(counts < 0) || any(counts != floor(counts)) ||
    any(colSums(counts) <= 0)) stop("Counts must be finite nonnegative integers with positive libraries")
rownames(counts) <- counts_frame$gene_id
samples$patient_id <- factor(samples$patient_id)
# Short labels keep the coefficient name the same for different cell types.
samples$condition <- factor(ifelse(samples$cell_type == tested, "tested", "reference"),
                            levels = c("reference", "tested"))
design <- model.matrix(~ patient_id + condition, data = samples)
if (qr(design)$rank != ncol(design) || nrow(design) <= ncol(design)) {
    stop("Paired design must be full rank with positive residual degrees of freedom")
}
y <- DGEList(counts = counts, samples = samples)
keep <- filterByExpr(y, group = samples$condition, min.count = 10, min.total.count = 15,
                     large.n = 10, min.prop = 0.7)
if (!any(keep)) stop("Expression filtering removed all genes")
# recalculate library sizes after filtering, then do TMM
y <- y[keep, , keep.lib.sizes = FALSE]
y <- calcNormFactors(y, method = "TMM")
y <- estimateDisp(y, design, robust = TRUE)
fit <- glmQLFit(y, design, robust = TRUE)
test <- glmQLFTest(fit, coef = "conditiontested")
result <- topTags(test, n = Inf, sort.by = "none")$table
result$FDR <- p.adjust(result$PValue, method = "BH")
result <- data.frame(gene_id = rownames(result), result, row.names = NULL, check.names = FALSE)
output <- args[[3L]]
if (file.exists(output)) stop("Output already exists; choose a new directory")
dir.create(output, recursive = TRUE)
write.table(result, file.path(output, "deg.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(gene_id = counts_frame$gene_id, tested = keep),
            file.path(output, "gene_filter.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(sample_id = samples$sample_id, library_size = y$samples$lib.size,
                       normalization_factor = y$samples$norm.factors),
            file.path(output, "normalization.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(design, file.path(output, "design.tsv"), sep = "\t", quote = FALSE, col.names = NA)
writeLines(c(paste("Contrast:", tested, "-", reference),
             "Design: ~ patient_id + condition; robust edgeR quasi-likelihood; TMM",
             paste("Genes tested:", sum(keep)), "BH family: all expression-filtered genes"),
           file.path(output, "analysis.txt"))
capture.output(sessionInfo(), file = file.path(output, "sessionInfo.txt"))
