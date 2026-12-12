#!/usr/bin/env Rscript
# statistics.py runs this for each pair cutoff
# Python saves the numbers in motif, gene, patient order as little-endian float64.
suppressPackageStartupMessages(library(limma))
suppressPackageStartupMessages(library(statmod))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 6L)
input_path <- args[[1L]]
output_dir <- args[[2L]]
n_genes <- as.integer(args[[3L]])
n_patients <- as.integer(args[[4L]])
n_motifs <- as.integer(args[[5L]])
minimum_prior_genes <- as.integer(args[[6L]])
fields <- c("mean_paired_difference", "moderated_se", "moderated_statistic",
            "moderated_df_residual", "moderated_df_prior", "moderated_df_total",
            "moderated_variance_residual", "moderated_variance_prior",
            "moderated_variance_posterior", "moderated_p", "moderated_ci_low",
            "moderated_ci_high", "moderated_status", "moderated_pool_member")
input <- file(input_path, "rb")
outputs <- lapply(fields, function(field) file(file.path(output_dir, paste0(field, ".f64")), "wb"))
names(outputs) <- fields
diagnostics <- file(file.path(output_dir, "motif_prior_diagnostics.tsv"), "wt")
writeLines(paste(c("motif_index", "eligible_genes", "prior_pool_genes", "all_zero_genes",
                  "zero_variance_genes", "ok_genes", "failed_genes", "df_prior_min",
                  "df_prior_max", "variance_prior_min", "variance_prior_max", "warnings", "error"), collapse = "\t"), diagnostics)
# Already subtracted the two cell types in Python, so just fit an intercept.
design <- matrix(1, nrow = n_patients, ncol = 1L)
colnames(design) <- "mean_paired_difference"
sanitize <- function(value) gsub("[\t\r\n]+", " ", paste(unique(value), collapse = "; "))
for (motif in seq_len(n_motifs)) {
    flat <- readBin(input, what = "double", n = n_genes * n_patients, size = 8L, endian = "little")
    stopifnot(length(flat) == n_genes * n_patients)
    D <- matrix(flat, nrow = n_genes, ncol = n_patients, byrow = TRUE)
    observed <- rowSums(is.finite(D))
    stopifnot(!any(is.infinite(D)), all(observed >= 5L))
    effect <- rowMeans(D, na.rm = TRUE)
    variance <- apply(D, 1L, var, na.rm = TRUE)
    constant <- apply(D, 1L, function(row) {
        observed_values <- row[is.finite(row)]
        min(observed_values) == max(observed_values)
    })
    variance[constant] <- 0
    all_zero <- rowSums(D != 0, na.rm = TRUE) == 0L
    pool <- !constant & is.finite(variance) & variance > 0
    out <- setNames(lapply(fields, function(field) rep(NA_real_, n_genes)), fields)
    out$mean_paired_difference <- effect
    out$moderated_df_residual <- observed - 1L
    out$moderated_variance_residual <- variance
    out$moderated_pool_member <- as.numeric(pool)
    out$moderated_status[] <- 2L
    out$moderated_status[all_zero] <- 1L
    out$moderated_p[all_zero] <- 1
    warning_messages <- character()
    error_message <- ""
    if (sum(pool) < minimum_prior_genes) {
        # not enough genes to estimate the prior
        out$moderated_status[pool] <- 3L
    } else {
        fit <- tryCatch(withCallingHandlers({
            initial <- limma::lmFit(D[pool, , drop = FALSE], design)
            limma::eBayes(initial, robust = TRUE, trend = FALSE,
                          winsor.tail.p = c(0.05, 0.10))
        }, warning = function(w) {
            warning_messages <<- c(warning_messages, conditionMessage(w))
            invokeRestart("muffleWarning")
        }), error = function(e) {
            error_message <<- conditionMessage(e)
            NULL
        })
        if (is.null(fit)) {
            out$moderated_status[pool] <- 4L
        } else {
            target <- which(pool)
            coefficient <- as.numeric(fit$coefficients[, 1L])
            residual <- as.numeric(fit$sigma ^ 2)
            prior <- rep_len(as.numeric(fit$s2.prior), length(target))
            posterior <- as.numeric(fit$s2.post)
            df_prior <- rep_len(as.numeric(fit$df.prior), length(target))
            df_total <- as.numeric(fit$df.total)
            statistic <- as.numeric(fit$t[, 1L])
            p_value <- as.numeric(fit$p.value[, 1L])
            se <- as.numeric(fit$stdev.unscaled[, 1L]) * sqrt(posterior)
            # Check that limma's intercept matches the mean difference.
            agrees <- abs(coefficient - effect[pool]) <= 1e-10 * pmax(1, abs(effect[pool]))
            valid <- agrees & is.finite(residual) & residual > 0 &
                     is.finite(prior) & prior > 0 & is.finite(posterior) & posterior > 0 &
                     !is.na(df_prior) & df_prior >= 0 & is.finite(df_total) & df_total > 0 &
                     is.finite(se) & se > 0 & is.finite(statistic) &
                     is.finite(p_value) & p_value >= 0 & p_value <= 1
            out$moderated_se[target] <- se
            out$moderated_statistic[target] <- statistic
            out$moderated_df_residual[target] <- as.numeric(fit$df.residual)
            out$moderated_df_prior[target] <- df_prior
            out$moderated_df_total[target] <- df_total
            out$moderated_variance_residual[target] <- residual
            out$moderated_variance_prior[target] <- prior
            out$moderated_variance_posterior[target] <- posterior
            out$moderated_p[target] <- ifelse(valid, p_value, NA_real_)
            critical <- qt(0.975, df_total)
            out$moderated_ci_low[target] <- ifelse(valid, coefficient - critical * se, NA_real_)
            out$moderated_ci_high[target] <- ifelse(valid, coefficient + critical * se, NA_real_)
            out$moderated_status[target] <- ifelse(valid, 0L, 5L)
        }
    }
    for (field in fields) writeBin(as.double(out[[field]]), outputs[[field]], size = 8L, endian = "little")
    prior_rows <- is.finite(out$moderated_variance_prior)
    prior_range <- if (any(prior_rows)) range(out$moderated_variance_prior[prior_rows]) else c(NA_real_, NA_real_)
    df_rows <- !is.na(out$moderated_df_prior)
    df_range <- if (any(df_rows)) range(out$moderated_df_prior[df_rows]) else c(NA_real_, NA_real_)
    writeLines(paste(c(motif - 1L, n_genes, sum(pool), sum(all_zero), sum(!pool & !all_zero),
                       sum(out$moderated_status == 0L), sum(out$moderated_status %in% c(4L, 5L)),
                       df_range, prior_range, sanitize(warning_messages), sanitize(error_message)), collapse = "\t"), diagnostics)
    if (motif %% 25L == 0L || motif == n_motifs) {
        cat(format(Sys.time(), tz = "UTC"), " motif ", motif, "/", n_motifs,
            " prior_pool=", sum(pool), "\n", sep = "")
        flush.console()
    }
}
stopifnot(length(readBin(input, what = "double", n = 1L, size = 8L, endian = "little")) == 0L)
close(input)
for (connection in outputs) close(connection)
close(diagnostics)
