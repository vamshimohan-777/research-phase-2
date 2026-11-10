# Count-model checks with the reference implementations.
#
# For every exported split (export_count_splits.py) the two groups A and B
# are compared four ways, as a study would compare them:
#   DESeq2       negative-binomial GLM, Wald test, independent filtering and
#                Cook's outlier handling at their defaults
#   edgeR_QL     TMM, quasi-likelihood F test (glmQLFit / glmQLFTest)
#   voom         limma with voom precision weights
#   limma_trend  limma on log-CPM with a mean-variance trend in the prior
# and the number of genes at FDR < 0.05, the share at p < 0.05 and the
# inflation factor are written for each.
#
#   Rscript count_check.R <dir> <out.tsv> <worker> <n_workers> [names]
suppressPackageStartupMessages({
  library(DESeq2); library(edgeR); library(limma)
})
args <- commandArgs(trailingOnly = TRUE)
indir <- args[1]; outfile <- args[2]
worker <- as.integer(args[3]); nworkers <- as.integer(args[4])

lam <- function(p) {
  p <- p[is.finite(p)]
  p <- pmin(pmax(p, 1e-300), 1)
  median(qchisq(p, 1, lower.tail = FALSE)) / qchisq(0.5, 1)
}
summ <- function(p, q) {
  p[!is.finite(p)] <- 1; q[!is.finite(q)] <- 1
  c(n_fdr = sum(q < 0.05), p05 = mean(p < 0.05), lam = lam(p))
}

run_deseq <- function(y, grp) {
  cd <- data.frame(grp = grp)
  dds <- DESeqDataSetFromMatrix(y, cd, ~grp)
  fit <- tryCatch(DESeq(dds, quiet = TRUE), error = function(e) NULL)
  if (is.null(fit)) {
    dds <- estimateSizeFactors(dds, type = "poscounts")
    fit <- tryCatch(DESeq(dds, quiet = TRUE),
                    error = function(e) DESeq(dds, quiet = TRUE,
                                              fitType = "mean"))
  }
  r <- results(fit, contrast = c("grp", "B", "A"))
  list(p = r$pvalue, q = r$padj)
}

run_edger <- function(y, grp) {
  des <- model.matrix(~grp)
  d <- calcNormFactors(DGEList(y, group = grp))
  d <- estimateDisp(d, des)
  f <- glmQLFit(d, des)
  t <- glmQLFTest(f, coef = 2)$table
  list(p = t$PValue, q = p.adjust(t$PValue, "BH"), dge = d, des = des)
}

datasets <- read.delim(file.path(indir, "datasets.tsv"),
                       stringsAsFactors = FALSE)
mine <- datasets$name[(seq_len(nrow(datasets)) - 1) %% nworkers == worker]
# optional fifth argument: an explicit, comma-separated list of datasets
if (length(args) >= 5) mine <- strsplit(args[5], ",")[[1]]
rows <- list()
for (ds in mine) {
  cnt <- as.matrix(read.delim(gzfile(file.path(indir,
                                               paste0(ds, "_counts.tsv.gz"))),
                              row.names = 1, check.names = FALSE))
  storage.mode(cnt) <- "integer"
  sp <- read.delim(file.path(indir, paste0(ds, "_splits.tsv")),
                   stringsAsFactors = FALSE, colClasses = "character")
  t0 <- Sys.time()
  for (i in seq_len(nrow(sp))) {
    a <- as.integer(strsplit(sp$A[i], ";")[[1]]) + 1L
    b <- as.integer(strsplit(sp$B[i], ";")[[1]]) + 1L
    y <- cnt[, c(a, b)]
    grp <- factor(c(rep("A", length(a)), rep("B", length(b))),
                  levels = c("A", "B"))
    out <- list()
    de <- run_deseq(y, grp)
    out$DESeq2 <- summ(de$p, de$q)
    er <- run_edger(y, grp)
    out$edgeR_QL <- summ(er$p, er$q)
    v <- voom(er$dge, er$des)
    fv <- eBayes(lmFit(v, er$des))
    out$voom <- summ(fv$p.value[, 2], p.adjust(fv$p.value[, 2], "BH"))
    lc <- cpm(er$dge, log = TRUE, prior.count = 2)
    ft <- eBayes(lmFit(lc, er$des), trend = TRUE)
    out$limma_trend <- summ(ft$p.value[, 2], p.adjust(ft$p.value[, 2], "BH"))
    for (m in names(out)) {
      rows[[length(rows) + 1]] <- data.frame(
        name = ds, kind = sp$kind[i], split = as.integer(sp$split[i]),
        method = m, n_fdr = out[[m]][["n_fdr"]], p05 = out[[m]][["p05"]],
        lam = out[[m]][["lam"]])
    }
  }
  cat(sprintf("  %s: %d splits in %.0fs\n", ds, nrow(sp),
              as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  flush.console()
  write.table(do.call(rbind, rows), outfile, sep = "\t", quote = FALSE,
              row.names = FALSE)
}
cat("written ->", outfile, "\n")
