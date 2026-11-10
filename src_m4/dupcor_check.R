# The limma check of the unit-of-replication analysis (analysis plan v10,
# section 3.2): libraries kept separate, the unit (individual, line or clone)
# entered as a block with its consensus within-unit correlation
# (duplicateCorrelation), moderated t statistics of disease against healthy.
# A dataset whose consensus correlation cannot be estimated (too few units
# with replicate libraries) is recorded as such and not fitted.
#
#   Rscript dupcor_check.R <dir>
#     reads  <dir>/<gse>_expr.csv (genes x libraries, log2 normalised + 1)
#            <dir>/<gse>_design.csv (library, arm H/D, unit)
#     writes <dir>/<gse>_dupcor.csv (t, df_total, coef) and
#            <dir>/<gse>_dupcor_summary.csv (consensus correlation)
suppressPackageStartupMessages(library(limma))
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
files <- list.files(dir, pattern = "_design\\.csv$")
for (f in files) {
  gse <- sub("_design\\.csv$", "", f)
  sfile <- file.path(dir, paste0(gse, "_dupcor_summary.csv"))
  if (file.exists(sfile)) next
  des <- read.csv(file.path(dir, f), stringsAsFactors = FALSE)
  y <- as.matrix(read.csv(file.path(dir, paste0(gse, "_expr.csv")),
                          row.names = 1, check.names = FALSE))
  y <- y[, des$library]
  arm <- factor(des$arm, levels = c("H", "D"))
  X <- model.matrix(~arm)
  dc <- duplicateCorrelation(y, X, block = des$unit)
  cc <- dc$consensus.correlation
  ok <- is.finite(cc) && abs(cc) < 1
  if (ok) {
    fit <- eBayes(lmFit(y, X, block = des$unit, correlation = cc))
    write.csv(data.frame(gene = rownames(y), coef = fit$coefficients[, 2],
                         t = fit$t[, 2], df_total = fit$df.total),
              file.path(dir, paste0(gse, "_dupcor.csv")), row.names = FALSE)
  }
  write.csv(data.frame(gse = gse, correlation = cc, estimable = ok,
                       libraries = ncol(y),
                       units = length(unique(des$unit))),
            sfile, row.names = FALSE)
  cat(gse, "consensus correlation", round(cc, 3),
      if (ok) "" else "(not estimable: not fitted)", "\n")
}
