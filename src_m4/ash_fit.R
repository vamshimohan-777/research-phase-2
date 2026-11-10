# Smooth unimodal effect distributions for the resolvable-fraction
# sensitivity analysis (amendment 1, N5b): ashr's scale mixture of normals
# centred at zero, fitted to standardised disease effects with their known
# sampling SD (and t degrees of freedom when finite).
#
#   Rscript ash_fit.R <dir>
#     reads  <dir>/<id>.csv   columns x, se, df
#     writes <dir>/<id>_g.csv columns pi, sd
suppressPackageStartupMessages(library(ashr))
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
files <- list.files(dir, pattern = "\\.csv$")
files <- files[!grepl("_g\\.csv$", files)]
for (f in files) {
  id <- sub("\\.csv$", "", f)
  out <- file.path(dir, paste0(id, "_g.csv"))
  if (file.exists(out)) next
  d <- read.csv(file.path(dir, f))
  d <- d[is.finite(d$x) & is.finite(d$se) & d$se > 0, ]
  df <- d$df[1]
  fit <- if (is.finite(df) && df < 1e5) {
    ash(d$x, d$se, mixcompdist = "normal", df = df)
  } else {
    ash(d$x, d$se, mixcompdist = "normal")
  }
  g <- get_fitted_g(fit)
  write.csv(data.frame(pi = g$pi, sd = g$sd), out, row.names = FALSE)
  cat(id, "components", length(g$pi), "\n")
}
