# E7 (growth experiments): which method chapters get a definition-first opening.
#
# 30 method chapters, one per method, in 15 pairs matched on topic and length
# (prose words outside code chunks, in the chapter's own .Rmd file). Within each
# pair one chapter is treated at random with a fixed seed; the other is held out.
# In treated chapters only, the opening paragraph is rewritten so that its first
# sentence says what the method is and when it applies. Nothing else changes.
#
# Run from the repo root:  Rscript experiments/e7-assign.R
# Writes experiments/e7-assignment.csv. Re-running gives the same assignment.

seed <- 20261123
base <- "https://mikenguyen13.github.io/data_analysis/"  # canonical host (redirects/set_canonical_host.R)

pairs <- list(
  c("30-dif-in-dif.Rmd", "32-synthetic-control.Rmd"),
  c("27-regression-discontinuity.Rmd", "28-interrupted-time-series.Rmd"),
  c("29-synthdid.Rmd", "31-changes-in-changes.Rmd"),
  c("34-instrumental_var.Rmd", "35-matching-methods.Rmd"),
  c("35.05-ml-causal-inference.Rmd", "35.055-uplift-modeling.Rmd"),
  c("22-experiment.Rmd", "22.5-interference-spillover.Rmd"),
  c("38-dag.Rmd", "19-mediation.Rmd"),
  c("42-sensitivity-robustness.Rmd", "45-clustered-inference.Rmd"),
  c("05-linear-regression.Rmd", "06-nonlinear-regession.Rmd"),
  c("07.6-tweedie-regression.Rmd", "10.05-quantile-distributional.Rmd"),
  c("24-ANOVA.Rmd", "25-multivariate.Rmd"),
  c("46.1-discrete-choice-demand.Rmd", "46.7-demand-systems.Rmd"),
  c("46.2-dynamic-discrete-choice.Rmd", "46.3-dynamic-games.Rmd"),
  c("46.5-production-productivity.Rmd", "46.55-frontier-efficiency.Rmd"),
  c("46.4-structural-selection.Rmd", "46.8-structural-auctions.Rmd")
)

method <- c(
  "30-dif-in-dif.Rmd" = "Difference-in-differences",
  "32-synthetic-control.Rmd" = "Synthetic control",
  "27-regression-discontinuity.Rmd" = "Regression discontinuity",
  "28-interrupted-time-series.Rmd" = "Interrupted time series / RD in time",
  "29-synthdid.Rmd" = "Synthetic difference-in-differences",
  "31-changes-in-changes.Rmd" = "Changes-in-changes",
  "34-instrumental_var.Rmd" = "Instrumental variables",
  "35-matching-methods.Rmd" = "Matching",
  "35.05-ml-causal-inference.Rmd" = "Double/debiased machine learning",
  "35.055-uplift-modeling.Rmd" = "Uplift modeling",
  "22-experiment.Rmd" = "Randomized experiments",
  "22.5-interference-spillover.Rmd" = "Interference and spillovers",
  "38-dag.Rmd" = "Directed acyclic graphs",
  "19-mediation.Rmd" = "Mediation analysis",
  "42-sensitivity-robustness.Rmd" = "Sensitivity analysis",
  "45-clustered-inference.Rmd" = "Clustered standard errors",
  "05-linear-regression.Rmd" = "Linear regression",
  "06-nonlinear-regession.Rmd" = "Nonlinear regression",
  "07.6-tweedie-regression.Rmd" = "Tweedie regression",
  "10.05-quantile-distributional.Rmd" = "Quantile regression",
  "24-ANOVA.Rmd" = "ANOVA",
  "25-multivariate.Rmd" = "Multivariate methods (MANOVA, PCA, factor analysis)",
  "46.1-discrete-choice-demand.Rmd" = "BLP demand estimation",
  "46.7-demand-systems.Rmd" = "Demand systems (AIDS)",
  "46.2-dynamic-discrete-choice.Rmd" = "Dynamic discrete choice",
  "46.3-dynamic-games.Rmd" = "Dynamic games",
  "46.5-production-productivity.Rmd" = "Production function estimation",
  "46.55-frontier-efficiency.Rmd" = "Stochastic frontier / DEA",
  "46.4-structural-selection.Rmd" = "Structural selection models (Roy, MTE)",
  "46.8-structural-auctions.Rmd" = "Structural auction models"
)

# Chapter page = the id of the file's first level-1 heading (bs4_book splits by chapter).
page_of <- function(f) {
  x <- readLines(f, warn = FALSE, encoding = "UTF-8")
  in_chunk <- cumsum(grepl("^\\s*```", x)) %% 2 == 1
  h <- x[!in_chunk & grepl("^# ", x)][1]
  id <- regmatches(h, regexpr("\\{#[^} ]+", h))
  if (length(id)) return(paste0(sub("^\\{#", "", id), ".html"))
  # pandoc auto identifier
  t <- tolower(trimws(sub("\\{.*$", "", sub("^# ", "", h))))
  t <- gsub("[^a-z0-9 _.-]", "", t)
  paste0(gsub(" +", "-", t), ".html")
}
# Lengths are measured on the text before the experiment (commit 9432e4c0e, the merge of
# main into lit-review/2026-08-12 that this branch starts from), so that
# re-running after the openings were rewritten reproduces the pairing inputs.
pre_commit <- "9432e4c0e"
prose_words <- function(f) {
  x <- tryCatch(suppressWarnings(system2("git", c("show", paste0(pre_commit, ":", f)), stdout = TRUE, stderr = FALSE)),
                error = function(e) character())
  if (!length(x) || !is.null(attr(x, "status"))) x <- readLines(f, warn = FALSE, encoding = "UTF-8")
  x <- sub("\r$", "", x)
  fence <- grepl("^\\s*```", x)
  in_chunk <- (cumsum(fence) %% 2 == 1) | fence
  sum(lengths(strsplit(trimws(x[!in_chunk]), "\\s+")) * nzchar(trimws(x[!in_chunk])))
}

set.seed(seed)
rows <- do.call(rbind, lapply(seq_along(pairs), function(i) {
  p <- pairs[[i]]
  first_treated <- sample(c(1L, 0L), 1)
  data.frame(chapter_file = p,
             url = paste0(base, vapply(p, page_of, "")),
             pair = i,
             treated = c(first_treated, 1L - first_treated),
             seed = seed,
             method = unname(method[p]),
             prose_words = vapply(p, prose_words, 1),
             row.names = NULL)
}))
stopifnot(nrow(rows) == 30, sum(rows$treated) == 15, !anyDuplicated(rows$url))
write.csv(rows, "experiments/e7-assignment.csv", row.names = FALSE)
print(rows[, c("pair", "treated", "chapter_file", "prose_words")])
