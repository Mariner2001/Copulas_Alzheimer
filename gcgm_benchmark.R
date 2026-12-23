#!/usr/bin/env Rscript
# =============================================================================
#  Gaussian copula graphical model (GCGM) on the same participants as the vine.
#
#  Usage:   Rscript gcgm_benchmark.R        (after src/01_merge.py)
#  Input:   data/adni_merged.csv
#  Output:  output/gcgm_results.csv, output/gcgm_summary.txt
# =============================================================================

if (!requireNamespace("BDgraph", quietly = TRUE))
  install.packages("BDgraph", repos = "https://cloud.r-project.org")
library(BDgraph)

set.seed(20240607)
d <- read.csv("data/adni_merged.csv")

VARS <- c("AGE","SEX_bin","EDUC","ADNI_MEM","ADNI_EF","APOE4_bin","AMY","FDG",
          "Hippocampus","Caudate","Putamen","Thalamus","PCC","Precuneus")
LAB  <- c("Age","Sex","Education","Memory","ExecFun","APOE4","Amyloid","FDG",
          "Hippocampus","Caudate","Putamen","Thalamus","PCC","Precuneus")

X <- d[, VARS]
X$AMY <- -X$AMY                       # smaller = more pathology, as in the vine.  Age and APOE4 are
X <- as.matrix(X)                     # NOT reflected here: this changes signs only, not which pairs are kept
colnames(X) <- LAB

# variables that are not continuous: sex, education, APOE4
not.cont <- rep(0L, length(VARS))
not.cont[match(c("SEX_bin","EDUC","APOE4_bin"), VARS)] <- 1L

cat("Fitting the GCGM:  n =", nrow(X), " p =", ncol(X), "\n")
fit <- bdgraph(data = X, method = "gcgm", not.cont = not.cont,
               iter = 30000, burnin = 10000, g.prior = 0.2, save = TRUE)

P   <- plinks(fit)                    # posterior inclusion probabilities
K   <- fit$K_hat                      # estimated precision matrix
PC  <- -K / sqrt(outer(diag(K), diag(K)))   # partial correlations
diag(PC) <- 1

# ---- all pairs ----
res <- do.call(rbind, lapply(1:(ncol(X)-1), function(i)
  do.call(rbind, lapply((i+1):ncol(X), function(j)
    data.frame(a = LAB[i], b = LAB[j], EIP = P[i,j], pcor = PC[i,j])))))
res <- res[order(-res$EIP), ]
dir.create("output", showWarnings = FALSE)
write.csv(res, "output/gcgm_results.csv", row.names = FALSE)

# ---- numbers quoted in the article ----
n_edges <- sum(res$EIP > 0.5)
am      <- res[(res$a=="Age" & res$b=="Memory") | (res$a=="Memory" & res$b=="Age"), ]

sink("output/gcgm_summary.txt")
cat("GCGM benchmark\n==============\n")
cat("n =", nrow(X), "  p =", ncol(X), "  pairs =", nrow(res), "\n")
cat("Pairs with inclusion probability > 0.5 :", n_edges, "   <- article: 33\n\n")
cat("Age-memory:\n"); print(am)
cat("   <- article: inclusion probability 0.01\n\n")
cat("15 pairs with the highest inclusion probability:\n"); print(head(res, 15), row.names = FALSE)
sink()
cat("Pairs with inclusion probability > 0.5:", n_edges, "\n")

# ---- overlap with the vine (needs output/vine_edges.csv, written by src/01_merge.py) ----
if (file.exists("output/vine_edges.csv")) {
  ve <- read.csv("output/vine_edges.csv")
  key <- function(a,b) apply(cbind(a,b), 1, function(z) paste(sort(z), collapse="|"))
  gk <- key(res$a, res$b)[res$EIP > 0.5]
  vk <- key(ve$a, ve$b)
  cat("\nShared    :", length(intersect(gk, vk)), "  <- article: 20\n")
  cat("Vine only :", length(setdiff(vk, gk)),     "  <- article: 3\n")
  cat("GCGM only :", length(setdiff(gk, vk)),     "  <- article: 13\n")
}
