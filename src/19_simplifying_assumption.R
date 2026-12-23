#!/usr/bin/env Rscript
# Constant conditional correlation (CCC) test of the simplifying assumption for every edge of trees
# T2 and T3 (Kurz & Spanhel 2022; package pacotest), accounting for the estimation of the
# pseudo-observations.  Called by 19_simplifying_assumption.py, which writes the input files.
suppressMessages({library(VineCopula); library(pacotest)})
U <- as.matrix(read.csv("data/sa_pseudo_obs.csv")); M <- as.matrix(read.csv("data/sa_matrix.csv", header = FALSE)); dimnames(M) <- NULL
k <- scan("data/sa_trunc.txt", quiet = TRUE); d <- ncol(U); nm <- colnames(U); set.seed(20240607)
RVM <- RVineCopSelect(U, familyset = c(0, 1, 2, 3, 4, 5, 6, 7, 9), Matrix = M, selectioncrit = "BIC", trunclevel = k, rotations = TRUE, presel = FALSE)
opt <- pacotestset(testType = "CCC"); out <- NULL
for (tr in 2:3) for (e in 1:(d - tr)) {
  r <- pacotestRvineSingleCopula(U, RVM, opt, tr, e); row <- d - tr + 1; a <- RVM$Matrix[e, e]; b <- RVM$Matrix[row, e]
  D <- if (row < d) RVM$Matrix[(row + 1):d, e] else integer(0)
  out <- rbind(out, data.frame(tree = tr, a = nm[a], b = nm[b], D = paste(sort(nm[D]), collapse = "; "), family_R = BiCopName(RVM$family[row, e]),
                               tau_R = BiCopPar2Tau(RVM$family[row, e], RVM$par[row, e], RVM$par2[row, e]), CCC_statistic = r$testStat, CCC_p = r$pValue))
}
write.csv(out, "output/simplifying_ccc.csv", row.names = FALSE)
cat("edges tested:", nrow(out), "  p < 0.05:", sum(out$CCC_p < 0.05), "\n")
