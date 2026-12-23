#!/usr/bin/env Rscript
# Extracts from ADNIMERGE2_*.tar.gz the tables that are not downloaded as separate CSV files.
# Usage:  Rscript src/00_extract_adnimerge2.R
# Output: data/adsl.csv, data/arm.csv, data/uwnp.csv, data/csf_elecsys.csv
tgz <- list.files("data", pattern = "^ADNIMERGE2.*gz$", full.names = TRUE)
if (length(tgz) == 0) stop("ADNIMERGE2_*.tar.gz not found in data/")
cat("Using:", tgz[1], "\n")
tabs <- c("ADSL", "ARM", "UWNPSYCHSUM", "UPENNBIOMK_ROCHE_ELECSYS")
untar(tgz[1], files = c("ADNIMERGE2/DESCRIPTION", paste0("ADNIMERGE2/data/", tabs, ".rda")),
      exdir = "data/_tmp")
cat(grep("^(Version|Packaged)", readLines("data/_tmp/ADNIMERGE2/DESCRIPTION"), value = TRUE), sep = "\n")
get1 <- function(t) { e <- new.env(); suppressWarnings(load(paste0("data/_tmp/ADNIMERGE2/data/", t, ".rda"), envir = e))
                      as.data.frame(get(t, envir = e)) }
a <- get1("ADSL"); for (j in seq_along(a)) if (is.factor(a[[j]])) a[[j]] <- as.character(a[[j]])
# ENRLFL is the enrolment flag: 'Y' = enrolled; people who were only screened have no flag
write.csv(a[, c("SUBJID","ORIGPROT","ENRLFL","AGE","SEX","EDUC","DX","APOE",
                "MMSCORE","CDGLOBAL","CDRSB","ADASTT13","LDELTOTL","RAVLTIMM",
                "RACE","ETHNIC","ENRLDT")],
          "data/adsl.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(get1("ARM")[, c("RID","ORIGPROT","COLPROT","ARM","ENROLLED")], "data/arm.csv", row.names = FALSE)
write.csv(get1("UWNPSYCHSUM")[, c("RID","VISCODE2","COLPROT","ORIGPROT","ADNI_MEM","ADNI_EF")],
          "data/uwnp.csv", row.names = FALSE)
write.csv(get1("UPENNBIOMK_ROCHE_ELECSYS")[, c("RID","VISCODE2","ABETA42","TAU","PTAU")],
          "data/csf_elecsys.csv", row.names = FALSE)
unlink("data/_tmp", recursive = TRUE)
cat("OK -> data/adsl.csv, data/arm.csv, data/uwnp.csv, data/csf_elecsys.csv\n")
