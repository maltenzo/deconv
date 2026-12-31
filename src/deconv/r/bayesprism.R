# BayesPrism (Chu et al. 2022, Nat Cancer) called from deconv.methods.BayesPrism.
# Usage: Rscript bayesprism.R <dir> <rlib> <n_cores>
# <dir> holds sc.mtx (cells x genes), genes.csv, cell_types.csv and bulk.csv (samples x genes); writes theta.csv and
# n_genes.txt (how many genes were passed to BayesPrism).
# No cell states (state = cell type), no "malignant" type; mitochondrial and chloroplast genes (ATMG/ATCG) and genes
# without counts in the reference are dropped. Final theta per cell type = fraction of reads (RNA) of each type.
args <- commandArgs(trailingOnly = TRUE)
d <- args[1]
if (length(args) >= 2 && nzchar(args[2])) .libPaths(c(args[2], .libPaths()))
n_cores <- if (length(args) >= 3) as.integer(args[3]) else 8L
suppressMessages({library(Matrix); library(BayesPrism)})

x <- as(readMM(file.path(d, "sc.mtx")), "CsparseMatrix")
colnames(x) <- read.csv(file.path(d, "genes.csv"))$gene
rownames(x) <- paste0("c", seq_len(nrow(x)))
cell_types <- read.csv(file.path(d, "cell_types.csv"))$cell_type
bk <- as.matrix(read.csv(file.path(d, "bulk.csv"), row.names = 1, check.names = FALSE))

genes <- intersect(colnames(x), colnames(bk))
genes <- genes[!grepl("^AT[MC]G", genes)]
genes <- genes[Matrix::colSums(x[, genes]) > 0]
p <- new.prism(reference = as.matrix(x[, genes]), mixture = bk[, genes, drop = FALSE],
               input.type = "count.matrix", cell.type.labels = cell_types, cell.state.labels = cell_types,
               key = NULL, outlier.cut = 0.01, outlier.fraction = 0.1)
res <- run.prism(prism = p, n.cores = n_cores)
theta <- get.fraction(bp = res, which.theta = "final", state.or.type = "type")
write.csv(theta, file.path(d, "theta.csv"))
writeLines(as.character(length(genes)), file.path(d, "n_genes.txt"))
cat(nrow(theta), "samples x", ncol(theta), "cell types,", length(genes), "genes\n")
