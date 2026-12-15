# Trace one problem with the R package CLA (Shi and Maechler), for rcla_agree.py.
#
#   Rscript rcla_trace.R DIR
#
# DIR holds n.txt, mean.txt, cov.txt (row-major), lb.txt and ub.txt, written by
# rcla_agree.py with 17 significant digits. The turning points are written back to
# DIR as weights.txt (one turning point per line) and lambdas.txt, also with 17
# significant digits, so nothing is lost in either direction.
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
read <- function(name) scan(file.path(dir, name), quiet = TRUE)
n <- read("n.txt")
cov <- matrix(read("cov.txt"), n, n, byrow = TRUE)
res <- CLA::CLA(read("mean.txt"), cov, lB = read("lb.txt"), uB = read("ub.txt"))
fmt <- function(x) formatC(x, digits = 17, format = "g")
w <- t(res$weights_set)
writeLines(apply(matrix(fmt(w), nrow(w)), 1, paste, collapse = " "), file.path(dir, "weights.txt"))
writeLines(fmt(res$lambdas), file.path(dir, "lambdas.txt"))
