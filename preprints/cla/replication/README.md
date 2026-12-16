# Replication materials for "cvxcla: an operator-based critical line algorithm for the exact mean–variance frontier"

This script reproduces every figure, table and number in the paper. It is the experiment
script of cvxcla 2.7.1 (`experiments/make_figures.py` at tag `v2.7.1`), less two steps (covariance estimators, resampled frontiers) whose
results the paper does not use, and extended with the steps and checks listed under
Computational details in the paper (among them `existing-cla`, `worked-example`,
`threads` and the KKT certificate of the largest traces). `real-frontier` no longer draws a figure, since the
paper uses only its numbers. The paper describes cvxcla 3.1.1, and the script pins it.

The materials are the folder `preprints/cla/` of
[Jebel-Quant/lasso](https://github.com/Jebel-Quant/lasso), and the tag `cla-mpc-v3`
freezes them as submitted. Paths below are relative to that folder:

```
make_figures.py                          every figure and every numerical check
make_figures.py.lock                     the script's locked environment
listings/                                the code listings of Sections 5.2 and 6, included in the paper verbatim, with their output (.out)
replication/custom_backend.py            the complete block-diagonal backend of Section 5.2
replication/output.txt                   the console output of `all` and of custom_backend.py, for comparison
replication/bldp_agree.py                PyPortfolioOpt's CLA and cvxcla against Clarabel on 90 problems (Section 7.7, Section S5)
replication/bldp_gap.py                  its helpers, and the variants of PyPortfolioOpt's code it also runs
replication/rcla_agree.py                the R package CLA on the same 90 problems and checks (Section 7.7, Section S5)
replication/rcla_trace.R                 traces one problem with the R package, for rcla_agree.py
replication/bldp_agree.txt               the console output of bldp_agree.py
replication/rcla_agree.txt               the console output of rcla_agree.py
replication/*.py.lock                    the locked environment of each script
figures/data/sp500_pct_returns.parquet   the frozen S&P 500 daily returns used by the data-driven steps
fetch_sp500.py                           how that snapshot was made, for provenance only
```

## Running

```sh
git clone --depth 1 --branch cla-mpc-v3 https://github.com/Jebel-Quant/lasso.git
cd lasso/preprints/cla
```

Then install [uv](https://docs.astral.sh/uv/). The script declares its exact dependencies
(PEP 723 inline metadata, pinned, including `cvxcla==3.1.1`), so `uv run` installs them
into an isolated environment:

```sh
uv run make_figures.py all            # every figure and every check, writes figures/
uv run make_figures.py all --quick    # the same, without the five slow steps
uv run make_figures.py frontier       # one figure; run with no argument for the list
uv run make_figures.py article-code   # the paper's code listings, run as printed
uv run make_figures.py existing-cla   # PyPortfolioOpt's CLA against cvxcla (Section 7.7), ~2 min
uv run replication/custom_backend.py  # the backend of Section 5.2 against the dense matrix
uv run replication/bldp_agree.py      # PyPortfolioOpt's CLA on 90 problems (Section S5), ~3 min
uv run replication/rcla_agree.py      # the R package CLA on the same problems, ~10 min; needs R and
                                      # install.packages("CLA") (the paper used R 4.6.1, CLA 0.96-3)
```

The code the paper prints is the code that runs: each listing of Sections 5.2 and 6 is a
file in `listings/`, which the paper includes verbatim together with the output it prints
(`.out`). `article-code` runs the listings of each example in order in one interpreter
session, as a reader would, and fails if an output differs from its `.out` file; the
worked example reads `data/sp500_pct_returns.parquet` relative to `figures/`, where the
step runs it. Section 5.2 prints two members of the block-diagonal backend; the step
checks that they appear unchanged in `replication/custom_backend.py`, which runs the whole
class. `worked-example` draws Figure 3 from the same three listings.

Inputs are drawn from fixed seeds and the returns are committed, so after the packages
are installed nothing is downloaded.

## Expected runtime and output

The paper's results were computed with cvxcla 3.1.1 on an Apple M4 Pro (14 cores, 48 GB) under macOS 26.6.2
with Python 3.12.13. On that machine `all` takes about 45 minutes, nearly all of it in the
two scaling sweeps (Sections 7.2 and 7.4) and the single-thread timings (`threads`);
`all --quick` skips those three and takes a few minutes.

Turning-point counts, accuracy figures and KKT residuals should agree with the paper up
to round-off. A run of the six correctness checks (`validate-exact`, `validate-constraints`,
`validate-kkt`, `validate-scaling`, `validate-factor`, `validate-projection`) on Linux
(Debian 12.13, Python 3.12.12, NumPy's bundled OpenBLAS, in the `ghcr.io/astral-sh/uv:python3.12-bookworm-slim`
Docker image) found the same turning points as macOS;
only round-off-level counts, such as zero-length segments and projections, moved. Wall-clock times and memory in the scaling figures and tables depend on
the machine and the BLAS. Elsewhere the absolute numbers will differ, but the ratios
between backends should be similar.

`output.txt` is the console output of `make_figures.py all` and `custom_backend.py` for
the run the paper reports (followed by a rerun of `real-frontier` alone for the rank-20
comparison of Section 7.8, which that run predates, by the `large-scale` and `active-rows` steps, each run alone, and by reruns of `blas`, `osqp` and `scaling` for the DAQP grid), made on 15 December 2026 with cvxcla 3.1.1 in 46 minutes; every
step passed. A complete run with cvxcla 3.1.0 made just before it on the same machine gave
identical output apart from timings: the two releases differ only in how the optimality
check that ends every trace groups its points, which changes its memory, not its result.

The paper summarizes the variability in one sentence; in full: at n >= 320 the medians of
the two runs agree to within 5% for every method (the factor trace at n = 2560 took 1.37 and
1.44 s, 30.2 and 28.9 times faster than the dense one; qpOASES at n = 2560 took 341 and
338 s), except the incremental backend at n = 640 (227 and 277 ms, 22%). On one BLAS
thread (`threads`) the times at n = 640 change by at most 12%; at n = 2560 the factor
backend is unchanged, the dense backend 1.26 times and the incremental one 1.44 times
slower than on all threads.