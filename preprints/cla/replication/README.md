# Replication materials for "cvxcla: An Operator-Based Critical Line Algorithm in Python"

This script reproduces every figure, table and number in the paper. It is the experiment
script of cvxcla 2.7.1 (`experiments/make_figures.py` at tag `v2.7.1`), less one
external timing baseline and two steps (covariance estimators, resampled frontiers) whose
results the paper does not use, and extended with the steps and checks listed under
Computational details in the paper (among them `worked-example`, `threads` and the KKT
certificate of the largest traces). `real-frontier` no longer draws a figure, since the
paper uses only its numbers. The paper describes cvxcla 3.0.1, and the script pins it.

The materials are the folder `preprints/cla/` of
[Jebel-Quant/lasso](https://github.com/Jebel-Quant/lasso), and the tag `cla-mpc-v1`
freezes them as submitted. Paths below are relative to that folder:

```
make_figures.py                          every figure and every numerical check
make_figures.py.lock                     the script's locked environment
replication/custom_backend.py            the complete block-diagonal backend of Section 5.2
replication/custom_backend.py.lock       its locked environment
replication/output.txt                   the console output of `all` and of custom_backend.py, for comparison
figures/data/sp500_pct_returns.parquet   the frozen S&P 500 daily returns used by the data-driven steps
fetch_sp500.py                           how that snapshot was made, for provenance only
```

## Running

```sh
git clone --depth 1 --branch cla-mpc-v1 https://github.com/Jebel-Quant/lasso.git
cd lasso/preprints/cla
```

Then install [uv](https://docs.astral.sh/uv/). The script declares its exact dependencies
(PEP 723 inline metadata, pinned, including `cvxcla==3.0.1`), so `uv run` installs them
into an isolated environment:

```sh
uv run make_figures.py all            # every figure and every check, writes figures/
uv run make_figures.py all --quick    # the same, without the three slow steps
uv run make_figures.py frontier       # one figure; run with no argument for the list
uv run replication/custom_backend.py  # the backend of Section 5.2 against the dense matrix
```

Inputs are drawn from fixed seeds and the returns are committed, so after the packages
are installed nothing is downloaded.

## Expected runtime and output

The paper's results were computed with cvxcla 2.7.1 on an Apple M4 Pro (14 cores, 48 GB) under macOS 15.6.1
with Python 3.14.6. On that machine `all` takes under an hour, nearly all of it in the
two scaling sweeps (Sections 7.2 and 7.4) and the single-thread timings (`threads`);
`all --quick` skips those three and takes a few minutes.

Turning-point counts, accuracy figures and KKT residuals should agree with the paper up
to round-off. A run of the six correctness checks (`validate-exact`, `validate-constraints`,
`validate-kkt`, `validate-scaling`, `validate-factor`, `validate-projection`) on Linux
(Debian, Python 3.12, OpenBLAS, in Docker) found the same turning points as macOS;
only round-off-level counts, such as zero-length segments and projections, moved. Wall-clock times and memory in the scaling figures and tables depend on
the machine and the BLAS. Elsewhere the absolute numbers will differ, but the ratios
between backends should be similar.

`output.txt` is the console output of `make_figures.py all` and `custom_backend.py` with
cvxcla 3.0.1, run on 12 December 2026 from these materials on the same machine, by then
upgraded to macOS 26.6.2. `all` took 60 minutes and every step passed. The
turning-point counts equal the paper's and the KKT residuals agree up to round-off; the
worked example prints 4732 portfolios, not 4731, because `interpolate` now also returns
the last turning point. The times lie within the ranges the paper gives over its three
runs: at n = 2560 the factor backend is 33.9 times faster than the dense one (32 to 36),
the Clarabel grid takes 1.9 s (1.8 to 3.0) and qpOASES 8.9 times the dense trace (8 to
12).
