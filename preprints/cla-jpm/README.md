# Resampled frontiers, exactly

A paper for *The Journal of Portfolio Management*, in draft: [`cla-jpm.tex`](cla-jpm.tex).
It uses the exact frontier of the critical line algorithm (cvxcla) to run Michaud-style
resampling at scale on the S&P 500, and measures against known true parameters what
resampling buys.

## Relation to the cvxcla paper

This is a separate paper from [`../cla`](../cla), which is under review at *Mathematical
Programming Computation*. It cites that paper for the algorithm and does not restate its
results; its own contribution is the resampling study. Do not submit it while the MPC
paper is under review without telling both editors.

## Run

With [uv](https://docs.astral.sh/uv/):

    make figures   # the study, about 90 s: figures/*.pdf and figures/results.tex
    make test      # 20 draws, with checks that each rank portfolio is exact and feasible
    make pdf       # cla-jpm.pdf

`python/make_figures.py` pins Python 3.14.6 and cvxcla 3.1.3, with its environment
locked in `python/make_figures.py.lock`. It reads the S&P 500 snapshot of the cvxcla
paper, `../cla/figures/data/sp500_pct_returns.parquet`.

## Open items

- Sections 2, 5 and 6 and the limits paragraph of Section 4 are TODO.
- The population means: the 2021-2026 sample means are high (the true frontier reaches
  about 90% a year); consider shrunk means or a longer history.
- Check the references against the publishers' records, and JPM's current author
  guidelines (length, abstract, Key Findings, reference style).
