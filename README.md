# lasso

Preprints on the identity between Markowitz's Critical Line Algorithm and the LASSO
path, each with its LaTeX source and the code and data behind it.

## Preprints

- [`preprints/lasso/`](preprints/lasso) — *The Efficient Frontier from a LASSO Solver*,
  published in the *Journal of Reproducible Statistics* 1, 7 (2026)
  ([doi:10.68365/jrepstat.2026.7](https://doi.org/10.68365/jrepstat.2026.7);
  [arXiv:2609.37108](https://arxiv.org/abs/2609.37108)): one script that reproduces
  every figure and number, a script that fetches the Fama-French returns it checks
  against, and an R check. See [`preprints/lasso/README.md`](preprints/lasso/README.md).
- [`preprints/constrained_lasso/`](preprints/constrained_lasso) — *The Constrained LASSO
  is a Portfolio*, published in the *Journal of Reproducible Statistics* 1, 10 (2026)
  ([doi:10.68365/jrepstat.2026.10](https://doi.org/10.68365/jrepstat.2026.10)): the
  identity run the other way, computing constrained-LASSO paths with
  an unmodified CLA, and one script that reproduces every figure and number. See
  [`preprints/constrained_lasso/README.md`](preprints/constrained_lasso/README.md).
- [`preprints/cla/`](preprints/cla) — *`cvxcla`: an operator-based critical line
  algorithm for the exact mean–variance frontier*, the software paper for
  Mathematical Programming Computation, moved here from
  [`Jebel-Quant/homotopy`](https://github.com/Jebel-Quant/homotopy). It is built from the
  journal's class and a BibTeX bibliography, and its figures are committed rather than
  drawn in CI. See [`preprints/cla/README.md`](preprints/cla/README.md).
- [`preprints/comparison/`](preprints/comparison) — *Revisiting the Open-Source Critical
  Line Algorithm of Bailey and López de Prado: Speed, Correctness and Robustness*, an
  SSRN preprint (7682727), moved here from
  [`cvxgrp/cvxcla`](https://github.com/cvxgrp/cvxcla): the note, its Markdown
  counterpart, the five experiments behind it, a community benchmark against
  PyPortfolioOpt, and a check that runs the CLA printed in its appendix. See
  [`preprints/comparison/README.md`](preprints/comparison/README.md).

## Reproducing the results

One command regenerates every result in every preprint, from the repository root:

```sh
make reproduce                        # every preprint, one after another
make -C preprints/lasso reproduce     # one preprint
```

In each preprint it runs `make figures` (the data, the figures and every number the text
quotes), `make test` (the checks against those numbers), `make pdf`, and `make arxiv-check`
(the arXiv source compiled on its own). The preprints run one at a time, because the
timings in `preprints/cla/` would otherwise measure the others' load.

Each preprint's numbers and figures come from one Python script, `python/make_figures.py`, run
with [uv](https://docs.astral.sh/uv/). Its dependencies are pinned in the script itself
([PEP 723](https://peps.python.org/pep-0723/)), and `python/make_figures.py.lock` next to it
fixes Python 3.12 and every package to an exact version and hash, so a rerun uses the
environment that produced the PDF. Everything is seeded and runs offline, except the
download of the Fama-French returns in `preprints/lasso/`, which are not
redistributed; without them, the script skips that check.

```sh
cd preprints/lasso
uv run python/make_figures.py          # draw the figures and print every number in the note
uv run python/make_figures.py test     # check those numbers against tolerances
```

[`Introduction.md`](Introduction.md) explains the setup in full and how to add a
preprint. [`Reproducibility.md`](Reproducibility.md) explains why this matters, with
stories of what goes wrong without it, here and elsewhere.

## Layout

Each folder in `preprints/` holds one preprint: a single `.tex` file with a
`\documentclass`, the Python behind its experiments, and a `Makefile` that is just
`include ../Makefile`. A preprint written for a journal, like `preprints/cla/`, may also
have its body in `sections/`, a BibTeX bibliography in `refs/` and the journal's class
bundled with it; the shared rules run BibTeX and find the class for it. The rules (`pdf`, `figures`, `test`, `clean`) live in
[`preprints/Makefile`](preprints/Makefile), with `arxiv` and `arxiv-check` to package the
arXiv source. The Python code sits in `python/`, each script
next to its lockfile; `python/make_figures.py`, if present, writes the
figures to `figures/`.

```sh
make -C preprints pdf          # build every preprint
make -C preprints/lasso pdf    # build one
```

Every pull request into `main` builds all the preprints. When it is merged, the PDFs are
published on the [`paper`](../../tree/paper) branch, with an `index.html` that links each
one by its title. GitHub Pages serves that branch at
<https://jebel-quant.github.io/lasso/>. Each preprint's arXiv source, its `.tex` and the
figures it includes, is published on the [`arxiv`](../../tree/arxiv) branch as
`arxiv/<preprint>.tar.gz` and as `arxiv/<preprint>.zip`, ready to upload; CI first compiles each tarball on its own, as
arXiv will.
