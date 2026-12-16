# cvxcla: an operator-based critical line algorithm for the exact mean–variance frontier

The LaTeX source of the paper on [`cvxcla`](https://github.com/cvxgrp/cvxcla), written
for *Mathematical Programming Computation* (MPC) in the Springer Nature journal template,
and the scripts behind its figures and
checks. The preprint is on SSRN,
[doi:10.2139/ssrn.7583179](https://doi.org/10.2139/ssrn.7583179). It moved here from
[`Jebel-Quant/homotopy`](https://github.com/Jebel-Quant/homotopy), where its history
before the move remains.

## Contents

```
cla.tex                  main file: preamble and an \input of each section
sections/                one .tex per section
supplement/supplement.tex  the supplementary material: the full robustness studies that Section 4.6 summarizes
refs/references.bib      the BibTeX database
cls/sn/                  the Springer Nature class (sn-jnl, December 2024) and BibTeX style, bundled
figures/                 the figure PDFs the paper includes, committed
figures/data/            the frozen S&P 500 returns the data-driven figures use
make_figures.py          redraws the figures and runs the numerical checks
make_figures.py.lock     the script's locked environment
replication/README.md    the README of the replication materials
replication/output.txt   the output of the full replication run, shipped with them
```

## Building

```sh
make reproduce      # every figure and check, then the PDF and the arXiv source
make pdf            # cla.pdf only: pdflatex, BibTeX, pdflatex, pdflatex
make arxiv-check    # package the arXiv source and compile it on its own
make supplement     # supplement/supplement.pdf, after the paper (it cites the paper's labels)
make mpc            # the MPC submission: PDF, supplement and the flat LaTeX source
```

`make figures` runs `make_figures.py all`; `make reproduce` runs it, then builds the PDF
and checks the arXiv source.

`make mpc` builds `mpc-submission/` and `cla-mpc-submission.zip`: `cla.pdf`,
`supplementary-material.pdf`, the LaTeX source tree that `make arxiv` builds, which compiles on its own, and
`REPLICATION.txt`. The Springer Nature
template asks for one `.tex` file; the sections are still `\input`, so flatten them before
uploading if the submission system insists. The replication materials are not
bundled: they are this folder at the git tag `cla-mpc-v3`, which the paper cites
(`\replref` in `cla.tex`) and `REPLICATION.txt` names. Create and push the tag on
`main` once this folder is final, before uploading; `make mpc` warns while it is missing. The JSS version of the paper, rejected without review in
December 2026, is in the git history up to commit `cfdb4f3`.

The shared rules in [`../Makefile`](../Makefile) put `cls/sn/` on TeX's and BibTeX's
search paths, so no system install of the template is needed, and the arXiv source
carries the class and style at its root.

## Figures and checks

Unlike the other preprints here, this one's figures are committed, and CI does not
redraw them: the scaling figures and tables report wall-clock times, which change from
machine to machine. Redraw them by hand:

```sh
uv run make_figures.py all            # every figure and every check
uv run make_figures.py all --quick    # without the two slow scaling sweeps
uv run make_figures.py frontier       # one figure
```
