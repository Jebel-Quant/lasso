# Build the cvxcla paper for Mathematical Programming Computation. The rules are shared
# by every preprint and live in ../Makefile. The Springer Nature class and BibTeX style
# are bundled under cls/sn/, the body is in sections/, and the bibliography is BibTeX's,
# from refs/references.bib.
#
# Unlike the other preprints, this one's figures are committed: its scaling figures report
# wall-clock times, so CI does not redraw them. `make figures` redraws them all and runs
# every numerical check (make_figures.py all), so `make test` has nothing left to run;
# `make reproduce` does both and builds the PDF.
FIGURES      := make_figures.py
FIGURES_ARGS := all
TEST         := true
include ../Makefile

# The code listings of Sections 5 and 6 are files in listings/, included verbatim with
# \VerbatimInput (make_figures.py article-code runs them). The arXiv source is flat, so
# they are copied to its root, where cla.tex looks when listings/ is absent.
LISTINGS := $(wildcard listings/*.py listings/*.out)
INCLUDED += $(LISTINGS)
$(MAIN).pdf $(ARXIV_TARBALL): $(LISTINGS)

# The supplementary material: the full results of the robustness studies that Appendix A
# summarizes. It cites the paper's labels through xr-hyper, so it is built after the paper
# and from its own folder, with the bundled class on the search path.
SUPP := supplement/supplement

.PHONY: supplement
supplement: $(SUPP).pdf

$(SUPP).pdf: $(SUPP).tex $(MAIN).pdf figures/degeneracy.pdf
	@test "$$(grep '^\\newcommand{\\replref}' $(SUPP).tex)" = "$$(grep '^\\newcommand{\\replref}' $(MAIN).tex)" \
	  || { echo "$(SUPP).tex and $(MAIN).tex name different tags in \\replref" >&2; exit 1; }
	cd $(dir $(SUPP)) && TEXINPUTS=.:../cls/sn/: $(LATEX) $(LATEXOPTS) $(notdir $(SUPP)).tex >/dev/null
	cd $(dir $(SUPP)) && TEXINPUTS=.:../cls/sn/: $(LATEX) $(LATEXOPTS) $(notdir $(SUPP)).tex
	@! grep -q -E 'Reference .* undefined' $(SUPP).log || { echo "$(SUPP): undefined references"; exit 1; }

# The MPC submission: the PDF, the supplementary material, the LaTeX source (the arXiv
# tree, which compiles on its own), the software and REPLICATION.txt. MPC reviews the
# software with the paper and archives it with the article, so the bundle carries it:
# software/ is the source distribution of the cvxcla release the scripts pin, fetched from
# the URL in make_figures.py.lock and checked against the hash there; replication-materials/
# is this folder's committed replication files, the same as at the git tag the paper cites
# (\replref in cla.tex). The workflow publication.yml runs this target when that tag is
# pushed and publishes the zip on the `publication` branch, which holds nothing else.
MPC_DIR  := mpc-submission
MPC_ZIP  := cla-mpc-submission.zip
REPL_TAG := $(shell sed -n 's/^\\newcommand{\\replref}{\(.*\)}$$/\1/p' $(MAIN).tex)
REPL_URL := https://github.com/Jebel-Quant/lasso/tree/$(REPL_TAG)/preprints/cla
REPL_FILES := make_figures.py make_figures.py.lock fetch_sp500.py replication listings figures/data
SRC_URL  := $(shell sed -n 's/^\\newcommand{\\repourl}{\(.*\)}$$/\1/p' $(MAIN).tex)
CVXCLA_SDIST   := $(shell awk '/^name = "cvxcla"/{f=1} f&&/^sdist/{print; exit}' make_figures.py.lock)
CVXCLA_URL     := $(shell echo '$(CVXCLA_SDIST)' | sed -n 's/.*url = "\([^"]*\)".*/\1/p')
CVXCLA_SHA256  := $(shell echo '$(CVXCLA_SDIST)' | sed -n 's/.*hash = "sha256:\([0-9a-f]*\)".*/\1/p')
CVXCLA_VERSION := $(shell awk '/^name = "cvxcla"/{f=1} f&&/^version/{print; exit}' make_figures.py.lock | sed -n 's/.*"\(.*\)".*/\1/p')
CVXCLA_DOI     := $(shell awk '/^@Manual\{cvxcla,/{f=1} f&&/doi/{print; exit}' refs/references.bib | sed -n 's/.*{\(.*\)}.*/\1/p')

.PHONY: mpc
mpc: $(MAIN).pdf $(SUPP).pdf $(ARXIV_TARBALL)
	@test -n "$(REPL_TAG)" || { echo "no \\replref in $(MAIN).tex" >&2; exit 1; }
	@test -n "$(CVXCLA_URL)" -a -n "$(CVXCLA_SHA256)" || { echo "no cvxcla sdist in make_figures.py.lock" >&2; exit 1; }
	@git diff --quiet HEAD -- $(REPL_FILES) \
	  || { echo "the replication files have uncommitted changes; commit them first" >&2; exit 1; }
	rm -rf $(MPC_DIR) $(MPC_ZIP)
	mkdir -p $(MPC_DIR)/software $(MPC_DIR)/replication-materials
	cp $(MAIN).pdf $(MPC_DIR)/
	cp $(SUPP).pdf $(MPC_DIR)/supplementary-material.pdf
	cp -R $(ARXIV_SRC) $(MPC_DIR)/source
	curl -sSfL -o $(MPC_DIR)/software/$(notdir $(CVXCLA_URL)) '$(CVXCLA_URL)'
	echo '$(CVXCLA_SHA256)  $(MPC_DIR)/software/$(notdir $(CVXCLA_URL))' | shasum -a 256 -c -
	git ls-files -z -- $(REPL_FILES) | xargs -0 tar cf - | tar xf - -C $(MPC_DIR)/replication-materials
	printf '%s\n' \
	  'This bundle holds, besides the article, its supplementary material and its LaTeX' \
	  'source, the software the article describes and the materials that reproduce it.' \
	  '' \
	  'software/$(notdir $(CVXCLA_URL))' \
	  '  The source distribution of cvxcla $(CVXCLA_VERSION), as published on PyPI and checked' \
	  '  against the hash in replication-materials/make_figures.py.lock. The release is' \
	  '  archived on Zenodo, doi:$(CVXCLA_DOI); its source is' \
	  '  $(SRC_URL)/tree/v$(CVXCLA_VERSION).' \
	  '' \
	  'replication-materials/' \
	  '  The files that reproduce every figure, table and number of the article and its' \
	  '  supplementary material: make_figures.py, the code listings of Sections 5.2 and 6,' \
	  '  the comparison scripts of Section S5, the S&P 500 returns snapshot, and the console' \
	  '  output of the runs the article reports. Each script pins its Python interpreter' \
	  '  and its packages (PEP 723 metadata and a uv lock file), and uv installs both.' \
	  '  replication-materials/replication/README.md says how to run them. They are also' \
	  '  the folder' '' '    $(REPL_URL)' '' \
	  '  of the git tag $(REPL_TAG).' \
	  > $(MPC_DIR)/REPLICATION.txt
	@git rev-parse -q --verify 'refs/tags/$(REPL_TAG)' >/dev/null \
	  || echo 'warning: tag $(REPL_TAG) does not exist yet; create it on main before uploading' >&2
	cd $(MPC_DIR) && zip -qr ../$(MPC_ZIP) . -x '.*' -x '__MACOSX/*'
	unzip -l $(MPC_ZIP)
