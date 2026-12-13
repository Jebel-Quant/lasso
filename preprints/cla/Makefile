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

# The MPC submission: the PDF, the LaTeX source (the arXiv tree, which compiles on its
# own) and REPLICATION.txt. The replication materials are not copied: they are this
# folder at the git tag the paper cites (\replref in cla.tex), and REPLICATION.txt says
# where. Create and push that tag on main before uploading.
MPC_DIR  := mpc-submission
MPC_ZIP  := cla-mpc-submission.zip
REPL_TAG := $(shell sed -n 's/^\\newcommand{\\replref}{\(.*\)}$$/\1/p' $(MAIN).tex)
REPL_URL := https://github.com/Jebel-Quant/lasso/tree/$(REPL_TAG)/preprints/cla

.PHONY: mpc
mpc: $(MAIN).pdf $(ARXIV_TARBALL)
	rm -rf $(MPC_DIR) $(MPC_ZIP)
	mkdir -p $(MPC_DIR)
	cp $(MAIN).pdf $(MPC_DIR)/
	cp -R $(ARXIV_SRC) $(MPC_DIR)/source
	@test -n "$(REPL_TAG)" || { echo "no \\replref in $(MAIN).tex" >&2; exit 1; }
	printf '%s\n' \
	  'The replication materials of this article (make_figures.py, its lock file,' \
	  'custom_backend.py, the S&P 500 returns snapshot and the output of a full run)' \
	  'are the folder' '' '  $(REPL_URL)' '' \
	  'of the git tag $(REPL_TAG). replication/README.md there says how to run them.' \
	  > $(MPC_DIR)/REPLICATION.txt
	@git rev-parse -q --verify 'refs/tags/$(REPL_TAG)' >/dev/null \
	  || echo 'warning: tag $(REPL_TAG) does not exist yet; create it on main before uploading' >&2
	cd $(MPC_DIR) && zip -qr ../$(MPC_ZIP) . -x '.*' -x '__MACOSX/*'
	unzip -l $(MPC_ZIP)
