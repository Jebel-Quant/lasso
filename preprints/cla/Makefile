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

# The MPC submission: the PDF and the LaTeX source (the arXiv tree, which compiles on its
# own). MPC's technical editor takes the code from the
# GitHub repository of the package, so no package or replication bundle is built here.
MPC_DIR := mpc-submission
MPC_ZIP := cla-mpc-submission.zip

.PHONY: mpc
mpc: $(MAIN).pdf $(ARXIV_TARBALL)
	rm -rf $(MPC_DIR) $(MPC_ZIP)
	mkdir -p $(MPC_DIR)
	cp $(MAIN).pdf $(MPC_DIR)/
	cp -R $(ARXIV_SRC) $(MPC_DIR)/source
	cd $(MPC_DIR) && zip -qr ../$(MPC_ZIP) . -x '.*' -x '__MACOSX/*'
	unzip -l $(MPC_ZIP)
