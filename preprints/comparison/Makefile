# Build the note "Revisiting the open-source Critical Line Algorithm of Bailey and López
# de Prado". The rules are shared by every preprint and live in ../Makefile. The note has
# no figure script: python/check_listing.py runs the KKT listing of Appendix A as printed
# and checks its claims against cvxcla, after `make figures` (so in CI) and as `make test`.
#
#   make              the tests, every experiment behind the note, and the PDF
#   make test         check_listing.py, the offline tests of python/ and of the note's claims (~30 s)
#   make experiments  the five experiments of README.md, reports in results/
#   make pdf          comparison.pdf
#
# The experiments run with the options behind the note's numbers, in about 25 minutes on
# an Apple M4 Pro: bldp_gap.py, its single-threaded rerun and bldp_fair.py take 7-8
# minutes each, because the shipped BLdP code grows like n^3.5; the others take seconds.
#
# An experiment reruns only when its script, a script it imports or its lockfile is newer
# than its report; delete results/ to run them all again. Each script pins Python 3.12 and
# its dependencies in a PEP 723 header, and its .lock file pins every transitive one; with
# --locked, uv refuses to run a script whose lockfile no longer matches its header. After
# the first run everything is in uv's cache and the tests need no network
# (`uv run --offline tests/test_scripts.py`).

TEST := uv run --locked python/check_listing.py && uv run --locked tests/test_scripts.py && uv run --locked tests/test_claims.py

EXPERIMENTS := bldp_gap bldp_agree bldp_fair markowitz_todd inverse_cla
RESULTS     := results
# bldp_gap_1thread is bldp_gap.py again with BLAS capped at one thread, for the note's
# claim about single-threaded timings.
REPORTS     := $(addprefix $(RESULTS)/,$(addsuffix .txt,$(EXPERIMENTS) bldp_gap_1thread))

# A report is piped through tee, so the pipe must fail when the script does.
SHELL       := /bin/bash
.SHELLFLAGS := -o pipefail -c

.PHONY: all experiments

all: test experiments pdf

experiments: $(REPORTS)

# The scripts import each other (see README.md), so each report depends on its imports.
$(RESULTS)/bldp_gap.txt:       python/inverse_cla.py
$(RESULTS)/bldp_agree.txt:     python/bldp_gap.py python/inverse_cla.py
$(RESULTS)/markowitz_todd.txt: python/bldp_agree.py python/bldp_gap.py python/inverse_cla.py
$(RESULTS)/bldp_fair.txt:      python/bldp_agree.py python/bldp_gap.py python/inverse_cla.py

# Every experiment runs with its default options, which the note's numbers use (n up to
# 320 for the runtime experiments); the three with raw data also write it as JSON.
ARGS_bldp_gap   := --json $(RESULTS)/bldp_gap.json --figure $(RESULTS)/bldp_gap.pdf
ARGS_bldp_agree := --json $(RESULTS)/bldp_agree.json
ARGS_bldp_fair  := --json $(RESULTS)/bldp_fair.json

$(RESULTS)/%.txt: python/%.py python/%.py.lock
	@mkdir -p $(RESULTS)
	uv run --locked $< $(ARGS_$*) | tee $@.part
	@mv $@.part $@

$(RESULTS)/bldp_gap_1thread.txt: python/bldp_gap.py python/bldp_gap.py.lock python/inverse_cla.py
	@mkdir -p $(RESULTS)
	uv run --locked $< --threads 1 --json $(RESULTS)/bldp_gap_1thread.json | tee $@.part
	@mv $@.part $@

include ../Makefile
