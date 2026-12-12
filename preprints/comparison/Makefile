# Build the note "Revisiting the open-source Critical Line Algorithm of Bailey and López
# de Prado". The rules are shared by every preprint and live in ../Makefile. The note has
# no figure script: python/check_listing.py runs the KKT listing of Appendix A as printed
# and checks its claims against cvxcla, after `make figures` (so in CI) and as `make test`.
# The experiments in python/ take minutes to hours and are run by hand; see README.md.
TEST := uv run python/check_listing.py
include ../Makefile
