# cvxcla and the CLA of Bailey and López de Prado

The note [`comparison.tex`](comparison.tex), its Markdown counterpart
[`comparison.md`](comparison.md), and the experiments behind them. They compare
cvxcla with the open-source Critical Line Algorithm of Bailey and López de Prado
(BLdP, 2013), in the form PyPortfolioOpt 1.6.0 ships it, on three questions:
where the runtime gap comes from, whether both compute the same frontier, and how
much of the gap survives a fair comparison.

## Experiments

In `python/`.


| Script | Question | Paper |
| --- | --- | --- |
| `bldp_gap.py` | Where does the runtime gap come from? Reads BLdP's source for the per-candidate `np.linalg.inv` calls, then times each part. | Runtime decomposition |
| `bldp_agree.py` | Do both compute the same frontier? A differential test of turning points, weights and lambdas, each segment checked against CVXPY/Clarabel. | Correctness |
| `bldp_fair.py` | How much of the gap may a fair comparison credit to cvxcla, on BLdP's own problem class and with BLdP's bugs fixed? | Runtime on BLdP's problem class |
| `markowitz_todd.py` | BLdP's own validation example: the 10-asset problem of Markowitz and Todd, against their printed tables. | BLdP's own example |
| `inverse_cla.py` | A minimal vectorised CLA that updates an explicit inverse, to separate the algorithm's formulation from cvxcla's design. | Formulation vs design |

The scripts import each other, so keep them in one folder: `bldp_gap.py` uses
`inverse_cla.py`; `bldp_agree.py` uses `bldp_gap.py`; `markowitz_todd.py` uses
`bldp_agree.py`; and `bldp_fair.py` uses `bldp_agree.py`, `bldp_gap.py` and
`inverse_cla.py`.

## Run

From this folder, with [uv](https://docs.astral.sh/uv/), or all at once with
`make experiments` (below). Each script pins Python 3.12 and its dependencies,
cvxcla and PyPortfolioOpt among them, in a PEP 723 header; its `.lock` file beside
it pins every transitive dependency, and `uv run --locked` installs exactly those on
first use:

```bash
uv run --locked python/bldp_gap.py            # n = 20..320, 3 seeds
uv run --locked python/bldp_agree.py
uv run --locked python/bldp_fair.py
uv run --locked python/markowitz_todd.py
uv run --locked python/inverse_cla.py       # verify both modes against cvxcla
```

Each script's docstring lists its options (`--help`), for instance more sizes or
seeds, single-threaded BLAS, or JSON output. The paper's timings were taken on an
Apple M4 Pro with Python 3.12 and NumPy 2.4.6 (Accelerate); expect other numbers
on other machines, and the same conclusions.

## Checks and the community benchmark

- `python/check_listing.py` runs the 39-line CLA of Appendix A exactly as the note
  prints it, and checks what the appendix claims of it against cvxcla. The note has
  no figure script, so `make figures` (and with it CI) runs just this check;
  `make test` runs it too.
- `python/benchmark.py` times cvxcla against PyPortfolioOpt on PyPortfolioOpt's own
  problem class and checks both answers. Anyone can run it without a clone:

  ```bash
  uv run https://raw.githubusercontent.com/Jebel-Quant/lasso/main/preprints/comparison/python/benchmark.py
  ```

## Build

```bash
make              # all three below
make test         # the Appendix A listing, tests/test_scripts.py and tests/test_claims.py
make experiments  # every script of the table above, reports in results/ (~25 min)
make pdf          # comparison.pdf
```

`tests/test_scripts.py` exercises the scripts' building blocks on small problems in a
few seconds. Once uv has cached the dependencies it needs no network:
`uv run --offline tests/test_scripts.py`. `tests/test_claims.py` checks what the note says: each test
names a section and asserts its claim on the problems and seeds behind it (the counts of
Table 3's "as cvxcla" column, how each defect loses or relabels points, the errors on
degenerate inputs, the cycle at κ = 1e16, the Markowitz–Todd example and the listings),
in about half a minute. The CVXPY efficiency check and the timings are left to
`make experiments`. An experiment reruns only when its script,
or one it imports, is newer than its report in `results/`.
