# /// script
# requires-python = "==3.12.13"
# dependencies = [
#     "clarabel==0.11.1",
#     "cvxcla==3.1.3",
#     "cvxpy==1.9.3",
#     "numpy==2.4.6",
#     # scikit-base (a PyPortfolioOpt dependency) imports packaging without declaring it.
#     "packaging==26.3",
#     "pyportfolioopt==1.6.0",
# ]
# ///
r"""Check the R package CLA against the same independent solver as bldp_agree.py.

The R package CLA 0.96-3 (Shi and Maechler) implements the CLA for box bounds and a
budget on a dense covariance, the same scope as PyPortfolioOpt's. This script runs it
on the 90 problems of ``bldp_agree.py`` (eight families over seeds 0 to 2) and applies
that script's checks unchanged:

``exact``      feasible to ``1e-9``, spans lambda from inf to 0, objective gap below
               ``1e-8`` against Clarabel at every turning point and segment midpoint;
``efficient``  every vertex and chord midpoint of the trace's polyline is a
               minimum-variance portfolio for its own return, and the polyline runs
               from a maximum-return to the global minimum-variance portfolio;
``same set``   the trace gives cvxcla's set of portfolios (every turning point of each
               within ``1e-8`` of the other's polyline).

R returns its turning points with finite lambdas only: the first is the maximum-return
vertex at the lambda where the first asset enters, so the path above it is that vertex,
held still. It is prepended at ``lambda = inf``, as the checks expect. The R package is
run through ``Rscript`` (``rcla_trace.R``), one problem per process, with a time limit
standing in for an iteration cap it does not have.

Usage (R with the package CLA installed, ``install.packages("CLA")``):
    uv run replication/rcla_agree.py
    uv run replication/rcla_agree.py --seeds 1 --families generic tied
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # for bldp_agree and bldp_gap
from bldp_agree import FAMILIES, Problem, agreement, efficient, run, validate

TIME_LIMIT = 120.0  # seconds per problem; R's loop has no iteration cap of its own
WELL_POSED = ("generic", "shorting", "conditioning", "binding")
INFEASIBLE = "uB=0.9/n"  # sum(uB) < 1: no feasible portfolio


def r_trace(p: Problem) -> tuple[np.ndarray, np.ndarray]:
    """Trace ``p`` with R's CLA; return (turning-point weights as rows, lambdas with inf first)."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        n = len(p["mean"])
        np.savetxt(d / "n.txt", [n], fmt="%d")
        for name, values in (("mean", p["mean"]), ("cov", p["cov"].ravel()), ("lb", p["lb"]), ("ub", p["ub"])):
            np.savetxt(d / f"{name}.txt", values, fmt="%.17g")
        proc = subprocess.run(
            ["Rscript", str(HERE / "rcla_trace.R"), str(d)],
            capture_output=True,
            text=True,
            timeout=TIME_LIMIT,
            check=False,
        )
        if proc.returncode != 0:
            lines = [line for line in proc.stderr.splitlines() if line.strip()]
            raise RuntimeError(" ".join(lines[-2:])[:160] if lines else "Rscript failed")
        weights = np.atleast_2d(np.loadtxt(d / "weights.txt", ndmin=2))
        lambdas = np.atleast_1d(np.loadtxt(d / "lambdas.txt"))
    return np.vstack([weights[:1], weights]), np.r_[np.inf, lambdas]


def check(p: Problem) -> dict[str, object]:
    """Run R's CLA and cvxcla on one problem, validate R's trace and compare it with cvxcla's."""
    verdict: dict[str, object]
    try:
        r = r_trace(p)
    except subprocess.TimeoutExpired:
        verdict, r = {"status": "timeout"}, None
    except RuntimeError as exc:
        verdict, r = {"status": "error", "message": str(exc)}, None
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            verdict = validate(p, *r)
            verdict.update(efficient(p, *r))
    try:
        ours = run("cvxcla", p)
    except Exception as exc:  # noqa: BLE001 -- a refusal is a finding, reported as such
        verdict["cvxcla"] = type(exc).__name__
    else:
        verdict["cvxcla"] = "traced"
        if r is not None:
            verdict["pair"] = agreement(r, ours)
    return verdict


def _cell(v: dict[str, object]) -> str:
    """R's verdict on one problem, compactly."""
    if v["status"] in {"exact", "wrong"}:
        same = v.get("pair", {}).get("same_set")
        tail = "" if same is None else (", same set" if same else f", off cvxcla by {v['pair']['missing']:.1e}")
        return f"{v['status']}, {'efficient' if v['efficient'] else 'not efficient'} ({v['points']} pts{tail})"
    return f"{v['status']}: {v.get('message', '')}".rstrip(": ")


def main() -> None:
    """Run every family and seed, print one line per problem and a summary by family."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    parser.add_argument("--seeds", type=int, default=3, help="instances per problem in each family")
    args = parser.parse_args()

    version = subprocess.run(
        ["Rscript", "-e", 'cat(R.version.string, "| CLA", as.character(packageVersion("CLA")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    print(f"R: {version}")
    rows: list[tuple[str, str, dict[str, object]]] = []
    for family in args.families:
        for seed in range(args.seeds):
            for p in FAMILIES[family](np.random.default_rng(seed)):
                v = check(p)
                rows.append((family, p["label"], v))
                print(f"{family:15s} {p['label'] + f' seed={seed}':28s} R: {_cell(v)}", flush=True)

    print("\nBy family (R's CLA; 'efficient' against Clarabel alone, 'same set' as cvxcla's frontier):")
    for family in args.families:
        vs = [v for f, _, v in rows if f == family]
        status = Counter(str(v["status"]) for v in vs)
        eff = sum(bool(v.get("efficient")) for v in vs)
        same = sum(bool(v.get("pair", {}).get("same_set")) for v in vs)
        print(f"  {family:15s} {len(vs):3d} problems  efficient {eff:3d}  same set {same:3d}  {dict(status)}")

    def tally(name: str, keep: list[dict[str, object]]) -> None:
        status = Counter(str(v["status"]) for v in keep)
        eff = sum(bool(v.get("efficient")) for v in keep)
        print(f"  {name}: {len(keep)} problems, efficient {eff}, {dict(status)}")

    print("\nTotals:")
    tally("well-posed (generic, shorting, conditioning, binding; feasible)", [v for f, lab, v in rows if f in WELL_POSED and lab != INFEASIBLE])
    tally("infeasible bounds", [v for f, lab, v in rows if f in WELL_POSED and lab == INFEASIBLE])
    tally("degenerate (all-equal, tied, duplicated, rank-deficient)", [v for f, _, v in rows if f not in WELL_POSED])


if __name__ == "__main__":
    main()
