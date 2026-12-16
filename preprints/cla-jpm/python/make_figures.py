# /// script
# requires-python = "==3.14.6"
# dependencies = [
#     "cvxcla==3.1.3",
#     "matplotlib==3.11.0",
#     "numpy==2.4.6",
#     "pandas==3.0.3",
#     "pyarrow==24.0.0",
# ]
# ///
r"""The resampling study of the JPM paper: resampled frontiers built from exact frontiers.

The population is the S&P 500 snapshot of the cvxcla paper (494 stocks, 1213 trading days,
``../cla/figures/data/sp500_pct_returns.parquet``): its sample mean and covariance are taken
as the true parameters. Each draw simulates a history of the same length from a normal
distribution with those parameters, estimates the mean and the covariance from it, and
traces the exact long-only, fully invested frontier of the estimates with cvxcla.

Resampling in the sense of Michaud (1998) averages, across draws, the portfolios at the
same rank on each draw's frontier: rank ``u`` in [0, 1] is the portfolio whose estimated
return lies the fraction ``u`` of the way from the draw's minimum-variance portfolio
(u = 0) to its maximum-return portfolio (u = 1). Between two turning points the weights
and the return are both affine in lambda, so the weights are affine in the return, and
the portfolio at rank ``u`` is an exact interpolation of two turning points, not a
solve on a grid.

Every portfolio is then judged under the true parameters: the draw's own frontier
portfolios (what a single optimization on noisy estimates delivers), the resampled
averages, and the true frontier itself.

    uv run python/make_figures.py          the full study, figures and figures/results.tex
    uv run python/make_figures.py test     a small run with checks of exactness and feasibility
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cvxcla import CLA

HERE = Path(__file__).resolve().parent.parent
DATA = HERE.parent / "cla" / "figures" / "data" / "sp500_pct_returns.parquet"
FIGURES = HERE / "figures"

SEED = 20261216
DRAWS = 1000  # resampled histories in the full run
TEST_DRAWS = 20
RANKS = np.linspace(0.0, 1.0, 101)  # positions along each frontier
ANNUAL = 252  # trading days per year
HELD = 1e-4  # a weight above this counts as a holding


def long_only(n: int) -> dict:
    """The long-only, fully invested problem of the cvxcla paper."""
    return {"lower_bounds": np.zeros(n), "upper_bounds": np.ones(n), "a": np.ones((1, n)), "b": np.ones(1)}


def frontier_points(mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turning points of the exact frontier, from maximum return to minimum variance.

    Returns the weights (one row per turning point) and their returns under ``mean``.
    """
    cla = CLA(mean=mean, covariance=cov, **long_only(len(mean)))
    pts = sorted(cla.turning_points, key=lambda tp: -tp.lamb)  # lambda = inf first
    weights = np.array([tp.weights for tp in pts])
    return weights, weights @ mean


def at_ranks(weights: np.ndarray, returns: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """The frontier portfolios at the given ranks, by exact interpolation in the return.

    ``returns`` falls from the first turning point (maximum return) to the last (minimum
    variance). A segment of zero return change (a step at a tie) is skipped, since both
    of its ends hold portfolios of the same return.
    """
    lo, hi = returns[-1], returns[0]
    targets = lo + ranks * (hi - lo)
    out = np.empty((len(ranks), weights.shape[1]))
    # Ascending returns for np.searchsorted: reverse the trace.
    r = returns[::-1]
    w = weights[::-1]
    for i, target in enumerate(targets):
        k = int(np.searchsorted(r, target, side="left"))
        if k == 0:
            out[i] = w[0]
        elif k >= len(r):
            out[i] = w[-1]
        else:
            r0, r1 = r[k - 1], r[k]
            t = 0.0 if r1 == r0 else (target - r0) / (r1 - r0)
            out[i] = (1.0 - t) * w[k - 1] + t * w[k]
    return out


def risk(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """The volatility of each row of ``weights`` under ``cov``."""
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", weights, cov, weights), 0.0))


def true_frontier_curve(weights: np.ndarray, mean: np.ndarray, cov: np.ndarray, per_segment: int = 40):
    """Volatility and return along the true frontier, densely sampled within each segment."""
    rows = [
        (1.0 - t) * a + t * b
        for a, b in zip(weights[:-1], weights[1:], strict=True)
        for t in np.linspace(0.0, 1.0, per_segment, endpoint=False)
    ]
    rows.append(weights[-1])
    w = np.array(rows)
    return risk(w, cov), w @ mean


@dataclass
class Study:
    """Accumulated results of the resampling run."""

    draws: int
    seconds_trace: list[float]
    turning_points: list[int]
    sum_weights: np.ndarray  # sum over draws of the rank-u portfolio, (ranks, n)
    true_ret: np.ndarray  # true return of each draw's rank-u portfolio, (draws, ranks)
    true_vol: np.ndarray
    est_ret: np.ndarray  # the draw's own estimate of that return and volatility
    est_vol: np.ndarray
    holdings: np.ndarray  # names held by each draw's rank-u portfolio, (draws, ranks)


def run(draws: int, mean: np.ndarray, cov: np.ndarray, days: int, *, check: bool = False) -> Study:
    """Resample ``draws`` histories of ``days`` days and trace each draw's exact frontier."""
    rng = np.random.default_rng(SEED)
    n = len(mean)
    chol = np.linalg.cholesky(cov)
    k = len(RANKS)
    s = Study(
        draws, [], [], np.zeros((k, n)),
        *(np.empty((draws, k)) for _ in range(4)),
        np.empty((draws, k), dtype=int),
    )
    for b in range(draws):
        sample = mean + rng.standard_normal((days, n)) @ chol.T
        m_hat = sample.mean(axis=0)
        c_hat = np.cov(sample, rowvar=False)
        start = time.perf_counter()
        weights, returns = frontier_points(m_hat, c_hat)
        s.seconds_trace.append(time.perf_counter() - start)
        s.turning_points.append(len(weights))
        w_u = at_ranks(weights, returns, RANKS)
        if check:
            target = returns[-1] + RANKS * (returns[0] - returns[-1])
            assert np.allclose(w_u @ m_hat, target, rtol=0, atol=1e-12 * max(1.0, abs(returns).max())), "rank return"
            assert np.allclose(w_u.sum(axis=1), 1.0, atol=1e-12), "budget"
            assert w_u.min() >= -1e-12, "long only"
        s.sum_weights += w_u
        s.true_ret[b], s.true_vol[b] = w_u @ mean, risk(w_u, cov)
        s.est_ret[b], s.est_vol[b] = w_u @ m_hat, risk(w_u, c_hat)
        s.holdings[b] = (w_u > HELD).sum(axis=1)
    return s


def shortfall(vol: np.ndarray, ret: np.ndarray, curve_vol: np.ndarray, curve_ret: np.ndarray) -> np.ndarray:
    """How far each (vol, ret) lies below the true frontier at the same volatility.

    The upper branch of the frontier is increasing in volatility, so its return at a given
    volatility is read off by interpolation of the densely sampled curve.
    """
    order = np.argsort(curve_vol)
    best = np.interp(vol, curve_vol[order], curve_ret[order])
    return best - ret


def figures(s: Study, mean: np.ndarray, cov: np.ndarray, true_w: np.ndarray) -> dict[str, float]:
    """Draw the figures and return the numbers the paper quotes."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    a_ret, a_vol = ANNUAL, np.sqrt(ANNUAL)
    curve_vol, curve_ret = true_frontier_curve(true_w, mean, cov)
    resampled = s.sum_weights / s.draws
    rs_ret, rs_vol = resampled @ mean, risk(resampled, cov)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(100 * a_vol * curve_vol, 100 * a_ret * curve_ret, color="black", lw=1.4, label="True frontier")
    ax.plot(100 * a_vol * s.est_vol.mean(0), 100 * a_ret * s.est_ret.mean(0), color="#c44e52", ls="--", lw=1.2,
            label="Estimated frontier, as promised (mean over draws)")
    ax.plot(100 * a_vol * s.true_vol.mean(0), 100 * a_ret * s.true_ret.mean(0), color="#c44e52", lw=1.2,
            label="Estimated frontier, as delivered (mean over draws)")
    ax.plot(100 * a_vol * rs_vol, 100 * a_ret * rs_ret, color="#4c72b0", lw=1.4, label="Resampled frontier, as delivered")
    ax.set_xlabel("Annualized volatility (%)")
    ax.set_ylabel("Annualized expected return (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "resampled_frontier.pdf")
    plt.close(fig)

    held_rs = (resampled > HELD).sum(axis=1)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(RANKS, np.median(s.holdings, axis=0), color="#c44e52", label="Estimated frontier (median over draws)")
    ax.fill_between(RANKS, np.percentile(s.holdings, 10, axis=0), np.percentile(s.holdings, 90, axis=0),
                    color="#c44e52", alpha=0.15, lw=0, label="10th to 90th percentile")
    ax.plot(RANKS, held_rs, color="#4c72b0", label="Resampled frontier")
    ax.set_xlabel("Position on the frontier (0 = minimum variance, 1 = maximum return)")
    ax.set_ylabel(f"Names held (weight > {HELD:g})")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "holdings.pdf")
    plt.close(fig)

    loss_single = shortfall(s.true_vol.ravel(), s.true_ret.ravel(), curve_vol, curve_ret).reshape(s.true_vol.shape)
    loss_rs = shortfall(rs_vol, rs_ret, curve_vol, curve_ret)
    mid = len(RANKS) // 2
    secs = np.array(s.seconds_trace)
    return {
        "Draws": s.draws,
        "TraceMedianMs": 1e3 * float(np.median(secs)),
        "TraceTotalS": float(secs.sum()),
        "TurningPointsMedian": float(np.median(s.turning_points)),
        "TurningPointsMin": float(min(s.turning_points)),
        "TurningPointsMax": float(max(s.turning_points)),
        "TrueFrontierPoints": float(len(true_w)),
        "PromisedReturnMid": 100 * a_ret * float(s.est_ret[:, mid].mean()),
        "DeliveredReturnMid": 100 * a_ret * float(s.true_ret[:, mid].mean()),
        "ResampledReturnMid": 100 * a_ret * float(rs_ret[mid]),
        "ShortfallSingleMid": 100 * a_ret * float(loss_single[:, mid].mean()),
        "ShortfallResampledMid": 100 * a_ret * float(loss_rs[mid]),
        "HoldingsSingleMid": float(np.median(s.holdings[:, mid])),
        "HoldingsResampledMid": float(held_rs[mid]),
    }


def write_results(numbers: dict[str, float]) -> None:
    """Write the quoted numbers as LaTeX macros, \\resDraws and the like, to figures/results.tex."""
    lines = ["% Written by python/make_figures.py; do not edit."]
    for key, value in numbers.items():
        text = f"{value:,.0f}" if float(value).is_integer() and abs(value) >= 10 else f"{value:.2f}"
        lines.append(f"\\newcommand{{\\res{key}}}{{{text.replace(',', '{,}')}}}")
    (FIGURES / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> None:
    """Run the full study, or with ``test`` a small one with checks."""
    test = argv[:1] == ["test"]
    if argv and not test:
        sys.exit(f"usage: {Path(__file__).name} [test]")
    r = pd.read_parquet(DATA).to_numpy()
    mean, cov = r.mean(axis=0), np.cov(r, rowvar=False)
    days, n = r.shape
    true_w, _ = frontier_points(mean, cov)
    draws = TEST_DRAWS if test else DRAWS
    print(f"population: S&P 500 snapshot, n={n}, T={days}; true frontier has {len(true_w)} turning points")
    s = run(draws, mean, cov, days, check=test)
    if test:
        print(f"test: {draws} draws, every rank portfolio exact, budgeted and long-only")
        return
    numbers = figures(s, mean, cov, true_w)
    write_results(numbers)
    for key, value in numbers.items():
        print(f"{key:24s} {value:12.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
