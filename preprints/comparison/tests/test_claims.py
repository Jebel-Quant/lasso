# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "clarabel==0.11.1",
#     "cvxcla==3.0.1",
#     "cvxpy==1.9.3",
#     "numpy==2.4.6",
#     # scikit-base (a PyPortfolioOpt dependency) imports packaging without declaring it.
#     "packaging==26.3",
#     "pyportfolioopt==1.6.0",
#     "pytest==9.2.0",
# ]
# ///
"""The note's claims, each checked against the code that makes it.

``test_scripts.py`` tests the experiment scripts' building blocks. This file tests what
the note *says*: every test names the section it checks and asserts that claim on the
same problems, seeds and implementations the note's numbers come from. A change to
PyPortfolioOpt, cvxcla, numpy or the scripts that would make a sentence of the note
false makes a test here fail.

Only claims that need no interior-point solve and no timing are checked: the counts of
traces that give cvxcla's set of portfolios (Table 3's "as cvxcla" column), the
mechanism of each defect, the degenerate inputs, termination, the Markowitz-Todd example
and the listings. The CVXPY/Clarabel efficiency check and the runtime ratios are left to
``make experiments``. Every trace is computed once and cached, so the file runs in about
half a minute::

    uv run --locked tests/test_claims.py        # from preprints/comparison
"""

from __future__ import annotations

import sys
import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(SCRIPTS))

import bldp_agree as ba  # noqa: E402
import bldp_gap  # noqa: E402
import markowitz_todd as mt  # noqa: E402

SEEDS = range(3)  # bldp_agree.py's default, behind every count in the note
WELL_POSED = ["generic", "shorting", "conditioning", "binding"]  # the first four families
DEGENERATE = ["all-equal", "tied", "duplicated", "rank-deficient"]


# ======================================================================================
# Running each implementation once per problem
# ======================================================================================
@cache
def _problems(family: str) -> tuple[tuple[int, ba.Problem], ...]:
    """Every (seed, problem) of a family, built as bldp_agree.py builds them."""
    return tuple((seed, p) for seed in SEEDS for p in ba.FAMILIES[family](np.random.default_rng(seed)))


@cache
def _trace(family: str, index: int, impl: str) -> tuple[np.ndarray, np.ndarray] | str:
    """The trace of one implementation on one problem, or the name of what it raised."""
    _, p = _problems(family)[index]
    try:
        return ba.run(impl, p)
    except ba.CycleError:
        return "cycled"
    except Exception as exc:  # noqa: BLE001 -- the failure mode is what is tested
        return type(exc).__name__


def _outcomes(family: str, impl: str) -> list[tuple[np.ndarray, np.ndarray] | str]:
    return [_trace(family, i, impl) for i in range(len(_problems(family)))]


def _errors(family: str, impl: str) -> list[str]:
    return [t for t in _outcomes(family, impl) if isinstance(t, str)]


@cache
def _agreement(family: str, index: int, impl: str) -> dict[str, object] | None:
    """bldp_agree.agreement of ``impl`` with cvxcla, or None if either did not finish."""
    a, b = _trace(family, index, impl), _trace(family, index, "cvxcla")
    if isinstance(a, str) or isinstance(b, str):
        return None
    return ba.agreement(a, b)


def _count(family: str, impl: str, key: str) -> int:
    """On how many problems of a family ``impl`` and cvxcla satisfy ``key``."""
    return sum(
        bool(r and r[key]) for r in (_agreement(family, i, impl) for i in range(len(_problems(family))))
    )


def _index(family: str, seed: int, label: str) -> int:
    return next(i for i, (s, p) in enumerate(_problems(family)) if s == seed and p["label"] == label)


def _solved(cls: type, p: ba.Problem) -> object:
    cla = cls(p["mean"].copy(), p["cov"], weight_bounds=(p["lb"], p["ub"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cla._solve()
    return cla


def _capped() -> type:
    return bldp_gap.bldp_classes()[1]


# ======================================================================================
# Section 2: the two listings compute the same frontier
# ======================================================================================
def test_listings_1_and_2_return_the_same_ten_turning_points_and_maximum_sharpe() -> None:
    """Section 2: on the instance of Listing 1, both libraries return the same ten
    turning points, to 1.4e-14, and the same maximum Sharpe ratio."""
    from cvxcla import CLA
    from pypfopt.cla import CLA as PyPfOptCLA

    rng = np.random.default_rng(0)
    n = 10
    mu = rng.uniform(0.0, 1.0, n)
    x = rng.standard_normal((2 * n, n))
    sigma = x.T @ x / (2 * n)

    cla = CLA.problem(mu, sigma).bounds(0.0, 1.0).budget().trace()
    ours = np.array([tp.weights for tp in cla.turning_points])
    sharpe, _ = cla.frontier.max_sharpe

    theirs = PyPfOptCLA(mu, sigma, weight_bounds=(0.0, 1.0))
    weights = np.array(list(theirs.max_sharpe().values()))
    traced = np.array([w.ravel() for w in theirs.w])

    assert ours.shape == traced.shape == (10, n)
    assert np.abs(ours - traced).max() < 2e-14  # the note: "to 1.4e-14"
    assert theirs.ls[0] is None  # the first stored lambda stands for infinity
    assert mu @ weights / np.sqrt(weights @ sigma @ weights) == pytest.approx(sharpe, rel=1e-12)


# ======================================================================================
# Section 3.1: the event search
# ======================================================================================
@pytest.mark.parametrize("n", [80, 160])
def test_shipped_code_inverts_about_n_over_2_blocks_per_turning_point(n: int) -> None:
    """Section 3.1: the addition branch inverts one free block per candidate, so a trace
    performs about n/2 inverses per turning point (321 at n = 640)."""
    dense, mean = bldp_gap.make_problem(n, bldp_gap.BASE_SEED)
    cla = bldp_gap.bldp_classes()[1](mean, dense, weight_bounds=(0, 1))
    cla._solve()
    per_step = cla.inverses / len(cla.ls)
    assert 0.4 * n < per_step < 0.6 * n


# ======================================================================================
# Section 4: correctness on well-posed problems
# ======================================================================================
# Table 3, "as cvxcla" column for shipped BLdP; and, in the text, the 54 of 57 on which
# the stale-weight fix gives cvxcla's set (all but the cycle at 1e16 and the two at
# kappa >= 1e14 where cvxcla itself is off).
SAME_SET = {
    "generic": (8, 12, 12),
    "shorting": (5, 9, 9),
    "conditioning": (0, 21, 24),
    "binding": (6, 12, 15),  # 15 problems: 12 feasible and 3 with infeasible bounds
}


@pytest.mark.parametrize("family", WELL_POSED)
def test_table_3_shipped_and_fixed_bldp_give_cvxclas_set_of_portfolios(family: str) -> None:
    """Section 4, Table 3: shipped BLdP gives cvxcla's set of portfolios on 19 of 57;
    with the stale-weight fix, on 54 of 57."""
    shipped, fixed, total = SAME_SET[family]
    assert len(_problems(family)) == total
    assert _count(family, "bldp", "same_set") == shipped
    assert _count(family, "bldp-fix-w", "same_set") == fixed


def test_the_well_posed_problems_number_57_with_3_infeasible() -> None:
    """Section 3: the first four families hold 60 problems, 57 feasible and 3 with
    infeasible bounds."""
    sizes = [len(_problems(f)) for f in WELL_POSED]
    assert sum(sizes) == 60
    infeasible = sum(t == "InfeasibleProblemError" for f in WELL_POSED for t in _outcomes(f, "cvxcla"))
    assert infeasible == 3


def _lost() -> list[dict[str, object]]:
    """Agreements of shipped BLdP with cvxcla where it misses cvxcla's set and the
    stale-weight fix does not, so that cvxcla is right and BLdP has lost points."""
    return [
        r
        for f in WELL_POSED
        for i in range(len(_problems(f)))
        if (r := _agreement(f, i, "bldp")) is not None
        and not r["same_set"]
        and (fixed := _agreement(f, i, "bldp-fix-w")) is not None
        and fixed["same_set"]
    ]


def test_shipped_code_loses_turning_points_by_up_to_013_in_a_weight() -> None:
    """Section 4: shipped BLdP skips turning points of cvxcla's frontier by between
    2.7e-4 and 0.13 in a weight. It loses them on the 32 problems the efficiency check
    fails and on 5 more at kappa >= 1e10; 2 of those 37 are the kappa >= 1e14 problems
    where cvxcla is off, which leaves 35 here."""
    missing = [r["missing"] for r in _lost()]
    assert len(missing) == 35
    assert min(missing) == pytest.approx(2.7e-4, rel=0.05)
    assert max(missing) == pytest.approx(0.13, abs=0.005)


def test_shipped_code_adds_no_wrong_portfolio() -> None:
    """Section 4: every point shipped BLdP returns lies on cvxcla's frontier; the code
    loses turning points but does not add wrong ones."""
    lost = _lost()
    assert lost
    assert max(r["extra"] for r in lost) <= ba.AGREE_TOL


def _recording(base: type) -> type:
    """``base`` with ``_purge_num_err`` recording each point it deletes and the point before it."""

    class Recording(base):
        def _purge_num_err(self, tol):  # noqa: ANN001, ANN202 -- upstream signature
            before = [w.copy() for w in self.w]
            super()._purge_num_err(tol)
            self.deleted = [
                (w.ravel(), before[k - 1].ravel())
                for k, w in enumerate(before)
                if not any(np.array_equal(w, v) for v in self.w)
            ]

    return Recording


def test_stale_blocked_weights_put_the_lost_point_off_budget_by_the_bound_step() -> None:
    """Section 4, stale blocked weights: the lost turning point misses the budget by
    exactly u_i - w_prev,i (for example -4.1e-2), and _purge_num_err deletes it. The
    first such point is within its bounds, which are all the 2013 purgeNumErr checks, so
    only the budget check PyPortfolioOpt adds deletes it. Reading the blocked weights from
    the working vector deletes nothing."""
    _, p = _problems("generic")[_index("generic", 0, "n=25")]
    shipped = _solved(_recording(_capped()), p)
    assert shipped.deleted
    for w, prev in shipped.deleted:
        off = w.sum() - 1.0
        assert abs(off) > 1e-6  # not rounding
        moved = np.flatnonzero(((w == p["lb"]) | (w == p["ub"])) & (np.abs(w - prev) > 1e-12))
        assert len(moved) == 1  # one weight was just set to its bound ...
        assert off == pytest.approx(w[moved[0]] - prev[moved[0]], rel=1e-9)  # ... and that step is the error
    first = shipped.deleted[0][0]
    assert first.sum() - 1.0 == pytest.approx(-4.1e-2, abs=1e-3)
    assert np.all(first >= p["lb"] - 1e-9) and np.all(first <= p["ub"] + 1e-9)  # only the budget check fires
    assert _solved(_recording(ba.fixed_class(_capped())), p).deleted == []


def test_with_the_2013_cleanup_33_traces_break_the_budget_by_up_to_1() -> None:
    """Section 4, stale blocked weights: with purgeNumErr as in the 2013 listing, which
    checks only the bounds, 33 of the 57 traces contain portfolios whose weights do not
    sum to one, by between 2.0e-4 and 1.0; one more cycles at kappa = 1e16."""
    off = []
    for family in WELL_POSED:
        for t, c in zip(_outcomes(family, "bldp-purge-2013"), _outcomes(family, "cvxcla"), strict=True):
            if c == "InfeasibleProblemError":
                continue
            if isinstance(t, str):
                assert t == "cycled"
                continue
            off.append(float(np.abs(t[0].sum(axis=1) - 1).max()))
    assert len(off) == 56
    broken = [x for x in off if x > ba.FEAS_TOL]
    assert len(broken) == 33
    assert min(broken) == pytest.approx(2.0e-4, rel=0.05)
    assert max(broken) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("family", WELL_POSED)
def test_with_the_fix_both_clean_ups_return_identical_traces(family: str) -> None:
    """Section 4, stale blocked weights: the fix corrects the defect under either
    clean-up, PyPortfolioOpt's or the 2013 one, which then return identical traces."""
    clean_up_2013 = ba._purge_2013(ba.fixed_class(_capped()))
    for (_, p), shipped in zip(_problems(family), _outcomes(family, "bldp-fix-w"), strict=True):
        try:
            cla = _solved(clean_up_2013, p)
        except Exception as exc:  # noqa: BLE001 -- must fail the same way
            assert isinstance(shipped, str)
            assert shipped == ("cycled" if isinstance(exc, ba.CycleError) else type(exc).__name__)
            continue
        assert not isinstance(shipped, str)
        assert np.array_equal(np.array([w.ravel() for w in cla.w]), shipped[0])


@pytest.mark.parametrize("family", ["generic", "shorting", "binding"])
def test_the_fixed_code_purges_no_point_as_infeasible(family: str) -> None:
    """Section 4: with the stale-weight fix no turning point misses the budget, so
    _purge_num_err has nothing to delete."""
    fixed = _recording(ba.fixed_class(_capped()))
    for _, p in _problems(family):
        if p["ub"].sum() < 1:
            continue  # infeasible bounds raise before any purge (Section 5)
        assert _solved(fixed, p).deleted == []


def test_all_four_long_only_failures_come_from_stale_weights() -> None:
    """Section 4: all four long-only failures come from the stale-weight defect: the fix
    alone gives cvxcla's set on every one."""
    failing = [i for i in range(12) if not _agreement("generic", i, "bldp")["same_set"]]
    assert len(failing) == 4
    assert all(_agreement("generic", i, "bldp-fix-w")["same_set"] for i in failing)


def _purging(base: type) -> type:
    """``base`` with ``_purge_excess`` recording how many points it deletes and how far
    each lies from the nearest point it keeps."""

    class Purging(base):
        def _purge_excess(self) -> None:
            before = [w.ravel().copy() for w in self.w]
            super()._purge_excess()
            kept = np.array([w.ravel() for w in self.w])
            self.purged = len(before) - len(self.w)
            # A deleted exact copy matches a kept point and counts here at distance 0.
            self.distances = [float(np.abs(kept - w).max(axis=1).min()) for w in before]

    return Purging


@cache
def _purge(family: str, index: int) -> tuple[int, float] | None:
    """(points deleted, largest distance of any of them to a kept point) for the
    zero-tolerance purge with the stale-weight fix, or None if the trace raised."""
    _, p = _problems(family)[index]
    try:
        cla = _solved(_purging(ba.fixed_class(_capped())), p)
    except Exception:  # noqa: BLE001 -- infeasible bounds, cycles: no purge to measure
        return None
    return cla.purged, max(cla.distances)


def test_the_zero_tolerance_purge_deletes_77_points_in_29_problems() -> None:
    """Section 4: with the first defect fixed, the purge removes 77 points in 29 of the
    57 problems."""
    deleted = [r[0] for f in WELL_POSED for i in range(len(_problems(f))) if (r := _purge(f, i))]
    assert sum(deleted) == 77
    assert sum(d > 0 for d in deleted) == 29


def test_the_zero_tolerance_purge_deletes_only_copies_of_kept_points() -> None:
    """Section 4: every deleted point lies within 1.1e-11 of a kept point, except on one
    problem at kappa = 1e14, where cvxcla is off too and the distance is 1.5e-10."""
    far = {}
    for f in WELL_POSED:
        for i, (seed, p) in enumerate(_problems(f)):
            if (r := _purge(f, i)) and r[0] and r[1] > 1.2e-11:
                far[(f, seed, p["label"])] = r[1]
    assert list(far) == [("conditioning", 0, "cond=1e14")]
    assert far[("conditioning", 0, "cond=1e14")] == pytest.approx(1.5e-10, rel=0.05)


@pytest.mark.parametrize("family", WELL_POSED)
def test_a_tolerant_purge_keeps_the_same_set_of_portfolios(family: str) -> None:
    """Section 4: no portfolio is lost to the purge: with a 1e-12 tolerance in its
    comparison, the corrected code gives the same set of portfolios."""
    for i in range(len(_problems(family))):
        a, b = _trace(family, i, "bldp-fix-w"), _trace(family, i, "bldp-fix-wp")
        if isinstance(a, str) or isinstance(b, str):
            continue
        assert len(b[0]) >= len(a[0])
        assert ba.agreement(a, b)["same_set"]


def test_the_purge_leaves_max_sharpe_unchanged() -> None:
    """Section 4: max_sharpe interpolates in weights, not in lambda, so the points the
    purge deletes do not change it."""
    tried = 0
    for family in ("shorting", "binding"):
        for _, p in _problems(family):
            if p["ub"].sum() < 1:
                continue
            plain = ba.fixed_class(_capped())(p["mean"].copy(), p["cov"], weight_bounds=(p["lb"], p["ub"]))
            tolerant = ba.fixed_class(_capped(), purge_tol=1e-12)(
                p["mean"].copy(), p["cov"], weight_bounds=(p["lb"], p["ub"])
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                a, b = plain.max_sharpe(), tolerant.max_sharpe()
            tried += len(tolerant.w) > len(plain.w)
            np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-10)
    assert tried > 0  # the comparison included problems where the purge deleted points


@pytest.mark.parametrize("family", WELL_POSED)
def test_with_both_fixes_bldp_traces_cvxclas_path(family: str) -> None:
    """Section 4: with both changes, BLdP and cvxcla trace the same path to 1e-8 on every
    problem except the cycle and the two at kappa >= 1e14."""
    assert _count(family, "bldp-fix-wp", "agree") == SAME_SET[family][1]


# ======================================================================================
# Section 4: BLdP's own example
# ======================================================================================
def test_markowitz_todd_never_takes_the_step_where_the_defect_acts() -> None:
    """Section 4: along the Markowitz-Todd frontier the free set only grows, from 0 to 10
    assets, so the stale-weight step is never taken: shipped and fixed BLdP coincide."""
    w, _ = ba.run("cvxcla", mt.problem())
    free = [int(np.sum((x > 1e-12) & (x < 1 - 1e-12))) for x in w]
    assert free[-1] == 10
    assert all(b >= a for a, b in zip(free, free[1:], strict=False))
    shipped, fixed = ba.run("bldp", mt.problem()), ba.run("bldp-fix-w", mt.problem())
    np.testing.assert_array_equal(shipped[0], fixed[0])
    np.testing.assert_array_equal(shipped[1], fixed[1])


# ======================================================================================
# Section 5: degenerate inputs
# ======================================================================================
@pytest.mark.parametrize("family", DEGENERATE)
def test_cvxcla_traces_every_degenerate_problem_from_infinity_to_zero(family: str) -> None:
    """Section 5: cvxcla handles all 30 degenerate problems."""
    for t in _outcomes(family, "cvxcla"):
        assert not isinstance(t, str), t
        _, lam = t
        assert lam[0] == np.inf and lam[-1] == 0.0


@pytest.mark.parametrize("impl", ["bldp", "bldp-fix-w", "bldp-fix-wp"])
def test_all_equal_means_raise_type_error(impl: str) -> None:
    """Section 5: BLdP, with or without the two changes, raises TypeError on all 6
    problems with all-equal means."""
    assert _errors("all-equal", impl) == ["TypeError"] * 6


def test_the_2013_perturbation_of_one_mean_helps_only_for_n_5() -> None:
    """Section 5: with the 2013 line mean[-1] += 1e-5 restored, the code still raises for
    n = 20 and traces the perturbed problem for n = 5."""
    for (_, p), t in zip(_problems("all-equal"), _outcomes("all-equal", "bldp-2013"), strict=True):
        if len(p["mean"]) == 20:
            assert t == "TypeError"
        else:
            assert not isinstance(t, str)


@pytest.mark.parametrize("impl", ["bldp", "bldp-fix-w"])
def test_tied_means_raise_type_error_on_7_of_9(impl: str) -> None:
    """Section 5: BLdP raises TypeError on 7 of the 9 problems with tied means."""
    assert _errors("tied", impl) == ["TypeError"] * 7


@pytest.mark.parametrize("impl", ["bldp", "bldp-fix-w"])
def test_duplicated_assets_raise_lin_alg_error_on_8_of_9(impl: str) -> None:
    """Section 5: BLdP raises LinAlgError on 8 of the 9 problems with duplicated assets."""
    assert _errors("duplicated", impl) == ["LinAlgError"] * 8


def test_a_late_duplicate_of_the_top_asset_cuts_the_frontier_off_at_lambda_11_4() -> None:
    """Section 5: when an exact duplicate of the top asset enters late, every later point
    misses the budget and is removed, so the frontier ends at lambda = 11.4, not 0."""
    finished = [t for t in _outcomes("duplicated", "bldp") if not isinstance(t, str)]
    assert len(finished) == 1
    _, lam = finished[0]
    assert lam[-1] == pytest.approx(11.4, abs=0.05)


def test_rank_deficient_covariances() -> None:
    """Section 5: of the 6 rank-deficient problems, BLdP raises TypeError on the 3 with
    8 observations for 20 assets; on the 3 with 30 for 40 the corrected code gives
    cvxcla's portfolios on 2."""
    for impl in ("bldp", "bldp-fix-w"):
        raised = [p["label"] for (_, p), t in zip(_problems("rank-deficient"), _outcomes("rank-deficient", impl), strict=True) if isinstance(t, str)]
        assert raised == ["n=20 T=8"] * 3
        assert set(_errors("rank-deficient", impl)) == {"TypeError"}
    assert _count("rank-deficient", "bldp-fix-w", "same_set") == 2


@pytest.mark.parametrize("impl", ba.BLDP)
def test_infeasible_bounds_raise_index_error_and_cvxcla_names_them(impl: str) -> None:
    """Section 5: with sum(u) < 1, BLdP raises IndexError while building the first
    turning point; cvxcla raises InfeasibleProblemError."""
    infeasible = [i for i, (_, p) in enumerate(_problems("binding")) if p["ub"].sum() < 1]
    assert len(infeasible) == 3
    for i in infeasible:
        assert _trace("binding", i, impl) == "IndexError"
        assert _trace("binding", i, "cvxcla") == "InfeasibleProblemError"


# ======================================================================================
# Section 6: termination
# ======================================================================================
@pytest.mark.parametrize("impl", ba.BLDP)
def test_bldp_cycles_on_exactly_one_problem_at_kappa_1e16(impl: str) -> None:
    """Sections 4 and 6: on one problem (kappa = 1e16) BLdP does not terminate, with or
    without the changes; cvxcla terminates on all 24 of the conditioning sweep."""
    cycled = [p["label"] for (_, p), t in zip(_problems("conditioning"), _outcomes("conditioning", impl), strict=True) if t == "cycled"]
    assert cycled == ["cond=1e16"]
    assert all(not isinstance(t, str) for t in _outcomes("conditioning", "cvxcla"))


# ======================================================================================
# Determinism
# ======================================================================================
@pytest.mark.parametrize("impl", ["bldp", "bldp-fix-w", "cvxcla"])
def test_traces_are_bitwise_reproducible(impl: str) -> None:
    """On a fixed platform every trace behind the counts above reproduces exactly, so the
    counts do too."""
    for family, label in (("generic", "n=25"), ("shorting", "n=25"), ("conditioning", "cond=1e8")):
        _, p = _problems(family)[_index(family, 2, label)]
        first, second = ba.run(impl, p), ba.run(impl, p)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
