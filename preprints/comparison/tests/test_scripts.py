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
"""Fast, offline tests of the experiment scripts in ``../python``.

The scripts themselves take minutes to hours; these tests exercise their building blocks
on small problems (n <= 40) in a few seconds. Nothing here touches the network once the
dependencies are in uv's cache, so they run with ``--offline``::

    uv run --offline tests/test_scripts.py        # from preprints/comparison

They check the helpers against hand-made inputs whose answer is known (polyline distances,
path interpolation, ratios, KKT violations), that every problem generator builds a valid
problem, and that each implementation the scripts time or compare traces the same frontier
as cvxcla on a small instance. No timing is asserted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(SCRIPTS))

import benchmark  # noqa: E402
import bldp_agree as ba  # noqa: E402
import bldp_fair  # noqa: E402
import bldp_gap  # noqa: E402
import markowitz_todd as mt  # noqa: E402
from inverse_cla import InverseCLA, make_factor_problem  # noqa: E402

from cvxcla import CLA  # noqa: E402

TOL = 1e-8


def _cvxcla(mean: np.ndarray, cov: np.ndarray, lb: float = 0.0, ub: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n = len(mean)
    cla = CLA(
        mean=mean,
        covariance=cov,
        lower_bounds=np.full(n, lb),
        upper_bounds=np.full(n, ub),
        a=np.ones((1, n)),
        b=np.ones(1),
    )
    return np.array([tp.weights for tp in cla.turning_points]), np.array([tp.lamb for tp in cla.turning_points])


def _assert_valid_problem(mean: np.ndarray, cov: np.ndarray) -> None:
    n = len(mean)
    assert cov.shape == (n, n)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > -1e-10 * np.abs(cov).max()


# A unit square's corners, as a polyline from (0, 0) to (1, 1) through (1, 0).
CORNER = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])


# ======================================================================================
# inverse_cla.py
# ======================================================================================
@pytest.mark.parametrize("n", [20, 40])
@pytest.mark.parametrize(("fresh", "loop"), [(False, False), (True, False), (True, True)])
def test_inverse_cla_matches_cvxcla(n: int, fresh: bool, loop: bool) -> None:
    """Every mode of InverseCLA returns cvxcla's turning points, as its ``main`` checks."""
    dense, problem = make_factor_problem(np.random.default_rng(7), n, 10)
    ref = np.array([tp.weights for tp in CLA(covariance=dense, **problem).turning_points])
    inv = InverseCLA(
        mean=problem["mean"],
        covariance=dense,
        lower_bounds=problem["lower_bounds"],
        upper_bounds=problem["upper_bounds"],
        fresh=fresh,
        loop=loop,
    )
    got = np.array(inv.weights)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=TOL)


# ======================================================================================
# bldp_gap.py
# ======================================================================================
def test_make_problem_is_deterministic_and_positive_definite() -> None:
    dense, mean = bldp_gap.make_problem(30, 7)
    again, mean_again = bldp_gap.make_problem(30, 7)
    np.testing.assert_array_equal(dense, again)
    np.testing.assert_array_equal(mean, mean_again)
    _assert_valid_problem(mean, dense)
    assert np.linalg.eigvalsh(dense).min() > 0
    assert np.all((mean >= 0) & (mean <= 1))
    assert not np.array_equal(bldp_gap.make_problem(30, 8)[1], mean)


def test_read_inverse_sites_finds_an_inverse_per_candidate() -> None:
    """The code reading the paper relies on: one ``np.linalg.inv`` sits inside the loop over candidates."""
    sites = bldp_gap.read_inverse_sites()
    assert sites, "no np.linalg.inv call found in pypfopt.cla.CLA._solve"
    assert all("np.linalg.inv" in s["code"] for s in sites)
    in_loop = [s for s in sites if s["in_loop"]]
    assert in_loop, "no np.linalg.inv call inside a for loop"
    assert all(s["loop"].startswith("for ") for s in in_loop)
    assert all(s["loop"] == "" for s in sites if not s["in_loop"])


def test_frontier_distance() -> None:
    ref = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert bldp_gap.frontier_distance(ref, ref) == 0.0
    assert bldp_gap.frontier_distance(np.array([[0.1, -0.2]]), ref) == pytest.approx(0.2)
    # Not symmetric: every point of a subset is close to the full set, not vice versa.
    assert bldp_gap.frontier_distance(ref[:1], ref) == 0.0
    assert bldp_gap.frontier_distance(ref, ref[:1]) == 1.0


@pytest.mark.parametrize("variant", bldp_gap.VARIANTS)
def test_run_variant_agrees_with_cvxcla(variant: str) -> None:
    """Every variant's turning points are cvxcla's; all but BLdP's find every one of them."""
    dense, mean = bldp_gap.make_problem(20, bldp_gap.BASE_SEED)
    ref = bldp_gap.run_variant("cvxcla", dense, mean)
    points = bldp_gap.run_variant(variant, dense, mean)
    assert points.shape[1] == 20
    np.testing.assert_allclose(points.sum(axis=1), 1.0, atol=1e-9)
    assert bldp_gap.frontier_distance(points, ref) <= TOL
    if variant in {"bldp", "bordered"}:
        # The stale-weight bug of bldp_agree.py: on this problem BLdP loses a turning point.
        assert bldp_gap.frontier_distance(ref, points) > 1e-3
    else:
        assert bldp_gap.frontier_distance(ref, points) <= TOL


def test_run_variant_rejects_unknown_names() -> None:
    dense, mean = bldp_gap.make_problem(5, 0)
    with pytest.raises(ValueError, match="unknown variant"):
        bldp_gap.run_variant("nope", dense, mean)


def test_instrumented_bldp_reproduces_the_shipped_code() -> None:
    """The statement-for-statement copy traces what PyPortfolioOpt ships, and counts its inverses."""
    dense, mean = bldp_gap.make_problem(20, bldp_gap.BASE_SEED)
    shipped, instrumented = bldp_gap.bldp_classes()
    a = shipped(mean, dense, weight_bounds=(0, 1))
    a._solve()
    b = instrumented(mean, dense, weight_bounds=(0, 1))
    b._solve()
    assert len(a.w) == len(b.w)
    np.testing.assert_allclose(np.array(a.w), np.array(b.w), atol=1e-12)
    assert a.ls == b.ls
    assert b.inverses > len(b.ls)  # more than one inverse per step: one per candidate
    assert b.borders == 0


def test_bordered_bldp_inverts_once_per_step() -> None:
    dense, mean = bldp_gap.make_problem(20, bldp_gap.BASE_SEED)
    _, instrumented = bldp_gap.bldp_classes()
    plain = instrumented(mean, dense, weight_bounds=(0, 1))
    plain._solve()
    bordered = instrumented(mean, dense, weight_bounds=(0, 1), bordered=True)
    bordered._solve()
    assert bordered.borders > 0
    assert bordered.inverses < plain.inverses
    np.testing.assert_allclose(np.array(bordered.w), np.array(plain.w), atol=TOL)


def test_instrumented_bldp_raises_cycle_error_at_its_cap() -> None:
    dense, mean = bldp_gap.make_problem(10, 0)
    _, instrumented = bldp_gap.bldp_classes()

    class Stuck(instrumented):
        def _init_algo(self):  # noqa: ANN202
            self.ls.extend([None] * 10 * (len(self.mean) + 1))  # as if the cap's steps were taken
            return super()._init_algo()

    with pytest.raises(bldp_gap.CycleError, match="no termination after 110 steps"):
        Stuck(mean, dense, weight_bounds=(0, 1))._solve()


def test_measure_and_profile() -> None:
    result = bldp_gap.measure("vec-incr", 20, bldp_gap.BASE_SEED, repeats=2)
    assert result["status"] == "ok"
    assert len(result["times"]) == 2
    assert result["median"] == pytest.approx(float(np.median(result["times"])))
    assert result["points"] == result["reference_points"]
    assert result["distance"] <= TOL

    prof = bldp_gap.profile(20, bldp_gap.BASE_SEED)
    assert prof is not None
    assert prof["inverses"] > prof["steps"] > 0
    assert set(prof["phases"]) >= {"init", "remove", "step"}
    assert sum(prof["phases"].values()) <= prof["total"] * 1.01


def test_summarise_and_seed_ratios() -> None:
    results = [
        {"variant": "a", "n": 10, "seed": 0, "status": "ok", "median": 2.0},
        {"variant": "a", "n": 10, "seed": 1, "status": "ok", "median": 4.0},
        {"variant": "a", "n": 10, "seed": 2, "status": "ok", "median": 9.0},
        {"variant": "b", "n": 10, "seed": 0, "status": "ok", "median": 1.0},
        {"variant": "b", "n": 10, "seed": 1, "status": "ok", "median": 1.0},
        {"variant": "b", "n": 10, "seed": 2, "status": "cycled"},
        {"variant": "b", "n": 20, "seed": 0, "status": "ok", "median": 7.0},
    ]
    summary = bldp_gap.summarise(results)
    assert summary[("a", 10)] == {"median": 4.0, "lo": 2.0, "hi": 9.0}
    assert summary[("b", 10)] == {"median": 1.0, "lo": 1.0, "hi": 1.0}
    assert ("b", 20) in summary
    # Seed 2 of b cycled, so only seeds 0 and 1 have both.
    assert bldp_gap.seed_ratios(results, "a", "b", 10) == [2.0, 4.0]
    assert bldp_gap.seed_ratios(results, "a", "b", 20) == []


def test_environment_describes_the_stack() -> None:
    env = bldp_gap.environment(threads=1)
    assert env["threads_limit"] == 1
    assert set(env["packages"]) == {"numpy", "pyportfolioopt", "cvxcla"}
    assert env["packages"]["cvxcla"] == "3.0.1"
    assert env["blas"]


# ======================================================================================
# bldp_agree.py
# ======================================================================================
def test_problem_broadcasts_bounds() -> None:
    p = ba._problem("x", [0.1, 0.2, 0.3], np.eye(3), 0.0, [0.5, 0.6, 0.7])
    assert p["label"] == "x"
    np.testing.assert_array_equal(p["lb"], np.zeros(3))
    np.testing.assert_array_equal(p["ub"], [0.5, 0.6, 0.7])
    p["lb"][0] = 1.0  # a writable copy, not a broadcast view
    assert p["mean"].dtype == float


@pytest.mark.parametrize("family", sorted(ba.FAMILIES))
def test_every_family_builds_valid_problems(family: str) -> None:
    problems = ba.FAMILIES[family](np.random.default_rng(0))
    assert problems
    labels = [p["label"] for p in problems]
    assert len(set(labels)) == len(labels)
    for p in problems:
        n = len(p["mean"])
        _assert_valid_problem(p["mean"], p["cov"])
        assert p["lb"].shape == p["ub"].shape == (n,)
        assert np.all(p["lb"] <= p["ub"])


def test_degenerate_families_are_degenerate_as_described() -> None:
    rng = np.random.default_rng(0)
    for p in ba.all_equal(rng):
        assert np.all(p["mean"] == p["mean"][0])
    for p in ba.rank_deficient(rng):
        t = int(p["label"].split("T=")[1])
        assert np.linalg.matrix_rank(p["cov"]) <= t
    conds = [np.linalg.cond(p["cov"]) for p in ba.conditioning(rng)[:4]]  # beyond 1e8 rounding takes over
    np.testing.assert_allclose(conds, ba.CONDITIONING[:4], rtol=1e-3)
    by_label = {p["label"]: p for p in ba.binding(rng)}
    assert by_label["uB=1/4"]["ub"][:4].sum() == 1.0
    assert by_label["uB=1/n"]["ub"].sum() == pytest.approx(1.0)
    assert by_label["uB=0.9/n"]["ub"].sum() < 1.0


def test_distinct_drops_consecutive_repeats_only() -> None:
    w = np.array([[1.0, 0.0], [1.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
    lam = np.array([np.inf, 3.0, 1.0, 0.0])
    kept_w, kept_l = ba.distinct(w, lam)
    np.testing.assert_array_equal(kept_w, w[[0, 2, 3]])
    np.testing.assert_array_equal(kept_l, lam[[0, 2, 3]])


def test_path_interpolates_linearly_and_clamps() -> None:
    w = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    lam = np.array([np.inf, 2.0, 0.0])
    got = ba.path(w, lam, np.array([0.0, 1.0, 2.0, 5.0]))
    np.testing.assert_allclose(got, [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [1.0, 0.0]])


def test_frontier_orders_by_decreasing_lambda() -> None:
    w = np.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(ba._frontier(w, np.array([0.0, np.inf, 1.0])), w[[1, 2, 0]])


def test_off_polyline() -> None:
    assert ba._off_polyline(np.array([[1.0, 0.5], [0.5, 0.0]]), CORNER) == 0.0
    # (0.5, 0.5) is 0.5 from both legs: the chord from (0, 0) to (1, 1) cuts the corner.
    assert ba._off_polyline(np.array([[0.5, 0.5]]), CORNER) == pytest.approx(0.5)
    # A single vertex, and a repeated vertex (a zero-length segment).
    assert ba._off_polyline(np.array([[1.0, 2.0]]), CORNER[:1]) == 2.0
    assert ba._off_polyline(np.array([[0.5, 0.0]]), CORNER[[0, 0, 1]]) == 0.0


def test_agreement_tells_a_lost_vertex_from_a_relabelled_one() -> None:
    lam = np.array([np.inf, 2.0, 0.0])
    full = (CORNER, lam)
    assert ba.agreement(full, full) == {
        "agree": True,
        "points": (3, 3),
        "distance": 0.0,
        "same_set": True,
        "missing": 0.0,
        "extra": 0.0,
    }
    # Drop the corner: b's turning point lies off a's frontier, not the other way round.
    lost = ba.agreement((CORNER[[0, 2]], lam[[0, 2]]), full)
    assert not lost["agree"] and not lost["same_set"]
    assert lost["missing"] == pytest.approx(0.5)
    assert lost["extra"] == 0.0
    # The same portfolios at other lambdas: the paths differ, the sets do not.
    moved = ba.agreement((CORNER, np.array([np.inf, 1.0, 0.0])), full)
    assert not moved["agree"] and moved["same_set"]


def test_objective() -> None:
    p = ba._problem("x", [1.0, 2.0], np.diag([2.0, 4.0]), 0.0, 1.0)
    w = np.array([0.5, 0.5])
    assert ba.objective(p, w, np.inf) == -1.5
    assert ba.objective(p, w, 2.0) == pytest.approx(0.5 * 1.5 - 3.0)


@pytest.fixture(scope="module")
def small() -> ba.Problem:
    return ba.generic(np.random.default_rng(0))[0]  # n = 10


def test_qp_matches_cvxcla_at_a_turning_point(small: ba.Problem) -> None:
    w, lam = ba.run("cvxcla", small)
    k = len(lam) // 2
    np.testing.assert_allclose(ba.qp(small, lam[k]), w[k], atol=1e-6)
    np.testing.assert_allclose(small["mean"] @ ba.qp(small, np.inf), small["mean"].max(), atol=1e-8)


@pytest.mark.parametrize("impl", ba.IMPLEMENTATIONS)
def test_run_returns_a_trace_from_inf_to_zero(small: ba.Problem, impl: str) -> None:
    w, lam = ba.run(impl, small)
    assert w.shape == (len(lam), 10)
    assert np.isinf(lam[0]) and lam[-1] == 0


def test_validate_and_efficient_accept_cvxcla(small: ba.Problem) -> None:
    w, lam = ba.run("cvxcla", small)
    v = ba.validate(small, w, lam)
    assert v["status"] == "exact", v
    # A probe at every turning point and at every finite segment's midpoint.
    assert v["probes"] == len(w) + int(np.sum(np.diff(lam[np.isfinite(lam)]) < 0))
    e = ba.efficient(small, w, lam)
    assert e["efficient"], e


def test_validate_and_efficient_reject_a_lost_turning_point(small: ba.Problem) -> None:
    w, lam = ba.run("cvxcla", small)
    keep = np.r_[0, 1, np.arange(3, len(w))]  # drop the third turning point
    assert ba.validate(small, w[keep], lam[keep])["status"] == "wrong"
    assert not ba.efficient(small, w[keep], lam[keep])["efficient"]


def test_validate_flags_infeasible_and_truncated_traces(small: ba.Problem) -> None:
    w, lam = ba.run("cvxcla", small)
    shifted = ba.validate(small, w + 1e-6, lam)
    assert shifted["status"] == "wrong" and shifted["infeasibility"] == pytest.approx(10e-6)
    truncated = ba.validate(small, w[:-1], lam[:-1])
    assert truncated["status"] == "wrong" and not truncated["spans"]


def test_check_compares_every_bldp_variant_with_cvxcla(small: ba.Problem) -> None:
    result = ba.check(small)
    assert result["label"] == small["label"]
    assert set(result["verdicts"]) == set(ba.IMPLEMENTATIONS)
    assert set(result["pairs"]) == {f"{b}|cvxcla" for b in ba.BLDP}
    assert result["verdicts"]["cvxcla"]["status"] == "exact"
    assert result["verdicts"]["bldp-fix-wp"]["status"] == "exact"
    assert result["pairs"]["bldp-fix-wp|cvxcla"]["agree"]


def test_check_reports_an_infeasible_problem_as_an_error() -> None:
    p = {q["label"]: q for q in ba.binding(np.random.default_rng(0))}["uB=0.9/n"]
    verdicts = ba.check(p)["verdicts"]
    assert verdicts["cvxcla"]["status"] not in {"exact", "wrong"}


def test_cell() -> None:
    v = {
        "status": "wrong",
        "points": 7,
        "repeats": 2,
        "infeasibility": 1e-3,
        "spans": False,
        "monotone": True,
        "gap": 0.0,
    }
    assert ba._cell(v) == "wrong (7 pts, 2 repeated, infeas 1e-03, no λ=0)"
    assert ba._cell({**v, "status": "exact", "repeats": 0, "infeasibility": 0.0, "spans": True}) == "exact (7 pts)"
    assert ba._cell({"status": "cycled"}) == "cycled"


# ======================================================================================
# markowitz_todd.py
# ======================================================================================
def test_markowitz_todd_problem() -> None:
    p = mt.problem()
    assert len(p["mean"]) == 10
    _assert_valid_problem(p["mean"], p["cov"])
    assert np.linalg.eigvalsh(p["cov"]).min() > 0
    for i, row in enumerate(mt.LOWER_TRIANGLE):  # Table 1, read back from the matrix
        np.testing.assert_array_equal(p["cov"][i, : len(row)], row)


def test_cvxcla_reproduces_table_2_and_the_quoted_figures() -> None:
    w, lam = ba.run("cvxcla", mt.problem())
    tp = mt.turning_points(w, lam)
    assert tp.shape == mt.TABLE2.shape
    assert np.abs(tp - mt.TABLE2).max() <= mt.HALF_ULP_3
    sharpe, risk, min_risk = mt.sharpe_and_minvar(w, lam)
    assert sharpe == pytest.approx(mt.MAX_SHARPE, abs=5e-5)
    assert risk == pytest.approx(mt.MAX_SHARPE_RISK, abs=5e-5)
    assert min_risk == pytest.approx(mt.MIN_VAR_RISK, abs=5e-5)


def test_turning_points_drops_the_inf_point_and_repeats() -> None:
    w, lam = ba.run("cvxcla", mt.problem())
    doubled_w, doubled_l = np.repeat(w, 2, axis=0), np.repeat(lam, 2)
    np.testing.assert_array_equal(mt.turning_points(doubled_w, doubled_l), mt.turning_points(w, lam))
    assert np.all(np.isfinite(mt.turning_points(w, lam)[:, 2]))


def test_main_runs(capsys: pytest.CaptureFixture[str]) -> None:
    mt.main()
    out = capsys.readouterr().out
    assert "cvxcla reproduces Table 2 to its 3 printed decimals: True" in out


# ======================================================================================
# bldp_fair.py
# ======================================================================================
@pytest.mark.parametrize("variant", bldp_fair.VARIANTS)
def test_fair_variants_agree_with_cvxcla(variant: str) -> None:
    dense, mean = bldp_gap.make_problem(20, bldp_fair.BASE_SEED)
    ref = bldp_fair.run("cvxcla", dense, mean)
    trace = bldp_fair.run(variant, dense, mean)
    assert (trace[1] is None) == (variant in {"loop", "vec-fresh"})
    if variant == "bldp":
        # The shipped code loses a turning point here; what it returns lies on cvxcla's frontier.
        assert bldp_fair.correctness(trace, ref) > 1e-3
        assert ba._off_polyline(trace[0], ba._frontier(*ref)) <= TOL
    else:
        assert bldp_fair.correctness(trace, ref) <= TOL


def test_fair_measure() -> None:
    result = bldp_fair.measure("loop", 20, bldp_fair.BASE_SEED, repeats=1)
    assert result["status"] == "ok"
    assert result["distance"] <= TOL
    assert result["median"] > 0


def test_fair_profile_splits_the_whole_trace() -> None:
    split = bldp_fair.profile(20, bldp_fair.BASE_SEED)
    assert 0.0 <= split["guards"] < 1.0
    assert 0.0 < split["core"] <= 1.0
    assert split["guards"] + split.get("generality", 0.0) + split["core"] == pytest.approx(1.0)
    assert set(split) - {"guards", "generality", "core", "plain_ms"} <= bldp_fair.GUARDS


def test_medians_ratio_slope() -> None:
    results = [
        {"variant": v, "n": n, "seed": s, "status": "ok", "median": t}
        for v, n, s, t in [
            ("a", 10, 0, 4.0),
            ("a", 10, 1, 6.0),
            ("b", 10, 0, 1.0),
            ("b", 10, 1, 2.0),
            ("a", 20, 0, 16.0),
            ("b", 20, 0, 1.0),
        ]
    ] + [{"variant": "b", "n": 20, "seed": 1, "status": "cycled"}]
    times = bldp_fair.medians(results)
    assert times[("a", 10, 1)] == 6.0
    assert ("b", 20, 1) not in times
    assert bldp_fair.ratio(times, "a", "b", 10, [0, 1]) == 3.5  # median of 4 and 3
    assert bldp_fair.ratio(times, "a", "b", 20, [0, 1]) == 16.0  # seed 1 has no b
    assert bldp_fair.ratio(times, "a", "c", 10, [0, 1]) is None
    assert bldp_fair.slope(times, "a", "b", [10, 20], [0, 1]) == pytest.approx(np.log2(16.0 / 3.5))
    assert bldp_fair.slope(times, "a", "b", [10], [0, 1]) is None
    assert bldp_fair.slope(times, "a", "c", [10, 20], [0, 1]) is None


def test_fmt() -> None:
    assert bldp_fair._fmt(None) == "     -"
    assert bldp_fair._fmt(3.14159) == "  3.14x"
    assert bldp_fair._fmt(314.159, "%") == " 314.2%"


# ======================================================================================
# benchmark.py
# ======================================================================================
@pytest.mark.parametrize("quick", [True, False])
def test_scenarios(quick: bool) -> None:
    out = benchmark.scenarios(quick)
    names = [s.name for s in out]
    assert len(set(names)) == len(names)
    assert all(s.name.endswith(str(s.n)) for s in out)
    assert [s.name for s in out if not s.head_to_head] == ["factor-op-5000"]
    assert max(s.n for s in out if s.head_to_head) == (200 if quick else 400)


@pytest.mark.parametrize("build", [benchmark.factor, benchmark.short_sample, benchmark.tied_means, benchmark.capped])
def test_benchmark_generators(build) -> None:  # noqa: ANN001
    n = 40
    problem = build(np.random.default_rng(0), n)
    _assert_valid_problem(problem["mean"], problem["cov"])
    assert problem["ub"].shape == (n,)
    assert problem["ub"].sum() >= 1.0  # feasible


def test_benchmark_generators_are_degenerate_as_described() -> None:
    rng = np.random.default_rng(0)
    assert np.linalg.matrix_rank(benchmark.short_sample(rng, 40)["cov"]) < 40
    assert len(np.unique(benchmark.tied_means(rng, 40)["mean"])) == 5
    np.testing.assert_array_equal(benchmark.capped(rng, 40)["ub"], np.full(40, 5.0 / 40))


def test_kkt_violation_is_zero_on_the_frontier_and_not_off_it() -> None:
    problem = benchmark.factor(np.random.default_rng(0), 30)
    points, lambdas = benchmark.trace_cvxcla(problem)
    assert benchmark.kkt_violation(points, lambdas, problem) <= benchmark.KKT_TOL
    # Swap two weights of an interior point: still feasible, but no longer optimal.
    k = len(points) // 2
    bad = points.copy()
    i, j = np.argsort(bad[k])[-2:]
    bad[k, [i, j]] = bad[k, [j, i]] + [0.05, -0.05]
    assert benchmark.kkt_violation(bad, lambdas, problem) > benchmark.KKT_TOL
    # An infeasible point.
    assert benchmark.kkt_violation(points + 0.01, lambdas, problem) >= 0.01 * 30 - 1e-12


def test_polyline_distance_and_compare() -> None:
    assert benchmark.polyline_distance(CORNER, CORNER) == 0.0
    assert benchmark.polyline_distance(np.array([[0.5, 0.5]]), CORNER) == pytest.approx(0.5)
    chord = CORNER[[0, 2]]
    assert benchmark.compare(CORNER, CORNER) == "yes"
    assert benchmark.compare(chord, CORNER) == "pypfopt misses a vertex (5e-01)"
    assert benchmark.compare(CORNER, chord) == "cvxcla misses a vertex (5e-01)"
    assert benchmark.compare(CORNER, CORNER + [0.0, 0.1]).startswith("differ (")


def test_pypfopt_loses_a_vertex_on_a_factor_problem() -> None:
    """What the benchmark reports for PyPortfolioOpt: right points, but one missing."""
    problem = benchmark.factor(np.random.default_rng(1), 30)
    pp, pp_lam = benchmark.trace_pypfopt(problem)
    cx, cx_lam = benchmark.trace_cvxcla(problem)
    assert np.isinf(pp_lam[0]) and np.isinf(cx_lam[0])
    assert benchmark.compare(pp, cx).startswith("pypfopt misses a vertex")
    assert benchmark.kkt_violation(pp, pp_lam, problem) <= benchmark.KKT_TOL
    assert benchmark.kkt_violation(cx, cx_lam, problem) <= benchmark.KKT_TOL


def test_factor_operator_traces_the_dense_frontier() -> None:
    rng = np.random.default_rng(0)
    d, u, delta = benchmark._factor_model(rng, 30)
    problem = {"mean": rng.uniform(0, 1, 30), "ub": np.ones(30), "factors": {"d": d, "u": u, "delta": delta}}
    dense = {**problem, "cov": np.diag(d) + (u * delta) @ u.T}
    op, _ = benchmark.trace_cvxcla(problem, factor_operator=True)
    ref, _ = benchmark.trace_cvxcla(dense)
    assert benchmark.compare(op, ref) == "yes"


@pytest.mark.parametrize("library", ["pypfopt", "cvxcla"])
def test_worker_in_process(library: str) -> None:
    scenario = benchmark.Scenario("factor-20", "", 20, benchmark.factor)
    result = benchmark.worker(library, scenario, seed=0, repeats=2)
    assert result["status"] == "ok"
    assert result["time"] > 0
    assert result["kkt"] <= benchmark.KKT_TOL
    assert benchmark._kkt(result) == "     ok"
    assert benchmark._seconds(result).strip() == f"{result['time']:.4f}"


def test_worker_reports_a_failure_as_a_status() -> None:
    def broken(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        return {"mean": np.zeros(n), "cov": np.full((n, n), np.nan), "ub": np.ones(n)}

    result = benchmark.worker("cvxcla", benchmark.Scenario("broken-5", "", 5, broken), seed=0, repeats=1)
    assert result["status"] != "ok"
    assert benchmark._seconds(result).strip() == result["status"]
    assert benchmark._kkt(result) == "      -"


def test_report_cells() -> None:
    assert benchmark._kkt({"status": "ok", "kkt": np.nan}) == "      -"
    assert benchmark._kkt({"status": "ok", "kkt": 1e-3}) == "  1e-03"
    assert benchmark._seconds({"status": "timeout"}) == "  timeout"


def test_benchmark_environment() -> None:
    lines = benchmark.environment()
    assert [line.split(":", 1)[0] for line in lines] == ["cpu", "system", "packages", "blas"]
    assert "cvxcla 3.0.1" in lines[2]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
