"""Equilibrium selection, pressure floors, search tiers and evaluation budgets."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from fixtures import (
    SOUNDING_FIXTURES,
    SoundingFixture,
    buoyancy_profile_sounding,
    corpus_sounding,
    oracle_potential_intensity,
)
from pi_cases import (
    CAPPED,
    DEEP,
    EXAMPLE,
    column_context,
    sawtooth_sounding,
    select_levels,
    solve_both,
    solve_fixture,
    solve_with_diagnostics,
    with_value,
)
from tcpyPI import (
    EMANUEL_THERMO,
    PotentialIntensityOptions,
    SolverTier,
    potential_intensity,
)
from tcpyPI import PotentialIntensityStatus as Status
from tcpyPI._bounds import launch_pressure_cap
from tcpyPI._column import (
    _DISTINCT_ROOT_SEP_PA,
    SearchOutcome,
    _exhausted,
    evaluate_point,
    predict_root,
)
from tcpyPI._equilibria import (
    highest_equilibrium,
    is_only_equilibrium,
    lowest_equilibrium,
)
from tcpyPI.thermodynamics import saturation_vapor_pressure

MULTI = (Status.OK_MULTIPLE_EQUILIBRIA,)
TOP = (Status.OK_TOP_TRUNCATED,)
DEEP_OPTIONS = {"pseudo_adiabatic": True, "p_top": 50.0}


def _check_pair(fx, options, statuses, targets, abs_tol=0.0):
    """Solve both equilibria; check each one's status, multi flag, residual and ``p_rmw`` target.

    A ``(lo, hi)`` target brackets the root for the independent brentq oracle, which ``p_rmw``,
    ``vmax`` and ``pmin`` must match to 1e-10; a float target pins ``p_rmw`` within ``abs_tol``.
    Returns ``(upper, lower, oracle_results)``.
    """
    pair = solve_both(fx, **options)
    refs = []
    cases = zip(("upper", "lower"), pair, statuses, targets, strict=True)
    for which, res, allowed, target in cases:
        assert allowed is None or res.status in allowed, which
        assert res.diagnostics.multiple_equilibria is True, which
        assert abs(res.diagnostics.residual) <= 1e-8, which
        if isinstance(target, tuple):
            ref = oracle_potential_intensity(fx, bracket=target, **options)
            assert math.isclose(res.diagnostics.p_rmw, ref[4], rel_tol=1e-10), which
            assert math.isclose(res.vmax, ref[0], rel_tol=1e-10), which
            assert math.isclose(res.pmin, ref[1], rel_tol=1e-10), which
            refs.append(ref)
        elif target is not None:
            assert math.isclose(res.diagnostics.p_rmw, target, abs_tol=abs_tol), which
    return (*pair, refs)


def _candidate(fx, **options):
    """Column context, surface residual and state, and the predictor's candidate equilibrium."""
    ctx = column_context(fx, **options)
    surface = evaluate_point(ctx.p_msl, ctx)
    assert surface.state.ok
    return ctx, surface, predict_root(surface, ctx)


def test_p_rmw_min_bounds_the_equilibrium_of_the_capped_launch_zone():
    """Above the lowest level ``G`` is constant; its root counts only at or above the floor."""
    elevated = select_levels(EXAMPLE, EXAMPLE.p <= 85_000.0)
    root = solve_with_diagnostics(elevated).diagnostics.p_rmw
    assert 85_000.0 < root < elevated.msl
    kept = solve_with_diagnostics(elevated, p_rmw_min=root - 1.0)
    assert kept.status == Status.OK and kept.diagnostics.p_rmw == root
    for floor in (root + 1.0, 95_000.0, elevated.msl + 1.0):
        res = solve_with_diagnostics(elevated, p_rmw_min=floor)
        assert res.status == Status.HYPERCANE_NO_EQUILIBRIUM, floor
        assert math.isnan(res.vmax) and math.isnan(res.diagnostics.p_rmw), floor


@pytest.mark.parametrize("equilibrium", ["upper", "lower"])
def test_equilibrium_just_above_p_rmw_min_is_found(equilibrium):
    """The sweeps treat the last stretch above the floor like any other cell."""
    cp = SOUNDING_FIXTURES["central_pacific_1989"]
    fx = select_levels(cp, slice(2, None))._replace(sst=cp.sst + 3.0)
    options = {"ck_cd": 0.76759366, "equilibrium": equilibrium}
    root = solve_with_diagnostics(fx, **options).diagnostics.p_rmw
    assert math.isclose(root, 94_999.99998409, abs_tol=1e-7)
    for below in (6e-5, 1e-6):
        res = solve_with_diagnostics(fx, p_rmw_min=root - below, **options)
        assert res.status == Status.OK, below
        assert math.isclose(res.diagnostics.p_rmw, root, abs_tol=1e-8), below
        ref = oracle_potential_intensity(fx, ck_cd=0.76759366, bracket=(root - below, 95_000.0))
        assert math.isclose(res.vmax, ref[0], rel_tol=1e-10), below
    assert (
        solve_with_diagnostics(fx, p_rmw_min=root + 1e-6, **options).status
        == Status.HYPERCANE_NO_EQUILIBRIUM
    )


@pytest.mark.parametrize("equilibrium", ["upper", "lower"])
@pytest.mark.parametrize(
    "case",
    [
        "example",
        "central_pacific_1989",
        "corpus:era5_classic_deep_tropics_2013",
        "corpus:era5_multiroot_coral_sea_mar_2020",
        "corpus:era5_multiroot_philippine_sea_oct_2013",
        "corpus:era5_multiroot_mozambique_channel_aug_2020",
        "corpus:era5_multiroot_arabian_sea_2020",
    ],
)
def test_returned_p_rmw_as_floor_returns_the_same_equilibrium(case, equilibrium):
    """``p_rmw`` is the end of the root bracket with ``F >= 0``, and the floor is in the domain."""
    name = case.removeprefix("corpus:")
    fx = corpus_sounding(name) if case.startswith("corpus:") else SOUNDING_FIXTURES[name]
    first = solve_with_diagnostics(fx, equilibrium=equilibrium)
    assert first.ok
    root = float(first.diagnostics.p_rmw)
    again = solve_with_diagnostics(fx, equilibrium=equilibrium, p_rmw_min=root)
    assert again.ok, again.status
    assert abs(float(again.diagnostics.p_rmw) - root) <= 1e-8
    assert math.isclose(again.vmax, first.vmax, rel_tol=1e-10)
    if equilibrium == "lower":  # whatever lies above the floor is still there
        assert again.status == first.status
        assert again.diagnostics.multiple_equilibria == first.diagnostics.multiple_equilibria
    else:  # nothing lies above the upper equilibrium
        assert not again.diagnostics.multiple_equilibria
    # An equilibrium below the floor by more than the root tolerance is outside the domain.
    above = solve_with_diagnostics(fx, equilibrium=equilibrium, p_rmw_min=root + 1e-6)
    assert not math.isclose(float(above.diagnostics.p_rmw), root, abs_tol=1e-3)


def test_returned_p_rmw_as_floor_returns_the_same_outflow_jump():
    """At a jump ``p_rmw`` is the end with ``F > 0`` even when the other end is reported."""
    # fmt: off
    t = np.array([
        295.0, 302.77389849, 296.47919845, 300.35655633, 305.78463337,
        301.48077333, 297.17705384, 300.83506704, 305.48841361,
    ])
    # fmt: on
    p = 96_000.0 * np.exp(-0.0075 * np.arange(-1, 8))
    fx = SoundingFixture(
        "outflow_jump", 300.0, 96_020.0, p, t, with_value(np.full(9, 0.008), 3, 0.018)
    )
    for equilibrium in ("upper", "lower"):
        first = solve_with_diagnostics(fx, ck_cd=2.786, equilibrium=equilibrium)
        assert first.status == Status.OK_OUTFLOW_AMBIGUOUS
        assert first.diagnostics.residual < 0.0  # the state reported is the one above the jump
        root = float(first.diagnostics.p_rmw)
        again = solve_with_diagnostics(fx, ck_cd=2.786, equilibrium=equilibrium, p_rmw_min=root)
        assert again.status == Status.OK_OUTFLOW_AMBIGUOUS
        assert abs(float(again.diagnostics.p_rmw) - root) <= 1e-8
        assert math.isclose(again.vmax, first.vmax, rel_tol=1e-10)
        assert math.isclose(again.diagnostics.residual, first.diagnostics.residual, rel_tol=1e-6)


def test_hypercane_turnover_and_narrow_hump():
    """A deep atmosphere reports hypercane turnover and resolves near-critical humps."""
    # Supercritical hypercane (48 C SST, pseudo-adiabatic): F(p) < 0 down to the floor.
    hyper = solve_fixture(DEEP._replace(sst=48.0 + 273.15), **DEEP_OPTIONS)
    assert hyper.status == Status.HYPERCANE_NO_EQUILIBRIUM
    assert math.isnan(hyper.vmax) and math.isnan(hyper.pmin)

    # Near-critical reversible storm (40 C SST, ck_cd=1.5): a narrow +2.9 hPa hump around 233 hPa,
    # well below v1's 400 hPa bailout, must converge.
    warm = DEEP._replace(sst=40.0 + 273.15)
    options = {"ck_cd": 1.5, "pseudo_adiabatic": False, "p_top": 50.0}
    near_crit = solve_with_diagnostics(warm, **options)
    assert near_crit.ok
    assert near_crit.diagnostics.p_rmw < 40_000.0
    assert abs(near_crit.diagnostics.residual) <= 1e-7

    # F crosses zero twice there (a stable hurricane root above an unstable hypercane-branch
    # root); the solver must return the highest-pressure one.
    ctx = column_context(warm, **options)

    def residual(p: float) -> float:
        return evaluate_point(p, ctx).f

    p_scan = np.linspace(8_000.0, 35_000.0, 120)
    f_scan = np.array([residual(float(pv)) for pv in p_scan])
    sign_flips = np.where(np.signbit(f_scan[:-1]) != np.signbit(f_scan[1:]))[0]
    assert sign_flips.size == 2
    brackets = [(float(p_scan[idx]), float(p_scan[idx + 1])) for idx in sign_flips]
    roots = [brentq(residual, lo, hi, xtol=1e-10) for lo, hi in brackets]
    assert math.isclose(near_crit.diagnostics.p_rmw, max(roots), rel_tol=1e-11)

    # A negative local peak (~35,770 Pa) must not stop the search short of the top-truncated
    # equilibrium at lower pressure.
    past_dip = solve_with_diagnostics(
        DEEP._replace(sst=306.7), ck_cd=1.5, pseudo_adiabatic=True, p_top=100.0
    )
    assert past_dip.status == Status.OK_TOP_TRUNCATED
    assert math.isclose(past_dip.diagnostics.p_rmw, 30_564.52628, rel_tol=1e-7)
    assert abs(past_dip.diagnostics.residual) <= 1e-8

    # Evaluation budget of the march through the isothermal stratosphere.
    budget = solve_with_diagnostics(DEEP._replace(sst=309.0), ck_cd=1.04, **DEEP_OPTIONS)
    assert int(budget.diagnostics.evaluations) <= 120


def test_narrow_hump_pair_with_top_truncated_lower_root():
    """A narrow positive hump between two negative march samples hides no root.

    Both roots match the oracle; the lower one's plume is cut at ``p_top``, and OK_TOP_TRUNCATED
    outranks OK_MULTIPLE_EQUILIBRIA while ``multiple_equilibria`` stays set.
    """
    fx, options = DEEP._replace(sst=310.0), {"ck_cd": 1.033, **DEEP_OPTIONS}
    targets = ((34_650.0, 34_850.0), (31_350.0, 31_550.0))
    upper, lower, (ref_upper, ref_lower) = _check_pair(fx, options, (MULTI, TOP), targets)
    assert math.isclose(upper.p_outflow, ref_upper[3], rel_tol=1e-10)
    assert lower.p_outflow == ref_lower[3] == 50.0


# (sst, ck_cd, upper status, (upper, lower) p_rmw target); the lower root is always top-truncated.
DEEP_PAIRS = [
    (310.25, 1.008, MULTI, (34_829.928, 32_181.819)),  # second narrow hump
    (303.0, 3.2665, TOP, ((11_000.0, 11_500.0), (10_429.0, 10_430.0))),  # same-outflow swallowtail
    # ~97 Pa arch below the 100 hPa boundary-LCL kink at 10,440.52 Pa
    (303.0, 3.2669, TOP, ((11_000.0, 11_500.0), (10_300.0, 10_375.0))),
    # bistable across a > 0.70 log-pressure outflow shift in the isothermal stratosphere
    (309.5, 1.084, MULTI, ((36_800.0, 37_050.0), (30_400.0, 30_650.0))),
    (308.0, 1.260, MULTI, ((41_300.0, 41_500.0), (28_150.0, 28_350.0))),
]


@pytest.mark.parametrize(
    "sst, ck_cd, upper_status, targets", DEEP_PAIRS, ids=[f"sst{c[0]}-ck{c[1]}" for c in DEEP_PAIRS]
)
def test_multi_root_pairs(sst, ck_cd, upper_status, targets):
    """Both roots of each deep-sounding multi-root case are isolated."""
    options = {"ck_cd": ck_cd, **DEEP_OPTIONS}
    _check_pair(DEEP._replace(sst=sst), options, (upper_status, TOP), targets, abs_tol=1e-2)


def test_multiple_stable_equilibria_flag_and_upper_vs_lower_selection():
    """The CIN-capped sounding flags OK_MULTIPLE_EQUILIBRIA and honors the equilibrium option."""
    upper, lower, _ = _check_pair(CAPPED, {"ck_cd": 5.5}, (MULTI, TOP), (None, None))
    assert upper.ok and lower.ok
    # Both are genuine fixed points, on a shallow and on a deep outflow branch.
    assert upper.diagnostics.p_rmw > 96_000.0
    assert lower.diagnostics.p_rmw < 85_000.0
    assert upper.p_outflow > 60_000.0
    assert lower.p_outflow < 15_000.0
    assert upper.vmax > 40.0
    assert lower.vmax > 2.0 * upper.vmax


# (sst, ck_cd, allowed (upper, lower) statuses, (upper, lower) p_rmw target)
CAPPED_PAIRS = [
    (304.0, 5.75, (MULTI, MULTI + TOP), ((96_000.0, 98_500.0), (50_000.0, 56_000.0))),
    # F dips negative just above the first deep probe, across a shallow-to-deep outflow shift
    (306.0, 3.8, (MULTI, TOP), ((89_500.0, 91_000.0), (74_000.0, 74_100.0))),
    # narrow pairs
    (307.5, 3.0, (None, None), (88_881.52, 73_161.90)),
    (303.0, 6.25, (None, None), (97_481.08, 54_111.87)),
    (302.5, 6.75, (None, None), (97_509.59, 53_925.82)),
    (302.0, 7.25, (None, None), (97_578.68, 54_063.12)),
]


@pytest.mark.parametrize(
    "sst, ck_cd, statuses, targets",
    CAPPED_PAIRS,
    ids=[f"sst{c[0]}-ck{c[1]}" for c in CAPPED_PAIRS],
)
def test_capped_bistable_pairs_match_oracle_or_pins(sst, ck_cd, statuses, targets):
    _check_pair(CAPPED._replace(sst=sst), {"ck_cd": ck_cd}, statuses, targets, abs_tol=0.1)


def test_capped_grid_lower_equilibria_are_distinct_fixed_points():
    multi_grid_count = 0
    for sst in (302.0, 304.0, 306.0):
        for ck in (4.5, 5.25, 5.75, 6.5):
            fx = CAPPED._replace(sst=sst)
            upper = solve_with_diagnostics(fx, ck_cd=ck, equilibrium="upper")
            if upper.diagnostics.multiple_equilibria:
                multi_grid_count += 1
                lower = solve_with_diagnostics(fx, ck_cd=ck, equilibrium="lower")
                assert abs(lower.diagnostics.residual) <= 1e-7, (sst, ck)
                assert lower.diagnostics.p_rmw < upper.diagnostics.p_rmw - 1000.0, (sst, ck)
    assert multi_grid_count >= 3


def test_zero_pi_at_msl_with_deeper_equilibrium_keeps_zero_status():
    """Zero PI at ambient MSL keeps ZERO_NO_BUOYANCY on "upper" yet records the deeper root."""
    p = CAPPED.p
    buoyancy = np.where(p >= 14_000.0, -0.5, -25.0)
    fx = buoyancy_profile_sounding(
        "zero_at_msl", p, buoyancy, p_tie=95_000.0, r_surface=0.017, t_surface=303.0
    )
    upper, lower = solve_both(fx._replace(sst=301.0), ck_cd=10.0)
    assert upper.status == Status.ZERO_NO_BUOYANCY
    assert upper.vmax == 0.0 and upper.pmin == 101_000.0
    assert upper.diagnostics.multiple_equilibria is True
    assert lower.status == Status.OK_TOP_TRUNCATED
    assert lower.diagnostics.multiple_equilibria is True
    assert abs(lower.diagnostics.residual) <= 1e-8
    assert math.isclose(lower.diagnostics.p_rmw, 55_198.42, abs_tol=0.1)


def test_evaluation_budget_no_ck_cd_cliff_and_clean_public_signature():
    """No cost cliff for ck_cd > 1 or equilibrium="lower"; no private parameter leaks."""
    assert "_units_verified" not in inspect.signature(potential_intensity).parameters

    for name in ("example", "francine_issue77", "arabian_sea"):
        fx = SOUNDING_FIXTURES[name]
        for ck in (0.9, 1.0001, 1.1, 1.5):
            evals = int(
                solve_with_diagnostics(fx, ck_cd=ck, equilibrium="upper").diagnostics.evaluations
            )
            assert evals <= 12, (name, ck, evals)
        evals = int(
            solve_with_diagnostics(fx, ck_cd=0.9, equilibrium="lower").diagnostics.evaluations
        )
        assert evals <= 30, (name, evals)


def test_search_tier_records_work_even_on_failure():
    """Escalation is independent of convergence and the number of roots."""
    for fx, options, tier, status in (
        (EXAMPLE._replace(sst=np.nan), {}, SolverTier.NOT_RUN, Status.MISSING_SST),
        (EXAMPLE, {}, SolverTier.ORDINARY, Status.OK),
        (EXAMPLE, {"ck_cd": 1.5}, SolverTier.REFINED, Status.OK),
        (corpus_sounding("era5_bimodal_capped_plume_2013"), {}, SolverTier.GLOBAL, Status.OK),
        (
            DEEP._replace(sst=342.0),
            {"ck_cd": 10.34328541},
            SolverTier.GLOBAL,
            Status.HYPERCANE_NO_EQUILIBRIUM,
        ),
        (
            sawtooth_sounding(),
            {"ck_cd": 10.34328541},
            SolverTier.EXCEPTIONAL,
            Status.OK_MULTIPLE_EQUILIBRIA,
        ),
    ):
        result = solve_with_diagnostics(fx, **options)
        assert result.status == status
        assert result.diagnostics.solver_tier is tier
        assert result.diagnostics.adversarial is (tier >= SolverTier.GLOBAL)


@pytest.mark.parametrize("parallel", [False, True])
def test_search_tier_is_per_column_and_independent_of_root_choice(parallel):
    fx = corpus_sounding("era5_multiroot_japan_oct_2013")
    for choice in ("upper", "lower"):
        result = potential_intensity(
            sst=np.array([fx.sst, np.nan]),
            msl=fx.msl,
            p=fx.p,
            t=fx.t,
            mixing_ratio=fx.r,
            diagnostics=True,
            parallel=parallel,
            options=PotentialIntensityOptions(equilibrium=choice),
        )
        diag = result.diagnostics
        assert diag.solver_tier.dtype == np.int8
        np.testing.assert_array_equal(diag.solver_tier, [SolverTier.GLOBAL, SolverTier.NOT_RUN])
        np.testing.assert_array_equal(diag.adversarial, [True, False])


def test_predictor_miss_leaves_the_full_search_open():
    fx = corpus_sounding("era5_bimodal_capped_plume_2013")
    _, _, candidate = _candidate(fx, ck_cd=1.5)
    assert candidate.outcome == SearchOutcome.EXHAUSTED
    result = solve_with_diagnostics(fx, ck_cd=1.5)
    expected = oracle_potential_intensity(fx, ck_cd=1.5, bracket=(97_650.0, 97_660.0))
    assert result.status == Status.OK
    assert result.diagnostics.solver_tier == SolverTier.GLOBAL
    assert result.vmax == pytest.approx(expected[0], rel=1e-10)
    assert result.diagnostics.p_rmw == pytest.approx(expected[4], rel=1e-10)


def test_era5_deeper_candidate_does_not_hide_the_upper_equilibrium():
    """Off Japan the predictor finds 28.68 m/s first. The default root gives 25.64 m/s."""
    fx = corpus_sounding("era5_multiroot_japan_oct_2013")
    # Bracket each crossing independently of the predictor and the sweep order.
    _check_pair(fx, {}, (MULTI, MULTI), ((99_080.0, 99_100.0), (98_910.0, 98_925.0)))


def test_uniqueness_proof_and_sweeps_on_single_root_and_era5_multi_root_profiles():
    """An ordinary profile is proved single-root; a bimodal one is left to the sweeps."""
    # Ordinary deep-tropical profile: F > 0 is shown up to a point below the root, G' < 1 beyond.
    ctx, surface, cand = _candidate(EXAMPLE)
    proved, p_clear, p_neg, tier = is_only_equilibrium(cand.root.p_rmw, surface.f, ctx)
    assert tier == SolverTier.ORDINARY
    assert proved
    assert ctx.p_floor < p_clear < cand.root.p_rmw
    # The sweeps agree: the highest equilibrium is the candidate and there is none below it.
    upper = highest_equilibrium(surface, ctx.p_msl, cand, ctx)
    assert upper.outcome == SearchOutcome.FOUND and upper.root.p_rmw == cand.root.p_rmw
    lower = lowest_equilibrium(ctx.p_floor, cand.root.p_rmw - _DISTINCT_ROOT_SEP_PA, cand, ctx)
    assert lower.outcome == SearchOutcome.EXHAUSTED

    # A strong storm sits far below the surface: G' < 1 does not hold all the way up, so the
    # proof also has to show F < 0 from the top down to a point above the root.
    ctx, surface, cand = _candidate(EXAMPLE, ck_cd=1.5)
    proved, p_clear, p_neg, tier = is_only_equilibrium(cand.root.p_rmw, surface.f, ctx)
    assert tier == SolverTier.REFINED
    assert proved
    assert p_clear < cand.root.p_rmw < p_neg < launch_pressure_cap(ctx.env, ctx.opts)

    # Bimodal ERA5 multi-root profile: the proof is undecided and the sweeps isolate both roots.
    mozambique = corpus_sounding("era5_multiroot_mozambique_channel_aug_2020")
    ctx, surface, cand = _candidate(mozambique)
    proved, p_clear, p_neg, _ = is_only_equilibrium(cand.root.p_rmw, surface.f, ctx)
    assert not proved
    upper = highest_equilibrium(surface, p_neg, cand, ctx)
    assert upper.outcome == SearchOutcome.FOUND
    lower = lowest_equilibrium(p_clear, upper.root.p_rmw - _DISTINCT_ROOT_SEP_PA, cand, ctx)
    assert lower.outcome == SearchOutcome.FOUND
    assert p_clear < lower.root.p_rmw < upper.root.p_rmw - _DISTINCT_ROOT_SEP_PA
    assert abs(lower.root.f_rmw) < 1e-6 and abs(upper.root.f_rmw) < 1e-6
    assert upper.evaluations + lower.evaluations <= 20


@pytest.mark.parametrize(
    "name, delta_sst, bracket, tier",
    [
        # A final slope check proves uniqueness after pressure exclusion stalls.
        ("era5_bimodal_capped_plume_2013", -0.01, (98_540.0, 98_550.0), SolverTier.REFINED),
        # The lower sweep reaches the pressure tolerance near the sounding top.
        ("era5_classic_deep_tropics_2013", 6.5, (80_250.0, 80_260.0), SolverTier.EXCEPTIONAL),
    ],
)
def test_single_equilibrium_near_an_outflow_transition(name, delta_sst, bracket, tier):
    """Perturb only SST and check both selections against an independently bracketed root."""
    base = corpus_sounding(name)
    fx = base._replace(sst=base.sst + delta_sst)
    wind, _, _, _, pressure = oracle_potential_intensity(fx, bracket=bracket)
    for result in solve_both(fx):
        assert result.status == Status.OK
        assert result.diagnostics.solver_tier is tier
        assert not result.diagnostics.multiple_equilibria
        assert result.diagnostics.p_rmw == pytest.approx(pressure, abs=1e-6)
        assert result.vmax == pytest.approx(wind, abs=1e-8)


def test_bistable_without_dissipative_heating():
    """Bistability persists with dissipative heating disabled.

    The dry Carnot ratio is low (gamma_max = 0.706 <= 0.80) and the outflow gap small (8 K <= 30 K).
    """
    p = np.array([100_000.0, 80_000.0, 65_000.0, 45_000.0, 20_000.0, 12_000.0])
    t = np.array([325.92, 331.10, 324.48, 272.13, 273.38, 265.13])
    r = np.array([0.0128, 0.001, 0.0, 0.0, 0.0, 0.0])
    fx = SoundingFixture("de1", 311.64, 101_000.0, p, t, r)
    options = dict(ck_cd=8.057, dissipative_heating=False, pseudo_adiabatic=True, p_top=12_000.0)
    _check_pair(fx, options, (MULTI, TOP), (100_927.66, 75_591.81), abs_tol=0.1)


def test_lowest_equilibrium_fails_loudly_below_surface_air_vapor_pole():
    """A sweep from p < e_s(T_0) with T_0 > SST reports UNPHYSICAL_INPUT."""
    # SST 294 K < T_0 = 299.65 K, so e_s(T_0) > e_s(SST).
    standard = column_context(DEEP._replace(sst=294.0), ck_cd=2.5, p_top=50.0)
    es_t0 = saturation_vapor_pressure(float(standard.env.T[0]), EMANUEL_THERMO)
    assert es_t0 > standard.es_sst and es_t0 > standard.ev_surface
    assert standard.p_floor >= 1.02 * es_t0
    p_bad = 0.95 * es_t0
    ctx = standard._replace(p_floor=p_bad)  # deliberately unphysical floor, kept hand-built

    search = lowest_equilibrium(p_bad, 100_000.0, _exhausted(0, SolverTier.ORDINARY), ctx)
    assert search.tier == SolverTier.GLOBAL
    assert search.outcome == SearchOutcome.FAILED
    assert search.failure_status == Status.UNPHYSICAL_INPUT


def _regrid_log_pressure(fx, p_new):
    """Interpolate a sounding linearly in log-pressure onto ``p_new``."""
    lp_src, lp_dst = np.log(fx.p)[::-1], np.log(p_new)
    t_new = np.interp(lp_dst, lp_src, fx.t[::-1])
    r_new = np.interp(lp_dst, lp_src, fx.r[::-1])
    return fx._replace(p=p_new, t=t_new, r=r_new)


def test_400_level_regridded_soundings_stay_within_evaluation_budget():
    """Bounds that span many sounding levels at once avoid a per-level knot explosion."""
    deep_400 = _regrid_log_pressure(DEEP, np.geomspace(1000.0, 0.5, 400) * 100.0)
    res_cool = solve_with_diagnostics(deep_400._replace(sst=295.0), ck_cd=0.9, p_top=50.0)
    assert res_cool.ok
    assert res_cool.diagnostics.evaluations <= 25

    capped_400 = _regrid_log_pressure(CAPPED, np.geomspace(1000.0, 50.0, 400) * 100.0)
    capped_400.t[0] = 299.0
    capped_400.r[0] = 0.017
    upper, lower = solve_both(capped_400, ck_cd=5.5, p_top=5000.0)
    assert upper.ok and lower.ok
    assert upper.status == Status.OK_MULTIPLE_EQUILIBRIA
    assert upper.diagnostics.multiple_equilibria is True
    assert lower.diagnostics.multiple_equilibria is True
    assert lower.diagnostics.p_rmw < 85_000.0 < 95_000.0 < upper.diagnostics.p_rmw
    assert upper.diagnostics.evaluations <= 80
