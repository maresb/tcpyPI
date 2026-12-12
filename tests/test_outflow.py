"""Outflow switches, discontinuous equilibria and status precedence."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fixtures import SoundingFixture
from pi_cases import (
    column_context,
    sawtooth_sounding,
    solve_both,
    solve_with_diagnostics,
    with_value,
)
from tcpyPI import PotentialIntensityStatus as Status
from tcpyPI import SolverTier
from tcpyPI._bounds import (
    g_slope_bounds,
    g_slope_bounds_by_outflow,
)
from tcpyPI._column import (
    RmwState,
    SearchOutcome,
    _classify_equilibrium_status,
    _exhausted,
    _has_outflow_jump,
    evaluate_point,
)
from tcpyPI._equilibria import (
    _outflow_switch_sides,
    lowest_equilibrium,
)
from tcpyPI.status import PARCEL_NO_BUOYANCY, PARCEL_OK, PARCEL_TOP_TRUNCATED

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_merra2_polar_zero_pi_outflow_jumps():
    """Real MERRA-2 cold polar soundings where rat jumps while vmax == 0 return zero-PI."""
    sample_path = REPO_ROOT / "data" / "sample_data.nc"
    if not sample_path.exists():
        pytest.skip("data/sample_data.nc not present.")
    xr = pytest.importorskip("xarray")
    with xr.open_dataset(sample_path) as ds:
        p_pa = ds["p"].values * 100.0
        for m_idx, lat_idx, lon_idx, d_sst in [(5, 61, 74, -2.65), (1, 64, 29, -2.35)]:
            col = ds.isel(month=m_idx, lat=lat_idx, lon=lon_idx)
            sst = float(col["sst"].values) + 273.15 + d_sst
            msl = float(col["msl"].values) * 100.0
            t, r = col["t"].values + 273.15, col["q"].values * 1e-3
            fx = SoundingFixture("merra2_polar", sst, msl, p_pa, t, r)
            out = solve_with_diagnostics(fx, missing_upper_humidity="zero")
            assert out.ok
            assert out.vmax == 0.0
            assert math.isfinite(out.pmin)
            assert abs(out.diagnostics.residual) > 1e-2


def test_outflow_jump_sawtooth_finds_highest_continuous_root():
    """A ~9 Pa positive sawtooth wedge at a downward outflow jump is not stepped over.

    F(p*+) = +3.0 Pa > 0 > F(p*-) = -2328 Pa: the solver must bisect the outflow-branch shift and
    return the highest-pressure continuous root (~93,131.9 Pa).
    """
    res = solve_with_diagnostics(sawtooth_sounding(), ck_cd=10.335)
    assert res.status in (Status.OK, Status.OK_MULTIPLE_EQUILIBRIA)
    assert res.diagnostics.p_rmw > 93_120.0
    assert abs(res.diagnostics.residual) <= 1e-8


# C_k / C_D just below the value at which the sawtooth wedge closes: F(p*+) = +0.018 Pa (wedge
# 0.015 Pa wide) and F(p*+) = +2e-6 Pa (wedge 2e-6 Pa wide, far narrower than a sweep cell).
_NARROW_WEDGE_CK_CD = (10.34326, 10.34328541)


@pytest.mark.parametrize("ck_cd", _NARROW_WEDGE_CK_CD)
def test_outflow_jump_wedge_narrower_than_a_sweep_cell_holds_the_upper_equilibrium(ck_cd):
    """``F < 0`` at both ends of every cell around the wedge: only ``F(p*+)`` reveals the root.

    Stepping over it returns the deep equilibrium (267 m/s instead of 94 m/s).
    """
    fx = sawtooth_sounding()
    upper, lower = solve_both(fx, ck_cd=ck_cd)
    assert upper.status == Status.OK_MULTIPLE_EQUILIBRIA
    assert 93_126.97 < upper.diagnostics.p_rmw < 93_127.0
    assert abs(upper.diagnostics.residual) <= 1e-8
    assert upper.vmax == pytest.approx(94.4, abs=0.05)
    assert lower.diagnostics.multiple_equilibria
    assert 48_000.0 < lower.diagnostics.p_rmw < 48_100.0


def test_slope_bound_certifies_the_single_outflow_switch_at_the_sawtooth_jump():
    """Around the jump there is no bound on ``G'``, but one on either side of a single switch."""
    ctx = column_context(sawtooth_sounding(), ck_cd=_NARROW_WEDGE_CK_CD[0])
    a, b = 93_126.0, 93_128.0
    assert not g_slope_bounds(a, b, ctx)[2]
    assert not g_slope_bounds(a, b, ctx, uniqueness=True)[2]
    assert g_slope_bounds_by_outflow(a, b, ctx, allow_switch=False).branches == 0
    slopes = g_slope_bounds_by_outflow(a, b, ctx)
    assert slopes.branches == 2
    p_split = slopes.p_split
    dg_lo, dg_hi = slopes.lower
    dg_lo_up, dg_hi_up = slopes.upper
    g = {p: evaluate_point(p, ctx).g for p in (a, a + 0.5, b - 0.5, b)}
    # The outflow level is the cold upper block below the jump and the warm lower block above.
    assert evaluate_point(a + 0.5, ctx).state.p_outflow < p_split
    assert evaluate_point(b - 0.5, ctx).state.p_outflow > p_split
    assert dg_lo_up <= (g[a + 0.5] - g[a]) / 0.5 <= dg_hi_up
    assert dg_lo <= (g[b] - g[b - 0.5]) / 0.5 <= dg_hi
    assert dg_lo_up > 1.0 > 0.0 > dg_hi
    # Away from the jump the cell has one block and the ordinary bound.
    above = g_slope_bounds_by_outflow(93_200.0, 93_300.0, ctx)
    assert above.branches == 1
    assert (*above.lower, True) == g_slope_bounds(93_200.0, 93_300.0, ctx)


@pytest.mark.parametrize("ck_cd", _NARROW_WEDGE_CK_CD)
def test_lowest_equilibrium_finds_a_wedge_narrower_than_a_sweep_cell(ck_cd):
    """The upward sweep, started below the jump where ``F < 0``, finds the same wedge."""
    ctx = column_context(sawtooth_sounding(), ck_cd=ck_cd)
    below = evaluate_point(93_126.0, ctx)
    above = evaluate_point(93_128.0, ctx)
    assert below.state.ok and above.state.ok and below.f < -2000.0 and -2.0 < above.f < 0.0
    search = lowest_equilibrium(93_126.0, 93_128.0, _exhausted(0, SolverTier.ORDINARY), ctx)
    assert search.tier == SolverTier.EXCEPTIONAL
    assert search.outcome == SearchOutcome.FOUND
    root = search.root
    assert not root.is_jump
    assert 93_126.97 < root.p_rmw < 93_127.0
    assert abs(root.f_rmw) <= 1e-8


def test_switch_bisection_stops_once_the_sign_of_f_is_settled_on_both_sides():
    """Beside a switch that is no equilibrium, ``F`` keeps the sign of the bracket end."""
    ctx = column_context(sawtooth_sounding(), ck_cd=10.335)
    a, b = 93_126.5, 93_127.5
    slopes = g_slope_bounds_by_outflow(a, b, ctx)
    assert slopes.branches == 2
    switch = _outflow_switch_sides(evaluate_point(a, ctx), evaluate_point(b, ctx), slopes, ctx)
    lo, hi = switch.below, switch.above
    assert switch.failure_status == Status.OK and lo.f < 0.0 < hi.f
    assert hi.p - lo.p > 1e-3 and switch.evaluations <= 10
    low_branch = lo.state.p_outflow > slopes.p_split
    assert low_branch != (hi.state.p_outflow > slopes.p_split)
    for p in np.linspace(lo.p, hi.p, 41):
        point = evaluate_point(p, ctx)
        same_side_as_lo = (point.state.p_outflow > slopes.p_split) == low_branch
        assert (point.f < 0.0) == same_side_as_lo
    # The sweep finds the root above the switch without closing onto the switch.
    search = lowest_equilibrium(93_126.0, 93_140.0, _exhausted(0, SolverTier.ORDINARY), ctx)
    assert search.outcome == SearchOutcome.FOUND
    assert search.root.p_rmw == pytest.approx(93_131.8748, abs=1e-3)
    assert search.evaluations <= 12


def test_ok_outflow_ambiguous_compact_synthetic_column():
    """A compact synthetic column collapses onto an outflow jump: OK_OUTFLOW_AMBIGUOUS."""
    # fmt: off
    t = np.array([
        295.0, 302.77389849, 296.47919845, 300.35655633, 305.78463337,
        301.48077333, 297.17705384, 300.83506704, 305.48841361,
    ])
    # fmt: on
    p = 96_000.0 * np.exp(-0.0075 * np.arange(-1, 8))
    r = with_value(np.full(9, 0.008), 3, 0.018)
    res = solve_with_diagnostics(
        SoundingFixture("outflow_ambiguous", 300.0, 96_020.0, p, t, r), ck_cd=2.7860535
    )
    assert res.status == Status.OK_OUTFLOW_AMBIGUOUS
    assert math.isclose(res.diagnostics.p_rmw, 96_000.0, abs_tol=1e-3)
    assert math.isclose(res.vmax, 4.79246, rel_tol=1e-4)
    assert math.isclose(res.diagnostics.residual, 0.01591, abs_tol=5e-4)


def _rmw_state(
    cape_s=1200.0, cape_b=400.0, p_out=20_000.0, out_st=PARCEL_OK, p_lfc=95_000.0, p_next=math.nan
) -> RmwState:
    """Build a state; the defaults describe a positive-PI column with outflow at 200 hPa."""
    capes = {"cape_boundary": cape_b, "cape_saturated": cape_s, "rat": 1.45, "tv_surface": 302.0}
    plume = {"t_outflow": 205.0, "p_outflow": p_out, "p_lfc": p_lfc, "p_next_plume": p_next}
    return RmwState(**capes, **plume, outflow_status=out_st, failure_status=0, ok=True)


NO_PLUME = {"cape_s": 0.0, "p_out": math.nan}


@pytest.mark.parametrize(
    "lo, hi, dissipative_heating, expected",
    [
        ({"p_out": 60_000.0}, {"p_out": 20_000.0}, False, False),
        # Buoyancy-onset sentinel (p_out NaN vs finite): a jump iff cape_boundary > 0.
        ({}, {**NO_PLUME, "cape_b": 0.0}, True, False),
        ({}, {**NO_PLUME, "cape_b": 250.0}, True, True),
        (NO_PLUME, NO_PLUME, True, False),
        (
            {"p_lfc": 55_000.0, "p_out": 18_000.0},
            {"p_lfc": 95_000.0, "p_out": 60_000.0},
            True,
            True,
        ),
        ({"p_out": 18_000.0}, {"p_out": 50_000.0, "p_next": 40_000.0}, True, True),
        ({"p_out": 20_000.0}, {"p_out": 60_000.0}, True, True),  # > 0.5 in log p
        ({"p_out": 19_500.0}, {"p_out": 20_000.0}, True, False),
    ],
    ids=[
        "no-dissipative-heating",
        "onset-zero-boundary-cape",
        "onset-with-boundary-cape",
        "both-without-plume",
        "lo-lfc-above-hi-outflow",
        "next-plume-separates-outflows",
        "large-log-p-jump",
        "smooth-same-plume",
    ],
)
def test_has_outflow_jump_branches(lo, hi, dissipative_heating, expected):
    jump = _has_outflow_jump(_rmw_state(**lo), _rmw_state(**hi), dissipative_heating)
    assert bool(jump) is expected


def test_classify_equilibrium_status_precedence():
    """Zero-PI statuses survive ``has_multiple``; else AMBIGUOUS > TOP_TRUNCATED > MULTIPLE > OK."""
    no_buoy = _rmw_state(cape_s=0.0, cape_b=0.0, p_out=math.nan, out_st=PARCEL_NO_BUOYANCY)
    subcrit = _rmw_state(cape_s=300.0, cape_b=500.0, p_out=25_000.0, out_st=PARCEL_OK)
    pos = _rmw_state()
    top = _rmw_state(out_st=PARCEL_TOP_TRUNCATED, p_out=5000.0)
    cases = [
        ((no_buoy, no_buoy, 0.0, False, True), Status.ZERO_NO_BUOYANCY),
        ((subcrit, subcrit, 0.0, False, True), Status.ZERO_SUBCRITICAL),
        ((pos, pos, 50.0, False, False), Status.OK),
        ((pos, pos, 50.0, False, True), Status.OK_MULTIPLE_EQUILIBRIA),
        ((top, top, 50.0, False, True), Status.OK_TOP_TRUNCATED),
        ((top, pos, 50.0, True, True), Status.OK_OUTFLOW_AMBIGUOUS),
    ]
    for args, expected in cases:
        assert _classify_equilibrium_status(*args) == int(expected), expected.name
