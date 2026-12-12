"""Conservative enclosures of parcel work, outflow temperatures and pressure slopes."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from fixtures import (
    SOUNDING_FIXTURES,
    SoundingFixture,
    buoyancy_profile_sounding,
)
from pi_cases import (
    CAPPED,
    DEEP,
    EXAMPLE,
    FRANCINE,
    column_context,
    solve_both,
    with_value,
)
from tcpyPI import (
    EMANUEL_THERMO,
    PHYSICAL_THERMO,
)
from tcpyPI._bounds import (
    exact_g_interval_bounds,
    fast_g_lower_bound,
    g_lower_bound_without_ascent,
    g_slope_bounds,
    launch_pressure_cap,
    needs_full_cape_bounds,
)
from tcpyPI._column import evaluate_point
from tcpyPI._parcel_bounds import (
    _dry_adiabat_is_coldest,
    _make_launch,
    _make_parcel,
    _step,
    fast_cape_upper_and_tout_min,
    parcel_cape_and_tout_bounds,
)
from tcpyPI.parcel import lift_parcel_prepared
from tcpyPI.thermodynamics import mixing_ratio, saturation_vapor_pressure


def _g_secant_slopes(ctx, a, b, n):
    """Secant slopes of ``G`` between ``n`` evenly spaced points of ``[a, b]``."""
    xs = np.linspace(a, b, n)
    gs = np.array([evaluate_point(float(x), ctx).g for x in xs])
    return np.diff(gs) / np.diff(xs)


@pytest.mark.parametrize(
    ("t_par", "humidity", "thermo", "holds"),
    [
        (300.0, 0.9, EMANUEL_THERMO, True),
        (371.0, 0.9, EMANUEL_THERMO, True),
        (385.0, 0.9, EMANUEL_THERMO, False),
        (385.0, 0.9, PHYSICAL_THERMO, True),
        # A supersaturated launch warms as it equilibrates, to at most 378.5 K here.
        (371.0, 1.073, EMANUEL_THERMO, False),
    ],
)
def test_dry_adiabat_floor_is_used_only_where_no_ascent_is_colder(t_par, humidity, thermo, holds):
    """Above about 372 K, Emanuel's constants let a moist ascent cool faster than the dry one."""
    es = saturation_vapor_pressure(t_par, thermo)
    par = _make_parcel(t_par, humidity * es, False, thermo)
    assert _dry_adiabat_is_coldest(par, thermo) == holds
    p = max(100_000.0, 2.0 * es)
    launch = _make_launch(par, p, math.log(p), thermo)
    state, ok = _step(p, math.log(p), par, launch, (t_par, launch.r, math.log(p)), thermo)
    assert ok
    coldest = 1.0
    for pj in p * np.exp(-np.linspace(0.02, 2.0, 30)):
        state, ok = _step(float(pj), math.log(pj), par, launch, state, thermo)
        assert ok
        coldest = min(coldest, state[0] / (t_par * (pj / p) ** (thermo.rd / thermo.cpd)))
    if holds:
        assert coldest >= 1.0
    elif humidity <= 1.0:
        assert coldest < 1.0 - 1e-6


def test_cat_clamp_kink_is_inside_the_slope_bound():
    """The clamp at cat == 0 kinks F inside a single smooth regime.

    G is constant on the clamped side, so a span crossing the kink must get a slope bound that
    holds both the slope 0 and the slopes of the unclamped side.
    """
    p = np.array([100_000.0, 50_000.0, 10_000.0])
    t = np.array([333.66, 296.11, 197.65])
    r = np.array([0.0121, 0.001, 0.00001])
    fx = SoundingFixture("de2a", 299.61, 101_000.0, p, t, r)
    ctx = column_context(fx, ck_cd=11.427, pseudo_adiabatic=True, p_top=10_000.0)
    f_lo = evaluate_point(28_500.0, ctx).f
    f_hi = evaluate_point(29_000.0, ctx).f
    assert f_lo + 28_500.0 < ctx.p_msl == f_hi + 29_000.0  # the kink lies in between

    dg_lo, dg_hi, ok = g_slope_bounds(28_500.0, 29_000.0, ctx)
    assert ok
    slopes = _g_secant_slopes(ctx, 28_500.0, 29_000.0, 41)
    assert slopes.min() == 0.0 and slopes.max() > 1.0
    assert dg_lo <= 0.0 and slopes.max() <= dg_hi
    # A span wholly on the clamped side has exactly zero slope.
    assert g_slope_bounds(29_000.0, 29_010.0, ctx) == (0.0, 0.0, True)


def test_condensate_loading_s_inflection_is_enclosed():
    """Reversible condensate loading makes F non-unimodal.

    F has two interior extrema on a knot-free, constant-regime, cat > 0 cell; the slope bound
    must hold on every sub-span and contain G' = 1 somewhere.
    """
    p = np.array([100_000.0, 70_000.0, 35_000.0, 10_000.0])
    t = np.array([284.63, 326.24, 304.95, 233.90])
    r = np.array([0.002098, 0.008365, 5e-4, 1e-5])
    fx = SoundingFixture("de2b", 324.10, 101_000.0, p, t, r)
    options = {"ck_cd": 8.221, "pseudo_adiabatic": False, "p_top": 10_000.0}
    ctx = column_context(fx, **options)
    grid = np.linspace(70_100.0, 94_100.0, 50)
    df = np.diff(np.array([evaluate_point(float(gp), ctx).f for gp in grid]))
    assert int(np.sum(df[:-1] * df[1:] < 0.0)) >= 2  # F' changes sign twice

    found_inflection_box = False
    for a, b in pairwise(float(gp) for gp in grid):
        dg_lo, dg_hi, ok = g_slope_bounds(a, b, ctx)
        assert ok, (a, b)
        slopes = _g_secant_slopes(ctx, a, b, 5)
        assert dg_lo <= slopes.min() and slopes.max() <= dg_hi
        if dg_lo <= 1.0 <= dg_hi:
            found_inflection_box = True
    assert found_inflection_box

    upper, lower = solve_both(fx, **options)
    assert upper.ok and lower.ok
    assert upper.diagnostics.multiple_equilibria == lower.diagnostics.multiple_equilibria


def test_boundary_cape_weight_decides_when_a_second_ascent_is_needed():
    """Without heating, alpha is exactly half the exchange coefficient ratio."""
    for ck in (math.nextafter(2.0, 0.0), 2.0, math.nextafter(2.0, math.inf)):
        ctx = column_context(EXAMPLE, ck_cd=ck, dissipative_heating=False)
        assert needs_full_cape_bounds(ctx) == (ck > 2.0)
        if ck > 2.0:
            lo, _, ok = exact_g_interval_bounds(89_000.0, 95_000.0, ctx)
            assert ok and fast_g_lower_bound(89_000.0, 95_000.0, ctx) == (lo, True)


def test_uniqueness_uses_the_pressure_ceiling_only_when_it_proves_strict_decrease():
    """The same pressure interval needs the exponential bounds for the stronger storm."""
    a, b = 88_000.0, 95_500.0
    ctx = column_context(EXAMPLE)
    lo, hi, ok = g_slope_bounds(a, b, ctx)
    outer_lo, outer_hi, certified = g_slope_bounds(a, b, ctx, uniqueness=True)
    assert ok and certified and outer_lo < lo <= hi < outer_hi < 1.0

    ctx = column_context(EXAMPLE, ck_cd=1.5)
    lo, hi, ok = g_slope_bounds(a, b, ctx)
    assert ok and hi < 1.0
    assert g_slope_bounds(a, b, ctx, uniqueness=True) == (lo, hi, ok)


def test_bounds_hold_on_sampled_spans():
    """Zero bound violations on deep, capped, reversible-extreme and fixture soundings.

    Samples the three bounds on G on random spans, and g_slope_bounds both on narrow sub-layer
    spans (against central differences) and on wide random spans (against secant slopes).
    """
    reversible = {"pseudo_adiabatic": False, "p_top": 5000.0}
    cases = [
        (DEEP._replace(sst=303.0), {"ck_cd": 3.2669, "pseudo_adiabatic": True, "p_top": 50.0}),
        (DEEP._replace(sst=342.0), {"ck_cd": 1.8, "pseudo_adiabatic": False, "p_top": 50.0}),
        (CAPPED, {"ck_cd": 5.75, **reversible}),
        (EXAMPLE, {"ck_cd": 1.5, **reversible}),
        (FRANCINE, {"ck_cd": 0.9, **reversible}),
        (EXAMPLE, {"dissipative_heating": False}),
    ]

    rng = np.random.default_rng(20261207)
    narrow_checked = 0
    wide_checked = 0
    for fx, options in cases:
        ctx = column_context(fx, **options)
        env, p_floor = ctx.env, ctx.p_floor
        p_cap = launch_pressure_cap(env, ctx.opts)
        t_warmest = float(np.max(env.T))

        for _ in range(35):
            u_r, v_r = sorted(rng.uniform(p_floor, fx.msl, size=2))
            if v_r - u_r <= 1.0:
                continue
            g_min, g_max, ok_g = exact_g_interval_bounds(float(u_r), float(v_r), ctx)
            g_fast, ok_f = fast_g_lower_bound(float(u_r), float(v_r), ctx)
            g_free = g_lower_bound_without_ascent(float(u_r), float(v_r), t_warmest, ctx)
            assert ok_g and ok_f
            for gp in np.linspace(u_r, v_r, 15):
                g_val = evaluate_point(float(gp), ctx).g
                assert g_min <= g_val <= g_max
                assert g_fast <= g_val
                assert g_free <= g_val

        # Narrow spans strictly inside each layer.
        for j in range(len(env.p) - 1):
            p_hi = float(env.p[j]) - 1.0
            p_lo = max(p_floor + 1.0, float(env.p[j + 1]) + 1.0)
            if p_hi - p_lo <= 20.0:
                continue
            u_s = p_lo + 0.2 * (p_hi - p_lo)
            v_s = min(p_hi - 1.0, u_s + 250.0)
            if v_s - u_s <= 5.0:
                continue
            dg_lo, dg_hi, ok_d = g_slope_bounds(u_s, v_s, ctx)
            if not ok_d:
                continue
            narrow_checked += 1
            for gp in np.linspace(u_s + 0.1 * (v_s - u_s), v_s - 0.1 * (v_s - u_s), 7):
                eps_p = 1e-4
                g1 = evaluate_point(float(gp - eps_p), ctx).g
                g2 = evaluate_point(float(gp + eps_p), ctx).g
                gp_num = (g2 - g1) / (2.0 * eps_p)
                assert dg_lo - 1e-6 <= gp_num <= dg_hi + 1e-6

        # Wide spans that cross sounding levels, lifting-condensation kinks and outflow layers.
        for _ in range(40):
            u_w = float(rng.uniform(max(p_floor * 1.01, 0.3 * p_cap), p_cap - 10.0))
            v_w = min(p_cap, u_w + 10.0 ** rng.uniform(1.0, 4.0))
            dg_lo, dg_hi, ok_d = g_slope_bounds(u_w, v_w, ctx)
            outer_lo, outer_hi, ok_outer = g_slope_bounds(u_w, v_w, ctx, uniqueness=True)
            assert ok_outer == ok_d
            if not ok_d:
                continue
            assert outer_lo <= dg_lo <= dg_hi <= outer_hi
            assert (outer_hi < 1.0) == (dg_hi < 1.0)
            wide_checked += 1
            slopes = _g_secant_slopes(ctx, u_w, v_w, 12)
            assert dg_lo - 1e-9 <= slopes.min() and slopes.max() <= dg_hi + 1e-9

    assert narrow_checked >= 25
    assert wide_checked >= 100


def test_dry_surface_bounds_include_the_launch_point_and_nearby_slopes():
    """The zero-vapor limit has a dry boundary parcel even when the sea parcel is moist."""
    ctx = column_context(EXAMPLE._replace(r=with_value(EXAMPLE.r, 0, 0.0)))
    a, b = 92_600.0, 92_610.0
    lo, hi, ok = exact_g_interval_bounds(a, a, ctx)
    assert ok and lo <= evaluate_point(a, ctx).g <= hi
    d_lo, d_hi, ok = g_slope_bounds(a, b, ctx)
    slopes = _g_secant_slopes(ctx, a, b, 11)
    assert ok and d_lo <= slopes.min() <= slopes.max() <= d_hi


def test_outflow_bounds_include_a_winner_after_the_first_four_peaks():
    """Eight alternating buoyancy layers put the winning peak in the last layer."""
    p = np.geomspace(100_000.0, 10_000.0, 17)
    buoyancy = np.where(np.arange(p.size) % 2, 8.0, -2.0)
    fx = buoyancy_profile_sounding(
        "eight_peaks", p, buoyancy, p_tie=95_000.0, r_surface=0.018, t_surface=299.0
    )
    ctx = column_context(fx)
    cape, tout, ok = parcel_cape_and_tout_bounds(
        fx.sst, ctx.es_sst, 94_999.0, 95_001.0, ctx.env, False, True, EMANUEL_THERMO
    )
    assert ok
    for launch in (94_999.0, 95_000.0, 95_001.0):
        r = mixing_ratio(ctx.es_sst, launch, EMANUEL_THERMO)
        ascent = lift_parcel_prepared(fx.sst, r, launch, ctx.env, False, EMANUEL_THERMO)
        assert p[-1] < ascent.p_outflow < p[-2]
        assert cape[0] <= ascent.cape <= cape[1]
        assert tout[0] <= ascent.t_outflow <= tout[1] < fx.sst


def test_cape_bounds_hold_at_the_ends_of_a_launch_interval():
    """The first trapezoid of an ascent starts at the launch, not at the bottom of the interval.

    Bounding it as if every parcel passed the bottom of the interval with its thermodynamic
    buoyancy put the lower CAPE bound 4e-6 J/kg above the CAPE of the parcel launched at ``b``.
    """
    fx = SOUNDING_FIXTURES["problematic_1995"]
    env = column_context(fx).env
    t_par = fx.sst - 12.0
    e_par = saturation_vapor_pressure(t_par, EMANUEL_THERMO)
    a, b = 92493.39602276706, 92495.90500055678
    (cape_lo, cape_hi), _, ok = parcel_cape_and_tout_bounds(
        t_par, e_par, a, b, env, True, True, EMANUEL_THERMO
    )
    cape_fast, _, ok_fast = fast_cape_upper_and_tout_min(
        t_par, e_par, a, b, env, True, True, EMANUEL_THERMO
    )
    assert ok and ok_fast
    for p_launch in (a, 0.5 * (a + b), b):
        r_launch = mixing_ratio(e_par, p_launch, EMANUEL_THERMO)
        cape = lift_parcel_prepared(t_par, r_launch, p_launch, env, True, EMANUEL_THERMO).cape
        assert cape_lo <= cape <= cape_hi
        assert cape <= cape_fast
    assert cape_hi - cape_lo < 0.2  # and the bounds stay tight: the CAPE itself is 47 J/kg
