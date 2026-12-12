"""Public PI inputs, options, statuses, diagnostics and batching."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from fixtures import (
    SOUNDING_FIXTURES,
    SoundingFixture,
    corpus_sounding,
    oracle_potential_intensity,
)
from pi_cases import (
    EXAMPLE,
    FRANCINE,
    level_index,
    select_levels,
    solve_fixture,
    solve_with_diagnostics,
    with_value,
)
from tcpyPI import (
    EMANUEL_THERMO,
    PHYSICAL_THERMO,
    PotentialIntensityOptions,
    potential_intensity,
)
from tcpyPI import PotentialIntensityStatus as Status
from tcpyPI.thermodynamics import mixing_ratio, saturation_vapor_pressure


@pytest.mark.parametrize("name", sorted(SOUNDING_FIXTURES))
@pytest.mark.parametrize(
    "pseudo_adiabatic, dissipative_heating, thermo",
    [
        (False, True, EMANUEL_THERMO),
        (True, True, EMANUEL_THERMO),
        (False, False, EMANUEL_THERMO),
        (False, True, PHYSICAL_THERMO),
    ],
)
def test_potential_intensity_matches_independent_brentq_oracle(
    name, pseudo_adiabatic, dissipative_heating, thermo
):
    fx = SOUNDING_FIXTURES[name]
    opts = {"pseudo_adiabatic": pseudo_adiabatic, "dissipative_heating": dissipative_heating}
    res = solve_with_diagnostics(fx, thermo=thermo, **opts)
    ref = oracle_potential_intensity(fx, thermo=thermo, **opts)
    vmax_ref, pmin_ref, to_ref, lnb_ref, prmw_ref = ref

    assert res.ok
    assert abs(res.diagnostics.residual) <= 1e-7
    assert res.diagnostics.evaluations <= 20
    assert math.isclose(res.vmax, vmax_ref, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(res.pmin, pmin_ref, rel_tol=1e-11, abs_tol=1e-8)
    if vmax_ref > 0.0:
        assert math.isclose(res.t_outflow, to_ref, rel_tol=1e-11)
        assert math.isclose(res.p_outflow, lnb_ref, rel_tol=1e-11)
        assert math.isclose(res.diagnostics.p_rmw, prmw_ref, rel_tol=1e-11)


def test_300_perturbed_marginal_1995_profiles_all_converge():
    fx = SOUNDING_FIXTURES["problematic_1995"]
    rng = np.random.default_rng(0)
    n = 300
    batch = fx._replace(
        sst=fx.sst + rng.uniform(-0.5, 0.5, n),
        msl=fx.msl + rng.uniform(-500.0, 500.0, n),
        t=fx.t[None, :] + rng.uniform(-0.5, 0.5, (n, fx.p.size)),
        r=fx.r[None, :] * rng.uniform(0.8, 1.2, (n, fx.p.size)),
    )
    res = solve_with_diagnostics(batch)
    assert np.all(res.status == int(Status.OK))
    assert np.all(np.isfinite(res.vmax))
    assert np.max(np.abs(res.diagnostics.residual)) <= 1e-7


def test_cold_sst_continuity_vs_optional_sst_min_mask():
    """Cold SST is smooth by default. The optional 278.15 K cutoff sets COLD_SST."""
    fx = SOUNDING_FIXTURES["subpolar_55s"]
    sst_sweep = np.array([279.15, 278.20, 278.15, 278.10, 276.15])  # crosses 5.0 C = 278.15 K
    cold = fx._replace(sst=sst_sweep, t=fx.t - 4.0, r=fx.r * 0.6)
    res_default = solve_fixture(cold)
    assert np.all(res_default.status == int(Status.OK))
    assert np.all(res_default.vmax > 0.0)
    assert abs(res_default.vmax[1] - res_default.vmax[3]) < 1.0  # no 34 m/s -> NaN cliff

    res_masked = solve_fixture(cold, sst_min=278.15)
    assert list(res_masked.status) == [int(Status.OK)] * 2 + [int(Status.COLD_SST)] * 3
    assert np.all(np.isnan(res_masked.vmax[2:]))


def test_elevated_lowest_pressure_clamps_to_p_lowest():
    """With 850 hPa as lowest valid level, the launch clamps to min(p_rmw, 850 hPa)."""
    elevated = select_levels(EXAMPLE, EXAMPLE.p <= 85_000.0)._replace(sst=296.0, msl=88_000.0)
    res = solve_with_diagnostics(elevated)
    assert res.ok
    assert res.vmax >= 0.0 and math.isfinite(res.pmin)


def test_missing_humidity_reject_default_vs_zero_override():
    """Missing upper humidity is rejected unless zeroed; the surface value is required.

    Specific humidity must carry NaNs through its conversion exactly like mixing ratio.
    """
    zero = {"missing_upper_humidity": "zero"}
    upper_nan = EXAMPLE._replace(r=with_value(EXAMPLE.r, 12, np.nan))
    res_reject = solve_fixture(upper_nan)
    assert res_reject.status == Status.MISSING_HUMIDITY
    assert math.isnan(res_reject.vmax)
    res_zero = solve_fixture(upper_nan, **zero)
    assert res_zero.status == Status.OK
    assert math.isfinite(res_zero.vmax)

    sfc_nan = EXAMPLE._replace(r=with_value(EXAMPLE.r, 0, np.nan))
    assert solve_fixture(sfc_nan, **zero).status == Status.MISSING_SURFACE_HUMIDITY
    q_sfc_nan = sfc_nan.r / (1.0 + sfc_nan.r)
    res_q_sfc = solve_fixture(sfc_nan, specific_humidity=q_sfc_nan, **zero)
    assert res_q_sfc.status == Status.MISSING_SURFACE_HUMIDITY

    r5_nan = EXAMPLE._replace(r=with_value(EXAMPLE.r, 5, np.nan))
    q5_nan = r5_nan.r / (1.0 + r5_nan.r)
    assert solve_fixture(r5_nan, specific_humidity=q5_nan).status == Status.MISSING_HUMIDITY
    q5_zero = solve_fixture(r5_nan, specific_humidity=q5_nan, **zero)
    assert q5_zero.status == Status.OK
    assert math.isclose(q5_zero.vmax, solve_fixture(r5_nan, **zero).vmax, rel_tol=1e-13)


def test_full_pi_status_waterfall_and_postconditions():
    """Zero-PI and top-truncated statuses with their finite/NaN postconditions."""
    # ZERO_NO_BUOYANCY: SST cold enough that the saturated parcel has zero CAPE.
    z_nb = solve_fixture(EXAMPLE._replace(sst=275.0))
    assert z_nb.status == Status.ZERO_NO_BUOYANCY
    assert z_nb.vmax == 0.0 and math.isfinite(z_nb.pmin)
    assert math.isnan(z_nb.t_outflow) and math.isnan(z_nb.p_outflow)

    # ZERO_SUBCRITICAL: 0 < CAPE* <= CAPE_boundary (SST slightly below a warm moist BL).
    z_sub = solve_fixture(EXAMPLE._replace(sst=299.0, r=with_value(EXAMPLE.r, 0, 0.0235)))
    assert z_sub.status == Status.ZERO_SUBCRITICAL
    assert z_sub.vmax == 0.0 and math.isfinite(z_sub.pmin)
    assert math.isfinite(z_sub.t_outflow) and math.isfinite(z_sub.p_outflow)

    # OK_TOP_TRUNCATED: p_top = 200 hPa cuts the warm tropical plume while still buoyant.
    trunc = solve_fixture(EXAMPLE, p_top=20_000.0)
    assert trunc.status == Status.OK_TOP_TRUNCATED
    assert trunc.vmax > 0.0 and trunc.p_outflow == 20_000.0


@pytest.mark.parametrize(
    "changes, status",
    [
        ({"sst": np.nan}, Status.MISSING_SST),
        ({"msl": np.nan}, Status.MISSING_PRESSURE),
        ({"p": with_value(EXAMPLE.p, 3, np.nan)}, Status.MISSING_PRESSURE),
        ({"t": with_value(EXAMPLE.t, 4, np.nan)}, Status.MISSING_TEMPERATURE),
        ({"sst": 390.0}, Status.UNPHYSICAL_INPUT),
    ],
    ids=["nan-sst", "nan-msl", "nan-pressure-level", "nan-temperature-level", "sst-390K"],
)
def test_status_waterfall_missing_and_unphysical_inputs(changes, status):
    assert solve_fixture(EXAMPLE._replace(**changes)).status == status


@pytest.mark.parametrize(
    "field, index, status",
    [
        ("sst", (), Status.MISSING_SST),
        ("msl", (), Status.MISSING_PRESSURE),
        ("t", 0, Status.MISSING_TEMPERATURE),
        ("r", 0, Status.MISSING_SURFACE_HUMIDITY),
        ("r", 5, Status.MISSING_HUMIDITY),
    ],
)
def test_masked_array_entries_are_missing_values(field, index, status):
    """A masked ``numpy.ma`` entry is treated like ``NaN``, not as the value stored under it."""
    values = np.ma.array(getattr(EXAMPLE, field), dtype=np.float64, copy=True)
    values[index] = np.ma.masked
    masked = solve_fixture(EXAMPLE._replace(**{field: values}))
    filled = solve_fixture(EXAMPLE._replace(**{field: np.ma.filled(values, np.nan)}))
    assert masked.status == filled.status == status
    assert math.isnan(masked.vmax)


def test_subsurface_nans_skip_fixes_surface_launch_level():
    fx = EXAMPLE
    sub = fx._replace(t=with_value(fx.t, slice(2), np.nan), r=with_value(fx.r, slice(2), np.nan))
    assert solve_fixture(sub).status == Status.MISSING_TEMPERATURE

    skipped = solve_fixture(sub, subsurface_nans="skip")
    trimmed = solve_fixture(select_levels(fx, slice(2, None)))
    assert skipped.status == Status.OK
    assert math.isclose(skipped.vmax, trimmed.vmax, rel_tol=1e-14)
    assert math.isclose(skipped.pmin, trimmed.pmin, rel_tol=1e-14)


@pytest.mark.parametrize("heating", [True, False])
def test_pi_diagnostics_match_standalone_calculations(heating):
    from tcpyPI import disequilibrium, efficiency, log_decomposition

    fx = EXAMPLE
    settings = dict(ck_cd=0.8, dissipative_heating=heating)
    for sst in (fx.sst, np.array([fx.sst, np.nan])):
        result = potential_intensity(
            sst=sst,
            msl=fx.msl,
            p=fx.p,
            t=fx.t,
            mixing_ratio=fx.r,
            options=PotentialIntensityOptions(**settings),
            diagnostics=True,
        )
        diag = result.diagnostics
        args = result.vmax, sst, result.t_outflow
        expected = log_decomposition(*args, **settings)
        np.testing.assert_equal(
            diag.efficiency, efficiency(sst, result.t_outflow, dissipative_heating=heating)
        )
        np.testing.assert_equal(diag.disequilibrium, disequilibrium(*args, **settings))
        for field in ("ln_vmax2", "ln_eff", "ln_diseq", "ln_ck_cd"):
            np.testing.assert_equal(getattr(diag, field), getattr(expected, field))


def test_shared_vs_2d_pressure_ascending_and_parallel_modes_are_bit_identical():
    fx = FRANCINE
    n = 150
    cols = {"sst": np.linspace(298.0, 304.0, n), "msl": np.linspace(100_500.0, 101_800.0, n)}
    t = np.broadcast_to(fx.t, (n, fx.p.size)).copy()
    q = np.broadcast_to(fx.r / (1.0 + fx.r), (n, fx.p.size)).copy()
    p_2d = np.broadcast_to(fx.p, (n, fx.p.size)).copy()
    ascending = {"t": t[:, ::-1], "specific_humidity": q[:, ::-1]}

    reference = potential_intensity(**cols, p=fx.p, t=t, specific_humidity=q, parallel=True)
    others = {
        "serial": potential_intensity(**cols, p=fx.p, t=t, specific_humidity=q, parallel=False),
        "ascending": potential_intensity(**cols, p=fx.p[::-1], **ascending, parallel=True),
        "2d-ascending": potential_intensity(**cols, p=p_2d[:, ::-1], **ascending),
    }
    for mode, other in others.items():
        for field in ("vmax", "pmin", "t_outflow", "p_outflow", "status"):
            np.testing.assert_array_equal(
                getattr(reference, field), getattr(other, field), err_msg=f"{mode}: {field}"
            )


def test_threadpool_concurrent_nogil_execution():
    sst_chunk = np.linspace(297.0, 304.0, 80)

    def _worker(offset: float) -> np.ndarray:
        fx = EXAMPLE
        out = potential_intensity(
            sst=sst_chunk + offset, msl=fx.msl, p=fx.p, t=fx.t, mixing_ratio=fx.r, parallel="auto"
        )
        return out.vmax

    offsets = [0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4]
    expected = [_worker(off) for off in offsets]
    with ThreadPoolExecutor(max_workers=8) as pool:
        actual = list(pool.map(_worker, offsets))
    for exp, act in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(exp, act)


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"sst": 29.0}, "Celsius"),
        ({"t": EXAMPLE.t - 273.15}, "Celsius"),
        ({"msl": 1010.0}, "hPa"),
        ({"p": EXAMPLE.p / 100.0}, "hPa"),
        ({"r": EXAMPLE.r * 1000.0}, "g/kg"),
        ({"p": with_value(EXAMPLE.p, [2, 3], EXAMPLE.p[[3, 2]])}, "monotonic"),
    ],
    ids=["sst-celsius", "t-celsius", "msl-hpa", "p-hpa", "humidity-g-per-kg", "p-non-monotonic"],
)
def test_unit_plausibility_errors(changes, match):
    with pytest.raises(ValueError, match=match):
        solve_fixture(EXAMPLE._replace(**changes))


def test_schema_and_option_validation_errors():
    fx = EXAMPLE
    # Exactly one humidity variable is required.
    with pytest.raises(ValueError, match="exactly one"):
        potential_intensity(sst=fx.sst, msl=fx.msl, p=fx.p, t=fx.t)
    with pytest.raises(ValueError, match="exactly one"):
        potential_intensity(
            sst=fx.sst, msl=fx.msl, p=fx.p, t=fx.t, mixing_ratio=fx.r, specific_humidity=fx.r
        )
    for field, bad_value in (("ck_cd", 0.0), ("wind_reduction", 0.0), ("equilibrium", "middle")):
        with pytest.raises(ValueError, match=field):
            PotentialIntensityOptions(**{field: bad_value})


def test_per_column_mixed_vertical_ordering_is_neighbor_independent():
    """Mixed descending and ascending per-column pressure profiles resolve independently."""
    fx = EXAMPLE
    p, t, r = (np.stack([x, x[::-1]], axis=0) for x in (fx.p, fx.t, fx.r))
    sst, msl = np.array([fx.sst, fx.sst]), np.array([fx.msl, fx.msl])
    batch = solve_with_diagnostics(SoundingFixture("mixed_ordering", sst, msl, p, t, r))
    single = solve_with_diagnostics(fx)
    assert list(batch.status) == [int(Status.OK)] * 2
    np.testing.assert_allclose(batch.vmax, [single.vmax, single.vmax], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(batch.pmin, [single.pmin, single.pmin], rtol=0.0, atol=0.0)


def test_sounding_reaching_the_mesosphere_and_the_lowest_supported_p_top():
    """Levels above ``p_top`` are ignored however high the sounding reaches."""
    p = np.geomspace(100_000.0, 1.0, 80)
    column = {
        "sst": 285.0,
        "msl": 101_000.0,
        "p": p,
        "t": np.maximum(185.0, 250.0 * (p / 1.0e5) ** 0.10),
        "specific_humidity": 1.0e-3 * (p / 1.0e5) ** 2.5,
    }
    default = potential_intensity(**column)
    assert default.status == Status.OK and default.vmax > 50.0
    default_vmax = default.vmax
    one_hpa = potential_intensity(**column, options=PotentialIntensityOptions(p_top=100.0))
    assert one_hpa.status == Status.OK
    assert one_hpa.vmax == pytest.approx(default.vmax, rel=1e-12)
    # The documented limit: at 1 Pa the parcel is colder than Bolton's formula reaches.
    no_top = potential_intensity(**column, options=PotentialIntensityOptions(p_top=0.0))
    assert no_top.status == Status.SOLVER_NONCONVERGENCE

    # The limit follows the dry adiabat from the lowest level. Polar winter air at 212 K
    # passes 29.75 K between 2 hPa and 1 hPa, the two highest ERA5 pressure levels.
    # fmt: off
    era5 = 100.0 * np.array([
        1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600, 550, 500, 450,
        400, 350, 300, 250, 225, 200, 175, 150, 125, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1.0,
    ])
    # fmt: on
    polar = {
        "sst": 271.55,
        "msl": 104_500.0,
        "p": era5,
        "t": np.maximum(200.0, 212.0 * (era5 / era5[0]) ** 0.19),
        "specific_humidity": 5.0e-5 * (era5 / era5[0]) ** 3,
    }
    kappa = EMANUEL_THERMO.rd / EMANUEL_THERMO.cpd
    assert 212.0 * (100.0 / era5[0]) ** kappa < 29.75 < 212.0 * (200.0 / era5[0]) ** kappa
    default = potential_intensity(**polar)
    two_hpa = potential_intensity(**polar, options=PotentialIntensityOptions(p_top=200.0))
    assert two_hpa.status == default.status == Status.OK
    assert two_hpa.vmax == pytest.approx(default.vmax, rel=1e-12)
    one_hpa = potential_intensity(**polar, options=PotentialIntensityOptions(p_top=100.0))
    assert one_hpa.status == Status.SOLVER_NONCONVERGENCE

    # Above that level the moisture decides. The dry adiabat from 300 K is at 24 K at 15 Pa
    # and at 30 K near 30 Pa: of two tropical columns one fails with p_top = 15 Pa and the
    # moister one solves, and both solve with p_top = 31 Pa, to the wind of the default.
    high = np.geomspace(100_000.0, 15.0, 80)
    warm = {
        "sst": 302.0,
        "msl": 101_000.0,
        "p": high,
        "t": np.maximum(192.0, 300.0 * (high / 1.0e5) ** 0.14),
    }
    assert 300.0 * (15.0 / 1.0e5) ** kappa < 25.0 and 300.0 * (31.0 / 1.0e5) ** kappa > 29.75
    statuses = {}
    for r0 in (0.010, 0.015):
        moist = {**warm, "mixing_ratio": r0 * (high / 1.0e5) ** 2.5}
        statuses[r0] = potential_intensity(
            **moist, options=PotentialIntensityOptions(p_top=15.0)
        ).status
        covered = potential_intensity(**moist, options=PotentialIntensityOptions(p_top=31.0))
        assert covered.status == Status.OK
        assert covered.vmax == pytest.approx(potential_intensity(**moist).vmax, rel=1e-12)
    assert statuses == {0.010: Status.SOLVER_NONCONVERGENCE, 0.015: Status.OK}

    # The unit check of bare arrays reads the ignored levels too: NaN marks missing data.
    filled = np.where(p < 5000.0, 2.0, column["specific_humidity"])
    with pytest.raises(ValueError, match="values > 1.0"):
        potential_intensity(**{**column, "specific_humidity": filled})
    masked = np.where(p < 5000.0, np.nan, column["specific_humidity"])
    res = potential_intensity(**{**column, "specific_humidity": masked})
    assert res.status == Status.OK and res.vmax == pytest.approx(default_vmax, rel=1e-12)


def test_supersaturated_boundary_launch_level_crossing_continuity():
    """A near-saturated boundary parcel crossing 950 hPa stays C0 continuous."""
    # 99% RH at 1000 hPa is slightly supersaturated at p_msl.
    fx = FRANCINE._replace(r=with_value(FRANCINE.r, 0, 0.02046101792742231))
    r_lo, r_mid, r_hi = (
        solve_with_diagnostics(fx._replace(sst=sst)) for sst in (303.0700, 303.0701, 303.0702)
    )
    for res in (r_lo, r_mid, r_hi):
        assert res.status == Status.OK
        assert abs(res.diagnostics.residual) <= 1e-8
    assert r_lo.diagnostics.p_rmw > 95_000.0 > r_mid.diagnostics.p_rmw > r_hi.diagnostics.p_rmw
    assert r_lo.vmax < r_mid.vmax < r_hi.vmax
    assert math.isclose(r_mid.diagnostics.p_rmw, 94_999.95187, abs_tol=1e-3)
    assert math.isclose(r_mid.vmax, 69.51588, abs_tol=1e-3)


def test_humidity_supersaturation_elevated_sounding_and_negative_q_screen():
    """Environmental humidity screen, elevated-launch equilibration and the negative-q rule."""
    fx = FRANCINE
    # A gross mid-level spike (0.5 kg/kg) is unphysical; a mild 1.15 e_s supersaturation is not.
    assert solve_fixture(fx._replace(r=with_value(fx.r, 10, 0.5))).status == Status.UNPHYSICAL_INPUT
    es_10 = saturation_vapor_pressure(float(fx.t[10]), EMANUEL_THERMO)
    r_mild = mixing_ratio(1.15 * es_10, float(fx.p[10]), EMANUEL_THERMO)
    assert solve_fixture(fx._replace(r=with_value(fx.r, 10, r_mild))).status == Status.OK

    # A g/kg-as-kg/kg unit error that stays below 10 g/kg (175 hPa: 0.00521 kg/kg at 215.33 K,
    # e/e_s = 58.36) is unphysical, while 0.3 g/kg of sensor noise at 100 hPa (-79 C) passes.
    hawaii = corpus_sounding("era5_multiroot_hawaii_feb_1995")
    assert solve_fixture(hawaii, equilibrium="lower").status == Status.OK_MULTIPLE_EQUILIBRIA
    j_175 = level_index(hawaii, 17_500.0)
    unit_error = hawaii._replace(r=with_value(hawaii.r, j_175, hawaii.r[j_175] * 1000.0))
    assert solve_fixture(unit_error, equilibrium="lower").status == Status.UNPHYSICAL_INPUT
    cold_noise = fx._replace(r=with_value(fx.r, level_index(fx, 10_000.0), 3e-4))
    assert solve_fixture(cold_noise).status == Status.OK

    # Unsaturated elevated sounding (450-50 hPa kept, 90% RH at 450 hPa, msl 1010 hPa): the
    # model-generated eyewall boundary parcel equilibrates at launch instead of failing.
    elevated = select_levels(EXAMPLE, EXAMPLE.p <= 45_000.0)
    es_450 = saturation_vapor_pressure(float(elevated.t[0]), EMANUEL_THERMO)
    r_450 = mixing_ratio(0.90 * es_450, float(elevated.p[0]), EMANUEL_THERMO)
    res_elevated = solve_fixture(elevated._replace(r=with_value(elevated.r, 0, r_450)))
    assert res_elevated.status == Status.OK_TOP_TRUNCATED
    assert res_elevated.vmax > 100.0

    # Slightly negative ERA5 spectral-ringing humidity (-1.5e-6 kg/kg) is unphysical unless
    # clipped to zero.
    q_neg = with_value(EXAMPLE.r / (1.0 + EXAMPLE.r), level_index(EXAMPLE, 40_000.0), -1.5e-6)
    assert solve_fixture(EXAMPLE, specific_humidity=q_neg).status == Status.UNPHYSICAL_INPUT
    res_clip = solve_fixture(EXAMPLE, specific_humidity=np.clip(q_neg, 0.0, None))
    assert res_clip.status == Status.OK
    assert res_clip.vmax > 70.0
