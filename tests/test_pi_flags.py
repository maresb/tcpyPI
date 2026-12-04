"""Tests for the output flag ``IFL`` of ``pi()`` (GitHub issue #78)."""

import json
from pathlib import Path

import numpy as np
import pytest

import tcpyPI
from tcpyPI import utilities
from tcpyPI.pi import cape

from test_outflow_source import _example_profile


def _dry_lowest_level_profile():
    # The lowest-level mixing ratio is just below the 1e-6 g/g that cape()
    # accepts, so the environmental CAPE call returns IFLAG=0. The boundary-layer
    # parcel of the PI iteration is moistened past that threshold, so none of
    # the later CAPE calls raises a flag.
    SSTC, MSL, P, TC, R = _example_profile()
    R = R.copy()
    R[0] = 0.00099
    return SSTC, MSL, P, TC, R


def test_flag_from_environmental_cape_is_kept():
    # v1.5.0 reset the flag after the environmental CAPE call and returned IFL=1
    SSTC, MSL, P, TC, R = _dry_lowest_level_profile()
    T = utilities.T_Ctok(TC)
    assert cape(T[0], R[0] * 0.001, P[0], T, R * 0.001, P)[3] == 0

    vmax, pmin, ifl, t0, otl = tcpyPI.pi(SSTC, MSL, P, TC, R)
    assert ifl == 0
    # the other outputs are still computed, with zero environmental CAPE
    assert np.all(np.isfinite([vmax, pmin, t0, otl]))


def test_flag_from_environmental_cape_is_not_masked_by_undefined_outflow():
    # with outflow_source="cape_env" this column has no environmental LNB
    # (IFL=4 if nothing else is wrong); the earlier flag takes precedence
    SSTC, MSL, P, TC, R = _dry_lowest_level_profile()
    # Keep the boundary-layer parcel negatively buoyant in the first layer.
    TC = TC.copy()
    TC[0] -= 2.0
    vmax, pmin, ifl, t0, otl = tcpyPI.pi(SSTC, MSL, P, TC, R, outflow_source="cape_env")
    assert ifl == 0
    assert np.all(np.isnan([vmax, pmin, t0, otl]))


def test_environmental_parcel_without_lnb_does_not_raise_a_flag():
    # IFLAG=4 from the environmental CAPE call (no level of neutral buoyancy)
    # is not a failure: a cold lowest level leaves the default outflow defined
    SSTC, MSL, P, TC, R = _example_profile()
    TC = TC.copy()
    TC[0] -= 8.0
    T = utilities.T_Ctok(TC)
    assert cape(T[0], R[0] * 0.001, P[0], T, R * 0.001, P)[3] == 4

    vmax, pmin, ifl, t0, otl = tcpyPI.pi(SSTC, MSL, P, TC, R)
    assert ifl == 1
    assert np.all(np.isfinite([vmax, pmin, t0, otl]))


@pytest.mark.parametrize("outflow_source", ["cape_star", "cape_env"])
@pytest.mark.parametrize("ptop, expected_flag", [(50, 1), (5, 2)])
def test_environmental_cape_flag_on_era5_sounding(ptop, expected_flag, outflow_source):
    path = Path(__file__).parent / "data" / "era5_western_caribbean_20041221_07z.json"
    sounding = json.loads(path.read_text())
    pressure, temperature, q = np.array(sounding["levels"]).T
    r = q / (1.0 - q)
    sst_c = utilities.T_ktoC(sounding["sea_surface_temperature_K"])
    msl_hpa = sounding["mean_sea_level_pressure_Pa"] / 100.0

    # At ptop=5 the environmental parcel fails its entropy solve at 7 hPa.
    # All later CAPE calls succeed, so resetting IFL would hide that failure.
    env_flag = cape(temperature[0], r[0], pressure[0], temperature, r, pressure, ptop=ptop)[3]
    assert env_flag == expected_flag

    vmax, pmin, ifl, t0, otl = tcpyPI.pi(
        sst_c,
        msl_hpa,
        pressure,
        utilities.T_ktoC(temperature),
        r * 1000.0,
        ptop=ptop,
        outflow_source=outflow_source,
    )
    assert ifl == env_flag
    assert np.all(np.isfinite([vmax, pmin, t0, otl]))
