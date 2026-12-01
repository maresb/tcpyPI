"""Tests for the flag raised when the LNB is the top of the profile (GitHub issue #88).

``cape()`` ignores the sounding above `ptop`. If the parcel is still buoyant at
the top retained level, that level is reported as the level of neutral
buoyancy: CAPE is cut off and the outflow temperature is that of the top
retained level. ``cape()`` flags this with IFLAG=5 and ``pi()`` with IFL=5. No
output value changes.
"""

import numpy as np
import pytest

import tcpyPI
from tcpyPI import utilities
from tcpyPI.pi import cape

from test_cape_jmin import _profile_si
from test_outflow_source import _example_profile, _no_env_lnb_profile


def _saturated_parcel(SSTC=30.0, PP=1000.0):
    _, _, P, T, R = _profile_si()
    return utilities.T_Ctok(SSTC), utilities.rv(utilities.es_cc(SSTC), PP), PP, T, R, P


def test_cape_lnb_below_profile_top_is_not_flagged():
    CAPED, TOB, LNB, IFLAG = cape(*_saturated_parcel())
    assert IFLAG == 1
    # the LNB is a zero crossing below the top retained level (70 hPa)
    assert 70.0 < LNB < 100.0


@pytest.mark.parametrize(
    "ptop, top_level, expected",
    [
        # (CAPED, TOB) before the flag was added, when IFLAG was 1
        (100, 125.0, (5682.242904329727, 200.14999999999998)),
        (150, 175.0, (4485.700641140534, 216.14999999999998)),
        (200, 225.0, (3575.2371799670354, 230.14999999999998)),
    ],
)
def test_cape_flags_lnb_at_profile_top(ptop, top_level, expected):
    # the parcel is still buoyant where the retained profile ends
    TP, RP, PP, T, R, P = _saturated_parcel()
    CAPED, TOB, LNB, IFLAG = cape(TP, RP, PP, T, R, P, ptop=ptop)
    assert IFLAG == 5
    assert LNB == top_level
    assert TOB == T[P == top_level][0]
    np.testing.assert_allclose((CAPED, TOB), expected, rtol=1e-12)
    # CAPE of the truncated profile is a lower bound
    assert CAPED < cape(TP, RP, PP, T, R, P, ptop=50)[0]


@pytest.mark.parametrize("outflow_source", ["cape_star", "cape_env"])
def test_pi_flags_truncated_profile_and_keeps_values(outflow_source):
    SSTC, MSL, P, TC, R = _example_profile()

    vmax, pmin, ifl, t0, otl = tcpyPI.pi(SSTC, MSL, P, TC, R, outflow_source=outflow_source)
    assert ifl == 1

    # with the profile cut off at 175 hPa both PI parcels are still buoyant at
    # its top; the values are those returned before the flag was added
    out = tcpyPI.pi(SSTC, MSL, P, TC, R, ptop=150, outflow_source=outflow_source)
    assert out[2] == 5
    np.testing.assert_allclose(
        (out[0], out[1], out[3], out[4]),
        (63.383386631488094, 953.5278943112648, 216.14999999999998, 175.0),
        rtol=1e-12,
    )


def test_pi_flags_hot_sst_with_default_ptop():
    # at an SST of 34 C the saturated parcel is still buoyant at 70 hPa, the top
    # level retained with the default ptop=50
    SSTC, MSL, P, TC, R = _example_profile()
    assert tcpyPI.pi(32.0, MSL, P, TC, R)[2] == 1
    vmax, pmin, ifl, t0, otl = tcpyPI.pi(34.0, MSL, P, TC, R)
    assert ifl == 5
    assert otl == 70.0
    np.testing.assert_allclose((vmax, pmin), (113.31573444145916, 796.1278368959132), rtol=1e-12)


def test_truncated_profile_does_not_mask_undefined_outflow():
    # IFL=4 (cape_env outflow undefined, missing outputs) takes precedence
    SSTC, MSL, P, TC, R = _no_env_lnb_profile()
    assert tcpyPI.pi(SSTC, MSL, P, TC, R, ptop=200, outflow_source="cape_star")[2] == 5
    vmax, pmin, ifl, t0, otl = tcpyPI.pi(SSTC, MSL, P, TC, R, ptop=200, outflow_source="cape_env")
    assert ifl == 4
    assert np.isnan(vmax) and np.isnan(pmin)
