"""Shared SI sounding cases and calls to the solver under test."""

from __future__ import annotations

import numpy as np

from fixtures import (
    SOUNDING_FIXTURES,
    buoyancy_profile_sounding,
    capped_bistable_sounding,
    deep_stratosphere_sounding,
)
from tcpyPI import (
    EMANUEL_THERMO,
    PotentialIntensityOptions,
    PotentialIntensityStatus,
    potential_intensity,
)
from tcpyPI._column import make_column_context
from tcpyPI.parcel import prepare_sounding

EXAMPLE = SOUNDING_FIXTURES["example"]
FRANCINE = SOUNDING_FIXTURES["francine_issue77"]
DEEP = deep_stratosphere_sounding()  # SST unset: every use supplies one
CAPPED = capped_bistable_sounding()


def with_value(arr, index, value):
    """Return a copy of ``arr`` with ``arr[index] = value``."""
    out = arr.copy()
    out[index] = value
    return out


def select_levels(fx, selection):
    """Return ``fx`` restricted to the selected levels."""
    return fx._replace(p=fx.p[selection], t=fx.t[selection], r=fx.r[selection])


def level_index(fx, p_pa):
    """Return the index of the level at exactly ``p_pa``."""
    return int(np.where(fx.p == p_pa)[0][0])


def solve_fixture(
    fx, *, specific_humidity=None, diagnostics=False, thermo=EMANUEL_THERMO, **options
):
    """Solve a fixture (optionally via ``specific_humidity``); other keywords are option fields."""
    column = {"sst": fx.sst, "msl": fx.msl, "p": fx.p, "t": fx.t, "thermo": thermo}
    if specific_humidity is None:
        column["mixing_ratio"] = fx.r
    else:
        column["specific_humidity"] = specific_humidity
    opts = PotentialIntensityOptions(**options)
    return potential_intensity(**column, options=opts, diagnostics=diagnostics)


def solve_with_diagnostics(fx, **kwargs):
    """:func:`solve_fixture` with diagnostics, which are asserted to be present."""
    res = solve_fixture(fx, diagnostics=True, **kwargs)
    assert res.diagnostics is not None
    return res


def solve_both(fx, **options):
    """Solve for the ``"upper"`` and the ``"lower"`` equilibrium (with diagnostics)."""
    return solve_with_diagnostics(fx, equilibrium="upper", **options), solve_with_diagnostics(
        fx, equilibrium="lower", **options
    )


def column_context(fx, **options):
    """Build the solver's standard per-column context for a fixture."""
    opts = PotentialIntensityOptions(**options)._to_kernel_options()
    env, code = prepare_sounding(
        fx.p, fx.t, fx.r, opts.p_top, False, False, EMANUEL_THERMO, np.empty(0), False
    )
    assert code == PotentialIntensityStatus.OK
    ctx, status = make_column_context(fx.sst, fx.msl, env, opts, EMANUEL_THERMO)
    assert status == PotentialIntensityStatus.OK
    return ctx


def sawtooth_sounding():
    """A sounding whose outflow level jumps down at ``p* = 93,126.98 Pa``, where ``F`` jumps up."""
    p = np.geomspace(1000.0, 80.0, 50) * 100.0
    buoyancy = np.where(p >= 40_000.0, -8.0, np.where(p >= 12_000.0, 2.70, -10.0))
    buoyancy = np.where(p >= 60_000.0, 35.0, buoyancy)
    return buoyancy_profile_sounding(
        "sawtooth", p, buoyancy, p_tie=93_000.0, r_surface=0.018, t_surface=299.0
    )
