"""Tests for independent lazy Pint, xarray, Dask, and pint-xarray integrations."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

import tcpyPI
from fixtures import SOUNDING_FIXTURES
from tcpyPI import PIOptions, PIStatus, lift_parcel, potential_intensity


def test_top_level_import_does_not_eagerly_import_xarray_or_pint():
    code = (
        "import sys, tcpyPI; "
        "assert 'xarray' not in sys.modules; "
        "assert 'pint_xarray' not in sys.modules"
    )
    import subprocess

    subprocess.run([sys.executable, "-c", code], check=True)


def test_pint_quantities_without_xarray():
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    fx = SOUNDING_FIXTURES["example"]

    res_si = potential_intensity(
        sst=fx.sst, msl=fx.msl, p=fx.p, t=fx.t, mixing_ratio=fx.r, diagnostics=True
    )

    # Pass degC, hPa, and g/kg wrapped in caller's own custom UnitRegistry!
    res_pint = potential_intensity(
        sst=ureg.Quantity(fx.sst - 273.15, "degC"),
        msl=ureg.Quantity(fx.msl / 100.0, "hPa"),
        p=ureg.Quantity(fx.p / 100.0, "millibar"),
        t=ureg.Quantity(fx.t - 273.15, "degC"),
        mixing_ratio=ureg.Quantity(fx.r * 1000.0, "g / kg"),
        options=PIOptions(ptop=ureg.Quantity(50.0, "hPa")),
        diagnostics=True,
    )
    assert res_pint.vmax._REGISTRY is ureg
    assert res_pint.pmin._REGISTRY is ureg
    assert np.isclose(res_pint.vmax.to("m / s").magnitude, res_si.vmax, rtol=1e-13)
    assert np.isclose(res_pint.pmin.to("Pa").magnitude, res_si.pmin, rtol=1e-13)
    assert res_pint.diagnostics is not None
    assert res_pint.diagnostics.cape_star._REGISTRY is ureg

    # Also check lift_parcel with Pint quantities
    cape_pint = lift_parcel(
        t_parcel=ureg.Quantity(fx.sst - 273.15, "degC"),
        r_parcel=ureg.Quantity(fx.r[0] * 1000.0, "g / kg"),
        p_parcel=ureg.Quantity(1000.0, "hPa"),
        p=ureg.Quantity(fx.p / 100.0, "hPa"),
        t=ureg.Quantity(fx.t - 273.15, "degC"),
        mixing_ratio=ureg.Quantity(fx.r * 1000.0, "g / kg"),
    )
    assert cape_pint.cape._REGISTRY is ureg
    assert cape_pint.cape.to("J / kg").magnitude > 0.0

    # Mixing Pint Quantities with a bare humidity array must raise TypeError
    with pytest.raises(TypeError, match="mixing_ratio"):
        potential_intensity(
            sst=ureg.Quantity(fx.sst, "K"),
            msl=ureg.Quantity(fx.msl, "Pa"),
            p=ureg.Quantity(fx.p, "Pa"),
            t=ureg.Quantity(fx.t, "K"),
            mixing_ratio=fx.r * 1000.0,
        )

    # Mixing different UnitRegistries must raise ValueError
    other_ureg = pint.UnitRegistry()
    with pytest.raises(ValueError, match="UnitRegistry"):
        potential_intensity(
            sst=other_ureg.Quantity(fx.sst, "K"),
            msl=ureg.Quantity(fx.msl, "Pa"),
            p=ureg.Quantity(fx.p, "Pa"),
            t=ureg.Quantity(fx.t, "K"),
            mixing_ratio=ureg.Quantity(fx.r, "kg / kg"),
        )


def test_xarray_era5_autodetect_ascending_p_and_strict_rejections():
    xr = pytest.importorskip("xarray")
    import tcpyPI.xarray as xr_pi

    fx = SOUNDING_FIXTURES["francine_issue77"]
    q_prof = fx.r / (1.0 + fx.r)

    # Construct an ERA5-like Dataset with ascending pressure_level (1 .. 1000 hPa)
    p_hpa_asc = (fx.p / 100.0)[::-1]
    t_asc = fx.t[::-1]
    q_asc = q_prof[::-1]

    ds_era5 = xr.Dataset(
        data_vars={
            "sst": (
                ("lat", "lon"),
                [[fx.sst, np.nan]],
                {"units": "K", "standard_name": "sea_surface_temperature"},
            ),
            "msl": (
                ("lat", "lon"),
                [[fx.msl, fx.msl]],
                {"units": "Pa", "standard_name": "air_pressure_at_mean_sea_level"},
            ),
            "t2m": (
                ("lat", "lon"),
                [[298.0, 295.0]],
                {"units": "K"},
            ),  # must NOT confuse 't' resolver!
            "r": (
                ("lat", "lon", "pressure_level"),
                np.full((1, 2, p_hpa_asc.size), 75.0),
                {"units": "%"},
            ),  # ERA5 RH!
            "t": (
                ("lat", "lon", "pressure_level"),
                np.broadcast_to(t_asc, (1, 2, p_hpa_asc.size)).copy(),
                {"units": "K", "standard_name": "air_temperature"},
            ),
            "q": (
                ("lat", "lon", "pressure_level"),
                np.broadcast_to(q_asc, (1, 2, p_hpa_asc.size)).copy(),
                {"units": "kg kg**-1", "standard_name": "specific_humidity"},
            ),
        },
        coords={
            "lat": [25.0],
            "lon": [-90.0, -95.0],
            "pressure_level": ("pressure_level", p_hpa_asc, {"units": "hPa"}),
        },
    )

    out = xr_pi.potential_intensity(ds_era5, diagnostics=True)
    ref = potential_intensity(
        sst=fx.sst, msl=fx.msl, p=fx.p, t=fx.t, specific_humidity=q_prof, diagnostics=True
    )

    assert np.isclose(float(out["vmax"].isel(lat=0, lon=0)), ref.vmax, rtol=1e-14)
    assert np.isclose(float(out["pmin"].isel(lat=0, lon=0)), ref.pmin, rtol=1e-14)
    assert int(out["status"].isel(lat=0, lon=0)) == int(PIStatus.OK)
    assert int(out["status"].isel(lat=0, lon=1)) == int(PIStatus.MISSING_SST)
    assert "flag_values" in out["status"].attrs
    assert "flag_meanings" in out["status"].attrs
    assert "standard_name" not in out["vmax"].attrs
    assert "long_name" in out["vmax"].attrs

    # Must NEVER auto-guess surface pressure 'sp' when 'msl' is absent!
    ds_sp = ds_era5.rename({"msl": "sp"})
    ds_sp["sp"].attrs["standard_name"] = "surface_air_pressure"
    with pytest.raises(ValueError, match="surface pressure"):
        xr_pi.potential_intensity(ds_sp)

    # Must reject legacy 'q' with ambiguous non-CF metadata unless explicitly mapped
    ds_ambig_q = ds_era5.copy(deep=True)
    ds_ambig_q["q"].attrs = {"units": "g/kg", "standard_name": "Specific Humidity"}
    with pytest.raises(ValueError, match="specific_humidity='q' or mixing_ratio='q'"):
        xr_pi.potential_intensity(ds_ambig_q)

    # Must reject relative humidity '%' if passed explicitly
    with pytest.raises(ValueError, match="relative humidity"):
        xr_pi.potential_intensity(ds_era5, mixing_ratio="r")


def test_xarray_lazy_dask_multichunk_with_all_land_chunk():
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    import tcpyPI.xarray as xr_pi

    fx = SOUNDING_FIXTURES["example"]
    nlat, nlon, nlev = 6, 8, fx.p.size
    sst_np = np.full((nlat, nlon), fx.sst - 273.15, dtype=np.float64)
    sst_np[:3, :] = np.nan  # First chunk (lat 0..2) is 100% land NaN!
    msl_np = np.full((nlat, nlon), fx.msl / 100.0, dtype=np.float64)
    t_np = np.broadcast_to(fx.t - 273.15, (nlat, nlon, nlev)).copy()
    r_np = np.broadcast_to(fx.r * 1000.0, (nlat, nlon, nlev)).copy()

    ds_eager = xr.Dataset(
        {
            "sst": (("lat", "lon"), sst_np, {"units": "degC"}),
            "msl": (("lat", "lon"), msl_np, {"units": "hPa"}),
            "t": (("lat", "lon", "p"), t_np, {"units": "degrees C"}),
            "mixing_ratio": (("lat", "lon", "p"), r_np, {"units": "g/kg"}),
        },
        coords={"p": ("p", fx.p / 100.0, {"units": "hPa"})},
    )
    ds_dask = ds_eager.chunk({"lat": 3, "lon": 4})

    out_lazy = xr_pi.potential_intensity(ds_dask, diagnostics=True)
    # Verify result is still a lazy Dask graph prior to .compute()
    assert isinstance(out_lazy["vmax"].variable._data, da.Array)

    out_computed = out_lazy.compute()
    out_eager = xr_pi.potential_intensity(ds_eager, diagnostics=True)
    xr.testing.assert_identical(out_computed, out_eager)

    # Chunking along vertical core dim must raise a clear ValueError
    ds_bad_vchunk = ds_eager.chunk({"p": 5})
    with pytest.raises(ValueError, match="Vertical dimension"):
        xr_pi.potential_intensity(ds_bad_vchunk)


def test_pint_xarray_quantified_round_trip():
    xr = pytest.importorskip("xarray")
    pint = pytest.importorskip("pint")
    pytest.importorskip("pint_xarray")

    ureg = pint.UnitRegistry(force_ndarray_like=True)
    fx = SOUNDING_FIXTURES["example"]

    ds = xr.Dataset(
        {
            "sst": (("x",), [fx.sst - 273.15], {"units": "degC"}),
            "msl": (("x",), [fx.msl / 100.0], {"units": "hPa"}),
            "t": (("x", "p"), (fx.t - 273.15)[None, :], {"units": "degC"}),
            "mixing_ratio": (("x", "p"), (fx.r * 1000.0)[None, :], {"units": "g / kg"}),
        },
        coords={"p": ("p", fx.p / 100.0, {"units": "hPa"})},
    )
    # 1. Standard `ds.pint.quantify()` leaves 1D index coord 'p' unquantified with attrs['units']
    ds_q = ds.pint.quantify(unit_registry=ureg)
    out_auto = tcpyPI.xarray.potential_intensity(ds_q, diagnostics=True)
    assert hasattr(out_auto["vmax"].variable._data, "_REGISTRY")
    assert out_auto["vmax"].variable._data._REGISTRY is ureg

    # 2. Explicit quantified DataArray for `p` also works identically
    p_q = xr.DataArray(
        ureg.Quantity(fx.p / 100.0, "hPa"),
        dims=("p",),
    )
    out_q = tcpyPI.xarray.potential_intensity(ds_q, p=p_q, diagnostics=True)
    assert out_q["vmax"].variable._data._REGISTRY is ureg
    assert np.isclose(
        out_q["vmax"].pint.to("m / s").pint.dequantify().values.item(),
        out_auto["vmax"].pint.to("m / s").pint.dequantify().values.item(),
        rtol=1e-14,
    )
    # Integer status and evaluations stay unquantified
    assert out_q["status"].dtype == np.uint8
    assert out_q["evaluations"].dtype == np.int32

    if importlib.util.find_spec("h5netcdf") is not None:
        deq = out_q.pint.dequantify()
        assert "units" in deq["vmax"].attrs


def test_batch_era5_pressure_stride_37_does_not_false_trigger_unit_guard():
    """512 x 37 reversed ERA5 profiles (100..100000 Pa) must not alias index 0 (100 Pa) as hPa."""
    fx = SOUNDING_FIXTURES["francine_issue77"]
    p_batch = np.tile(fx.p[::-1], (512, 1))
    t_batch = np.tile(fx.t[::-1], (512, 1))
    r_batch = np.tile(fx.r[::-1], (512, 1))

    res = potential_intensity(
        sst=np.full(512, fx.sst),
        msl=np.full(512, fx.msl),
        p=p_batch,
        t=t_batch,
        mixing_ratio=r_batch,
    )
    single = potential_intensity(sst=fx.sst, msl=fx.msl, p=fx.p, t=fx.t, mixing_ratio=fx.r)
    assert np.all(res.status == int(single.status))
    np.testing.assert_allclose(res.vmax, single.vmax, rtol=0.0, atol=0.0)

    # Conversely, 512 copies of top-first profiles with g/kg humidity must still raise ValueError!
    with pytest.raises(ValueError, match="g/kg"):
        potential_intensity(
            sst=np.full(512, fx.sst),
            msl=np.full(512, fx.msl),
            p=p_batch,
            t=t_batch,
            mixing_ratio=r_batch * 1000.0,
        )


def test_public_namespace_has_no_module_function_shadowing():
    """Verify tcpyPI.pi and tcpyPI.cape are functions while tcpyPI.parcel is a clean module."""
    import types

    import tcpyPI.parcel as parcel_mod

    assert callable(tcpyPI.pi) and not isinstance(tcpyPI.pi, types.ModuleType)
    assert callable(tcpyPI.cape) and not isinstance(tcpyPI.cape, types.ModuleType)
    assert isinstance(parcel_mod, types.ModuleType)
    assert parcel_mod.lift_parcel is tcpyPI.lift_parcel
    assert not hasattr(tcpyPI, "cape_mod")


def test_readme_sample_quickstart_runs_verbatim():
    """Verify the README xarray quickstart snippet on bundled data/sample_data.nc."""
    from pathlib import Path

    xr = pytest.importorskip("xarray")
    sample_path = Path("data/sample_data.nc")
    if not sample_path.exists():
        pytest.skip("data/sample_data.nc not present.")

    with xr.open_dataset(sample_path) as ds:
        sub = ds.isel(lat=slice(30, 36), lon=slice(0, 6)).load()
    sample_pi = tcpyPI.xarray.potential_intensity(
        sub, sst="sst", msl="msl", p="p", t="t", mixing_ratio="q"
    )
    assert "vmax" in sample_pi and "status" in sample_pi
