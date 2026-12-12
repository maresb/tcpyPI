"""Discover pressure and humidity fields on a known temperature grid."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import tcpyPI.xarray as xr_pi
from fixtures import HYBRID_NAMES, HYBRID_PRESSURE_ATTRS, SOUNDING_FIXTURES, hybrid_grid
from tcpyPI import PotentialIntensityOptions, PotentialIntensityStatus

xr = pytest.importorskip("xarray")


def test_xarray_hybrid_level_coordinate_is_not_read_as_pressure():
    """A CF hybrid coordinate holds nominal levels: the per-column pressure field is used."""
    ds = hybrid_grid(xr, p_name="pressure")
    ds["lev"].attrs["standard_name"] = "atmosphere_hybrid_sigma_pressure_coordinate"
    detected = xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)
    assert detected["p"].name == "pressure"
    auto = xr_pi.potential_intensity(ds, **HYBRID_NAMES)
    explicit = xr_pi.potential_intensity(ds, p="pressure", **HYBRID_NAMES)
    np.testing.assert_array_equal(auto["vmax"].values, explicit["vmax"].values)
    assert auto["vmax"].values[0] != auto["vmax"].values[1]

    # The per-column pressure is also found by its standard name (CAM "PMID", CMIP6 "pfull"),
    # and a pressure axis that is not the vertical dimension of t is passed over.
    for p_name in ("PMID", "pfull"):
        renamed = ds.rename({"pressure": p_name}).assign_coords(
            plev=("plev", [100_000.0, 85_000.0], {"units": "Pa"})
        )
        assert xr_pi.identify_dataset_variables(renamed, **HYBRID_NAMES)["p"].name == p_name
    # Two air-pressure fields on the vertical dimension are ambiguous.
    twice = ds.rename({"pressure": "pa_mid"}).assign(pa_alt=lambda d: d["pa_mid"] * 1.0)
    twice["pa_alt"].attrs = dict(ds["pressure"].attrs)
    for alias in ("pa_alt", "P", "pressure"):
        named = twice if alias == "pa_alt" else twice.rename(pa_alt=alias)
        with pytest.raises(ValueError, match="Ambiguous 'p'"):
            xr_pi.identify_dataset_variables(named, **HYBRID_NAMES)
        other = 1.03 * named["pa_mid"]
        other.attrs = {"units": "Pa", "long_name": "pressure at lower layer interface"}
        named = named.assign({alias: other})
        assert xr_pi.identify_dataset_variables(named, **HYBRID_NAMES)["p"].name == "pa_mid"
        xr.testing.assert_identical(
            xr_pi.potential_intensity(named, **HYBRID_NAMES),
            xr_pi.potential_intensity(named, p="pa_mid", **HYBRID_NAMES),
        )

    # Without a pressure field the nominal levels are refused, not used.
    with pytest.raises(ValueError, match="holds nominal levels"):
        xr_pi.identify_dataset_variables(ds.drop_vars("pressure"), **HYBRID_NAMES)
    # An explicit choice is respected.
    assert xr_pi.identify_dataset_variables(ds, p="lev", **HYBRID_NAMES)["p"].name == "lev"


@pytest.mark.parametrize(
    "long_name",
    ["ref full pressure level", "approx full pressure level", "Nominal pressure", "sigma level"],
)
def test_xarray_reference_pressure_axis_is_not_read_as_pressure(long_name):
    """A 1-D axis labelled as reference levels (FV3 / GFDL ``pfull``) is not the pressure."""
    ds = hybrid_grid(
        xr,
        p_name="pres_full",
        p_attrs={"units": "Pa"},
        lev_attrs={"units": "hPa", "long_name": long_name},
    ).rename(lev="pfull")
    # The file names its pressure field in no way this adapter knows: ask, do not guess.
    with pytest.raises(ValueError, match="holds nominal levels"):
        xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)
    assert xr_pi.identify_dataset_variables(ds, p="pfull", **HYBRID_NAMES)["p"].name == "pfull"
    # With its standard name the field is found.
    ds["pres_full"].attrs["standard_name"] = "air_pressure"
    assert xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)["p"].name == "pres_full"
    # The same axis under a name on the pressure list is refused as well.
    by_name = ds.drop_vars("pres_full").rename({"pfull": "lev"})
    with pytest.raises(ValueError, match="holds nominal levels"):
        xr_pi.identify_dataset_variables(by_name, **HYBRID_NAMES)
    # An axis that says it is the air pressure is believed, whatever its long name.
    ds["pfull"].attrs["standard_name"] = "air_pressure"
    assert (
        xr_pi.identify_dataset_variables(ds.drop_vars("pres_full"), **HYBRID_NAMES)["p"].name
        == "pfull"
    )


@pytest.mark.parametrize(
    "long_name",
    ["pressure", "pressure_level", "vertical level", "Level", "Isobaric surface", "air_pressure"],
)
def test_xarray_isobaric_axis_long_names_are_read_as_pressure(long_name):
    """The axis labels of the common reanalyses and of CMIP6 are not taken for nominal levels."""
    fx = SOUNDING_FIXTURES["example"]
    ds = xr.Dataset(
        data_vars={
            "sst": ((), fx.sst, {"units": "K"}),
            "msl": ((), fx.msl, {"units": "Pa"}),
            "t": ("lev", fx.t, {"units": "K"}),
            "q": ("lev", fx.r, {"units": "kg/kg"}),
        },
        coords={"lev": ("lev", fx.p / 100.0, {"units": "hPa", "long_name": long_name})},
    )
    assert xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)["p"].name == "lev"


@pytest.mark.parametrize(
    ("level_attrs", "field_attrs", "expected"),
    [
        pytest.param({"units": "hPa", "standard_name": "air_pressure"}, None, "lev", id="cf-index"),
        pytest.param({"units": "hPa"}, None, "PMID", id="cf-field"),
        pytest.param({"units": "hPa"}, {"units": "Pa"}, "lev", id="pressure-index"),
        pytest.param(None, {"units": "Pa"}, "PMID", id="alias-on-hybrid-levels"),
    ],
)
def test_discovery_matches_explicit_pressure_and_humidity(level_attrs, field_attrs, expected):
    """The two sites have different air pressures. Only one matches the level labels."""
    ds = hybrid_grid(xr, lev_attrs=level_attrs, p_attrs=field_attrs).rename(q="hus")
    # The declared mixing ratio takes precedence over the specific-humidity alias.
    ds.hus.attrs["standard_name"] = "humidity_mixing_ratio"
    explicit = xr_pi.potential_intensity(
        ds, sst="sst", msl="msl", t="t", p=expected, mixing_ratio="hus"
    )
    for data in (ds, ds[list(ds.data_vars)[::-1]]):
        found = xr_pi.identify_dataset_variables(data)
        assert found["p"].name == expected
        assert found["humidity_kind"] == "mixing_ratio"
        xr.testing.assert_identical(xr_pi.potential_intensity(data), explicit)


def test_xarray_layer_interface_pressure_is_excluded():
    ds = hybrid_grid(xr, p_name="pmid_field", lev_attrs={"units": "hPa"})
    field = ds["pmid_field"].values
    air_pressure = ds["pmid_field"].attrs
    assert xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)["p"].name == "pmid_field"
    assert (
        xr_pi.identify_dataset_variables(ds.drop_vars("pmid_field"), **HYBRID_NAMES)["p"].name
        == "lev"
    )

    edges = np.concatenate([field, field[:, -1:] * 0.5], axis=1)
    staggered = ds.drop_vars("pmid_field").assign(pressure=(("site", "ilev"), edges, air_pressure))
    assert xr_pi.identify_dataset_variables(staggered, **HYBRID_NAMES)["p"].name == "lev"
    staggered["lev"].attrs = {"units": "hPa", "long_name": "ref full pressure level"}
    with pytest.raises(ValueError, match="holds nominal levels"):
        xr_pi.identify_dataset_variables(staggered, **HYBRID_NAMES)


@pytest.mark.parametrize("quantified", [False, True])
def test_xarray_converts_low_precision_inputs_before_applying_sst_cutoff(quantified):
    warm = np.nextafter(np.float32(30), np.float32(31))
    ds = (
        hybrid_grid(xr)
        .rename(q="mixing_ratio")
        .assign(
            sst=("site", np.array([30, warm], dtype="f4"), {"units": "degC"}),
            msl=("site", np.full(2, 1010, dtype="f2"), {"units": "hPa"}),
        )
    )
    options = PotentialIntensityOptions(sst_min=303.15)
    control = xr_pi.potential_intensity(ds.astype("float64"), options=options)
    if quantified:
        pint = pytest.importorskip("pint")
        pytest.importorskip("pint_xarray")
        ds = ds.pint.quantify(unit_registry=pint.UnitRegistry(force_ndarray_like=True))
    out = xr_pi.potential_intensity(ds, options=options)
    assert list(out.status.values) == [
        PotentialIntensityStatus.COLD_SST,
        PotentialIntensityStatus.OK,
    ]
    wind = out.vmax.pint.dequantify() if quantified else out.vmax
    np.testing.assert_array_equal(wind.values, control.vmax.values)


def test_cf_pressure_does_not_disappear_when_its_units_need_conversion():
    ds = hybrid_grid(xr, p_name="p_air", lev_attrs={"units": "hPa"}).rename(q="mixing_ratio")
    expected = xr_pi.potential_intensity(ds, p="p_air")
    assert expected.vmax[0] != expected.vmax[1]
    for units, scale in (("bar", 1e-5), ("atm", 1 / 101325), ("dyn cm-2", 10), ("kg m-1 s-2", 1)):
        field = ds.p_air * scale
        field.attrs = {"standard_name": "air_pressure", "units": units}
        other = ds.assign(p_air=field)
        assert xr_pi.identify_dataset_variables(other)["p"].name == "p_air"
        if importlib.util.find_spec("pint") is None:
            with pytest.raises(ValueError, match="install 'pint'"):
                xr_pi.potential_intensity(other)
        else:
            xr.testing.assert_allclose(xr_pi.potential_intensity(other), expected)

    ds.p_air.attrs["units"] = "meters"
    with pytest.raises(ValueError, match="meters"):
        xr_pi.potential_intensity(ds)


def test_xarray_pressure_candidates_lie_on_the_grid_of_t():
    """Cell bounds and pressures on another grid are not the pressure of the sounding."""
    fx = SOUNDING_FIXTURES["example"]
    edges = np.stack([fx.p * 1.01, fx.p * 0.99], axis=1) / 100.0
    air_pressure = {"units": "hPa", "standard_name": "air_pressure"}
    ds = xr.Dataset(
        data_vars={
            "sst": ("site", [fx.sst, fx.sst], {"units": "K"}),
            "msl": ("site", [fx.msl, fx.msl], {"units": "Pa"}),
            "t": (("site", "lev"), np.tile(fx.t, (2, 1)), {"units": "K"}),
            "q": (("site", "lev"), np.tile(fx.r, (2, 1)), {"units": "kg/kg"}),
            "lev_bounds": (("lev", "bnds"), edges, air_pressure),
        },
        coords={"lev": ("lev", fx.p / 100.0, {"units": "hPa", "axis": "Z"})},
    )
    for holder in ("attrs", "encoding"):  # the two places xarray keeps the CF attribute
        marked = ds.copy()
        getattr(marked["lev"], holder)["bounds"] = "lev_bounds"
        assert xr_pi.identify_dataset_variables(marked, **HYBRID_NAMES)["p"].name == "lev"
        out = xr_pi.potential_intensity(marked, **HYBRID_NAMES)
        assert out["vmax"].dims == ("site",)
    # Unmarked bounds still have a dimension that t lacks.
    assert xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)["p"].name == "lev"

    # An air pressure of other columns does not lend its dimension to the result.
    other = ds.drop_vars("lev_bounds").assign(
        air_pressure=(("station", "lev"), np.tile(fx.p, (3, 1)), {**air_pressure, "units": "Pa"})
    )
    assert xr_pi.identify_dataset_variables(other, **HYBRID_NAMES)["p"].name == "lev"
    assert xr_pi.potential_intensity(other, **HYBRID_NAMES)["vmax"].dims == ("site",)


@pytest.mark.parametrize("decode_coords", [True, "all"])
def test_xarray_hybrid_file_reads_the_same_under_both_coordinate_decodings(tmp_path, decode_coords):
    """``decode_coords="all"`` moves ``formula_terms`` to the encoding of the coordinate."""
    pytest.importorskip("h5netcdf")

    path = tmp_path / "hybrid.nc"
    attrs = {"units": "Pa", "long_name": "Air pressure on hybrid levels"}
    grid = hybrid_grid(xr, p_attrs=attrs)
    n_lev = grid.sizes["lev"]
    grid.assign(  # xarray drops a formula whose terms are not all in the file
        hyam=("lev", np.zeros(n_lev)),
        hybm=("lev", np.linspace(1.0, 0.1, n_lev)),
        P0=((), 100_000.0),
        PS=("site", [100_000.0, 90_000.0]),
    ).to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf", decode_coords=decode_coords) as ds:
        assert xr_pi.identify_dataset_variables(ds, **HYBRID_NAMES)["p"].name == "PMID"
        vmax = xr_pi.potential_intensity(ds, **HYBRID_NAMES)["vmax"].values
    assert vmax[0] != vmax[1]


def test_xarray_air_pressure_is_found_as_an_auxiliary_coordinate_and_in_one_column():
    """Storing the pressures as a coordinate, or selecting a column, keeps them discoverable."""
    ds = hybrid_grid(xr, p_name="P_AIR")
    grid = xr_pi.potential_intensity(ds, **HYBRID_NAMES)["vmax"].values
    as_coord = ds.set_coords("P_AIR")
    assert xr_pi.identify_dataset_variables(as_coord, **HYBRID_NAMES)["p"].name == "P_AIR"
    np.testing.assert_array_equal(
        xr_pi.potential_intensity(as_coord, **HYBRID_NAMES)["vmax"].values, grid
    )

    # One column: the pressures are 1-D now, and they are still not the nominal axis.
    for lev_attrs in (None, {"units": "hPa"}):  # hybrid axis, and an axis with no marker
        for p_attrs in (
            {"units": "Pa", "standard_name": "air_pressure"},
            {"units": "Pa", "long_name": "Air pressure on hybrid levels"},
        ):
            if lev_attrs is not None and "standard_name" not in p_attrs:
                continue  # nothing tells such an axis from an isobaric one
            column = hybrid_grid(xr, p_attrs=p_attrs, lev_attrs=lev_attrs).isel(site=1)
            assert xr_pi.identify_dataset_variables(column, **HYBRID_NAMES)["p"].name == "PMID"
            one = xr_pi.potential_intensity(column, **HYBRID_NAMES)["vmax"].values
            assert float(one) == grid[1]


def test_xarray_assume_si_units_corners():
    """Pressures without units: by standard name, as a Dask array, and above the hPa range."""
    names = {**HYBRID_NAMES, "assume_si_units": True}
    ds = hybrid_grid(xr, p_name="P_AIR", p_attrs={"standard_name": "air_pressure"})
    assert xr_pi.identify_dataset_variables(ds, **names)["p"].name == "P_AIR"

    # A 1-D pressure in Pa that starts above the surface range is taken as Pa, as N-D ones are.
    fx = SOUNDING_FIXTURES["example"]
    keep = fx.p <= 45_000.0
    column = xr.Dataset(
        data_vars={
            "sst": ((), fx.sst),
            "msl": ((), fx.msl),
            "t": ("lev", fx.t[keep]),
            "q": ("lev", fx.r[keep]),
            "pres": ("lev", fx.p[keep]),
        }
    )
    col_names = {**names, "p": "pres"}
    assert np.isfinite(float(xr_pi.potential_intensity(column, **col_names)["vmax"]))
    with pytest.raises(ValueError, match="no 'units' attribute"):  # 450 could be hPa or Pa
        xr_pi.potential_intensity(column.assign(pres=column["pres"] / 100.0), **col_names)

    # A Dask-backed 1-D pressure is not computed while the graph is built.
    dask = pytest.importorskip("dask")
    dask_array = pytest.importorskip("dask.array")
    computed = []
    values = column["pres"].values
    load = dask.delayed(lambda: (computed.append(1), values)[1])()
    lazy = column.chunk({"lev": -1})
    lazy["pres"] = ("lev", dask_array.from_delayed(load, values.shape, values.dtype))
    out = xr_pi.potential_intensity(lazy, **col_names)
    assert not computed
    assert np.isfinite(float(out["vmax"].compute()))


@pytest.mark.parametrize(
    "long_name",
    [
        "ref full pressure level",
        "atmosphere hybrid sigma pressure coordinate",
        "hybrid pressure level",
        "hybrid pressure levels at layer midpoints",
        "hybrid level at midpoints",
    ],
)
def test_xarray_reference_pressures_stay_refused_when_the_axis_is_demoted(tmp_path, long_name):
    """``swap_dims`` and ``reset_coords`` change no value, so they change no wind."""
    lev_attrs = {"units": "hPa", "long_name": long_name}
    ds = hybrid_grid(xr, p_attrs=HYBRID_PRESSURE_ATTRS, lev_attrs=lev_attrs)
    expected = xr_pi.potential_intensity(ds, p="PMID", **HYBRID_NAMES)["vmax"].values
    assert expected[0] != expected[1]
    index = ("lev", np.arange(ds.sizes["lev"]))
    swapped = ds.assign_coords(model_level_number=index).swap_dims({"lev": "model_level_number"})
    variants = {"axis": ds, "auxiliary": swapped, "data variable": swapped.reset_coords("lev")}
    if importlib.util.find_spec("h5netcdf") is not None:
        swapped.to_netcdf(tmp_path / "swapped.nc", engine="h5netcdf")
        variants["reopened"] = xr.open_dataset(tmp_path / "swapped.nc", engine="h5netcdf").load()
    for label, variant in variants.items():
        assert xr_pi.identify_dataset_variables(variant, **HYBRID_NAMES)["p"].name == "PMID", label
        out = xr_pi.potential_intensity(variant, **HYBRID_NAMES)
        np.testing.assert_array_equal(out["vmax"].values, expected, err_msg=label)

    # A level system named without "pressure" marks a demoted axis too, and with no other
    # pressure the reference values are refused instead of read ...
    labelled = swapped.drop_vars("PMID")
    labelled["lev"].attrs = {"units": "hPa", "long_name": "hybrid level at midpoints"}
    for variant in (labelled, labelled.reset_coords("lev")):
        with pytest.raises(ValueError, match="Could not uniquely identify 'p'"):
            xr_pi.identify_dataset_variables(variant, **HYBRID_NAMES)
    # ... while the pressure of one column on hybrid levels is a pressure.
    column = ds.isel(site=0).drop_vars("lev")
    assert xr_pi.identify_dataset_variables(column, **HYBRID_NAMES)["p"].name == "PMID"
    assert np.isclose(float(xr_pi.potential_intensity(column, **HYBRID_NAMES)["vmax"]), expected[0])


def test_xarray_unitless_air_pressure_axis_under_assume_si_units():
    """``standard_name="air_pressure"`` identifies a unitless axis whose values look like Pa."""
    fx = SOUNDING_FIXTURES["example"]
    marks = {"axis": "Z", "standard_name": "air_pressure"}
    ds = xr.Dataset(
        data_vars={"sst": ((), fx.sst), "msl": ((), fx.msl), "t": ("z", fx.t), "q": ("z", fx.r)},
        coords={"z": ("z", fx.p, marks)},
    )
    explicit = xr_pi.potential_intensity(ds, p="z", assume_si_units=True, **HYBRID_NAMES)
    auto = xr_pi.potential_intensity(ds, assume_si_units=True, **HYBRID_NAMES)
    assert float(auto["vmax"]) == float(explicit["vmax"]) > 0.0
    in_hpa = ds.assign_coords(z=("z", fx.p / 100.0, marks))
    assert float(
        xr_pi.potential_intensity(in_hpa, assume_si_units=True, **HYBRID_NAMES)["vmax"]
    ) == (pytest.approx(float(explicit["vmax"]), rel=1e-12))
    # Values that look like neither Pa nor hPa are still refused, as are missing units.
    implausible = ds.assign_coords(z=("z", fx.p / 1.0e4, marks))
    for names in (HYBRID_NAMES, {"p": "z", **HYBRID_NAMES}):
        with pytest.raises(ValueError, match="no 'units' attribute"):
            xr_pi.potential_intensity(implausible, assume_si_units=True, **names)
    with pytest.raises(ValueError):
        xr_pi.potential_intensity(ds, **HYBRID_NAMES)

    # A profile that starts aloft is discovered as it is read when named: as Pa.
    keep = fx.p <= 45_000.0
    aloft = ds.isel(z=keep)
    explicit = xr_pi.potential_intensity(aloft, p="z", assume_si_units=True, **HYBRID_NAMES)
    auto = xr_pi.potential_intensity(aloft, assume_si_units=True, **HYBRID_NAMES)
    assert float(auto["vmax"]) == float(explicit["vmax"]) > 0.0

    # A unitless axis that declares model level numbers is not the pressure under a name
    # from the pressure list.
    number = {"standard_name": "model_level_number", "positive": "down"}
    numbered = hybrid_grid(xr, p_name="P_AIR").assign_coords(
        lev=("lev", np.arange(1, fx.p.size + 1), number)
    )
    expected = xr_pi.potential_intensity(numbered, p="P_AIR", **HYBRID_NAMES)["vmax"].values
    for assume in (False, True):
        names = {**HYBRID_NAMES, "assume_si_units": assume}
        assert xr_pi.identify_dataset_variables(numbered, **names)["p"].name == "P_AIR"
        out = xr_pi.potential_intensity(numbered, **names)
        np.testing.assert_array_equal(out["vmax"].values, expected)


def test_humidity_uses_the_declared_quantity_before_grib_and_variable_aliases():
    grid = hybrid_grid(xr)
    expected = xr_pi.potential_intensity(grid, mixing_ratio="q")
    grid.q.attrs.update(GRIB_cfName="humidity_mixing_ratio", GRIB_shortName="q")
    xr.testing.assert_identical(xr_pi.potential_intensity(grid), expected)

    grid.q.attrs["GRIB_cfName"] = "relative_humidity"
    with pytest.raises(ValueError, match="humidity"):
        xr_pi.identify_dataset_variables(grid)
    grid.q.attrs.update(
        standard_name="mass_fraction_of_cloud_ice_in_air", GRIB_cfName="specific_humidity"
    )
    with pytest.raises(ValueError, match="humidity"):
        xr_pi.identify_dataset_variables(grid)

    grid.q.attrs["standard_name"] = "humidity_mixing_ratio"
    xr.testing.assert_identical(xr_pi.potential_intensity(grid), expected)


def test_humidity_discovery_survives_quantifying_and_dequantifying():
    pint = pytest.importorskip("pint")
    pytest.importorskip("pint_xarray")

    reg = pint.UnitRegistry(force_ndarray_like=True)
    grid = hybrid_grid(xr)
    expected = xr_pi.potential_intensity(grid, mixing_ratio="q")
    for units, scale in (
        ("kg/kg", 1),
        ("g / kg", 1e3),
        ("mg/kg", 1e6),
        ("ug/kg", 1e9),
        ("percent", 100),
    ):
        ds = grid.assign(q=grid.q * scale)
        ds.q.attrs = {"units": units, "GRIB_shortName": "q"}
        quantified = ds.pint.quantify(unit_registry=reg)
        for variant in (ds, quantified, quantified.pint.dequantify()):
            if units == "kg/kg":
                assert (
                    xr_pi.identify_dataset_variables(variant)["humidity_kind"]
                    == "specific_humidity"
                )
            else:
                with pytest.raises(ValueError, match="humidity"):
                    xr_pi.identify_dataset_variables(variant)

            variant.q.attrs["standard_name"] = "humidity_mixing_ratio"
            if units == "percent":
                with pytest.raises(ValueError, match="humidity"):
                    xr_pi.identify_dataset_variables(variant)
                continue
            result = xr_pi.potential_intensity(variant)
            if variant is quantified:
                result = result.pint.dequantify()
            xr.testing.assert_allclose(result, expected)


def test_xarray_grib_humidity_accepts_udunits_dot_multiplication():
    """A bare GRIB ``q`` is specific humidity in ``kg.kg-1`` as in ``kg kg-1``."""
    ds = hybrid_grid(xr, p_name="P_AIR")
    names = {"sst": "sst", "msl": "msl", "t": "t"}
    results = []
    for units in ("kg kg-1", "kg.kg-1"):
        ds["q"].attrs = {"units": units, "GRIB_shortName": "q"}
        found = xr_pi.identify_dataset_variables(ds, **names)
        assert (found["humidity"].name, found["humidity_kind"]) == ("q", "specific_humidity")
        results.append(xr_pi.potential_intensity(ds, **names)["vmax"].values)
    np.testing.assert_array_equal(results[0], results[1])
    ds["q"].attrs = {"units": "g.kg-1", "GRIB_shortName": "q"}  # not unambiguous kg/kg
    with pytest.raises(ValueError, match="humidity"):
        xr_pi.identify_dataset_variables(ds, **names)


def test_xarray_selecting_or_broadcasting_a_hybrid_column_reads_the_same_pressure():
    """Selecting a site, broadcasting it over time and concatenating it all read ``PMID``."""
    lev_attrs = {"units": "hPa", "long_name": "hybrid pressure levels at layer midpoints"}
    ds = hybrid_grid(xr, p_attrs=HYBRID_PRESSURE_ATTRS, lev_attrs=lev_attrs)
    expected = xr_pi.potential_intensity(ds, p="PMID", **HYBRID_NAMES)["vmax"].values
    assert expected[0] != expected[1]
    index = ("lev", np.arange(ds.sizes["lev"]))
    swapped = ds.assign_coords(model_level_number=index).swap_dims({"lev": "model_level_number"})
    stamps = np.array(["2020-01-01", "2020-01-02"], "M8[ns]")
    for layout in (ds, swapped, swapped.reset_coords("lev")):
        for site in (0, 1):
            one = layout.isel(site=site)
            series = one.assign(
                t=one["t"].expand_dims(time=stamps), q=one["q"].expand_dims(time=stamps)
            )
            # Concatenating and expanding broadcast every variable, the nominal axis included.
            joined = xr.concat([one, one], dim="time", data_vars="all")
            expanded = one.expand_dims(time=[0, 1])
            for column in (one, layout.isel(site=[site]), series, joined, expanded):
                found = xr_pi.identify_dataset_variables(column, **HYBRID_NAMES)
                assert found["p"].name == "PMID"
                out = xr_pi.potential_intensity(column, **HYBRID_NAMES)["vmax"].values
                assert np.all(out == expected[site])
    # "Pressure on / at ..." names a pressure field as "air pressure" does, in any rank.
    for long_name in ("Pressure on hybrid levels", "pressure at hybrid level midpoints"):
        worded = hybrid_grid(xr, p_attrs={"units": "Pa", "long_name": long_name})
        for column in (worded, worded.isel(site=1).drop_vars("lev")):
            assert xr_pi.identify_dataset_variables(column, **HYBRID_NAMES)["p"].name == "PMID"


def test_xarray_humidity_of_other_stations_is_not_paired_with_the_profiles():
    """A humidity field with a dimension of its own is not the humidity of the columns of ``t``."""
    fx = SOUNDING_FIXTURES["example"]
    specific = {"units": "kg/kg", "standard_name": "specific_humidity"}
    ds = hybrid_grid(xr).rename(q="hus")
    ds["hus"].attrs = specific
    names = {"sst": "sst", "msl": "msl", "t": "t"}
    local = xr_pi.potential_intensity(ds, **names)["vmax"]
    assert local.dims == ("site",)
    remote = (("remote_station", "lev"), np.tile(0.9 * fx.r, (3, 1)), specific)
    both = ds.assign(specific_humidity=remote)
    assert xr_pi.identify_dataset_variables(both, **names)["humidity"].name == "hus"
    np.testing.assert_array_equal(
        xr_pi.potential_intensity(both, **names)["vmax"].values, local.values
    )
    only_remote = both.drop_vars("hus")
    with pytest.raises(ValueError, match="Could not uniquely auto-detect humidity"):
        xr_pi.potential_intensity(only_remote, **names)
    # Named, it is broadcast against the profiles as asked.
    out = xr_pi.potential_intensity(only_remote, specific_humidity="specific_humidity", **names)
    assert set(out["vmax"].dims) == {"site", "remote_station"}
