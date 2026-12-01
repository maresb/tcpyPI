"""Reproduce the parcel, option and pressure-iteration comparisons."""

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from adaptations import observe, parcel_settings, published, python_epsilon
from octave_batch import REFERENCE, ROOT, interpreter
from python_sample import matched_ptop, unpack
from revisions import REVISIONS, git, load_revision, replace_once
from sample import load_sample

from tcpyPI.pi import cape, pi

# Absolute tolerances for the same finite solution across libm implementations.
# The pressure, velocity and temperature regression checks report native units.
PI_ATOL = (1e-9, 1e-9, 1e-10)


def pi_case(name, sounding, **options):
    sst, msl, p, t, r = sounding
    return dict(id=name, kind="pi", sst=sst, msl=msl, p=p, t=t, r=r, options=options)


def parcel(name, pp, p, t, r, tp, rp):
    return dict(id=name, kind="cape", pp=pp, p=p, t=t, r=r, tp=tp, rp=rp, ascent=0)


def cases(directory, branches):
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_cape_jmin import _saturated_parcel_column
        from test_outflow_source import _example_profile, _no_env_lnb_profile
    finally:
        sys.path.pop(0)
    example = _example_profile()
    profiles = [pi_case("published-example", example), pi_case("issue-90", _no_env_lnb_profile())]
    for key, value in [("ascent_flag", 1), ("diss_flag", 0), ("CKCD", 0.6), ("V_reduc", 1.0)]:
        profiles.append(pi_case(key, example, **{key: value}))
    for sst in (5.0, 15.0):
        profiles.append(pi_case(f"sst-{sst}", (sst, *example[1:])))
    profiles.append(pi_case("pressure-floor", (example[0], 350.0, *example[2:])))
    # At the 60/40 midpoint argmin chooses 60, which Python excludes.
    # The official strict cutoff retains it. Selecting 40 matches levels.
    sst, msl, p, t, r = example
    p2 = np.r_[p[:-2], 70.0, 60.0, 40.0, 20.0]
    t2 = np.r_[t[:-2], -95.0, -98.0, -90.0, -50.0]
    r2 = np.r_[r[:-2], 0.002, 0.002, 0.002, 0.001]
    profiles.append(pi_case("cutoff-tie", (sst, msl, p2, t2, r2)))
    profiles.append(pi_case("cutoff-matched", (sst, msl, p2, t2, r2), ptop=matched_ptop(p2)))
    _, matrix = load_sample(ROOT / "data/sample_data.nc")
    for idx in (28514, 89565, 26918, 37463):
        profiles.append(pi_case(f"merra2-{idx}", unpack(matrix[idx])))
    if branches:
        path = directory / "marginal.py"
        path.write_bytes(git("show", REVISIONS["max_work"] + ":tests/test_marginal_convergence.py"))
        fixtures = runpy.run_path(str(path))
        for name in fixtures["ERA5_NONCONVERGENT"]:
            profiles.append(pi_case(name, fixtures["era5_sounding"](name)))
        for key in ("FRANCINE", "PROBLEMATIC", "CONTROL"):
            profiles.append(
                pi_case(
                    key,
                    (fixtures["SST_" + key], fixtures["MSL_" + key], *fixtures["PROFILE_" + key].T),
                )
            )
    sst, p, t, r = _saturated_parcel_column()
    for pp in (1000.0, 999.9, 990.0, 975.001, 975.0, 974.999):
        es = 6.112 * np.exp(17.67 * sst / (243.5 + sst))
        profiles.append(
            parcel(f"issue-89-{pp}", pp, p, t, r, sst + 273.15, (287.04 / 461.5) * es / (pp - es))
        )
    # A subsaturated parcel is dry-adiabatic throughout the retained column.
    # Prescribe its density-temperature excess at each retained level in K.
    p = np.array([1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0, 59.0, 50.0])
    tp, rp, pp = 300.0, 0.001, 990.0
    for name, b in [
        ("two-positive-regions", [0, 2, 2, -5, -5, 1, -1, -1]),
        ("initial-negative", [0, -1, -1, 3, 4, 2, -1, -1]),
        ("shallow", [0, 2, -1, -1, -1, -1, -1, -1]),
        ("no-buoyancy", [-1] * 8),
    ]:
        t = tp * (p / pp) ** (287.04 / 1005.7) - np.r_[b, 0, 0] * (1 + rp) / (
            1 + rp / (287.04 / 461.5)
        )
        profiles.append(parcel(name, pp, p, t, np.full(len(p), rp), tp, rp))
    profiles.append(parcel("above-retained-sounding", 45.0, p, t, np.full(len(p), rp), tp, rp))
    return profiles


def plain(obj):
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list, np.ndarray)):
        return [plain(x) for x in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def common(record):
    # Map Python VMAX, PMIN, IFL, TO, OTL to official shared output order.
    return np.asarray(record, dtype=float)[[1, 0, 3, 2]]


def check_pi(c, out, py):
    native = common(py)
    ref = np.asarray(out["adapted"], dtype=float)
    if c["sst"] <= 5:
        np.testing.assert_array_equal(ref, [0, 0, 230, 0])
        np.testing.assert_array_equal(native, [np.nan, np.nan, np.nan, 0])
    elif ref[3] == 0:
        assert out["adapted_state"][0] == 201 or out["adapted_state"][3] < 400
        assert ref[0] == c["msl"] and ref[1] == 0
        np.testing.assert_array_equal(native, [np.nan, np.nan, np.nan, 2])
    else:
        assert ref[3] == native[3] == 1
        state = out["adapted_state"]
        if state[6] == 0 and state[11] <= state[10]:
            assert np.isnan(native[2])
            assert ref[2] == c["t"][0] + 273.15 and np.isnan(py[4])
            ref[2] = np.nan
        for a, b, tol in zip(native[:3], ref[:3], PI_ATOL):
            np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def focused(directory, branches=False):
    scratch = Path(directory)
    source = published()
    traced = observe(source)
    (scratch / "pcmin_observed.m").write_text(traced)
    for code, name in [(source, "cape_native"), (traced, "cape_observed")]:
        sub = code[code.index("function [CAPED,TOB,") :]
        (scratch / (name + ".m")).write_text(sub.replace("= cape(", f"= {name}(", 1))

    def write_model(code, name):
        (scratch / (name + ".m")).write_text(replace_once(code, "= pcmin_observed(", f"= {name}("))

    stop = replace_once(traced, "> 0.2", "> 0.5")
    epsilon = python_epsilon(stop)
    write_model(stop, "pcmin_stop")
    write_model(epsilon, "pcmin_epsilon")
    suite = cases(scratch, branches)
    requests = []
    for i, c in enumerate(suite):
        req = {k: v for k, v in c.items() if k != "options"}
        if c["kind"] == "pi":
            o = c["options"]
            cutoff = c["p"][np.argmin(np.abs(c["p"] - o.get("ptop", 50)))]
            retained = replace_once(epsilon, "ptop=59;", f"ptop={cutoff};")
            req["cutoff_model"] = f"pcmin_cutoff_{i}"
            write_model(retained, req["cutoff_model"])
            code = parcel_settings(
                retained,
                ascent=o.get("ascent_flag", 0),
                heating=o.get("diss_flag", 1),
                ckcd=o.get("CKCD", 0.9),
                wind=o.get("V_reduc", 0.8),
            )
            name = f"pcmin_settings_{i}"
            write_model(code, name)
            req["adapted"] = name
        requests.append(plain(req))
    inputs = scratch / "focused-input.json"
    output = scratch / "octave-output.json"
    inputs.write_text(json.dumps(requests, allow_nan=False))
    exe, env = interpreter()
    subprocess.run(
        [exe, "-qf", ROOT / "reference/probe.m", scratch, REFERENCE.parent, inputs, output],
        cwd=scratch,
        env=env,
        check=True,
        timeout=240,
    )
    revisions = {k: load_revision(scratch, k) for k in REVISIONS} if branches else {}
    records = []
    for c, out in zip(suite, json.loads(output.read_text()), strict=True):
        if c["kind"] == "pi":
            args = [c[k] for k in ("sst", "msl", "p", "t", "r")]
            py = pi(*args, **c["options"])
            check_pi(c, out, py)
            stages = ["official", "stop", "epsilon", "cutoff", "adapted"]
            out["changed_outputs"] = {
                after: [
                    field
                    for field, a, b in zip(
                        ("PMIN", "VMAX", "TO", "IFL"), out[before], out[after], strict=True
                    )
                    if a != b
                ]
                for before, after in zip(stages[:-1], stages[1:], strict=True)
            }
            if c["id"] == "issue-90":
                env = pi(*args, outflow_source="cape_env")
                np.testing.assert_array_equal(env, [np.nan, np.nan, 4, np.nan, np.nan])
                out["python_only"] = {"cape_env": env}
            versions = {k: mod.pi(*args, **c["options"]) for k, mod in revisions.items()}
        else:
            args = [c[k] for k in ("tp", "rp", "pp", "t", "r", "p")]
            # Match the retained levels of the unmodified reference on any grid.
            kw = dict(ptop=matched_ptop(c["p"]))
            py = cape(*args, **kw)
            versions = {k: mod.cape(*args, **kw) for k, mod in revisions.items()}
            if "error" in out:
                assert c["id"] == "above-retained-sounding" and "JMIN" in out["error"]
                assert py[0] == 0 and py[3] == 4 and np.isnan(py[1:3]).all()
            else:
                work, to, flag = out["native_cape"]
                assert flag == 1
                np.testing.assert_allclose(py[0], work, rtol=0, atol=1e-9)
                d = out["parcel"]
                if d["inb"] <= d["jmin"]:
                    assert py[3] == 4
                    assert work == 0 and to == c["t"][0] and np.isnan(py[1:3]).all()
                else:
                    assert py[3] == 1
                    np.testing.assert_allclose(py[1], to, rtol=0, atol=1e-10)
                    if d["crossing"] is not None:
                        np.testing.assert_allclose(py[2], d["crossing"], rtol=0, atol=1e-9)
            if c["id"] == "issue-89-990.0":
                # Hold the parcel fixed and mask the surface environmental air.
                missing = c["t"].copy()
                missing[0] = np.nan
                kwargs = dict(ptop=kw["ptop"])
                vals = {
                    str(mode): cape(*args[:3], missing, *args[4:], miss_handle=mode, **kwargs)
                    for mode in (0, 1)
                }
                assert vals["0"][3] == 1
                np.testing.assert_array_equal(vals["1"], [np.nan, np.nan, np.nan, 3])
                out["python_only"] = {"missing_surface_T_by_miss_handle": vals}
        records.append(plain(dict(input=c, **out, python=py, revisions=versions)))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--branches", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        results = focused(temp, args.branches)
    if args.output:
        args.output.write_text(json.dumps(results, allow_nan=False) + "\n")
    print(f"{len(results)} focused reference comparisons passed")
