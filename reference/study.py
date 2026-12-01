"""Regenerate the per-cell comparison, investigation records and report."""

import argparse
import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
from adaptations import STATE
from focused import PI_ATOL, focused, plain
from octave_batch import DIGEST, REFERENCE, ROOT, digest, interpreter
from python_sample import python_sample
from revisions import REVISIONS, git
from sample import load_sample, official_sample

# Flags can overlap. A stop/epsilon flag requires a measured change in a
# shared output when only that setting changes on this particular sounding.
BITS = {
    "masked_sst": 1,
    "cold_sst": 2,
    "incomplete_warm": 4,
    "pressure_stopping": 8,
    "outer_epsilon": 16,
    "no_star_lnb": 32,
    "iteration_limit": 64,
    "finite_residual_within_tolerance": 128,
    "unresolved": 256,
}
PY_FIELDS = ["VMAX", "PMIN", "IFL", "TO", "OTL"]
REF_FIELDS = ["PMIN", "VMAX", "TO", "IFL"]


def differs(a, b):
    return ~((a == b) | (np.isnan(a) & np.isnan(b)))


def metadata():
    exe, env = interpreter()
    octave = subprocess.check_output([exe, "--version"], env=env, text=True, timeout=30)
    return {
        "sample_sha256": digest(ROOT / "data/sample_data.nc"),
        "official_sha256": DIGEST,
        "official_url": "https://texmex.mit.edu/pub/emanuel/TCMAX/pcmin.m",
        "python_commits": REVISIONS,
        "python_source_trees": {
            k: git("rev-parse", rev + ":src/tcpyPI").decode().strip()
            for k, rev in REVISIONS.items()
        },
        "harness_sha256": {
            p.name: digest(p)
            for p in sorted((ROOT / "reference").iterdir())
            if p.suffix in (".m", ".py")
        },
        "working_python_sha256": {
            p.name: digest(p) for p in sorted((ROOT / "src/tcpyPI").glob("*.py"))
        },
        "lock_sha256": digest(ROOT / "pixi.lock"),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "octave": octave.splitlines()[0],
            "platform": platform.platform(),
        },
        "row_axes": ["month", "lat", "lon"],
        "official_fields": REF_FIELDS,
        "python_fields": PY_FIELDS,
        "extracted_cape_fields": ["CAPE", "TOB", "IFLAG"],
        "python_cape_fields": ["CAPE", "TOB", "LNB", "IFLAG"],
        "instrumented_fields": STATE,
        "mechanism_bits": BITS,
        "configurations": {
            "official": "unmodified pcmin, 0.2 hPa, outer epsilon 0.622, retain P > 59",
            "release": "unmodified v1.5.0 defaults",
            "main": "unmodified upstream main defaults",
            "stop_02": "main with only the outer pressure threshold changed to 0.2 hPa",
            "matched": "stop_02 with outer epsilon 0.622 and first excluded pressure as ptop",
            "common": "CKCD=0.9, reversible ascent, heating on, wind factor 0.8, CAPE-star outflow",
        },
    }


def diagnose(profiles, official, python, state):
    ref = official
    main, stop, matched = [python[k][:, [1, 0, 3, 2]] for k in ("main", "stop_02", "matched")]
    sst = profiles[:, 0]
    masked = np.isnan(sst)
    cold = sst <= 5
    warm = sst > 5
    complete = warm & np.isfinite(profiles).all(axis=1)
    incomplete = warm & ~complete
    diag = dict(zip(STATE, state.T, strict=True))
    # Verify both directions of each status/missingness convention. Cells
    # without evidence for one of the conditions retain their residual below.
    expected = ref.copy()
    expected[masked | cold] = [np.nan, np.nan, np.nan, 0]
    expected[incomplete] = [np.nan, np.nan, np.nan, 3]
    failed = (
        complete
        & (ref[:, 3] == 0)
        & (diag["iterations"] == 201)
        & (ref[:, 0] == profiles[:, 1])
        & (ref[:, 1] == 0)
    )
    expected[failed] = [np.nan, np.nan, np.nan, 2]
    first_t = profiles[:, 2 + (profiles.shape[1] - 2) // 3] + 273.15
    no_lnb = (
        complete
        & (ref[:, 3] == 1)
        & (diag["cape_star"] == 0)
        & (diag["star_inb"] <= diag["star_jmin"])
        & (ref[:, 2] == first_t)
    )
    expected[no_lnb, 2] = np.nan
    tol = [*PI_ATOL, 0]
    exact = ~differs(matched, expected).any(axis=1)
    close = np.isclose(matched, expected, rtol=0, atol=tol, equal_nan=True).all(axis=1)
    cases = {
        "cold_sst": cold,
        "masked_sst": masked,
        "incomplete_warm": incomplete,
        "pressure_stopping": complete & differs(main, stop).any(axis=1),
        "outer_epsilon": complete & differs(stop, matched).any(axis=1),
        "iteration_limit": failed,
        "no_star_lnb": no_lnb,
        "finite_residual_within_tolerance": close & ~exact,
        "unresolved": ~close,
    }
    # These are observed reference behaviors on the declared invalid inputs.
    # A different status or sentinel needs investigation even if Python masks it.
    # Missing surface air temperature makes TVAV and the first PNEW missing.
    # A saturated parcel with a crossing can still return finite VMAX and TO.
    missing_outflow = diag["star_inb"] <= diag["star_jmin"]
    inconsistent_partial = (
        (diag["iterations"] != 1)
        | ~np.isnan(diag["pm_new"])
        | ~np.isnan(ref[:, 0])
        | (np.isnan(ref[:, 1]) != missing_outflow)
        | (np.isnan(ref[:, 2]) != missing_outflow)
        | (ref[:, 3] != 1)
    )
    cases["unresolved"] |= (
        masked & differs(ref, [np.nan, np.nan, np.nan, 1]).any(axis=1)
        | cold & differs(ref, [0, 0, 230, 0]).any(axis=1)
        | incomplete & inconsistent_partial
    )
    codes = np.zeros(len(ref), dtype=np.uint16)
    for key, selected in cases.items():
        codes[selected] |= BITS[key]

    raw_difference = differs(main, ref).any(axis=1)
    codes[raw_difference & (codes == 0)] |= BITS["unresolved"]
    return codes, expected, complete


def statistics(official, py, complete):
    # Descriptive error statistics use common successful finite outputs only.
    v = py[:, [1, 0, 3, 2]]
    accept = complete & (v[:, 3] == 1) & (official[:, 3] == 1)
    delta = np.abs(official[:, :3] - v[:, :3])
    return {
        "both_success": int(accept.sum()),
        "finite_pairs": np.sum(accept[:, None] & np.isfinite(delta), axis=0),
        "median": np.nanmedian(delta[accept], axis=0),
        "maximum": np.nanmax(delta[accept], axis=0),
        "status_disagreements": int(np.sum(complete & (v[:, 3] != official[:, 3]))),
        "missingness_disagreements": np.sum(
            complete[:, None] & (np.isnan(official[:, :3]) != np.isnan(v[:, :3])), axis=0
        ),
    }


def summarize(output, raw_path, observed_path, python_path, probes):
    meta = metadata()
    grid, profiles = load_sample(ROOT / "data/sample_data.nc")
    with np.load(raw_path) as raw, np.load(observed_path) as obs, np.load(python_path) as model:
        for inputs in (raw, obs, model):
            assert str(inputs["sample"]) == meta["sample_sha256"]
            for key, axis in grid.items():
                np.testing.assert_array_equal(axis, inputs[key])
        assert str(raw["source"]) == str(obs["source"]) == DIGEST == digest(REFERENCE)
        ref = raw["official"]
        measured = obs["official"]
        np.testing.assert_array_equal(ref.view(np.uint64), measured[:, :4].view(np.uint64))
        state = measured[:, 4:]
        python = {k: model[k] for k in ("main", "release", "stop_02", "matched")}
    np.testing.assert_array_equal(python["release"].view(np.uint64), python["main"].view(np.uint64))
    codes, expected, valid = diagnose(profiles, ref, python, state)
    shape = tuple(len(axis) for axis in grid.values())

    def gridify(values):
        return values.reshape(shape + values.shape[1:])

    fields = dict(
        official=ref,
        **python,
        observed_state=state,
        expected_matched_shared=expected,
        mechanism=codes,
    )
    meta["counts"] = {k: int(np.count_nonzero(codes & bit)) for k, bit in BITS.items()}
    meta["comparison"] = {k: statistics(ref, v, valid) for k, v in python.items()}
    meta["complete_warm"] = int(valid.sum())
    meta["focused_cases"] = len(probes)
    paired = [r for r in probes if "adapted" in r and r["adapted"][3] == r["python"][2] == 1]
    reference_values = np.array([r["adapted"][:3] for r in paired], dtype=float)
    python_values = np.array([r["python"] for r in paired], dtype=float)[:, [1, 0, 3]]
    meta["focused_maximum_finite_residual"] = np.nanmax(
        abs(reference_values - python_values), axis=0
    )
    meta["absolute_tolerances"] = dict(zip(REF_FIELDS, [*PI_ATOL, 0], strict=True))
    stats = meta["comparison"]
    text = [
        "# Emanuel 2017 reference comparison",
        "",
        f"The MERRA2 2004 grid contains {len(codes):,} cells. "
        f"{valid.sum():,} have SST above 5 °C and a complete sounding. "
        f"The instrumented Octave run reproduced all four native outputs, including missingness, "
        f"on every cell. Independent v1.5.0 and upstream main runs agreed on all five Python outputs.",
        "",
        "Absolute differences below use mutually finite values where both implementations returned IFL=1. "
        "Each triplet gives PMIN (hPa), VMAX (m/s) and TO (K), in that order.",
        "",
        "| Python configuration | Both successful | Median absolute difference | Maximum absolute difference | Raw IFL disagreements on complete warm inputs |",
        "|---|---:|---|---|---:|",
    ]

    def fmt(values):
        return " / ".join(f"{n:.6g}" for n in values)

    for k in ("release", "main", "stop_02", "matched"):
        s = stats[k]
        text.append(
            f"| {k} | {s['both_success']:,} | {fmt(s['median'])} | {fmt(s['maximum'])} | {s['status_disagreements']} |"
        )
    text.extend(
        [
            "",
            "The following counts use the case bitmask. A cell can respond to both controlled changes.",
            "",
            "| Mechanism | Cells |",
            "|---|---:|",
        ]
    )
    for k, n in meta["counts"].items():
        text.append(f"| {k.replace('_', ' ')} | {n:,} |")
    failed = (codes & BITS["iteration_limit"]) != 0
    d = dict(zip(STATE, state.T, strict=True))
    if failed.any():
        swing = np.abs(d["pm_old"] - d["pm_new"])[failed]
        same = np.abs(d["pm_two_back"] - d["pm_new"])[failed]
        p = profiles[0, 2 : 2 + (profiles.shape[1] - 2) // 3]
        flip = np.sum(
            (p > d["pm_new"][failed, None]).sum(axis=1)
            != (p > d["pm_old"][failed, None]).sum(axis=1)
        )
        text.extend(
            [
                "",
                f"All {failed.sum()} complete warm reference failures reached iteration 201. "
                f"The last pressure step spans {swing.min():.4f}–{swing.max():.4f} hPa. "
                f"The return to the pressure two iterations earlier is within {same.max():.2g} hPa. "
                f"{flip} cycles cross a sounding level and change JMIN.",
            ]
        )
    text.extend(
        [
            "",
            f"The focused run contains {len(probes)} cases. "
            "Counts below compare each implementation branch with its immediate parent on the same inputs. "
            "PI and CAPE retain their respective native output order in the case records.",
            "",
            "| One-commit intervention | Cases with a changed native tuple |",
            "|---|---:|",
        ]
    )
    for old, new in (
        ("release", "max_work"),
        ("max_work", "first_layer"),
        ("first_layer", "log_pressure"),
    ):
        changed = [r["input"]["id"] for r in probes if r["revisions"][old] != r["revisions"][new]]
        meta.setdefault("branch_changes", {})[new] = changed
        text.append(f"| {new} | {len(changed)} / {len(probes)} |")
    text.extend(
        [
            "",
            "See [the investigation](README.md) for controlled examples, units, exclusions and reproduction commands.",
        ]
    )
    (output / "README.md").write_bytes((ROOT / "reference/README.md").read_bytes())
    (output / "RESULTS.md").write_text("\n".join(text) + "\n")
    (output / "focused.json").write_text(json.dumps(probes, allow_nan=False) + "\n")
    manifest = json.dumps(plain(meta), indent=2, allow_nan=False)
    (output / "manifest.json").write_text(manifest + "\n")
    np.savez_compressed(
        output / "comparison.npz",
        **grid,
        **{k: gridify(v) for k, v in fields.items()},
        manifest=manifest,
    )
    return meta["counts"]["unresolved"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4, help="parallel Octave interpreters")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Check all requested revisions are available before running Octave.
    for rev in REVISIONS.values():
        git("cat-file", "-e", rev + "^{commit}")
    with TemporaryDirectory(dir=args.output) as tmp:
        temp = Path(tmp).resolve()
        raw, observed, python = [temp / k for k in ("official.npz", "observed.npz", "python.npz")]
        official_sample(raw, args.jobs)
        official_sample(observed, args.jobs, observed=True)
        python_sample(python)
        probes = focused(temp, branches=True)
        unresolved = summarize(temp, raw, observed, python, probes)
        for name in ("comparison.npz", "manifest.json", "focused.json", "RESULTS.md", "README.md"):
            (temp / name).replace(args.output / name)
    if unresolved:
        raise SystemExit(f"{unresolved} unresolved grid cells; inspect the saved case ledger")
    print(f"Comparison complete in {args.output}")


if __name__ == "__main__":
    main()
