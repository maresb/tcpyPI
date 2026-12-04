# Repository Guidelines

Guidance for AI agents and human contributors working in this repo. (`CLAUDE.md` points here.)

## Project Structure & Module Organization
Core library in `src/tcpyPI/`:
- `pi.py` — the Bister and Emanuel (2002) PI algorithm: `pi()` (thin wrapper around the Numba-compiled `_pi_numba`), `cape()`, and the entropy inversion `solve_temperature_from_entropy()`. It is a port of `matlab_scripts/pc_min.m` and is written to be read side by side with it: the same variable names, the same order of operations, the same comment headings.
- `utilities.py` — thermodynamic helpers, unit and longitude conversions, PI efficiency and disequilibrium (`decompose_pi`).
- `analyses.py` — the PI log-decomposition (`log_decompose_pi`, `pi_log_decomposition`).
- `constants.py` — meteorological constants, including the deliberately modified `CL=2500`.
- `numba.py` — the `njit` wrapper. `TCPYPI_DISABLE_NUMBA=1` runs everything in pure Python (for coverage).

Sample workflow in `run_sample.py` (writes `data/raw_sample_output.nc` and `data/full_sample_output.nc`). Tests in `tests/`. Notebooks in `notebooks/`; figures in `figures/`; the MATLAB reference in `matlab_scripts/`.

## Build, Test, and Development Commands
- `pip install -e .` installs the package. Tests and development environments use pixi.
- Environments: `default`, `minimal`, `test-latest`, `test-xarray-latest`, `test-old`, `test-xarray-old` (`pixi info` lists them). The `old` environments pin the oldest supported versions (Python 3.7, numpy 1.19.5, numba 0.51.2) and exist for linux-64 and win-64 only.
  - `pixi run -e test-latest basic-tests` and `pixi run -e test-old basic-tests` — core suite and doctests.
  - `pixi run -e test-xarray-latest xarray-tests` and `pixi run -e test-xarray-old xarray-tests` — sample-output regression (`rtol=1e-13`).
- pytest runs with `--doctest-modules`, so it imports every `.py` file it finds. A script that reads data or does work at import time breaks collection: guard it with `if __name__ == "__main__":`, or exclude it from the test task as `run_sample.py` is.
- `python run_sample.py` regenerates the two output files. xarray needs netCDF4 or scipy to write netCDF; the pixi xarray environments have only h5netcdf, which is enough to read.

## Data Policy
- `data/sample_data.nc` holds MERRA-2 monthly means for 2004 on a global 2.5° grid with 31 pressure levels, plus the MATLAB reference outputs. The two output files repeat the inputs next to the results, so all three files are 73–78 MB.
- `.gitignore` ignores every `.nc` file outside `data/`. Do not add other large binaries.
- Regenerate the output files only when a change alters results, in the same commit as that change, from the unchanged `sample_data.nc`. Replacing the sample input is a separate change.
- `run_sample.py` passes the sample's `q` variable (g/kg) to `pi()` as the mixing ratio.

## Coding Style & Scientific Invariants
- Keep `pi.py` readable against `pc_min.m`. No formatter is configured; do not reformat existing code.
- **Never enable Numba `fastmath`.** The missing-value logic relies on IEEE NaN semantics (`NaN > 0` is False, NaN propagates through `min`/`max`).
- `pi()` expects SST and T in °C, MSL and P in hPa, and mixing ratio in g/kg. Profiles must be ordered from the lowest model level upward (decreasing pressure); `pi()` does not sort them.
- Output flag `IFL`: `1` success; `0` improper input; `2` no convergence; `3` missing data; `4` outflow undefined (`outflow_source="cape_env"` only). A flag other than 1 does not always set the other outputs to missing, so `IFL == 1` is the test for a valid result.
- Outputs are pinned: the `pi()` doctests, and `tests/test_run_sample.py` against the tracked output files at `rtol=1e-13`.

### Changes to the PI and CAPE kernels
`cape()`, `solve_temperature_from_entropy()` and `_pi_numba()` implement a published algorithm. Every change to them is one of two kinds, and a pull request contains only one kind.

- **Mechanical changes** (refactoring, performance, moving code) must leave every output bit-identical. Do not reorder or reassociate floating-point arithmetic. Show the identity on the tracked sample and on a wider set of soundings; the tracked output files must not need regenerating.
- **Scientific changes** alter a result or a flag on purpose. The pull request states which definition changes and why, keeps the arithmetic of every unaffected path unchanged, adds tests that fail before the change, regenerates the tracked outputs in the same commit, adds an entry to the revision history at the top of `pi.py`, and reports the effect on flags, convergence, VMAX, PMIN, TO and OTL for the tracked sample and for an independent set of soundings. The maintainer reviews the science before it is merged.

## Commit & Pull Request Guidelines
- Imperative commit summaries; one logical change per commit. Reference issues and pull requests; note any data or API change.
- Before pushing, run `basic-tests` in `test-latest` and `test-old`, and `xarray-tests` when touching `pi.py`, `run_sample.py` or `data/`.
- **Releases.** Versions come from git tags (hatch-vcs), so publishing a GitHub release is the version bump.
  - `release.yaml` runs from the tagged commit's copy of the workflow, so workflow fixes must be merged before tagging.
  - The PyPI upload runs only in `dgilford/tcpyPI` and waits for approval on the `release` environment.
  - Before approving, check that the version in the build log matches the tag. The `v1.4.2` tag reached PyPI as `1.4.1`.
  - `build-and-inspect-python-package` is pinned by commit SHA.
