"""Read the tracked monthly MERRA2 grid without modifying historical data."""

from pathlib import Path

import numpy as np
import xarray as xr


def load_sample(path):
    with xr.open_dataset(path, engine="h5netcdf") as data:
        dims = ("month", "lat", "lon")
        grid = {name: data[name].values for name in dims}
        pressure = data.p.values
        scalars = [data[k].transpose(*dims).values.ravel() for k in ("sst", "msl")]
        t, r = [data[k].transpose(*dims, "p").values.reshape(-1, len(pressure)) for k in ("t", "q")]
        profiles = np.column_stack((*scalars, np.broadcast_to(pressure, t.shape), t, r))
    return grid, profiles


def official_sample(output, jobs):
    from octave_batch import REFERENCE, digest, evaluate

    sample = Path(__file__).resolve().parents[1] / "data/sample_data.nc"
    grid, profiles = load_sample(sample)
    # Land has identical NaN payloads. Execute a representative and fan its
    # actual return values back out to every corresponding grid cell.
    levels = (profiles.shape[1] - 2) // 3
    masked = np.isnan(profiles[:, :2]).all(axis=1) & np.isnan(profiles[:, 2 + levels :]).all(axis=1)
    assert np.all(profiles[masked, 2 : 2 + levels] == profiles[0, 2 : 2 + levels])
    evaluate_rows = ~masked
    if masked.any():
        evaluate_rows[np.flatnonzero(masked)[0]] = True
    results = np.empty((len(profiles), 4))
    results[evaluate_rows] = evaluate(profiles[evaluate_rows], jobs=jobs)
    if masked.any():
        results[masked] = results[np.flatnonzero(masked)[0]]
    np.savez_compressed(
        output, **grid, official=results, source=digest(REFERENCE), sample=digest(sample)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    official_sample(args.output, args.jobs)
