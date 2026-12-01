"""Measure as-shipped and controlled PI calls on all tracked grid cells."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from octave_batch import ROOT, digest
from revisions import load_revision
from sample import load_sample


def unpack(row):
    p, t, r = np.split(row[2:], 3)
    return row[0], row[1], p, t, r


def matched_ptop(p):
    # Python slices *before* its nearest level; pcmin keeps every P > 59.
    return p[np.flatnonzero(p <= 59)[0]]


def python_sample(output):
    sample = ROOT / "data/sample_data.nc"
    grid, profiles = load_sample(sample)
    levels = (profiles.shape[1] - 2) // 3
    cutoff = matched_ptop(profiles[0, 2 : 2 + levels])
    results = {}
    with TemporaryDirectory() as temp:
        for name in ("release", "main", "stop_02", "matched"):
            model = load_revision(temp, name)
            options = {"ptop": cutoff} if name == "matched" else {}
            # The public wrapper has the same conversion and return ordering
            # as _pi_numba. Use its normal entry point for each revision.
            results[name] = np.array([model.pi(*unpack(row), **options) for row in profiles])
            print(f"completed {name}", flush=True)
    np.savez_compressed(output, **grid, **results, sample=digest(sample))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    python_sample(parser.parse_args().output)
