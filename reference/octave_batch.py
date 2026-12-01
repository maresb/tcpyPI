"""Binary64 transport for the unmodified pcmin interface."""

import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "matlab_scripts" / "pcmin.m"
DIGEST = "b1ad9f87d25d432ad4e2abd14682f130d7c09d4e750e3347e8dd99adce448940"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interpreter():
    # Pixi environments may be relocated or stored outside .pixi/envs.
    # Ask the activated Octave environment for its actual executable and prefix.
    cmd = [
        "pixi",
        "run",
        "--locked",
        "-e",
        "octave",
        "sh",
        "-c",
        'command -v octave-cli && echo "$OCTAVE_HOME"',
    ]
    result = subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True, timeout=180)
    exe, prefix = result.stdout.strip().splitlines()
    return exe, dict(os.environ, OCTAVE_HOME=prefix, OPENBLAS_NUM_THREADS="1")


def evaluate(profiles, jobs=1, source=REFERENCE, extra=0):
    """Return one native [PMIN, VMAX, TO, IFL] row per input, in order."""
    if digest(REFERENCE) != DIGEST:
        raise ValueError("MIT pcmin.m checksum mismatch")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    count, width = profiles.shape
    levels, remainder = divmod(width - 2, 3)
    if remainder or levels < 3 or not count:
        raise ValueError("expected SST, MSL and three equal-length sounding vectors")
    exe, env = interpreter()

    def batch(start):
        block = profiles[start : start + 256]
        with TemporaryDirectory() as temp:
            inp, out = Path(temp) / "in.bin", Path(temp) / "out.bin"
            block.astype("<f8", copy=False).tofile(inp)
            cmd = [
                exe,
                "-qf",
                str(ROOT / "reference/run_batch.m"),
                str(source.parent),
                str(levels),
                str(inp),
                str(out),
                source.stem,
                str(extra),
            ]
            try:
                subprocess.run(
                    cmd,
                    check=True,
                    env=env,
                    cwd=temp,
                    timeout=600,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"Octave failed on rows {start}:{start + len(block)}: {exc.stderr}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Octave timed out on rows {start}:{start + len(block)}"
                ) from exc
            return np.fromfile(out, dtype="<f8").reshape(len(block), 4 + extra)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return np.concatenate(list(pool.map(batch, range(0, count, 256))))
