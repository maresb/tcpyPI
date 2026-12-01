"""Load exact Python revisions and controlled PI-loop variations in isolation."""

import importlib
import subprocess
import sys
from pathlib import Path

from octave_batch import ROOT

REVISIONS = {
    "release": "1446243958139468b3de66bff10e1eee1cceefdf",
    "main": "a427c9669a1d6f459caf1b8b9d7ecad8a14cdbeb",
    "max_work": "335f6e1966b6b1fc9a0ce1b895dade3885fb66f8",
    "first_layer": "c6fa9930476f64e052d706d72c285ed8eb5c7a45",
    "log_pressure": "095c7b3a9d549739c7dc00d4e49b6b3c9a1b911b",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"source audit failed at {old!r}")
    return code.replace(old, new)


def load_revision(directory, name):
    """Use native sources; only diagnostics named stop_02 and matched edit PI."""
    revision = REVISIONS["main" if name in ("stop_02", "matched") else name]
    # A full run loads each revision in two separate temporary directories.
    # Give each package its own module-cache entry and source path.
    package = Path(directory) / f"study_{Path(directory).name}_{name}"
    package.mkdir()
    for path in git("ls-tree", "-r", "--name-only", revision, "src/tcpyPI").decode().splitlines():
        content = git("show", f"{revision}:{path}")
        if path.endswith("/pi.py") and name in ("stop_02", "matched"):
            code = replace_once(
                content.decode(), "np.abs(PNEW-PMOLD) > 0.5", "np.abs(PNEW-PMOLD) > 0.2"
            )
            if name == "matched":
                # pcmin uses rounded epsilon only in the outer PI loop.
                for old, new in [
                    (
                        "constants.EPS*R[NK]*MSL/(PP*(constants.EPS+R[NK])",
                        "0.622*R[NK]*MSL/(PP*(0.622+R[NK])",
                    ),
                    ("RP=utilities.rv(ES0,PP)", "RP=0.622*ES0/(PP-ES0)"),
                    ("utilities.Trho(T[NK],R[NK],R[NK])", "T[NK]*(1.+R[NK]/0.622)/(1.+R[NK])"),
                    ("utilities.Trho(SSTK,RS0,RS0)", "SSTK*(1.+RS0/0.622)/(1.+RS0)"),
                ]:
                    code = replace_once(code, old, new)
            content = code.encode()
        (package / Path(path).name).write_bytes(content)
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module(package.name + ".pi")
    finally:
        sys.path.pop(0)
