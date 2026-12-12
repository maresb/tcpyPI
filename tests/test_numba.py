"""Pure-Python fallback, Numba compilation and disk-cache invalidation."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fixtures import solve_all_fixtures
from tcpyPI import PotentialIntensityStatus as Status
from tcpyPI._numba import NUMBA_DISABLED, _kernel_source_digest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_python(code: str, env: dict[str, str]) -> str:
    """Run ``code`` in a fresh interpreter and return its stripped stdout."""
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    )
    return proc.stdout.strip()


def test_numba_disabled_pure_python_fallback_parity():
    """TCPYPI_DISABLE_NUMBA=1 reproduces all 13 fixtures under two option sets to 1e-14."""
    expected = solve_all_fixtures()
    env = os.environ.copy()
    env["TCPYPI_DISABLE_NUMBA"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT / 'tests'}"
    code = (
        "import json; from fixtures import solve_all_fixtures; "
        "from tcpyPI._numba import NUMBA_DISABLED; assert NUMBA_DISABLED; "
        "print(json.dumps(solve_all_fixtures()))"
    )
    actual = json.loads(_run_python(code, env))
    assert len(actual) == len(expected)
    for exp, act in zip(expected, actual, strict=True):
        row = (exp["opt_idx"], exp["name"])
        assert (act["opt_idx"], act["name"]) == row
        for key in ("status", "evaluations", "multiple_equilibria"):
            assert act[key] == exp[key], (row, key)
        for key in ("vmax", "pmin", "t_outflow", "p_outflow", "p_rmw"):
            ev, av = float(exp[key]), float(act[key])  # type: ignore[arg-type]
            if math.isnan(ev):
                assert math.isnan(av), (row, key)
            else:
                assert math.isclose(av, ev, rel_tol=1e-14, abs_tol=0.0), (row, key)


def test_numba_disable_jit_runs_the_pure_python_kernels():
    """Numba's own ``NUMBA_DISABLE_JIT=1`` leaves no dispatcher to cache; import must still work."""
    env = os.environ.copy()
    env.pop("TCPYPI_DISABLE_NUMBA", None)
    env["NUMBA_DISABLE_JIT"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT / 'tests'}"
    code = "from tcpyPI._numba import NUMBA_DISABLED; assert NUMBA_DISABLED; " + CACHE_PROBE
    assert _run_python(code, env) == str(int(Status.OK))


def _set_tree_mode(root_dir: Path, dir_mode: int, file_mode: int) -> None:
    """chmod a tree: top-down when granting write permission, bottom-up when revoking it."""
    paths = [root_dir, *sorted(root_dir.rglob("*"))]
    for path in paths if dir_mode & 0o200 else reversed(paths):
        path.chmod(dir_mode if path.is_dir() else file_mode)


CACHE_PROBE = """
import sys
import tcpyPI
from fixtures import SOUNDING_FIXTURES
from tcpyPI._numba import _ADAPTER_SOURCES
fx = SOUNDING_FIXTURES["example"]
r = tcpyPI.potential_intensity(sst=fx.sst, msl=fx.msl, p=fx.p, t=fx.t, mixing_ratio=fx.r)
for source in _ADAPTER_SOURCES:
    assert "tcpyPI." + source.removesuffix(".py") not in sys.modules
print(int(r.status))
"""
IMPORT_RACE = """\
import importlib, threading, numba
before = numba.config.CACHE_DIR
bar = threading.Barrier(3)
errs = []
def _imp(mod):
    try:
        bar.wait()
        m = importlib.import_module(mod)
        if mod == 'ext_numba_user':
            assert m.add1(2.0) == 3.0
        assert numba.config.CACHE_DIR == before
    except BaseException as exc:
        errs.append(repr(exc))
mods = ('tcpyPI.legacy', 'ext_tcpypi_user', 'ext_numba_user')
ts = [threading.Thread(target=_imp, args=(mod,)) for mod in mods]
for t in ts: t.start()
for t in ts: t.join()
assert not errs, errs
assert numba.config.CACHE_DIR == before
print('OK')
"""


def test_cache_key_tracks_kernel_dependencies_and_ignores_adapter_edits(tmp_path):
    """Changing plot colors or CF names should leave compiled pressure kernels usable."""
    for name in ("_batch.py", "parcel.py", "status.py", "plotting.py", "_xarray_fields.py"):
        (tmp_path / name).write_text("original")
    baseline = _kernel_source_digest(tmp_path)
    for name in ("plotting.py", "_xarray_fields.py"):
        (tmp_path / name).write_text("updated")
    assert _kernel_source_digest(tmp_path) == baseline

    # _batch calls through parcel into helpers. Additions default to being dependencies.
    for name in ("parcel.py", "status.py", "new_helper.py"):
        (tmp_path / name).write_text("updated")
        changed = _kernel_source_digest(tmp_path)
        assert changed != baseline
        baseline = changed


def test_numba_cross_module_source_edit_invalidates_cache(tmp_path):
    """A cross-module source edit invalidates every per-dispatcher cache location.

    Covers a writable in-tree cache, an explicit NUMBA_CACHE_DIR and a read-only install (per-user
    cache), plus a concurrent-import race that must never mutate ``numba.config.CACHE_DIR``.
    """
    if NUMBA_DISABLED:
        pytest.skip("Numba JIT disabled via TCPYPI_DISABLE_NUMBA=1.")

    pkg_root, ro_root = tmp_path / "pkg", tmp_path / "ro_pkg"
    # Other test workers write byte-code into the live __pycache__ while this copy runs.
    skip_pycache = shutil.ignore_patterns("__pycache__")
    for root in (pkg_root, ro_root):
        shutil.copytree(REPO_ROOT / "src" / "tcpyPI", root / "tcpyPI", ignore=skip_pycache)
    # A legacy in-tree nbcache-* directory must be pruned on import.
    legacy_nb = pkg_root / "tcpyPI" / "__pycache__" / "nbcache-deadbeef"
    legacy_nb.mkdir(parents=True)
    nb_cache, xdg_cache, fake_home = (tmp_path / d for d in ("nbcache", "xdg_cache", "home"))
    for cache_dir in (nb_cache, xdg_cache, fake_home):
        cache_dir.mkdir()

    base_env = os.environ.copy()
    for var in ("TCPYPI_DISABLE_NUMBA", "TCPYPI_DISABLE_NUMBA_CACHE", "NUMBA_CACHE_DIR"):
        base_env.pop(var, None)
    base_env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{REPO_ROOT / 'tests'}"
    env_shared = {**base_env, "NUMBA_CACHE_DIR": str(nb_cache)}
    env_ro = {
        **base_env,
        "PYTHONPATH": f"{ro_root}{os.pathsep}{REPO_ROOT / 'tests'}",
        "XDG_CACHE_HOME": str(xdg_cache),
        "HOME": str(fake_home),
    }
    envs = {"in-tree": base_env, "NUMBA_CACHE_DIR": env_shared}
    target = "if ev_j >= pj or _has_unphysical_supersaturation(tj, rj, pj, ev_j, thermo):"

    def assert_probe_status(expected: Status) -> None:
        for install, env in envs.items():
            assert int(_run_python(CACHE_PROBE, env)) == int(expected), install

    try:
        _set_tree_mode(ro_root / "tcpyPI", 0o555, 0o444)
        # Windows os.chmod does not revoke directory write permission (and POSIX root bypasses
        # mode bits); only assert the read-only fallback when the tree is genuinely non-writable.
        ro_enforced = not os.access(ro_root / "tcpyPI", os.W_OK)
        if ro_enforced:
            envs["read-only"] = env_ro

        # 1. Populate the in-tree, NUMBA_CACHE_DIR and (if enforced) per-user caches.
        assert_probe_status(Status.OK)
        assert not legacy_nb.exists()
        assert len(list((pkg_root / "tcpyPI" / "__pycache__").glob("*.nbi"))) > 0
        assert len(list(nb_cache.rglob("*.nbi"))) > 0
        if ro_enforced:
            user_nbis = list(xdg_cache.rglob("*.nbi")) + list(fake_home.rglob("*.nbi"))
            assert len(user_nbis) > 0

        # 2. Edit parcel.py alone (leaving _batch.py untouched) and re-run.
        for root in (pkg_root, ro_root) if ro_enforced else (pkg_root,):
            if root is ro_root:
                _set_tree_mode(ro_root / "tcpyPI", 0o755, 0o644)
            parcel_copy = root / "tcpyPI" / "parcel.py"
            src_txt = parcel_copy.read_text(encoding="utf-8")
            assert target in src_txt
            parcel_copy.write_text(src_txt.replace(target, "if True:"), encoding="utf-8")
            if root is ro_root:
                _set_tree_mode(ro_root / "tcpyPI", 0o555, 0o444)
        assert_probe_status(Status.UNPHYSICAL_INPUT)

        # 3. Concurrent kernel-defining imports must never mutate the global numba.config.CACHE_DIR.
        # The second tcpyPI kernel module lives outside the package: CPython 3.12 raises
        # _DeadlockError when a thread imports a submodule that the package __init__ also imports
        # while another thread is importing the package.
        ext_dir = tmp_path / "ext_pkg"
        ext_dir.mkdir()
        (ext_dir / "ext_numba_user.py").write_text(
            "import numba\n\n@numba.njit(cache=True)\ndef add1(x):\n    return x + 1.0\n",
            encoding="utf-8",
        )
        (ext_dir / "ext_tcpypi_user.py").write_text(
            "import tcpyPI\nfrom tcpyPI.numba import njit\n\n"
            "@njit\ndef add2(x):\n    return x + 2.0\n",
            encoding="utf-8",
        )
        race_path = f"{ext_dir}{os.pathsep}{env_shared['PYTHONPATH']}"
        assert _run_python(IMPORT_RACE, {**env_shared, "PYTHONPATH": race_path}) == "OK"
        assert len(list(nb_cache.rglob("ext_numba_user.add1*.nbi"))) == 1
    finally:
        _set_tree_mode(ro_root / "tcpyPI", 0o755, 0o644)
