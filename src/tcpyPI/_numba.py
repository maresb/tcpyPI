"""Numba JIT compilation wrapper with pure-Python fallback for debugging and coverage.

Set ``TCPYPI_DISABLE_NUMBA=1`` before importing ``tcpyPI`` to execute all kernels
as plain Python functions (Numba's own ``NUMBA_DISABLE_JIT=1`` has the same effect), or
``TCPYPI_DISABLE_NUMBA_CACHE=1`` to disable on-disk Numba caching during development.
``fastmath`` is strictly prohibited because missing-value and status logic relies on
IEEE 754 NaN semantics.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

F = TypeVar("F", bound=Callable[..., Any])


def _cast_python_scalars(value: Any) -> Any:
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, tuple):
        if hasattr(value, "_fields"):
            return type(value)(*(_cast_python_scalars(v) for v in value))
        return tuple(_cast_python_scalars(v) for v in value)
    return value


def noop_njit(*args: Any, **kwargs: Any) -> Any:
    """Pure-Python decorator standing in for ``numba.njit`` when Numba is disabled."""
    if kwargs.get("fastmath"):
        raise ValueError("fastmath is prohibited in tcpyPI kernels.")

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*f_args: Any, **f_kwargs: Any) -> Any:
            return _cast_python_scalars(func(*f_args, **f_kwargs))

        return wrapper  # type: ignore[return-value]

    if len(args) == 1 and callable(args[0]) and not kwargs:
        return decorator(args[0])
    return decorator


# These front ends call the kernels. The kernels never import them.
# Include new modules by default so a new transitive dependency is safe.
_ADAPTER_SOURCES = frozenset(
    {
        "plotting.py",
        "_plot_data.py",
        "xarray.py",
        "_xarray_fields.py",
        "_xarray_grid.py",
        "_xarray_units.py",
    }
)


def _kernel_source_digest(pkg_dir: Path) -> str:
    """Invalidate cached callers when a kernel or any of its dependencies changes."""
    hasher = hashlib.blake2b(digest_size=8)
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel = py_file.relative_to(pkg_dir).as_posix()
        if rel in _ADAPTER_SOURCES:
            continue
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(py_file.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _prune_legacy_intree_nbcache_dirs() -> None:
    """Remove legacy ``nbcache-*`` subdirectories inside ``tcpyPI/__pycache__`` if writable."""
    pycache_dir = Path(__file__).resolve().parent / "__pycache__"
    if not pycache_dir.is_dir():
        return
    for old_dir in pycache_dir.glob("nbcache-*"):
        shutil.rmtree(old_dir, ignore_errors=True)


def _numba_disabled() -> bool:
    """Whether the kernels run as plain Python: our switch, or Numba's ``NUMBA_DISABLE_JIT``."""
    if os.getenv("TCPYPI_DISABLE_NUMBA") == "1":
        return True
    import numba

    # With its JIT disabled, numba.njit returns the function itself: there is no dispatcher.
    return bool(getattr(numba.config, "DISABLE_JIT", False))


NUMBA_DISABLED: bool = _numba_disabled()
NUMBA_CACHE_DISABLED: bool = os.getenv("TCPYPI_DISABLE_NUMBA_CACHE") == "1"
prange: Any

if NUMBA_DISABLED:
    njit = noop_njit
    prange = range
else:
    import numba as _nb
    from numba.core.caching import FunctionCache as _FunctionCache

    _prune_legacy_intree_nbcache_dirs()
    _KERNEL_SOURCE_DIGEST: str = _kernel_source_digest(Path(__file__).resolve().parent)

    def _attach_package_stamped_cache(disp: Any) -> Any:
        """Attach a ``FunctionCache`` stamped with ``_KERNEL_SOURCE_DIGEST`` to ``disp``.

        Constructing ``disp`` with ``cache=False`` and attaching a per-dispatcher
        ``FunctionCache`` avoids mutating process-wide ``numba.config.CACHE_DIR``
        (staying thread-safe across concurrent imports and leaving external Numba
        callers untouched). Numba's locator chain handles ``NUMBA_CACHE_DIR``,
        writable in-tree ``__pycache__``, and read-only installations falling back
        to the user-wide cache, while embedding ``_KERNEL_SOURCE_DIGEST`` into
        ``_source_stamp`` guarantees cross-module edits invalidate cached overloads
        in every location. If no writable cache location exists, ``disp._cache``
        remains ``NullCache()`` rather than serving un-stamped cached code.
        """
        try:
            cache: Any = _FunctionCache(disp.py_func)
            cache._cache_file._source_stamp = (
                cache._cache_file._source_stamp,
                _KERNEL_SOURCE_DIGEST,
            )
            disp._cache = cache
        except (RuntimeError, OSError):
            pass
        return disp

    def njit(*args: Any, **kwargs: Any) -> Any:
        """Compile with package-stamped caching and ``nogil=True``; forbid ``fastmath``."""
        if kwargs.get("fastmath"):
            raise ValueError("fastmath is prohibited in tcpyPI kernels.")
        default_cache = not NUMBA_CACHE_DISABLED
        if len(args) == 1 and callable(args[0]) and not kwargs:
            disp = _nb.njit(cache=False, nogil=True)(args[0])
            return _attach_package_stamped_cache(disp) if default_cache else disp

        want_cache = bool(kwargs.pop("cache", default_cache)) and not NUMBA_CACHE_DISABLED
        kwargs["cache"] = False
        if not kwargs.get("parallel", False):
            kwargs.setdefault("nogil", True)
        raw_dec = _nb.njit(*args, **kwargs)

        def _decorator(func: Any) -> Any:
            disp = raw_dec(func)
            return _attach_package_stamped_cache(disp) if want_cache else disp

        return _decorator

    prange = _nb.prange
