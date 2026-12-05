"""tcpyPI: Tropical cyclone potential intensity calculations in Python (Bister & Emanuel 2002)."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from . import (
    analyses,
    constants,
    diagnostics,
    parcel,
    solvers,
    status,
    thermodynamics,
    utilities,
)
from ._potential_intensity import PIDiagnostics, PIOptions, PIResult, potential_intensity
from .analyses import log_decompose_pi, pi_log_decomposition
from .constants import EMANUEL_THERMO, PHYSICAL_THERMO, ThermoConstants, make_thermo_constants
from .diagnostics import LogDecomposition, decompose_pi_log, disequilibrium, efficiency
from .legacy import cape, pi
from .parcel import CAPEResult, lift_parcel
from .status import CAPEStatus, PIStatus, cf_status_attrs, summarize_status_counts

if TYPE_CHECKING:
    from . import xarray as xarray

try:
    __version__ = version("tcpyPI")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = [
    "CAPEResult",
    "CAPEStatus",
    "EMANUEL_THERMO",
    "LogDecomposition",
    "PHYSICAL_THERMO",
    "PIDiagnostics",
    "PIOptions",
    "PIResult",
    "PIStatus",
    "ThermoConstants",
    "__version__",
    "analyses",
    "cape",
    "cf_status_attrs",
    "constants",
    "decompose_pi_log",
    "diagnostics",
    "disequilibrium",
    "efficiency",
    "lift_parcel",
    "log_decompose_pi",
    "make_thermo_constants",
    "parcel",
    "pi",
    "pi_log_decomposition",
    "potential_intensity",
    "solvers",
    "status",
    "summarize_status_counts",
    "thermodynamics",
    "utilities",
    "xarray",
]


def __getattr__(name: str) -> Any:
    if name == "xarray":
        return importlib.import_module(".xarray", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
