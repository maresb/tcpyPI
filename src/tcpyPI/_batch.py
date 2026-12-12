"""Numba-compiled single-column solver and tiled-parallel batch kernels for potential intensity.

``solve_pi_column`` finds the eyewall fixed point ``G(p) = p`` of Bister & Emanuel (2002):
``_column.predict_root`` locates one equilibrium and ``_equilibria.is_only_equilibrium`` proves it
unique. The rare column for which that proof fails is swept for its highest and lowest
equilibrium instead.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ._bounds import launch_pressure_cap
from ._column import (
    _DISTINCT_ROOT_SEP_PA,
    ColumnSolution,
    KernelOptions,
    SearchOutcome,
    _failed_column,
    _finalize_equilibrium,
    evaluate_point,
    make_column_context,
    predict_root,
)
from ._equilibria import highest_equilibrium, is_only_equilibrium, lowest_equilibrium
from ._numba import njit, prange
from .constants import ThermoConstants
from .parcel import prepare_sounding
from .status import (
    STATUS_COLD_SST,
    STATUS_HYPERCANE_NO_EQUILIBRIUM,
    STATUS_MISSING_PRESSURE,
    STATUS_MISSING_SST,
    STATUS_OK,
    STATUS_UNPHYSICAL_INPUT,
    TIER_NOT_RUN,
    TIER_ORDINARY,
)

# 64 columns * 1 byte (uint8 status) == 64 bytes (one CPU cache line), preventing false sharing.
_TILE_COLS: int = 64
_MAX_WORKERS: int = 192

# --- Physical sanity bounds for column SST (kelvin) ---
_MIN_VALID_SST_K: float = 100.0
_MAX_VALID_SST_K: float = 373.15


class BatchInputs(NamedTuple):
    """Flattened C-contiguous column inputs of the batch kernels (``n_cols`` leading axis)."""

    sst: np.ndarray
    msl: np.ndarray
    p: np.ndarray  # (1, nlev) when every column shares one pressure grid, else (n_cols, nlev)
    t: np.ndarray
    r: np.ndarray
    shared_log_p: np.ndarray  # log of the shared grid; empty when pressure is per-column


class BatchOutputs(NamedTuple):
    """Preallocated per-column outputs; the diagnostic arrays are empty unless requested."""

    vmax: np.ndarray
    pmin: np.ndarray
    t_outflow: np.ndarray
    p_outflow: np.ndarray
    status: np.ndarray  # uint8
    p_rmw: np.ndarray
    cape_star: np.ndarray
    cape_boundary: np.ndarray
    cape_ambient: np.ndarray
    residual: np.ndarray
    evaluations: np.ndarray  # int32
    multiple_equilibria: np.ndarray  # bool
    solver_tier: np.ndarray  # int8


@njit
def solve_pi_column(
    sst: float,
    p_msl: float,
    p: np.ndarray,
    T: np.ndarray,
    R: np.ndarray,
    opts: KernelOptions,
    thermo: ThermoConstants,
    shared_log_p: np.ndarray,
    use_shared_p: bool,
) -> ColumnSolution:
    """Solve Bister & Emanuel (2002) potential intensity for one SI sounding column."""
    if math.isnan(sst):
        return _failed_column(STATUS_MISSING_SST, 0, TIER_NOT_RUN)
    if not math.isnan(opts.sst_min) and _MIN_VALID_SST_K < sst <= opts.sst_min:
        return _failed_column(STATUS_COLD_SST, 0, TIER_NOT_RUN)
    if math.isnan(p_msl):
        return _failed_column(STATUS_MISSING_PRESSURE, 0, TIER_NOT_RUN)

    env, prep_code = prepare_sounding(
        p,
        T,
        R,
        opts.p_top,
        opts.skip_subsurface_nans,
        opts.zero_missing_upper_humidity,
        thermo,
        shared_log_p,
        use_shared_p,
    )
    if prep_code != STATUS_OK:
        return _failed_column(prep_code, 0, TIER_NOT_RUN)
    if not math.isfinite(sst) or sst <= _MIN_VALID_SST_K or sst >= _MAX_VALID_SST_K:
        return _failed_column(STATUS_UNPHYSICAL_INPUT, 0, TIER_NOT_RUN)
    if not math.isfinite(p_msl) or p_msl <= 0.0:
        return _failed_column(STATUS_UNPHYSICAL_INPUT, 0, TIER_NOT_RUN)
    ctx, ctx_status = make_column_context(sst, p_msl, env, opts, thermo)
    if ctx_status != STATUS_OK:
        return _failed_column(ctx_status, 0, TIER_NOT_RUN)

    surface = evaluate_point(p_msl, ctx)
    if not surface.state.ok:
        return _failed_column(surface.state.failure_status, 1, TIER_ORDINARY)

    # Common case. Predict an equilibrium and prove it is the only one.
    candidate = predict_root(surface, ctx)
    evals = 1 + candidate.evaluations
    if candidate.outcome == SearchOutcome.FAILED:
        return _failed_column(candidate.failure_status, evals, candidate.tier)

    p_pos, p_neg = ctx.p_floor, ctx.p_msl  # F > 0 below p_pos, F < 0 above p_neg
    if candidate.outcome == SearchOutcome.FOUND and not candidate.root.is_jump:
        proved, p_pos, p_neg, tier = is_only_equilibrium(candidate.root.p_rmw, surface.f, ctx)
        if proved:
            return _finalize_equilibrium(candidate.root, ctx, evals, False, tier)

    # Only the exhaustive upper search can rule out all equilibria.
    upper = highest_equilibrium(surface, p_neg, candidate, ctx)
    evals += upper.evaluations
    tier = upper.tier
    if upper.outcome == SearchOutcome.FAILED:
        return _failed_column(upper.failure_status, evals, tier)
    if upper.outcome == SearchOutcome.EXHAUSTED:
        return _failed_column(STATUS_HYPERCANE_NO_EQUILIBRIUM, evals, tier)

    selected = upper.root
    multiple = False
    limit = min(selected.p_rmw - _DISTINCT_ROOT_SEP_PA, launch_pressure_cap(env, opts))
    if limit > p_pos:
        lower = lowest_equilibrium(p_pos, limit, candidate, ctx)
        tier = max(tier, lower.tier)
        evals += lower.evaluations
        if lower.outcome == SearchOutcome.FAILED:
            return _failed_column(lower.failure_status, evals, tier)
        multiple = lower.outcome == SearchOutcome.FOUND
        if multiple and opts.prefer_lower_equilibrium:
            selected = lower.root

    return _finalize_equilibrium(selected, ctx, evals, multiple, tier)


@njit
def _solve_and_store(
    i: int,
    inp: BatchInputs,
    opts: KernelOptions,
    thermo: ThermoConstants,
    record_diag: bool,
    out: BatchOutputs,
) -> None:
    shared = len(inp.shared_log_p) > 0
    sol = solve_pi_column(
        inp.sst[i],
        inp.msl[i],
        inp.p[0] if shared else inp.p[i],
        inp.t[i],
        inp.r[i],
        opts,
        thermo,
        inp.shared_log_p,
        shared,
    )
    out.vmax[i] = sol.vmax
    out.pmin[i] = sol.pmin
    out.t_outflow[i] = sol.t_outflow
    out.p_outflow[i] = sol.p_outflow
    out.status[i] = np.uint8(sol.status)
    if record_diag:
        out.p_rmw[i] = sol.p_rmw
        out.cape_star[i] = sol.cape_star
        out.cape_boundary[i] = sol.cape_boundary
        out.cape_ambient[i] = sol.cape_ambient
        out.residual[i] = sol.residual
        out.evaluations[i] = np.int32(sol.evaluations)
        out.multiple_equilibria[i] = sol.multiple_equilibria
        out.solver_tier[i] = sol.solver_tier


@njit
def solve_pi_batch_serial(
    inp: BatchInputs,
    opts: KernelOptions,
    thermo: ThermoConstants,
    record_diag: bool,
    out: BatchOutputs,
) -> None:
    """GIL-released serial batch kernel (safe inside Dask worker threads)."""
    for i in range(len(inp.sst)):
        _solve_and_store(i, inp, opts, thermo, record_diag, out)


@njit(parallel=True)
def solve_pi_batch_parallel(
    inp: BatchInputs,
    opts: KernelOptions,
    thermo: ThermoConstants,
    record_diag: bool,
    out: BatchOutputs,
) -> None:
    """Cyclic 64-column tiled OpenMP parallel batch kernel for multi-core execution."""
    n_cols = len(inp.sst)
    n_tiles = (n_cols + _TILE_COLS - 1) // _TILE_COLS
    n_workers = min(n_tiles, _MAX_WORKERS)
    for worker in prange(n_workers):
        for tile in range(worker, n_tiles, n_workers):
            for i in range(tile * _TILE_COLS, min((tile + 1) * _TILE_COLS, n_cols)):
                _solve_and_store(i, inp, opts, thermo, record_diag, out)
