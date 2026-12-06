"""Numba-compiled single-column and tiled-parallel batch solvers for potential intensity."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ._numba import njit, prange
from .constants import ThermoConstants
from .parcel import (
    Environment,
    equilibrate_parcel_launch,
    integrate_layer_buoyancy,
    lift_parcel_prepared,
    prepare_sounding,
    step_parcel_level,
)
from .solvers import chandrupatla_next_t
from .status import (
    PARCEL_FAILURE_MIN,
    PARCEL_MISSING_DATA,
    PARCEL_NO_BUOYANCY,
    PARCEL_SOLVER_NONCONVERGENCE,
    PARCEL_TOP_TRUNCATED,
    STATUS_COLD_SST,
    STATUS_HYPERCANE_NO_EQUILIBRIUM,
    STATUS_MISSING_HUMIDITY,
    STATUS_MISSING_PRESSURE,
    STATUS_MISSING_SST,
    STATUS_OK,
    STATUS_OK_MULTIPLE_EQUILIBRIA,
    STATUS_OK_OUTFLOW_AMBIGUOUS,
    STATUS_OK_TOP_TRUNCATED,
    STATUS_SOLVER_NONCONVERGENCE,
    STATUS_UNPHYSICAL_INPUT,
    STATUS_ZERO_NO_BUOYANCY,
    STATUS_ZERO_SUBCRITICAL,
)
from .thermodynamics import (
    density_temperature,
    mixing_ratio,
    saturation_vapor_pressure,
    total_entropy,
    vapor_pressure,
)

# 64 columns * 1 byte (uint8 status) == 64 bytes (one CPU cache line), preventing false sharing.
_TILE_COLS: int = 64
_MAX_WORKERS: int = 192

# --- Physical sanity bounds for column SST (kelvin) ---
_MIN_VALID_SST_K: float = 100.0
_MAX_VALID_SST_K: float = 373.15

# --- Eyewall fixed-point solver constants (pressures in Pa) ---
# Safety margin above max(e_s(SST), e_v) so mixing_ratio(e, p) stays strictly finite.
_VAPOR_POLE_MARGIN: float = 1.02
# Safety margin above the highest retained sounding level so launch retains >= 2 levels.
_SOUNDING_TOP_MARGIN: float = 1.001
# Initial Tarski-safe Picard step G(p_msl) = p_msl + 1.0 * F(p_msl) (never overshoots when G' >= 0).
_INITIAL_STEP_GAIN: float = 1.0
# Largest single-step pressure drop allowed on the initial trial from p_msl.
_MAX_INITIAL_STEP_RATIO: float = 0.85
# Over-relaxed secant step factor while F(p) is rising toward zero.
_SECANT_STEP_GAIN: float = 1.25
# Per-step pressure ratio clamp [min_ratio, max_ratio] during top-down bracketing.
_BRACKET_STEP_MAX_RATIO: float = 0.95
_BRACKET_STEP_MIN_RATIO: float = 0.78
# Geometric step ratio used to continue downward past a negative local peak.
_POST_PEAK_STEP_RATIO: float = 0.88
# Golden-section peak-search stopping width (1e-3 Pa resolves ultra-narrow critical humps).
_PEAK_SEARCH_TOL_PA: float = 1e-3
_MAX_PEAK_SEARCH_ITERS: int = 36
# Maximum top-down bracket steps down to p_floor.
_MAX_BRACKET_STEPS: int = 80
# Chandrupatla bracket convergence tolerance (1e-8 Pa == 1e-10 hPa, near float64 precision).
_ROOT_TOL_PA: float = 1e-8
# Maximum acceptable bracket width if float64 ULP stagnation stops iteration early.
_MAX_CONVERGED_WIDTH_PA: float = 1e-4
_MAX_ROOT_ITERS: int = 60
# Residual threshold distinguishing a continuous root from a discontinuous T_outflow jump.
_JUMP_RESIDUAL_TOL_PA: float = 1e-2
# Fallback log-pressure shift threshold catching same-step plume nucleation + merger.
_LARGE_JUMP_LOG_P: float = 0.70
_MAX_JUMP_BISECT_ITERS: int = 18
_JUMP_BISECT_TOL_PA: float = 0.1
# --- Local Maxwell outflow-jump screen constants (see _needs_local_jump_probe docstring) ---
# Minimum cooling (K) above the upper-root outflow needed for a distinct colder outflow branch.
_LOCAL_PROBE_MIN_COOLING_K: float = 0.02
# Conservative safety factor (> 1) on d(T_rho*)/ds and (SST - T_cand) when lower-bounding the
# parcel entropy gain ds_req needed to overcome negative buoyancy or tie CAPE*(p_upper).
_LOCAL_PROBE_THERMO_SAFETY: float = 1.25
# Minimum pressure-drop scale (Pa) and safety-factor multiplier (4x) defining [p_window, p_upper].
_LOCAL_PROBE_MIN_DP_SCALE_PA: float = 25.0
_LOCAL_PROBE_WINDOW_FACTOR: float = 4.0
# Fallback window step (Pa) if a parcel-level solve fails during the screen ascent.
_LOCAL_PROBE_FALLBACK_STEP_PA: float = 500.0
# Rounding slack (J/(kg*K)) added to available entropy increase s*(p_window) - s*(p_upper).
_LOCAL_PROBE_ENTROPY_SLACK: float = 0.02

# --- Deeper-equilibrium stratified branch-and-bound constants ---
# Fraction of p_msl below which an upper root is already deep enough to warrant fold checks.
_DEEP_ROOT_PRESSURE_RATIO: float = 0.80
# Carnot-gain and outflow-gap gates for Step 2 of _probe_deeper_equilibria, calibrated against
# ERA5/MERRA-2 (up to ck_cd=1.5), the 46,800-case deep-sounding hypercane-transition sweep, and
# the 1,775-case capped-sounding bistability sweep:
# 1) Smooth single-plume or LCL-kink folds near hypercane turnover require gamma_max > ~0.95
#    (safety margin 0.80 keeps ordinary Earth ocean columns at ck_cd <= 1.4 off Step 2).
_DEEP_TURNOVER_GAMMA_MIN: float = 0.80
# 2) Wide shallow-vs-deep CIN-barrier bistability requires both a warm-capped upper outflow
#    (T_out - T_min > 30 K; observed bimodal pairs span 55..85 K) and sufficient deep Carnot gain
#    (gamma_max > 0.58; observed wide bistable pairs satisfy gamma_max >= 0.65).
_CAPPED_BISTABLE_GAMMA_MIN: float = 0.58
_CAPPED_BISTABLE_OUTFLOW_GAP_K: float = 30.0
# Minimum knot separation (Pa) when deduplicating precomputed jmin and boundary-LCL knots.
_KNOT_DEDUP_TOL_PA: float = 0.25
# Minimum fraction of [a, b] eliminated before taking an explicit Tarski bound-contraction probe.
_TARSKI_MIN_SHRINK_FRAC: float = 0.30
# Explicit branch-and-bound stack capacity (each knot/regime binary split pushes 2 intervals).
_BNB_STACK_CAPACITY: int = 96


class KernelOptions(NamedTuple):
    """Unboxed primitive configuration passed into compiled PI kernels."""

    ck_cd: float
    pseudo_adiabatic: bool
    dissipative_heating: bool
    wind_reduction: float
    eye_exponent: float
    p_top: float
    sst_min: float
    p_rmw_min: float
    p_launch_cap: float
    skip_subsurface_nans: bool
    zero_missing_upper_humidity: bool
    prefer_lower_equilibrium: bool


class RmwState(NamedTuple):
    """Thermodynamic state at a candidate radius-of-maximum-winds surface pressure."""

    cape_boundary: float
    cape_saturated: float
    rat: float
    tv_surface: float
    t_outflow: float
    p_outflow: float
    p_lfc: float
    p_next_plume: float
    j_outflow: int
    outflow_status: int
    j_outflow_m: int
    outflow_status_m: int
    failure_status: int
    ok: bool


class ColumnContext(NamedTuple):
    """Immutable per-column context shared across eyewall bracketing and root refinement."""

    sst: float
    es_sst: float
    ev_surface: float
    env: Environment
    cape_ambient: float
    p_msl: float
    p_floor: float
    opts: KernelOptions
    thermo: ThermoConstants


class Bracket(NamedTuple):
    """Sign-changing eyewall pressure bracket ``[a, b]`` with ``a <= b``."""

    found: bool
    err: int
    a: float
    f_a: float
    state_a: RmwState
    b: float
    f_b: float
    state_b: RmwState
    evals: int


class RefinedRoot(NamedTuple):
    """Converged eyewall equilibrium or collapsed outflow-jump point."""

    err: int
    p_rmw: float
    f_rmw: float
    state_best: RmwState
    state_other: RmwState
    is_jump: bool
    evals: int


class ColumnSolution(NamedTuple):
    """Complete solution and intermediate diagnostics for one atmospheric column."""

    vmax: float
    pmin: float
    t_outflow: float
    p_outflow: float
    status: int
    p_rmw: float
    cape_star: float
    cape_boundary: float
    cape_ambient: float
    residual: float
    evaluations: int
    multiple_equilibria: bool


@njit
def _parcel_failure_to_status(cape_status: int) -> int:
    if cape_status == PARCEL_SOLVER_NONCONVERGENCE:
        return STATUS_SOLVER_NONCONVERGENCE
    if cape_status == PARCEL_MISSING_DATA:
        return STATUS_MISSING_HUMIDITY
    return STATUS_UNPHYSICAL_INPUT


@njit
def _invalid_rmw_state(pi_failure_status: int) -> RmwState:
    return RmwState(
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        -1,
        0,
        -1,
        0,
        pi_failure_status,
        False,
    )


@njit
def _failed_column(status: int, evaluations: int) -> ColumnSolution:
    return ColumnSolution(
        vmax=math.nan,
        pmin=math.nan,
        t_outflow=math.nan,
        p_outflow=math.nan,
        status=status,
        p_rmw=math.nan,
        cape_star=math.nan,
        cape_boundary=math.nan,
        cape_ambient=math.nan,
        residual=math.nan,
        evaluations=evaluations,
        multiple_equilibria=False,
    )


@njit
def compute_p_floor(es_sst: float, ev_surface: float, env: Environment, p_rmw_min: float) -> float:
    """Compute the lowest valid eyewall search pressure (Pa) for ``env``."""
    p_vap = max(es_sst, ev_surface)
    p_top_sounding = env.p[len(env.p) - 1]
    return max(p_rmw_min, _VAPOR_POLE_MARGIN * p_vap, _SOUNDING_TOP_MARGIN * p_top_sounding)


@njit
def evaluate_rmw_state(
    p_rmw: float,
    sst: float,
    es_sst: float,
    ev_surface: float,
    env: Environment,
    opts: KernelOptions,
    thermo: ThermoConstants,
) -> RmwState:
    """Evaluate boundary-layer and sea-surface saturated CAPE at candidate ``p_rmw`` (Pa)."""
    p_cap = env.p[0] if math.isinf(opts.p_launch_cap) else opts.p_launch_cap
    p_parcel = p_rmw if p_rmw < p_cap else p_cap
    if p_parcel <= es_sst or p_parcel <= ev_surface:
        return _invalid_rmw_state(STATUS_UNPHYSICAL_INPUT)

    r_boundary = mixing_ratio(ev_surface, p_parcel, thermo)
    ascent_m = lift_parcel_prepared(
        env.T[0],
        r_boundary,
        p_parcel,
        env,
        opts.pseudo_adiabatic,
        thermo,
    )
    if ascent_m.status >= PARCEL_FAILURE_MIN:
        return _invalid_rmw_state(_parcel_failure_to_status(ascent_m.status))

    r_sat_sst = mixing_ratio(es_sst, p_parcel, thermo)
    ascent_s = lift_parcel_prepared(
        sst,
        r_sat_sst,
        p_parcel,
        env,
        opts.pseudo_adiabatic,
        thermo,
    )
    if ascent_s.status >= PARCEL_FAILURE_MIN:
        return _invalid_rmw_state(_parcel_failure_to_status(ascent_s.status))

    if not opts.dissipative_heating:
        rat = 1.0
    elif ascent_s.status == PARCEL_NO_BUOYANCY:
        rat = sst / env.T[0]
    else:
        rat = sst / ascent_s.t_outflow

    tv_sst = density_temperature(sst, r_sat_sst, r_sat_sst, thermo)
    tv_surface = 0.5 * (env.Tv[0] + tv_sst)
    return RmwState(
        cape_boundary=ascent_m.cape,
        cape_saturated=ascent_s.cape,
        rat=rat,
        tv_surface=tv_surface,
        t_outflow=ascent_s.t_outflow,
        p_outflow=ascent_s.p_outflow,
        p_lfc=ascent_s.p_lfc,
        p_next_plume=ascent_s.p_next_plume,
        j_outflow=ascent_s.j_outflow,
        outflow_status=ascent_s.status,
        j_outflow_m=ascent_m.j_outflow,
        outflow_status_m=ascent_m.status,
        failure_status=0,
        ok=True,
    )


@njit
def pressure_drop(
    state: RmwState,
    cape_ambient: float,
    p_msl: float,
    ck_cd: float,
    rd: float,
    eye_weight: float,
) -> float:
    """Compute surface pressure (Pa) from BE02 Eq. 4 & 12.

    ``eye_weight = 0.5`` yields candidate eyewall pressure ``G(p_rmw)``;
    ``eye_weight = 0.5 * (1 + 1 / b)`` yields central minimum pressure ``pmin``.
    """
    cat = (state.cape_boundary - cape_ambient) + eye_weight * ck_cd * state.rat * (
        state.cape_saturated - state.cape_boundary
    )
    if cat < 0.0:
        cat = 0.0
    denom = rd * state.tv_surface
    exponent = -cat / denom
    if exponent < -700.0:
        return 0.0
    return p_msl * math.exp(exponent)


@njit
def _eval_pressure_residual(
    p_cand: float,
    sst: float,
    es_sst: float,
    ev_surface: float,
    env: Environment,
    cape_ambient: float,
    p_msl: float,
    opts: KernelOptions,
    thermo: ThermoConstants,
) -> tuple[float, RmwState]:
    """Evaluate fixed-point residual ``F(p) = G(p) - p`` (Pa) and ``RmwState`` at ``p_cand``."""
    state = evaluate_rmw_state(p_cand, sst, es_sst, ev_surface, env, opts, thermo)
    if not state.ok:
        return math.nan, state
    f_val = pressure_drop(state, cape_ambient, p_msl, opts.ck_cd, thermo.rd, 0.5) - p_cand
    return f_val, state


@njit
def _eval_ctx_residual(p_cand: float, ctx: ColumnContext) -> tuple[float, RmwState]:
    return _eval_pressure_residual(
        p_cand,
        ctx.sst,
        ctx.es_sst,
        ctx.ev_surface,
        ctx.env,
        ctx.cape_ambient,
        ctx.p_msl,
        ctx.opts,
        ctx.thermo,
    )


@njit
def _classify_equilibrium_status(
    state: RmwState,
    state_other: RmwState,
    vmax: float,
    is_jump: bool,
    multiple_equilibria: bool,
) -> int:
    """Classify the mutually exclusive ``PotentialIntensityStatus`` code for a converged state."""
    cape_diff = state.cape_saturated - state.cape_boundary
    if cape_diff <= 0.0 or vmax <= 0.0:
        return STATUS_ZERO_NO_BUOYANCY if state.cape_saturated <= 0.0 else STATUS_ZERO_SUBCRITICAL

    if is_jump:
        both_zero_pi = (state.cape_saturated <= state.cape_boundary) and (
            state_other.cape_saturated <= state_other.cape_boundary
        )
        if not both_zero_pi:
            return STATUS_OK_OUTFLOW_AMBIGUOUS

    if state.outflow_status == PARCEL_TOP_TRUNCATED:
        return STATUS_OK_TOP_TRUNCATED
    if multiple_equilibria:
        return STATUS_OK_MULTIPLE_EQUILIBRIA
    return STATUS_OK


@njit
def _finalize_equilibrium(
    root: RefinedRoot,
    ctx: ColumnContext,
    evaluations: int,
    multiple_equilibria: bool,
) -> ColumnSolution:
    state = root.state_best
    eye_weight = 0.5 * (1.0 + 1.0 / ctx.opts.eye_exponent)
    pmin = pressure_drop(
        state, ctx.cape_ambient, ctx.p_msl, ctx.opts.ck_cd, ctx.thermo.rd, eye_weight
    )
    cape_diff = state.cape_saturated - state.cape_boundary

    if cape_diff <= 0.0:
        vmax = 0.0
        if state.cape_saturated <= 0.0:
            t_outflow = math.nan
            p_outflow = math.nan
        else:
            t_outflow = state.t_outflow
            p_outflow = state.p_outflow
    else:
        vmax = ctx.opts.wind_reduction * math.sqrt(ctx.opts.ck_cd * state.rat * cape_diff)
        if vmax <= 0.0:
            vmax = 0.0
        t_outflow = state.t_outflow
        p_outflow = state.p_outflow

    status = _classify_equilibrium_status(
        state, root.state_other, vmax, root.is_jump, multiple_equilibria
    )
    return ColumnSolution(
        vmax=vmax,
        pmin=pmin,
        t_outflow=t_outflow,
        p_outflow=p_outflow,
        status=status,
        p_rmw=root.p_rmw,
        cape_star=state.cape_saturated,
        cape_boundary=state.cape_boundary,
        cape_ambient=ctx.cape_ambient,
        residual=root.f_rmw,
        evaluations=evaluations,
        multiple_equilibria=multiple_equilibria,
    )


@njit
def _has_outflow_jump(s_lo: RmwState, s_hi: RmwState, dissipative_heating: bool) -> bool:
    """Return ``True`` when ``[lo, hi]`` crosses a potential discontinuous outflow shift."""
    if not dissipative_heating:
        return False
    lo_fin = math.isfinite(s_lo.p_outflow)
    hi_fin = math.isfinite(s_hi.p_outflow)
    if lo_fin != hi_fin:
        # When CAPE_m == 0 at the zero-CAPE* endpoint, CAPE* - CAPE_m == 0 at
        # buoyancy onset annihilates the T_s/T_o sentinel jump (F is C^0).
        if not hi_fin:
            return s_hi.cape_boundary > 0.0
        return s_lo.cape_boundary > 0.0
    if not lo_fin:
        return False
    if s_lo.p_lfc < s_hi.p_outflow:
        return True
    if math.isfinite(s_hi.p_next_plume) and s_lo.p_outflow < s_hi.p_next_plume:
        return True
    return abs(math.log(s_lo.p_outflow / s_hi.p_outflow)) > _LARGE_JUMP_LOG_P


@njit
def _has_colder_outflow_shift(s_lo: RmwState, s_hi: RmwState, dissipative_heating: bool) -> bool:
    """Detect whether ``s_lo`` switched to a colder higher-altitude layer than ``s_hi``.

    Used when probing inward (``p_lo < p_hi``) below an upper equilibrium: only a shift
    to a *strictly colder* outflow temperature (``s_hi.t_outflow - s_lo.t_outflow > 0.02 K``)
    increases ``rat = SST / T_outflow`` and amplifies the Carnot pressure drop downward to
    create a negative residual dip ``F(p) < 0`` and a deeper stable equilibrium. Isothermal
    or warming shifts across finite outflow levels cannot amplify ``rat`` downward, so they
    return ``False`` early before invoking ``_has_outflow_jump`` (including when
    ``_LARGE_JUMP_LOG_P`` would otherwise flag a large isothermal stratospheric LNB shift).
    """
    if not dissipative_heating:
        return False
    lo_fin = math.isfinite(s_lo.p_outflow)
    hi_fin = math.isfinite(s_hi.p_outflow)
    if lo_fin != hi_fin:
        return lo_fin and s_hi.cape_boundary > 0.0
    if not lo_fin:
        return False
    # Non-cooling shifts cannot increase SST / T_outflow downward to produce a negative dip.
    if (s_hi.t_outflow - s_lo.t_outflow) <= _LOCAL_PROBE_MIN_COOLING_K:
        return False
    return _has_outflow_jump(s_lo, s_hi, dissipative_heating) or (
        s_lo.j_outflow > s_hi.j_outflow >= 0
    )


@njit
def _refine_peak_bracket(
    lo: float,
    hi: float,
    f_hi: float,
    state_hi: RmwState,
    ctx: ColumnContext,
) -> Bracket:
    """Golden-section peak search on ``[lo, hi]`` (``f_hi < 0``) to catch narrow positive humps."""
    inv_phi = 0.6180339887498949
    inv_phi2 = 0.3819660112501051

    g1 = lo + inv_phi2 * (hi - lo)
    g2 = lo + inv_phi * (hi - lo)

    fg2, sg2 = _eval_ctx_residual(g2, ctx)
    if not sg2.ok:
        return Bracket(False, sg2.failure_status, lo, 0.0, state_hi, hi, f_hi, state_hi, 1)
    if fg2 >= 0.0:
        return Bracket(True, 0, g2, fg2, sg2, hi, f_hi, state_hi, 1)

    fg1, sg1 = _eval_ctx_residual(g1, ctx)
    if not sg1.ok:
        return Bracket(False, sg1.failure_status, lo, 0.0, state_hi, hi, f_hi, state_hi, 2)
    if fg1 >= 0.0:
        return Bracket(True, 0, g1, fg1, sg1, g2, fg2, sg2, 2)

    gs_evals = 2
    for _ in range(_MAX_PEAK_SEARCH_ITERS):
        if hi - lo <= _PEAK_SEARCH_TOL_PA:
            break
        gs_evals += 1
        if fg1 > fg2:
            hi, f_hi, state_hi = g2, fg2, sg2
            g2, fg2, sg2 = g1, fg1, sg1
            g1 = lo + inv_phi2 * (hi - lo)
            fg1, sg1 = _eval_ctx_residual(g1, ctx)
            if not sg1.ok:
                return Bracket(
                    False, sg1.failure_status, lo, 0.0, state_hi, hi, f_hi, state_hi, gs_evals
                )
            if fg1 >= 0.0:
                return Bracket(True, 0, g1, fg1, sg1, g2, fg2, sg2, gs_evals)
        else:
            lo = g1
            g1, fg1, sg1 = g2, fg2, sg2
            g2 = lo + inv_phi * (hi - lo)
            fg2, sg2 = _eval_ctx_residual(g2, ctx)
            if not sg2.ok:
                return Bracket(
                    False, sg2.failure_status, lo, 0.0, state_hi, hi, f_hi, state_hi, gs_evals
                )
            if fg2 >= 0.0:
                return Bracket(True, 0, g2, fg2, sg2, hi, f_hi, state_hi, gs_evals)

    return Bracket(False, 0, lo, 0.0, state_hi, hi, f_hi, state_hi, gs_evals)


@njit
def _resolve_outflow_jump_bracket(
    p_curr: float,
    f_curr: float,
    state_curr: RmwState,
    p_prev: float,
    f_prev: float,
    state_prev: RmwState,
    ctx: ColumnContext,
) -> Bracket:
    """Bisect outflow-regime jumps on ``[p_curr, p_prev]`` from highest pressure down."""
    hi_outer, f_hi_outer, s_hi_outer = p_prev, f_prev, state_prev
    evals = 0

    for _ in range(3):
        if not _has_outflow_jump(state_curr, s_hi_outer, ctx.opts.dissipative_heating):
            break
        lo_b, f_lo_b, s_lo_b = p_curr, f_curr, state_curr
        hi_b, f_hi_b, s_hi_b = hi_outer, f_hi_outer, s_hi_outer

        for _ in range(_MAX_JUMP_BISECT_ITERS):
            if hi_b - lo_b <= _JUMP_BISECT_TOL_PA:
                break
            if not _has_outflow_jump(s_lo_b, s_hi_b, ctx.opts.dissipative_heating):
                break
            mid = 0.5 * (lo_b + hi_b)
            evals += 1
            f_mid, st_mid = _eval_ctx_residual(mid, ctx)
            if not st_mid.ok:
                return Bracket(
                    False,
                    st_mid.failure_status,
                    p_curr,
                    f_curr,
                    state_curr,
                    p_prev,
                    f_prev,
                    state_prev,
                    evals,
                )

            if not _has_outflow_jump(st_mid, s_hi_b, ctx.opts.dissipative_heating):
                if f_mid >= 0.0:
                    return Bracket(True, 0, mid, f_mid, st_mid, hi_b, f_hi_b, s_hi_b, evals)
                hi_b, f_hi_b, s_hi_b = mid, f_mid, st_mid
            else:
                lo_b, f_lo_b, s_lo_b = mid, f_mid, st_mid

        if f_lo_b >= 0.0:
            return Bracket(True, 0, lo_b, f_lo_b, s_lo_b, hi_b, f_hi_b, s_hi_b, evals)
        hi_outer, f_hi_outer, s_hi_outer = lo_b, f_lo_b, s_lo_b

    if f_curr >= 0.0:
        return Bracket(True, 0, p_curr, f_curr, state_curr, hi_outer, f_hi_outer, s_hi_outer, evals)
    return Bracket(False, 0, p_curr, f_curr, state_curr, p_prev, f_prev, state_prev, evals)


@njit
def _bracket_eyewall_pressure(
    p_start: float,
    f_start: float,
    state_start: RmwState,
    ctx: ColumnContext,
) -> Bracket:
    """March down from ``p_start`` (``f_start < 0``) to bracket the highest root ``<= p_start``."""
    p_floor = ctx.p_floor
    p_prevprev, f_prevprev, state_prevprev = p_start, f_start, state_start
    p_prev, f_prev, state_prev = p_start, f_start, state_start

    p_curr = p_start + _INITIAL_STEP_GAIN * f_start
    if p_curr >= p_start:
        p_curr = p_start * (1.0 - 1e-12)
    min_init_ratio = _MAX_INITIAL_STEP_RATIO if p_start == ctx.p_msl else _BRACKET_STEP_MIN_RATIO
    p_curr = max(p_curr, min_init_ratio * p_start, p_floor)

    evals = 0
    for _ in range(_MAX_BRACKET_STEPS):
        evals += 1
        f_curr, state_curr = _eval_ctx_residual(p_curr, ctx)
        if not state_curr.ok:
            return Bracket(
                False,
                state_curr.failure_status,
                p_curr,
                0.0,
                state_start,
                p_start,
                f_start,
                state_start,
                evals,
            )

        if _has_outflow_jump(state_curr, state_prev, ctx.opts.dissipative_heating):
            j_brk = _resolve_outflow_jump_bracket(
                p_curr, f_curr, state_curr, p_prev, f_prev, state_prev, ctx
            )
            evals += j_brk.evals
            if j_brk.err != 0:
                return Bracket(
                    False,
                    j_brk.err,
                    p_curr,
                    0.0,
                    state_start,
                    p_start,
                    f_start,
                    state_start,
                    evals,
                )
            if j_brk.found:
                return Bracket(
                    True,
                    0,
                    j_brk.a,
                    j_brk.f_a,
                    j_brk.state_a,
                    j_brk.b,
                    j_brk.f_b,
                    j_brk.state_b,
                    evals,
                )

        if f_curr >= 0.0:
            return Bracket(True, 0, p_curr, f_curr, state_curr, p_prev, f_prev, state_prev, evals)

        at_local_peak = (p_prev == p_start or f_prev > f_prevprev) and (f_curr <= f_prev)
        at_floor_rising = (p_curr <= p_floor) and (f_curr > f_prev)
        near_tangent = (
            p_prev != p_start
            and -f_curr < 0.05 * (p_prev - p_curr)
            and -f_prev < 0.05 * (p_prev - p_curr)
        )
        if at_local_peak or at_floor_rising or near_tangent:
            hi_p = p_prevprev if at_local_peak else p_prev
            hi_f = f_prevprev if at_local_peak else f_prev
            hi_s = state_prevprev if at_local_peak else state_prev
            gs_brk = _refine_peak_bracket(p_curr, hi_p, hi_f, hi_s, ctx)
            evals += gs_brk.evals
            if gs_brk.err != 0:
                return Bracket(
                    False,
                    gs_brk.err,
                    p_curr,
                    0.0,
                    state_start,
                    p_start,
                    f_start,
                    state_start,
                    evals,
                )
            if gs_brk.found:
                return Bracket(
                    True,
                    0,
                    gs_brk.a,
                    gs_brk.f_a,
                    gs_brk.state_a,
                    gs_brk.b,
                    gs_brk.f_b,
                    gs_brk.state_b,
                    evals,
                )

        if p_curr <= p_floor:
            return Bracket(
                False,
                STATUS_HYPERCANE_NO_EQUILIBRIUM,
                p_curr,
                0.0,
                state_start,
                p_start,
                f_start,
                state_start,
                evals,
            )

        if f_curr > f_prev:
            slope = (f_curr - f_prev) / (p_curr - p_prev)
            p_next = p_curr - _SECANT_STEP_GAIN * (f_curr / slope)
            min_drop = max(
                _PEAK_SEARCH_TOL_PA,
                min((1.0 - _BRACKET_STEP_MAX_RATIO) * p_curr, -f_curr),
            )
            p_next = min(p_next, p_curr - min_drop)
            p_next = max(p_next, _BRACKET_STEP_MIN_RATIO * p_curr)
        else:
            p_next = _POST_PEAK_STEP_RATIO * p_curr
        p_next = max(p_next, p_floor)

        p_prevprev, f_prevprev, state_prevprev = p_prev, f_prev, state_prev
        p_prev, f_prev, state_prev = p_curr, f_curr, state_curr
        p_curr = p_next

    return Bracket(
        False,
        STATUS_HYPERCANE_NO_EQUILIBRIUM,
        p_curr,
        0.0,
        state_start,
        p_start,
        f_start,
        state_start,
        evals,
    )


@njit
def _refine_eyewall_root(brk: Bracket, ctx: ColumnContext) -> RefinedRoot:
    """Refine opposite-sign bracket ``brk`` via Chandrupatla (1997) inverse-quadratic/bisection."""
    if brk.f_a == 0.0:
        return RefinedRoot(0, brk.a, brk.f_a, brk.state_a, brk.state_b, False, 0)
    if brk.f_b == 0.0:
        return RefinedRoot(0, brk.b, brk.f_b, brk.state_b, brk.state_a, False, 0)
    if (brk.f_a >= 0.0) == (brk.f_b >= 0.0):
        return RefinedRoot(
            STATUS_SOLVER_NONCONVERGENCE, brk.a, brk.f_a, brk.state_a, brk.state_b, False, 0
        )

    x1, f1, s1 = brk.a, brk.f_a, brk.state_a
    x2, f2, s2 = brk.b, brk.f_b, brk.state_b
    x3, f3 = brk.b, brk.f_b
    evals = 0

    for _ in range(_MAX_ROOT_ITERS):
        width = abs(x2 - x1)
        if width <= _ROOT_TOL_PA or f1 == 0.0:
            break

        if x3 == x2:
            t = min(max(f1 / (f1 - f2), 0.05), 0.95)
        else:
            t = chandrupatla_next_t(x1, f1, x2, f2, x3, f3)

        t_lim = min(0.25, 0.5 * _ROOT_TOL_PA / width)
        t = min(max(t, t_lim), 1.0 - t_lim)

        xt = x1 + t * (x2 - x1)
        if xt == x1 or xt == x2:
            xt = 0.5 * (x1 + x2)
            if xt == x1 or xt == x2:
                break

        evals += 1
        ft, st = _eval_ctx_residual(xt, ctx)
        if not st.ok:
            return RefinedRoot(st.failure_status, x1, f1, s1, s2, False, evals)

        if (ft >= 0.0) == (f1 >= 0.0):
            x3, f3 = x1, f1
            x1, f1, s1 = xt, ft, st
        else:
            x3, f3 = x2, f2
            x2, f2, s2 = x1, f1, s1
            x1, f1, s1 = xt, ft, st

    if abs(x2 - x1) > _MAX_CONVERGED_WIDTH_PA and f1 != 0.0 and f2 != 0.0:
        return RefinedRoot(STATUS_SOLVER_NONCONVERGENCE, x1, f1, s1, s2, False, evals)

    if abs(f1) <= abs(f2):
        p_best, f_best, s_best, s_other = x1, f1, s1, s2
    else:
        p_best, f_best, s_best, s_other = x2, f2, s2, s1

    if abs(f_best) <= _JUMP_RESIDUAL_TOL_PA:
        return RefinedRoot(0, p_best, f_best, s_best, s_other, False, evals)

    s_lo = s1 if x1 <= x2 else s2
    s_hi = s2 if x1 <= x2 else s1
    if _has_colder_outflow_shift(s_lo, s_hi, ctx.opts.dissipative_heating) or _has_outflow_jump(
        s_lo, s_hi, ctx.opts.dissipative_heating
    ):
        return RefinedRoot(0, p_best, f_best, s_best, s_other, True, evals)
    # Also handle upward jump where s_lo has warmer t_outflow than s_hi (status 4)!
    if (
        ctx.opts.dissipative_heating
        and math.isfinite(s_lo.p_outflow)
        and math.isfinite(s_hi.p_outflow)
        and abs(s_lo.t_outflow - s_hi.t_outflow) > 0.01
    ):
        return RefinedRoot(0, p_best, f_best, s_best, s_other, True, evals)

    return RefinedRoot(STATUS_SOLVER_NONCONVERGENCE, p_best, f_best, s_best, s_other, False, evals)


@njit
def _needs_local_jump_probe(
    p_upper: float, st_upper: RmwState, ctx: ColumnContext
) -> tuple[bool, float]:
    """Screen whether a colder upper-tropospheric level can overtake ``CAPE*`` near ``p_upper``.

    In hourly ERA5 soundings, bimodal outflow profiles (a warm mid-tropospheric LNB ``(p_out,
    T_out)`` beneath a weak inversion and a much colder tropopause aloft) can produce two closely
    spaced stable equilibria separated by a discontinuous jump in ``rat = SST / T_outflow``.
    Rather than running extra ``evaluate_rmw_state`` calls on every column, this single-pass
    screen lifts the ``p_upper`` sea-surface parcel through ``ctx.env`` and tests two bounds:

    1. **Local pressure window ``[p_window, p_upper]``**:
       Switching outflow from ``T_out`` down to the coldest level ``T_min_abv < T_out`` above
       ``p_out`` amplifies the Carnot pressure drop by at most the fractional efficiency increase
       ``(T_out - T_min_abv) / T_min_abv``, giving scale
       ``dp_scale = max(25 Pa, max(p_msl - p_upper, carnot_dp) * (T_out - T_min_abv) / T_min_abv)``.
       Multiplying by safety factor ``_LOCAL_PROBE_WINDOW_FACTOR = 4.0`` sets
       ``p_window = max(p_floor, p_upper - 4 * dp_scale)``. (Wider shallow-vs-deep CIN-barrier
       bistability beyond ``p_window`` is handled separately by Step 2 of
       :func:`_probe_deeper_equilibria`.)

    2. **Thermodynamic / Maxwell entropy lower bound ``min_ds_req``**:
       For any level ``j`` above ``p_out`` with ``T_cand < T_out`` to become a winning LNB at
       some ``p in [p_window, p_upper]``, increasing sea-surface saturation entropy by
       ``ds <= s*(p_window) - s*(p_upper)`` must:
       - supply the cumulative work deficit ``def_work = max(0, CAPE*(p_upper) - W_j(p_upper))``
         via ``(dW_j / ds)_p <= _LOCAL_PROBE_THERMO_SAFETY * (SST - T_cand)`` (where ``1.25`` is
         a conservative safety margin covering virtual/condensate effects on ``dT_rho / ds``), so
         ``ds_work = def_work / max(1.0, 1.25 * (SST - T_cand))``; and
       - if the entire layer is currently negatively buoyant (``b_lower <= 0`` and
         ``b_upper <= 0``), raise ``T_rho`` to neutral buoyancy at ``p_j`` via
         ``(dT_rho / ds)_p <= 1.25 * SST / c_pd``, requiring
         ``ds_buoy = (-b_upper) / (1.25 * SST / c_pd)``.
       If ``min_j max(ds_work, ds_buoy) > (s*(p_window) - s*(p_upper)) + 0.02``, no colder upper
       branch can overtake ``CAPE*(p_upper)`` on ``[p_window, p_upper]``, and the screen returns
       ``(False, p_upper)`` with zero additional RMW evaluations.
    """
    if not ctx.opts.dissipative_heating:
        return False, p_upper
    if not math.isfinite(st_upper.p_outflow) or st_upper.cape_saturated <= 0.0:
        return False, p_upper
    env = ctx.env
    if env.t_min >= st_upper.t_outflow - _LOCAL_PROBE_MIN_COOLING_K:
        return False, p_upper

    p_cap = env.p[0] if math.isinf(ctx.opts.p_launch_cap) else ctx.opts.p_launch_cap
    p_parcel = p_upper if p_upper < p_cap else p_cap
    r_parcel = mixing_ratio(ctx.es_sst, p_parcel, ctx.thermo)

    nlvl = len(env.p)
    jmin = 0
    for j in range(nlvl):
        if env.p[j] <= p_parcel:
            jmin = j
            break

    log_pp = math.log(p_parcel)
    s_parcel = total_entropy(ctx.sst, r_parcel, p_parcel, ctx.thermo)
    kappa_dry = ctx.thermo.rd / ctx.thermo.cpd
    kappa_moist = (ctx.thermo.rd + r_parcel * ctx.thermo.rv) / (
        ctx.thermo.cpd + r_parcel * ctx.thermo.cpv
    )

    tv_pp = env.Tv[jmin]
    if jmin > 0:
        w_interp = (log_pp - env.log_p[jmin]) / (env.log_p[jmin - 1] - env.log_p[jmin])
        tv_pp += w_interp * (env.Tv[jmin - 1] - env.Tv[jmin])

    t_launch, r_vap_launch, ok_launch = equilibrate_parcel_launch(
        ctx.sst, r_parcel, p_parcel, s_parcel, ctx.thermo
    )
    if not ok_launch:
        return True, max(ctx.p_floor, p_upper - _LOCAL_PROBE_FALLBACK_STEP_PA)
    r_tot_launch = r_vap_launch if ctx.opts.pseudo_adiabatic else r_parcel

    log_p_lower = log_pp
    b_lower = density_temperature(t_launch, r_tot_launch, r_vap_launch, ctx.thermo) - tv_pp
    work = 0.0
    t_prev, r_prev, lp_prev = t_launch, r_vap_launch, log_pp

    min_ds_req = math.inf
    t_min_abv = st_upper.t_outflow

    for j in range(jmin, nlvl):
        pj = env.p[j]
        log_pj = env.log_p[j]
        tg, rg, ok = step_parcel_level(
            pj,
            log_pj,
            ctx.sst,
            r_parcel,
            p_parcel,
            log_pp,
            s_parcel,
            kappa_dry,
            kappa_moist,
            t_prev,
            r_prev,
            lp_prev,
            ctx.thermo,
        )
        if not ok:
            return True, max(ctx.p_floor, p_upper - _LOCAL_PROBE_FALLBACK_STEP_PA)
        t_prev, r_prev, lp_prev = tg, rg, log_pj
        rtot = rg if ctx.opts.pseudo_adiabatic else r_parcel
        b_upper = density_temperature(tg, rtot, rg, ctx.thermo) - env.Tv[j]
        depth = log_p_lower - log_pj

        work_next, peak_in_layer, _ = integrate_layer_buoyancy(
            work, b_lower, b_upper, depth, ctx.thermo.rd
        )

        if math.exp(log_p_lower) <= st_upper.p_outflow + 1e-6:
            t_cand = min(env.T[j], env.T[j - 1] if j > jmin else env.T[j])
            if t_cand < st_upper.t_outflow:
                if env.T[j] < t_min_abv:
                    t_min_abv = env.T[j]
                if b_lower <= 0.0 and b_upper <= 0.0:
                    def_work = max(0.0, st_upper.cape_saturated - max(work, work_next))
                    ds_buoy = max(0.0, -b_upper) / (
                        _LOCAL_PROBE_THERMO_SAFETY * ctx.sst / ctx.thermo.cpd
                    )
                else:
                    def_work = max(0.0, st_upper.cape_saturated - peak_in_layer)
                    ds_buoy = 0.0
                ds_work = def_work / max(1.0, _LOCAL_PROBE_THERMO_SAFETY * (ctx.sst - t_cand))
                ds_req = max(ds_work, ds_buoy)
                if ds_req < min_ds_req:
                    min_ds_req = ds_req

        work = work_next
        log_p_lower = log_pj
        b_lower = b_upper

    if (
        not math.isfinite(min_ds_req)
        or t_min_abv >= st_upper.t_outflow - _LOCAL_PROBE_MIN_COOLING_K
    ):
        return False, p_upper

    carnot_dp = (
        p_upper
        * 0.5
        * ctx.opts.ck_cd
        * st_upper.rat
        * max(0.0, st_upper.cape_saturated - st_upper.cape_boundary)
        / (ctx.thermo.rd * st_upper.tv_surface)
    )
    eff_drop = max(ctx.p_msl - p_upper, carnot_dp)
    dp_scale = max(
        _LOCAL_PROBE_MIN_DP_SCALE_PA, eff_drop * (st_upper.t_outflow - t_min_abv) / t_min_abv
    )
    p_window = max(ctx.p_floor, p_upper - _LOCAL_PROBE_WINDOW_FACTOR * dp_scale)
    if p_window >= p_upper:
        return False, p_upper

    p_l_lo = p_window if p_window < p_cap else p_cap
    if p_l_lo >= p_parcel or p_l_lo <= ctx.es_sst:
        return True, p_window
    s_lo = total_entropy(ctx.sst, mixing_ratio(ctx.es_sst, p_l_lo, ctx.thermo), p_l_lo, ctx.thermo)
    return bool(min_ds_req <= (s_lo - s_parcel) + _LOCAL_PROBE_ENTROPY_SLACK), p_window


@njit
def _bisect_colder_jump_for_dip(
    lo_p: float,
    f_lo: float,
    s_lo: RmwState,
    hi_p: float,
    s_hi: RmwState,
    ctx: ColumnContext,
) -> Bracket:
    """Bisect ``[lo_p, hi_p]`` across up to 3 colder outflow jumps to find ``F < -_ROOT_TOL_PA``."""
    evals = 0
    hi_outer, s_hi_outer = hi_p, s_hi

    for _ in range(12):
        if not _has_colder_outflow_shift(s_lo, s_hi_outer, ctx.opts.dissipative_heating):
            break
        cur_lo, cur_f_lo, cur_s_lo = lo_p, f_lo, s_lo
        cur_hi, cur_s_hi = hi_outer, s_hi_outer

        for _ in range(26):
            if cur_hi - cur_lo <= _MAX_CONVERGED_WIDTH_PA:
                break
            if not _has_colder_outflow_shift(cur_s_lo, cur_s_hi, ctx.opts.dissipative_heating):
                break
            mid = 0.5 * (cur_lo + cur_hi)
            evals += 1
            fm, sm = _eval_ctx_residual(mid, ctx)
            if not sm.ok:
                return Bracket(
                    False,
                    sm.failure_status,
                    cur_lo,
                    cur_f_lo,
                    cur_s_lo,
                    cur_hi,
                    0.0,
                    cur_s_hi,
                    evals,
                )
            if not _has_colder_outflow_shift(sm, cur_s_hi, ctx.opts.dissipative_heating):
                if f_lo > _ROOT_TOL_PA and fm < -_ROOT_TOL_PA:
                    return Bracket(True, 0, lo_p, f_lo, s_lo, mid, fm, sm, evals)
                cur_hi, cur_s_hi = mid, sm
            else:
                if fm < -_ROOT_TOL_PA:
                    return Bracket(True, 0, lo_p, f_lo, s_lo, mid, fm, sm, evals)
                cur_lo, cur_f_lo, cur_s_lo = mid, fm, sm

        if cur_f_lo < -_ROOT_TOL_PA:
            return Bracket(True, 0, lo_p, f_lo, s_lo, cur_lo, cur_f_lo, cur_s_lo, evals)
        hi_outer, s_hi_outer = cur_lo, cur_s_lo

    return Bracket(False, 0, lo_p, f_lo, s_lo, hi_outer, 0.0, s_hi_outer, evals)


@njit
def _same_smooth_regime(s1: RmwState, s2: RmwState) -> bool:
    """Return ``True`` when both sea-surface and boundary plumes stay in the same regime."""
    return (
        s1.j_outflow == s2.j_outflow
        and s1.outflow_status == s2.outflow_status
        and s1.j_outflow_m == s2.j_outflow_m
        and s1.outflow_status_m == s2.outflow_status_m
    )


@njit
def _build_column_knots(ctx: ColumnContext, p_lo: float, p_hi: float) -> np.ndarray:
    """Return descending array of ``jmin``, launch-cap, and boundary-LCL knots on ``[p_lo, p_hi]``.

    The discrete BE02 fixed-point residual ``F(p) = G(p) - p`` is piecewise ``C^1`` except at:
    1) outflow-regime transitions ``(j_outflow, outflow_status, j_outflow_m, outflow_status_m)``;
    2) launch-level crossings ``p = env.p[j]`` (``jmin`` shifts) and ``p = p_launch_cap``; and
    3) boundary-parcel LCL level crossings ``p = e_v * p_j / e_s(T_j)`` where
       ``s_sat(T_j, r_m(p), p_j) == s_total(T_0, r_m(p), p)`` switches level ``j`` between
       unsaturated and saturated parcel solvers, jumping ``F'(p)``.
    All category (2) and (3) knots depend only on ``ctx`` and are computed analytically here
    in ``<= 8`` scalar Newton steps per level with zero parcel ascents.
    """
    env = ctx.env
    thermo = ctx.thermo
    n_env = len(env.p)
    raw = np.empty(2 * n_env + 3, dtype=np.float64)
    cnt = 0
    raw[cnt] = p_hi
    cnt += 1
    raw[cnt] = p_lo
    cnt += 1

    p_cap = env.p[0] if math.isinf(ctx.opts.p_launch_cap) else ctx.opts.p_launch_cap
    if p_lo < p_cap < p_hi:
        raw[cnt] = p_cap
        cnt += 1
    p_lcl_hi = min(p_hi, p_cap)

    t0 = env.T[0]
    es0 = saturation_vapor_pressure(t0, thermo)
    ev = ctx.ev_surface
    can_lcl = 0.0 < ev < es0
    t_guess_base = t0 * ((ev / es0) ** 0.2) if can_lcl else t0

    for j in range(n_env):
        pj = env.p[j]
        if p_lo < pj < p_hi:
            raw[cnt] = pj
            cnt += 1
        if can_lcl and pj < p_lcl_hi:
            tj = t_guess_base
            ok = True
            for _ in range(8):
                es_j = saturation_vapor_pressure(tj, thermo)
                if es_j <= 0.0 or es_j >= pj:
                    ok = False
                    break
                p_cand = ev * pj / es_j
                if p_cand <= ev:
                    ok = False
                    break
                rm = mixing_ratio(ev, p_cand, thermo)
                res = total_entropy(tj, rm, pj, thermo) - total_entropy(t0, rm, p_cand, thermo)
                if abs(res) < 1e-12:
                    break
                dt = 1e-6 * tj
                es_jp = saturation_vapor_pressure(tj + dt, thermo)
                if es_jp <= 0.0 or es_jp >= pj:
                    break
                p_cand_p = ev * pj / es_jp
                rm_p = mixing_ratio(ev, p_cand_p, thermo)
                res_p = total_entropy(tj + dt, rm_p, pj, thermo) - total_entropy(
                    t0, rm_p, p_cand_p, thermo
                )
                dres = (res_p - res) / dt
                if dres == 0.0:
                    break
                tj -= res / dres
            if ok:
                es_j = saturation_vapor_pressure(tj, thermo)
                if 0.0 < es_j < pj:
                    pk = ev * pj / es_j
                    if p_lo < pk < p_lcl_hi:
                        raw[cnt] = pk
                        cnt += 1

    sub = np.sort(raw[:cnt])[::-1]
    out = np.empty(cnt, dtype=np.float64)
    m = 0
    for k in range(cnt):
        val = sub[k]
        if m == 0 or out[m - 1] - val > _KNOT_DEDUP_TOL_PA or k == cnt - 1:
            if m > 0 and k == cnt - 1 and out[m - 1] - val <= 1e-9:
                out[m - 1] = val
            else:
                out[m] = val
                m += 1
    return out[:m]


@njit
def _local_g_bounds(
    a: float,
    sa: RmwState,
    b: float,
    sb: RmwState,
    is_smooth_regime: bool,
    ctx: ColumnContext,
) -> tuple[float, float]:
    """Compute rigorous ``[G_min, G_max]`` interval bounds on ``G(p)`` for ``p in [a, b]``."""
    env = ctx.env
    thermo = ctx.thermo
    p_cap = env.p[0] if math.isinf(ctx.opts.p_launch_cap) else ctx.opts.p_launch_cap
    pa = min(a, p_cap)
    pb = min(b, p_cap)
    if pb <= pa:
        ga = pressure_drop(sa, ctx.cape_ambient, ctx.p_msl, ctx.opts.ck_cd, thermo.rd, 0.5)
        return ga, ga
    dlogp = math.log(pb / pa)

    tv_band_min = math.inf
    tv_band_max = -math.inf
    nlvl = len(env.p)
    for j in range(nlvl):
        prev_p = env.p[j - 1] if j > 0 else env.p[j]
        next_p = env.p[j + 1] if j + 1 < nlvl else env.p[j]
        if prev_p >= pa and next_p <= pb:
            tvj = env.Tv[j]
            if tvj < tv_band_min:
                tv_band_min = tvj
            if tvj > tv_band_max:
                tv_band_max = tvj
    if not math.isfinite(tv_band_min):
        tv_band_min = env.Tv[nlvl - 1]
        tv_band_max = env.Tv[0]

    rs_a = mixing_ratio(ctx.es_sst, pa, thermo)
    trho_sa = density_temperature(ctx.sst, rs_a, rs_a, thermo)
    rs_b = mixing_ratio(ctx.es_sst, pb, thermo)
    trho_sb = density_temperature(ctx.sst, rs_b, rs_b, thermo)

    rm_a = mixing_ratio(ctx.ev_surface, pa, thermo)
    trho_ma = density_temperature(env.T[0], rm_a, rm_a, thermo)
    rm_b = mixing_ratio(ctx.ev_surface, pb, thermo)
    trho_mb = density_temperature(env.T[0], rm_b, rm_b, thermo)

    u_star = max(
        sa.cape_saturated + thermo.rd * max(0.0, trho_sa - tv_band_min) * dlogp,
        sb.cape_saturated + thermo.rd * max(0.0, tv_band_max - trho_sb) * dlogp,
    )
    l_star = max(
        0.0,
        min(
            sb.cape_saturated - thermo.rd * max(0.0, trho_sb - tv_band_min) * dlogp,
            sa.cape_saturated - thermo.rd * max(0.0, tv_band_max - trho_sa) * dlogp,
        ),
    )
    u_m = max(
        sa.cape_boundary + thermo.rd * max(0.0, trho_ma - tv_band_min) * dlogp,
        sb.cape_boundary + thermo.rd * max(0.0, tv_band_max - trho_mb) * dlogp,
    )
    l_m = max(
        0.0,
        min(
            sb.cape_boundary - thermo.rd * max(0.0, trho_mb - tv_band_min) * dlogp,
            sa.cape_boundary - thermo.rd * max(0.0, tv_band_max - trho_ma) * dlogp,
        ),
    )

    if not ctx.opts.dissipative_heating:
        alpha_min = 0.5 * ctx.opts.ck_cd
        alpha_max = alpha_min
    elif is_smooth_regime:
        # Within a constant-regime span, LNB stays inside a single linear sounding layer so
        # rat(p) = SST / T_outflow(p) is monotone between endpoints.
        alpha_min = 0.5 * ctx.opts.ck_cd * min(sa.rat, sb.rat)
        alpha_max = 0.5 * ctx.opts.ck_cd * max(sa.rat, sb.rat)
    else:
        t_lo_b = min(env.t_min, env.T[0])
        t_hi_b = env.T[0]
        for j in range(nlvl):
            if env.T[j] > t_hi_b:
                t_hi_b = env.T[j]
        alpha_max = 0.5 * ctx.opts.ck_cd * (ctx.sst / t_lo_b)
        alpha_min = 0.5 * ctx.opts.ck_cd * (ctx.sst / t_hi_b)

    cat_hi = -math.inf
    cat_lo = math.inf
    for al in (alpha_min, alpha_max):
        c_max = al * u_star + (1.0 - al) * (u_m if al <= 1.0 else l_m) - ctx.cape_ambient
        c_min = al * l_star + (1.0 - al) * (l_m if al <= 1.0 else u_m) - ctx.cape_ambient
        if c_max > cat_hi:
            cat_hi = c_max
        if c_min < cat_lo:
            cat_lo = c_min

    cat_hi = max(0.0, cat_hi)
    cat_lo = max(0.0, cat_lo)

    exp_min = -cat_hi / (thermo.rd * sb.tv_surface)
    g_min = 0.0 if exp_min < -700.0 else ctx.p_msl * math.exp(exp_min)
    exp_max = -cat_lo / (thermo.rd * sa.tv_surface)
    g_max = 0.0 if exp_max < -700.0 else ctx.p_msl * math.exp(exp_max)
    return g_min, g_max


@njit
def _search_smooth_span_for_stable_bracket(
    u: float,
    fu: float,
    su: RmwState,
    v: float,
    fv: float,
    sv: RmwState,
    p_upper_excl: float,
    ctx: ColumnContext,
) -> Bracket:
    """Isolate a ``[+, -]`` root on a single knot-free, constant-regime unimodal span ``[u, v]``."""
    if v - u <= 1e-6:
        return Bracket(False, 0, u, fu, su, v, fv, sv, 0)

    if fu >= 0.0 > fv:
        return Bracket(True, 0, u, fu, su, v, fv, sv, 0)

    evals = 0
    if abs(v - p_upper_excl) <= 0.5 and abs(fv) <= 1e-5:
        v_in = v - min(0.5, 0.25 * (v - u))
        if v_in <= u:
            return Bracket(False, 0, u, fu, su, v, fv, sv, 0)
        evals += 1
        fv, sv = _eval_ctx_residual(v_in, ctx)
        v = v_in
        if not sv.ok:
            return Bracket(False, sv.failure_status, u, fu, su, v, fv, sv, evals)
        if fu >= 0.0 > fv:
            return Bracket(True, 0, u, fu, su, v, fv, sv, evals)

    inv_phi = 0.6180339887498949
    inv_phi2 = 0.3819660112501051

    # Both endpoints negative: Tarski upper contraction + golden-section peak search.
    if fu < 0.0 and fv < 0.0:
        lo, s_lo = u, su
        hi, f_hi, s_hi = v, fv, sv
        for _ in range(8):
            if hi - lo <= _PEAK_SEARCH_TOL_PA:
                return Bracket(False, 0, u, fu, su, v, fv, sv, evals)
            _, gm_cur = _local_g_bounds(lo, s_lo, hi, s_hi, True, ctx)
            if gm_cur < lo:
                return Bracket(False, 0, u, fu, su, v, fv, sv, evals)
            p_t = gm_cur + 1e-4
            if hi - p_t > _TARSKI_MIN_SHRINK_FRAC * (hi - lo) and p_t > lo:
                evals += 1
                ft, st = _eval_ctx_residual(p_t, ctx)
                if not st.ok:
                    return Bracket(False, st.failure_status, u, fu, su, v, fv, sv, evals)
                if ft >= 0.0:
                    return Bracket(True, 0, p_t, ft, st, hi, f_hi, s_hi, evals)
                hi, f_hi, s_hi = p_t, ft, st
            else:
                break

        if hi - lo <= _PEAK_SEARCH_TOL_PA:
            return Bracket(False, 0, u, fu, su, v, fv, sv, evals)
        g1 = lo + inv_phi2 * (hi - lo)
        g2 = lo + inv_phi * (hi - lo)
        evals += 1
        fg2, sg2 = _eval_ctx_residual(g2, ctx)
        if not sg2.ok:
            return Bracket(False, sg2.failure_status, u, fu, su, v, fv, sv, evals)
        if fg2 >= 0.0:
            return Bracket(True, 0, g2, fg2, sg2, hi, f_hi, s_hi, evals)
        evals += 1
        fg1, sg1 = _eval_ctx_residual(g1, ctx)
        if not sg1.ok:
            return Bracket(False, sg1.failure_status, u, fu, su, v, fv, sv, evals)
        if fg1 >= 0.0:
            return Bracket(True, 0, g1, fg1, sg1, g2, fg2, sg2, evals)

        for _ in range(_MAX_PEAK_SEARCH_ITERS):
            if hi - lo <= _PEAK_SEARCH_TOL_PA:
                break
            _, gm_cur = _local_g_bounds(lo, s_lo, hi, s_hi, True, ctx)
            if gm_cur < lo:
                break
            evals += 1
            if fg1 > fg2:
                hi, f_hi, s_hi = g2, fg2, sg2
                g2, fg2, sg2 = g1, fg1, sg1
                g1 = lo + inv_phi2 * (hi - lo)
                fg1, sg1 = _eval_ctx_residual(g1, ctx)
                if not sg1.ok:
                    return Bracket(False, sg1.failure_status, u, fu, su, v, fv, sv, evals)
                if fg1 >= 0.0:
                    return Bracket(True, 0, g1, fg1, sg1, g2, fg2, sg2, evals)
            else:
                lo, s_lo = g1, sg1
                g1, fg1, sg1 = g2, fg2, sg2
                g2 = lo + inv_phi * (hi - lo)
                fg2, sg2 = _eval_ctx_residual(g2, ctx)
                if not sg2.ok:
                    return Bracket(False, sg2.failure_status, u, fu, su, v, fv, sv, evals)
                if fg2 >= 0.0:
                    return Bracket(True, 0, g2, fg2, sg2, hi, f_hi, s_hi, evals)
        return Bracket(False, 0, u, fu, su, v, fv, sv, evals)

    # Both endpoints non-negative: Tarski lower contraction + golden-section dip search.
    if fu >= 0.0 and fv >= 0.0:
        lo, s_lo = u, su
        hi, s_hi = v, sv
        for _ in range(8):
            if hi - lo <= 0.05:
                return Bracket(False, 0, u, fu, su, v, fv, sv, evals)
            gl_cur, _ = _local_g_bounds(lo, s_lo, hi, s_hi, True, ctx)
            if gl_cur > hi:
                return Bracket(False, 0, u, fu, su, v, fv, sv, evals)
            p_t = gl_cur - 1e-4
            if p_t - lo > _TARSKI_MIN_SHRINK_FRAC * (hi - lo) and p_t < hi:
                evals += 1
                ft, st = _eval_ctx_residual(p_t, ctx)
                if not st.ok:
                    return Bracket(False, st.failure_status, u, fu, su, v, fv, sv, evals)
                if ft < -_ROOT_TOL_PA:
                    return Bracket(True, 0, u, fu, su, p_t, ft, st, evals)
                lo, s_lo = p_t, st
            else:
                break

        if hi - lo <= 0.05:
            return Bracket(False, 0, u, fu, su, v, fv, sv, evals)
        m1 = lo + inv_phi2 * (hi - lo)
        m2 = lo + inv_phi * (hi - lo)
        evals += 2
        fm1, sm1 = _eval_ctx_residual(m1, ctx)
        fm2, sm2 = _eval_ctx_residual(m2, ctx)
        if sm1.ok and fm1 < -_ROOT_TOL_PA:
            return Bracket(True, 0, u, fu, su, m1, fm1, sm1, evals)
        if sm2.ok and fm2 < -_ROOT_TOL_PA:
            return Bracket(True, 0, u, fu, su, m2, fm2, sm2, evals)
        if not (sm1.ok and sm2.ok):
            return Bracket(False, 0, u, fu, su, v, fv, sv, evals)

        for _ in range(26):
            if hi - lo <= 0.05:
                break
            gl_cur, _ = _local_g_bounds(lo, s_lo, hi, s_hi, True, ctx)
            if gl_cur > hi:
                break
            evals += 1
            if fm1 < fm2:
                hi, s_hi = m2, sm2
                m2, fm2, sm2 = m1, fm1, sm1
                m1 = lo + inv_phi2 * (hi - lo)
                fm1, sm1 = _eval_ctx_residual(m1, ctx)
                if not sm1.ok:
                    break
                if fm1 < -_ROOT_TOL_PA:
                    return Bracket(True, 0, u, fu, su, m1, fm1, sm1, evals)
            else:
                lo, s_lo = m1, sm1
                m1, fm1, sm1 = m2, fm2, sm2
                m2 = lo + inv_phi * (hi - lo)
                fm2, sm2 = _eval_ctx_residual(m2, ctx)
                if not sm2.ok:
                    break
                if fm2 < -_ROOT_TOL_PA:
                    return Bracket(True, 0, u, fu, su, m2, fm2, sm2, evals)
        return Bracket(False, 0, u, fu, su, v, fv, sv, evals)

    return Bracket(False, 0, u, fu, su, v, fv, sv, evals)


@njit
def _solve_from_dip_or_bracket(
    direct_brk: Bracket,
    has_dip: bool,
    p_dip: float,
    f_dip: float,
    st_dip: RmwState,
    ctx: ColumnContext,
) -> tuple[bool, RefinedRoot, int]:
    """Given either a direct ``[a, b]`` bracket or a negative dip ``p_dip``, solve the next root."""
    extra_ev = 0
    if direct_brk.found:
        brk2 = direct_brk
    elif has_dip and p_dip > ctx.p_floor:
        brk2 = _bracket_eyewall_pressure(p_dip, f_dip, st_dip, ctx)
        extra_ev += brk2.evals
        if not brk2.found or brk2.err != 0:
            return False, RefinedRoot(brk2.err, p_dip, f_dip, st_dip, st_dip, False, 0), extra_ev
    else:
        return False, RefinedRoot(0, p_dip, f_dip, st_dip, st_dip, False, 0), extra_ev

    r2 = _refine_eyewall_root(brk2, ctx)
    extra_ev += r2.evals
    if r2.err != 0:
        return False, r2, extra_ev
    return True, r2, extra_ev


@njit
def _probe_deeper_equilibria(
    root_upper: RefinedRoot,
    ctx: ColumnContext,
) -> tuple[bool, RefinedRoot, int]:
    """Detect deeper stable equilibria below ``root_upper.p_rmw`` and optionally select lowest."""
    extra_evals = 0
    p_top_s = root_upper.p_rmw
    if p_top_s <= ctx.p_floor + 1.0:
        return False, root_upper, 0

    # 1. Fast targeted local outflow-jump probe near p_upper (catches narrow ERA5 bimodal jumps
    #    in 1 probe on candidates and 0 extra evaluations on ordinary columns).
    need_local, p_win = _needs_local_jump_probe(p_top_s, root_upper.state_best, ctx)
    if need_local and p_win < p_top_s and not ctx.opts.prefer_lower_equilibrium:
        extra_evals += 1
        f_w, st_w = _eval_ctx_residual(p_win, ctx)
        if st_w.ok:
            empty_brk = Bracket(
                False, 0, p_win, f_w, st_w, p_top_s, root_upper.f_rmw, root_upper.state_best, 0
            )
            if f_w < -_ROOT_TOL_PA:
                ok2, r2, ev2 = _solve_from_dip_or_bracket(empty_brk, True, p_win, f_w, st_w, ctx)
                extra_evals += ev2
                if ok2 and p_top_s - r2.p_rmw > 1.0:
                    return True, root_upper, extra_evals
            elif _has_colder_outflow_shift(
                st_w, root_upper.state_best, ctx.opts.dissipative_heating
            ):
                j_brk = _bisect_colder_jump_for_dip(
                    p_win, f_w, st_w, p_top_s, root_upper.state_best, ctx
                )
                extra_evals += j_brk.evals
                if j_brk.found:
                    ok2, r2, ev2 = _solve_from_dip_or_bracket(j_brk, False, p_win, f_w, st_w, ctx)
                    extra_evals += ev2
                    if ok2 and p_top_s - r2.p_rmw > 1.0:
                        return True, root_upper, extra_evals

    # 2. Exact knot-and-regime stratified branch-and-bound on [p_floor, p_top_s].
    t_min = ctx.env.t_min
    rat_max = (ctx.sst / t_min) if ctx.opts.dissipative_heating else 1.0
    gamma_max = 0.5 * ctx.opts.ck_cd * rat_max * max(0.0, ctx.sst - t_min) / t_min
    outflow_gap = (
        (root_upper.state_best.t_outflow - t_min)
        if math.isfinite(root_upper.state_best.t_outflow)
        else (ctx.sst - t_min)
    )
    need_deep = (
        ctx.opts.prefer_lower_equilibrium
        or p_top_s < _DEEP_ROOT_PRESSURE_RATIO * ctx.p_msl
        or gamma_max > _DEEP_TURNOVER_GAMMA_MIN
        or (gamma_max > _CAPPED_BISTABLE_GAMMA_MIN and outflow_gap > _CAPPED_BISTABLE_OUTFLOW_GAP_K)
    )
    if not need_deep:
        return False, root_upper, extra_evals

    knots = _build_column_knots(ctx, ctx.p_floor, p_top_s)
    m = len(knots)
    if m < 2:
        return False, root_upper, extra_evals

    f0, s0 = root_upper.f_rmw, root_upper.state_best
    extra_evals += 1
    fm1, sm1 = _eval_ctx_residual(knots[m - 1], ctx)
    if not (s0.ok and sm1.ok):
        return False, root_upper, extra_evals

    stk_a = np.empty(_BNB_STACK_CAPACITY, dtype=np.float64)
    stk_fa = np.empty(_BNB_STACK_CAPACITY, dtype=np.float64)
    stk_b = np.empty(_BNB_STACK_CAPACITY, dtype=np.float64)
    stk_fb = np.empty(_BNB_STACK_CAPACITY, dtype=np.float64)
    stk_ihi = np.empty(_BNB_STACK_CAPACITY, dtype=np.int64)
    stk_ilo = np.empty(_BNB_STACK_CAPACITY, dtype=np.int64)
    stk_sa = [s0 for _ in range(_BNB_STACK_CAPACITY)]
    stk_sb = [s0 for _ in range(_BNB_STACK_CAPACITY)]

    stk_a[0], stk_fa[0], stk_sa[0] = knots[m - 1], fm1, sm1
    stk_b[0], stk_fb[0], stk_sb[0] = knots[0], f0, s0
    stk_ihi[0], stk_ilo[0] = 0, m - 1
    sp = 1
    want_lowest = ctx.opts.prefer_lower_equilibrium

    while sp > 0:
        sp -= 1
        a, fa, sa = stk_a[sp], stk_fa[sp], stk_sa[sp]
        b, fb, sb = stk_b[sp], stk_fb[sp], stk_sb[sp]
        ihi, ilo = stk_ihi[sp], stk_ilo[sp]

        if b - a <= 1e-6:
            continue

        is_sm = _same_smooth_regime(sa, sb)
        g_min, g_max = _local_g_bounds(a, sa, b, sb, is_sm, ctx)
        if fa > 0.0 and fb >= 0.0 and g_min > b:
            continue
        if fa < 0.0 and fb < 0.0 and g_max < a:
            continue

        if ihi >= 0 and ilo - ihi > 1:
            # Tarski lower-tail knot elimination: F(p) >= g_min - p > 0 for all p <= pm < g_min.
            if g_min - a > _TARSKI_MIN_SHRINK_FRAC * (b - a) and knots[ilo - 1] < g_min - 1e-3:
                k_cut = ilo - 1
                for k in range(ihi + 1, ilo):
                    if knots[k] < g_min - 1e-3:
                        k_cut = k
                        break
                pm = knots[k_cut]
                extra_evals += 1
                fm, sm = _eval_ctx_residual(pm, ctx)
                if not sm.ok:
                    continue
                if fa > 0.0 and fm > 0.0 and sp + 1 <= _BNB_STACK_CAPACITY:
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = pm, fm, sm
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = b, fb, sb
                    stk_ihi[sp], stk_ilo[sp] = ihi, k_cut
                    sp += 1
                    continue
                imid = k_cut
            elif b - g_max > _TARSKI_MIN_SHRINK_FRAC * (b - a) and knots[ihi + 1] > g_max + 1e-3:
                # Tarski upper-tail knot elimination: F(p) <= g_max - p < 0 for all p >= pm > g_max.
                k_cut = ihi + 1
                for k in range(ilo - 1, ihi, -1):
                    if knots[k] > g_max + 1e-3:
                        k_cut = k
                        break
                pm = knots[k_cut]
                extra_evals += 1
                fm, sm = _eval_ctx_residual(pm, ctx)
                if not sm.ok:
                    continue
                if fb < 0.0 and fm < 0.0 and sp + 1 <= _BNB_STACK_CAPACITY:
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = a, fa, sa
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = pm, fm, sm
                    stk_ihi[sp], stk_ilo[sp] = k_cut, ilo
                    sp += 1
                    continue
                imid = k_cut
            else:
                p_target = 0.5 * (a + b)
                imid = ihi + 1
                best_dist = abs(knots[imid] - p_target)
                for k in range(ihi + 2, ilo):
                    d = abs(knots[k] - p_target)
                    if d < best_dist:
                        best_dist = d
                        imid = k
                pm = knots[imid]
                extra_evals += 1
                fm, sm = _eval_ctx_residual(pm, ctx)
                if not sm.ok:
                    continue

            if sp + 2 <= _BNB_STACK_CAPACITY:
                if want_lowest:
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = pm, fm, sm
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = b, fb, sb
                    stk_ihi[sp], stk_ilo[sp] = ihi, imid
                    sp += 1
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = a, fa, sa
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = pm, fm, sm
                    stk_ihi[sp], stk_ilo[sp] = imid, ilo
                    sp += 1
                else:
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = a, fa, sa
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = pm, fm, sm
                    stk_ihi[sp], stk_ilo[sp] = imid, ilo
                    sp += 1
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = pm, fm, sm
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = b, fb, sb
                    stk_ihi[sp], stk_ilo[sp] = ihi, imid
                    sp += 1
            continue

        if not is_sm and b - a > _JUMP_BISECT_TOL_PA:
            pm = 0.5 * (a + b)
            extra_evals += 1
            fm, sm = _eval_ctx_residual(pm, ctx)
            if not sm.ok:
                continue
            if sp + 2 <= _BNB_STACK_CAPACITY:
                if want_lowest:
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = pm, fm, sm
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = b, fb, sb
                    stk_ihi[sp], stk_ilo[sp] = -1, -1
                    sp += 1
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = a, fa, sa
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = pm, fm, sm
                    stk_ihi[sp], stk_ilo[sp] = -1, -1
                    sp += 1
                else:
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = a, fa, sa
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = pm, fm, sm
                    stk_ihi[sp], stk_ilo[sp] = -1, -1
                    sp += 1
                    stk_a[sp], stk_fa[sp], stk_sa[sp] = pm, fm, sm
                    stk_b[sp], stk_fb[sp], stk_sb[sp] = b, fb, sb
                    stk_ihi[sp], stk_ilo[sp] = -1, -1
                    sp += 1
            continue

        if not is_sm:
            if fa >= 0.0 > fb and abs(b - p_top_s) > 0.5:
                r2 = _refine_eyewall_root(Bracket(True, 0, a, fa, sa, b, fb, sb, 0), ctx)
                extra_evals += r2.evals
                if r2.err == 0 and p_top_s - r2.p_rmw > 1.0:
                    return True, (r2 if want_lowest else root_upper), extra_evals
            continue

        brk = _search_smooth_span_for_stable_bracket(a, fa, sa, b, fb, sb, p_top_s, ctx)
        extra_evals += brk.evals
        if brk.found:
            r2 = _refine_eyewall_root(brk, ctx)
            extra_evals += r2.evals
            if r2.err == 0 and p_top_s - r2.p_rmw > 1.0:
                return True, (r2 if want_lowest else root_upper), extra_evals

    return False, root_upper, extra_evals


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
        return _failed_column(STATUS_MISSING_SST, 0)
    if not math.isnan(opts.sst_min) and _MIN_VALID_SST_K < sst <= opts.sst_min:
        return _failed_column(STATUS_COLD_SST, 0)
    if math.isnan(p_msl):
        return _failed_column(STATUS_MISSING_PRESSURE, 0)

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
    if prep_code != 0:
        return _failed_column(prep_code, 0)

    if not math.isfinite(sst) or sst <= _MIN_VALID_SST_K or sst >= _MAX_VALID_SST_K:
        return _failed_column(STATUS_UNPHYSICAL_INPUT, 0)
    if not math.isfinite(p_msl) or p_msl <= 0.0:
        return _failed_column(STATUS_UNPHYSICAL_INPUT, 0)

    es_sst = saturation_vapor_pressure(sst, thermo)
    ev_surface = vapor_pressure(env.R[0], p_msl, thermo)
    p_cap = env.p[0] if math.isinf(opts.p_launch_cap) else opts.p_launch_cap
    p_init_launch = min(p_msl, p_cap)
    if max(es_sst, ev_surface) >= min(p_msl, p_init_launch):
        return _failed_column(STATUS_UNPHYSICAL_INPUT, 0)

    ascent_ambient = lift_parcel_prepared(
        env.T[0], env.R[0], env.p[0], env, opts.pseudo_adiabatic, thermo
    )
    if ascent_ambient.status >= PARCEL_FAILURE_MIN:
        return _failed_column(_parcel_failure_to_status(ascent_ambient.status), 0)
    cape_ambient = ascent_ambient.cape

    p_floor = compute_p_floor(es_sst, ev_surface, env, opts.p_rmw_min)
    ctx = ColumnContext(
        sst=sst,
        es_sst=es_sst,
        ev_surface=ev_surface,
        env=env,
        cape_ambient=cape_ambient,
        p_msl=p_msl,
        p_floor=p_floor,
        opts=opts,
        thermo=thermo,
    )

    # 1. Evaluate at p_msl first for immediate zero-PI equilibrium check.
    evals = 1
    f_msl, state_msl = _eval_ctx_residual(p_msl, ctx)
    if not state_msl.ok:
        return _failed_column(state_msl.failure_status, evals)

    if abs(f_msl) <= _ROOT_TOL_PA:
        root_selected = RefinedRoot(0, p_msl, f_msl, state_msl, state_msl, False, 0)
    else:
        if p_floor >= p_msl:
            return _failed_column(STATUS_HYPERCANE_NO_EQUILIBRIUM, evals)

        # 2. Bracket highest-pressure root on [p_floor, p_msl].
        brk = _bracket_eyewall_pressure(p_msl, f_msl, state_msl, ctx)
        evals += brk.evals
        if brk.err != 0:
            return _failed_column(brk.err, evals)

        # 3. Refine bracket [a, b] via Chandrupatla to 1e-8 Pa.
        root_selected = _refine_eyewall_root(brk, ctx)
        evals += root_selected.evals
        if root_selected.err != 0:
            return _failed_column(root_selected.err, evals)

    # 4. Probe for a deeper stable equilibrium when thermodynamically possible.
    multiple_equilibria = False
    if p_floor < root_selected.p_rmw:
        multiple_equilibria, root_selected, m_evals = _probe_deeper_equilibria(root_selected, ctx)
        evals += m_evals

    return _finalize_equilibrium(root_selected, ctx, evals, multiple_equilibria)


@njit
def _store_column_outputs(
    idx: int,
    sol: ColumnSolution,
    vmax_out: np.ndarray,
    pmin_out: np.ndarray,
    tout_out: np.ndarray,
    pout_out: np.ndarray,
    status_out: np.ndarray,
    record_diag: bool,
    prmw_out: np.ndarray,
    cstar_out: np.ndarray,
    cbnd_out: np.ndarray,
    camb_out: np.ndarray,
    resid_out: np.ndarray,
    evals_out: np.ndarray,
    multi_out: np.ndarray,
) -> None:
    vmax_out[idx] = sol.vmax
    pmin_out[idx] = sol.pmin
    tout_out[idx] = sol.t_outflow
    pout_out[idx] = sol.p_outflow
    status_out[idx] = np.uint8(sol.status)
    if record_diag:
        prmw_out[idx] = sol.p_rmw
        cstar_out[idx] = sol.cape_star
        cbnd_out[idx] = sol.cape_boundary
        camb_out[idx] = sol.cape_ambient
        resid_out[idx] = sol.residual
        evals_out[idx] = np.int32(sol.evaluations)
        multi_out[idx] = sol.multiple_equilibria


@njit
def solve_pi_batch_serial(
    sst_flat: np.ndarray,
    msl_flat: np.ndarray,
    p_arr: np.ndarray,
    t_flat: np.ndarray,
    r_flat: np.ndarray,
    shared_log_p: np.ndarray,
    use_shared_p: bool,
    opts: KernelOptions,
    thermo: ThermoConstants,
    record_diag: bool,
    vmax_out: np.ndarray,
    pmin_out: np.ndarray,
    tout_out: np.ndarray,
    pout_out: np.ndarray,
    status_out: np.ndarray,
    prmw_out: np.ndarray,
    cstar_out: np.ndarray,
    cbnd_out: np.ndarray,
    camb_out: np.ndarray,
    resid_out: np.ndarray,
    evals_out: np.ndarray,
    multi_out: np.ndarray,
) -> None:
    """GIL-released serial batch kernel (safe inside Dask worker threads)."""
    n_cols = len(sst_flat)
    for i in range(n_cols):
        p_col = p_arr[0] if use_shared_p else p_arr[i]
        sol = solve_pi_column(
            sst_flat[i],
            msl_flat[i],
            p_col,
            t_flat[i],
            r_flat[i],
            opts,
            thermo,
            shared_log_p,
            use_shared_p,
        )
        _store_column_outputs(
            i,
            sol,
            vmax_out,
            pmin_out,
            tout_out,
            pout_out,
            status_out,
            record_diag,
            prmw_out,
            cstar_out,
            cbnd_out,
            camb_out,
            resid_out,
            evals_out,
            multi_out,
        )


@njit(parallel=True)
def solve_pi_batch_parallel(
    sst_flat: np.ndarray,
    msl_flat: np.ndarray,
    p_arr: np.ndarray,
    t_flat: np.ndarray,
    r_flat: np.ndarray,
    shared_log_p: np.ndarray,
    use_shared_p: bool,
    opts: KernelOptions,
    thermo: ThermoConstants,
    record_diag: bool,
    vmax_out: np.ndarray,
    pmin_out: np.ndarray,
    tout_out: np.ndarray,
    pout_out: np.ndarray,
    status_out: np.ndarray,
    prmw_out: np.ndarray,
    cstar_out: np.ndarray,
    cbnd_out: np.ndarray,
    camb_out: np.ndarray,
    resid_out: np.ndarray,
    evals_out: np.ndarray,
    multi_out: np.ndarray,
) -> None:
    """Cyclic 64-column tiled OpenMP parallel batch kernel for multi-core execution."""
    n_cols = len(sst_flat)
    n_tiles = (n_cols + _TILE_COLS - 1) // _TILE_COLS
    n_workers = min(n_tiles, _MAX_WORKERS)
    for worker in prange(n_workers):
        for tile in range(worker, n_tiles, n_workers):
            start = tile * _TILE_COLS
            stop = start + _TILE_COLS
            if stop > n_cols:
                stop = n_cols
            for i in range(start, stop):
                p_col = p_arr[0] if use_shared_p else p_arr[i]
                sol = solve_pi_column(
                    sst_flat[i],
                    msl_flat[i],
                    p_col,
                    t_flat[i],
                    r_flat[i],
                    opts,
                    thermo,
                    shared_log_p,
                    use_shared_p,
                )
                _store_column_outputs(
                    i,
                    sol,
                    vmax_out,
                    pmin_out,
                    tout_out,
                    pout_out,
                    status_out,
                    record_diag,
                    prmw_out,
                    cstar_out,
                    cbnd_out,
                    camb_out,
                    resid_out,
                    evals_out,
                    multi_out,
                )
