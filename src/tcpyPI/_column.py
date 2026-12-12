"""One column of the potential intensity problem: its residual ``F(p) = G(p) - p`` and a root.

``make_column_context`` prepares a sounding, ``evaluate_point`` evaluates the eyewall map of
Bister & Emanuel (2002) at one candidate eyewall pressure, and ``predict_root`` finds one
equilibrium by a Picard/secant march followed by Chandrupatla refinement. Whether that
equilibrium is the only one is the business of ``_equilibria.py``.
"""

from __future__ import annotations

import math
from enum import Enum, auto
from typing import NamedTuple

from ._bounds import launch_pressure_cap
from ._numba import njit
from .constants import EMANUEL_THERMO, ThermoConstants
from .parcel import Environment, lift_parcel_prepared
from .solvers import chandrupatla_next_t
from .status import (
    PARCEL_FAILURE_MIN,
    PARCEL_MISSING_DATA,
    PARCEL_NO_BUOYANCY,
    PARCEL_SOLVER_NONCONVERGENCE,
    PARCEL_TOP_TRUNCATED,
    STATUS_MISSING_HUMIDITY,
    STATUS_OK,
    STATUS_OK_MULTIPLE_EQUILIBRIA,
    STATUS_OK_OUTFLOW_AMBIGUOUS,
    STATUS_OK_TOP_TRUNCATED,
    STATUS_SOLVER_NONCONVERGENCE,
    STATUS_UNPHYSICAL_INPUT,
    STATUS_ZERO_NO_BUOYANCY,
    STATUS_ZERO_SUBCRITICAL,
    TIER_ORDINARY,
)
from .thermodynamics import (
    density_temperature,
    mixing_ratio,
    saturation_vapor_pressure,
    vapor_pressure,
)

# --- Physical sanity bounds for column SST (kelvin) ---
_MIN_VALID_SST_K: float = 100.0
_MAX_VALID_SST_K: float = 373.15

# --- Search-domain floor (pressures in Pa) ---
# Safety margin above max(e_s(SST), e_s(T_0), e_v) so mixing_ratio(e, p) stays strictly finite
# and boundary-parcel launch at T_0 stays strictly below boiling even when T_0 > SST.
_VAPOR_POLE_MARGIN: float = 1.02
# Safety margin above the highest retained sounding level so launch retains >= 2 levels.
_SOUNDING_TOP_MARGIN: float = 1.001

# --- Picard/secant bracket predictor ---
# Largest single-step pressure drop allowed on the initial Picard trial G(p_msl).
_MAX_INITIAL_STEP_RATIO: float = 0.85
# Over-relaxed secant step factor while F(p) is rising toward zero.
_SECANT_STEP_GAIN: float = 1.25
# Per-step pressure ratio clamp [min_ratio, max_ratio] and smallest step (Pa) of the march.
_BRACKET_STEP_MAX_RATIO: float = 0.95
_BRACKET_STEP_MIN_RATIO: float = 0.78
_MIN_BRACKET_STEP_PA: float = 1e-3
_MAX_BRACKET_STEPS: int = 80

# --- Chandrupatla root refinement ---
# Bracket convergence tolerance (1e-8 Pa == 1e-10 hPa, near float64 precision).
_ROOT_TOL_PA: float = 1e-8
# Maximum acceptable bracket width if float64 ULP stagnation stops iteration early.
_MAX_CONVERGED_WIDTH_PA: float = 1e-4
_MAX_ROOT_ITERS: int = 60
# Residual threshold distinguishing a continuous root from a discontinuous T_outflow jump.
_JUMP_RESIDUAL_TOL_PA: float = 1e-2
# Outflow changes across a collapsed bracket that identify a jump: a log-pressure shift catching
# same-step plume nucleation + merger, or any resolvable outflow-temperature difference (K).
_LARGE_JUMP_LOG_P: float = 0.70
_MIN_JUMP_TOUT_DIFF_K: float = 0.01

# Minimum eyewall-pressure separation (Pa) distinguishing two equilibria.
_DISTINCT_ROOT_SEP_PA: float = 1.0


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
    outflow_status: int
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


class Point(NamedTuple):
    """Pressure p, residual F and mapped pressure G (all Pa) with the evaluated state."""

    p: float
    f: float
    g: float
    state: RmwState


class RefinedRoot(NamedTuple):
    """Equilibrium pressure and residual, with both sides of any outflow jump."""

    p_rmw: float
    f_rmw: float
    state_best: RmwState
    state_other: RmwState
    is_jump: bool


class SearchOutcome(Enum):
    """Only exhausting the full upper search establishes that no equilibrium exists."""

    FOUND = auto()
    EXHAUSTED = auto()
    FAILED = auto()


class SearchResult(NamedTuple):
    """One search, including the work it did independently of earlier searches."""

    outcome: SearchOutcome
    root: RefinedRoot  # meaningful only for FOUND
    failure_status: int  # meaningful only for FAILED
    evaluations: int
    tier: int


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
    evaluations: int  # evaluations of F; the parcel ascents spent on bounds are not counted
    multiple_equilibria: bool
    solver_tier: int


@njit
def _parcel_failure_to_status(cape_status: int) -> int:
    if cape_status == PARCEL_SOLVER_NONCONVERGENCE:
        return STATUS_SOLVER_NONCONVERGENCE
    if cape_status == PARCEL_MISSING_DATA:
        return STATUS_MISSING_HUMIDITY
    return STATUS_UNPHYSICAL_INPUT


@njit
def _invalid_rmw_state(pi_failure_status: int) -> RmwState:
    nan = math.nan
    return RmwState(nan, nan, nan, nan, nan, nan, nan, nan, 0, pi_failure_status, False)


@njit
def _failed_column(status: int, evaluations: int, tier: int) -> ColumnSolution:
    nan = math.nan
    return ColumnSolution(
        nan, nan, nan, nan, status, nan, nan, nan, nan, nan, evaluations, False, tier
    )


@njit
def compute_p_floor(
    es_sst: float,
    ev_surface: float,
    env: Environment,
    p_rmw_min: float,
    thermo: ThermoConstants = EMANUEL_THERMO,
) -> float:
    """Compute the lowest valid eyewall search pressure (Pa) for ``env``.

    Includes ``e_s(T_0)`` alongside ``e_s(SST)`` and ``e_v`` so that when surface air is warmer
    than the sea (``T_0 > SST``), the boundary-layer parcel launched at ``(T_0, r_m(p), p)``
    remains strictly below its boiling point across the entire search domain ``[p_floor, p_msl]``.
    """
    es_t0 = saturation_vapor_pressure(env.T[0], thermo)
    p_vap = max(es_sst, es_t0, ev_surface)
    p_top_sounding = env.p[len(env.p) - 1]
    return max(p_rmw_min, _VAPOR_POLE_MARGIN * p_vap, _SOUNDING_TOP_MARGIN * p_top_sounding)


@njit
def valid_surface(sst: float, p_msl: float) -> bool:
    """Whether surface temperature (K) and sea-level pressure (Pa) permit a column solve."""
    return _MIN_VALID_SST_K < sst < _MAX_VALID_SST_K and math.isfinite(p_msl) and p_msl > 0.0


@njit
def make_column_context(
    sst: float, p_msl: float, env: Environment, opts: KernelOptions, thermo: ThermoConstants
) -> tuple[ColumnContext, int]:
    """Build the per-column context; a nonzero status means the column cannot be solved."""
    es_sst = saturation_vapor_pressure(sst, thermo)
    es_t0 = saturation_vapor_pressure(env.T[0], thermo)
    ev_surface = vapor_pressure(env.R[0], p_msl, thermo)
    status = STATUS_OK
    cape_ambient = math.nan
    if max(es_sst, es_t0, ev_surface) >= min(p_msl, launch_pressure_cap(env, opts)):
        status = STATUS_UNPHYSICAL_INPUT
    else:
        ambient = lift_parcel_prepared(
            env.T[0], env.R[0], env.p[0], env, opts.pseudo_adiabatic, thermo
        )
        if ambient.status >= PARCEL_FAILURE_MIN:
            status = _parcel_failure_to_status(ambient.status)
        cape_ambient = ambient.cape
    p_floor = compute_p_floor(es_sst, ev_surface, env, opts.p_rmw_min, thermo)
    ctx = ColumnContext(sst, es_sst, ev_surface, env, cape_ambient, p_msl, p_floor, opts, thermo)
    return ctx, status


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
    p_cap = launch_pressure_cap(env, opts)
    p_parcel = p_rmw if p_rmw < p_cap else p_cap
    if p_parcel <= es_sst or p_parcel <= ev_surface:
        return _invalid_rmw_state(STATUS_UNPHYSICAL_INPUT)

    r_boundary = mixing_ratio(ev_surface, p_parcel, thermo)
    ascent_m = lift_parcel_prepared(
        env.T[0], r_boundary, p_parcel, env, opts.pseudo_adiabatic, thermo
    )
    if ascent_m.status >= PARCEL_FAILURE_MIN:
        return _invalid_rmw_state(_parcel_failure_to_status(ascent_m.status))
    r_sat_sst = mixing_ratio(es_sst, p_parcel, thermo)
    ascent_s = lift_parcel_prepared(sst, r_sat_sst, p_parcel, env, opts.pseudo_adiabatic, thermo)
    if ascent_s.status >= PARCEL_FAILURE_MIN:
        return _invalid_rmw_state(_parcel_failure_to_status(ascent_s.status))

    if not opts.dissipative_heating:
        rat = 1.0
    elif ascent_s.status == PARCEL_NO_BUOYANCY:
        rat = sst / env.T[0]
    else:
        rat = sst / ascent_s.t_outflow
    tv_sst = density_temperature(sst, r_sat_sst, r_sat_sst, thermo)
    return RmwState(
        cape_boundary=ascent_m.cape,
        cape_saturated=ascent_s.cape,
        rat=rat,
        tv_surface=0.5 * (env.Tv[0] + tv_sst),
        t_outflow=ascent_s.t_outflow,
        p_outflow=ascent_s.p_outflow,
        p_lfc=ascent_s.p_lfc,
        p_next_plume=ascent_s.p_next_plume,
        outflow_status=ascent_s.status,
        failure_status=STATUS_OK,
        ok=True,
    )


@njit
def pressure_from_cape(
    cape_boundary: float,
    cape_saturated: float,
    rat: float,
    tv_surface: float,
    ctx: ColumnContext,
    eye_weight: float,
) -> float:
    """Compute surface pressure (Pa) from BE02 Eq. 4 & 12.

    ``eye_weight = 0.5`` yields candidate eyewall pressure ``G(p_rmw)``;
    ``eye_weight = 0.5 * (1 + 1 / b)`` yields central minimum pressure ``pmin``.
    """
    cat = (cape_boundary - ctx.cape_ambient) + eye_weight * ctx.opts.ck_cd * rat * (
        cape_saturated - cape_boundary
    )
    if cat < 0.0:
        cat = 0.0
    denom = ctx.thermo.rd * tv_surface
    exponent = -cat / denom
    if exponent < -700.0:
        return 0.0
    return ctx.p_msl * math.exp(exponent)


@njit
def evaluate_point(p: float, ctx: ColumnContext) -> Point:
    """Evaluate G(p) and F(p) = G(p) - p at one eyewall pressure (Pa)."""
    state = evaluate_rmw_state(
        p, ctx.sst, ctx.es_sst, ctx.ev_surface, ctx.env, ctx.opts, ctx.thermo
    )
    if not state.ok:
        return Point(p, math.nan, math.nan, state)
    g = pressure_from_cape(
        state.cape_boundary, state.cape_saturated, state.rat, state.tv_surface, ctx, 0.5
    )
    return Point(p, g - p, g, state)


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
    tier: int,
) -> ColumnSolution:
    state = root.state_best
    opts = ctx.opts
    eye_weight = 0.5 * (1.0 + 1.0 / opts.eye_exponent)
    pmin = pressure_from_cape(
        state.cape_boundary, state.cape_saturated, state.rat, state.tv_surface, ctx, eye_weight
    )
    cape_diff = state.cape_saturated - state.cape_boundary

    vmax = 0.0
    if cape_diff > 0.0:
        vmax = max(0.0, opts.wind_reduction * math.sqrt(opts.ck_cd * state.rat * cape_diff))
    has_outflow = cape_diff > 0.0 or state.cape_saturated > 0.0
    status = _classify_equilibrium_status(
        state, root.state_other, vmax, root.is_jump, multiple_equilibria
    )
    return ColumnSolution(
        vmax=vmax,
        pmin=pmin,
        t_outflow=state.t_outflow if has_outflow else math.nan,
        p_outflow=state.p_outflow if has_outflow else math.nan,
        status=status,
        p_rmw=root.p_rmw,
        cape_star=state.cape_saturated,
        cape_boundary=state.cape_boundary,
        cape_ambient=ctx.cape_ambient,
        residual=root.f_rmw,
        evaluations=evaluations,
        multiple_equilibria=multiple_equilibria,
        solver_tier=tier,
    )


@njit
def _has_outflow_jump(s_lo: RmwState, s_hi: RmwState, dissipative_heating: bool) -> bool:
    """Return ``True`` when ``F`` is discontinuous between two adjacent evaluated states.

    Only ``rat = SST / T_out`` can jump, so this needs dissipative heating and a change of the
    winning outflow plume (or its onset) between ``s_lo`` (lower pressure) and ``s_hi``.
    """
    if not dissipative_heating:
        return False
    lo_fin = math.isfinite(s_lo.p_outflow)
    hi_fin = math.isfinite(s_hi.p_outflow)
    if lo_fin != hi_fin:
        # When CAPE_m == 0 at the zero-CAPE* endpoint, CAPE* - CAPE_m == 0 at
        # buoyancy onset annihilates the T_s/T_o sentinel jump (F is C^0).
        return (s_lo.cape_boundary if hi_fin else s_hi.cape_boundary) > 0.0
    if not lo_fin:
        return False
    return (
        abs(s_lo.t_outflow - s_hi.t_outflow) > _MIN_JUMP_TOUT_DIFF_K
        or s_lo.p_lfc < s_hi.p_outflow
        or (math.isfinite(s_hi.p_next_plume) and s_lo.p_outflow < s_hi.p_next_plume)
        or abs(math.log(s_lo.p_outflow / s_hi.p_outflow)) > _LARGE_JUMP_LOG_P
    )


@njit
def _found(root: RefinedRoot, evaluations: int, tier: int) -> SearchResult:
    return SearchResult(SearchOutcome.FOUND, root, STATUS_OK, evaluations, tier)


@njit
def _empty_root() -> RefinedRoot:
    # Numba needs the same return layout even for a search that yielded no root.
    empty = _invalid_rmw_state(STATUS_OK)
    return RefinedRoot(math.nan, math.nan, empty, empty, False)


@njit
def _exhausted(evaluations: int, tier: int) -> SearchResult:
    return SearchResult(SearchOutcome.EXHAUSTED, _empty_root(), STATUS_OK, evaluations, tier)


@njit
def _search_failure(status: int, evaluations: int, tier: int) -> SearchResult:
    return SearchResult(SearchOutcome.FAILED, _empty_root(), status, evaluations, tier)


@njit
def predict_root(surface: Point, ctx: ColumnContext) -> SearchResult:
    """March down from sea level by Picard and secant steps to the first sign change.

    Stop if F stops rising or the floor is reached. A miss here leaves the full
    search open. Even a successful prediction can have skipped another equilibrium.
    """
    if ctx.p_floor > surface.p:
        return _exhausted(0, TIER_ORDINARY)
    if abs(surface.f) <= _ROOT_TOL_PA:
        root = RefinedRoot(surface.p, surface.f, surface.state, surface.state, False)
        return _found(root, 0, TIER_ORDINARY)
    if ctx.p_floor >= surface.p:
        return _exhausted(0, TIER_ORDINARY)

    prev = surface
    p = prev.p + prev.f  # Picard step G(p_msl)
    if p >= prev.p:
        p = prev.p * (1.0 - 1e-12)
    p = max(p, _MAX_INITIAL_STEP_RATIO * prev.p, ctx.p_floor)
    evals = 0
    for _ in range(_MAX_BRACKET_STEPS):
        current = evaluate_point(p, ctx)
        evals += 1
        if not current.state.ok:
            return _search_failure(current.state.failure_status, evals, TIER_ORDINARY)
        if current.f >= 0.0:
            return _refine_eyewall_root(current, prev, ctx, evals, TIER_ORDINARY)
        if current.f <= prev.f or p <= ctx.p_floor:
            break
        slope = (current.f - prev.f) / (p - prev.p)
        min_drop = max(_MIN_BRACKET_STEP_PA, min((1.0 - _BRACKET_STEP_MAX_RATIO) * p, -current.f))
        p_next = min(p - _SECANT_STEP_GAIN * (current.f / slope), p - min_drop)
        p_next = max(p_next, _BRACKET_STEP_MIN_RATIO * p, ctx.p_floor)
        prev = current
        p = p_next
    return _exhausted(evals, TIER_ORDINARY)


@njit
def _refine_eyewall_root(
    left: Point, right: Point, ctx: ColumnContext, evals: int, tier: int
) -> SearchResult:
    """Refine the sign-changing bracket ``[a, b]`` via Chandrupatla (1997) IQI/bisection.

    A bracket that collapses onto a nonzero residual is a discontinuous outflow jump
    (``is_jump=True``) when :func:`_has_outflow_jump` confirms it, and a failure otherwise.

    The pressure returned is the end of the final bracket at which ``F >= 0``, so that the
    equilibrium is still inside ``[p_rmw, p_msl]`` when ``p_rmw`` comes back as the floor of
    another solve. The state and the residual returned are those of the end with the smaller
    ``|F|``; the two ends lie within the root tolerance of each other, and they differ by
    more than rounding only at a jump.
    """
    a, f_a, state_a = left.p, left.f, left.state
    b, f_b, state_b = right.p, right.f, right.state
    if f_a == 0.0:
        return _found(RefinedRoot(a, f_a, state_a, state_b, False), evals, tier)
    if f_b == 0.0:
        return _found(RefinedRoot(b, f_b, state_b, state_a, False), evals, tier)
    if (f_a >= 0.0) == (f_b >= 0.0):
        return _search_failure(STATUS_SOLVER_NONCONVERGENCE, evals, tier)

    x1, f1, s1 = a, f_a, state_a
    x2, f2, s2 = b, f_b, state_b
    x3, f3 = b, f_b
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
        point = evaluate_point(xt, ctx)
        ft, st = point.f, point.state
        if not st.ok:
            return _search_failure(st.failure_status, evals, tier)
        if (ft >= 0.0) == (f1 >= 0.0):
            x3, f3 = x1, f1
        else:
            x3, f3 = x2, f2
            x2, f2, s2 = x1, f1, s1
        x1, f1, s1 = xt, ft, st

    if abs(x2 - x1) > _MAX_CONVERGED_WIDTH_PA and f1 != 0.0 and f2 != 0.0:
        return _search_failure(STATUS_SOLVER_NONCONVERGENCE, evals, tier)
    p_plus = x1 if f1 >= 0.0 else x2
    if abs(f1) <= abs(f2):
        f_best, s_best, s_other = f1, s1, s2
    else:
        f_best, s_best, s_other = f2, s2, s1
    if abs(f_best) <= _JUMP_RESIDUAL_TOL_PA:
        return _found(RefinedRoot(p_plus, f_best, s_best, s_other, False), evals, tier)

    s_lo, s_hi = (s1, s2) if x1 <= x2 else (s2, s1)
    if _has_outflow_jump(s_lo, s_hi, ctx.opts.dissipative_heating):
        return _found(RefinedRoot(p_plus, f_best, s_best, s_other, True), evals, tier)
    return _search_failure(STATUS_SOLVER_NONCONVERGENCE, evals, tier)
