"""Numerical parcel and fixed-point curves used by the sounding plot."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, NamedTuple

import numpy as np

from ._column import (
    ColumnContext,
    RmwState,
    _eval_ctx_residual,
    compute_p_floor,
    pressure_drop,
)
from ._potential_intensity import PotentialIntensityOptions, potential_intensity
from .constants import EMANUEL_THERMO, ThermoConstants
from .parcel import (
    Environment,
    equilibrate_parcel_launch,
    integrate_layer_buoyancy,
    lift_parcel_prepared,
    step_parcel_level,
)
from .status import PARCEL_FAILURE_MIN, PARCEL_OK, PARCEL_TOP_TRUNCATED, PotentialIntensityStatus
from .thermodynamics import (
    density_temperature,
    latent_heat,
    saturation_vapor_pressure,
    total_entropy,
    vapor_pressure,
)
from .thermodynamics import mixing_ratio as calc_mixing_ratio

_DEFAULT_OPTIONS = PotentialIntensityOptions()


@dataclass(frozen=True)
class ParcelCandidateLNB:
    """One candidate level of neutral buoyancy (down-crossing of parcel buoyancy)."""

    p_lnb_pa: float
    t_outflow_k: float
    work_j_kg: float
    is_top_truncated: bool
    is_selected: bool


@dataclass(frozen=True)
class BuoyancyRegion:
    """Contiguous buoyant (b >= 0) or non-buoyant (b <= 0) polygon up to highest candidate LNB."""

    is_positive: bool
    p_pa: np.ndarray
    buoyancy_k: np.ndarray
    work_j_kg: float
    p_mid_pa: float


@dataclass(frozen=True)
class ParcelProfileCurves:
    """Parcel ascent curves, discrete sounding-level buoyancies, regions, and candidate LNBs."""

    p_pa: np.ndarray
    t_parcel_k: np.ndarray
    tv_parcel_k: np.ndarray
    tv_env_k: np.ndarray
    buoyancy_k: np.ndarray
    work_j_kg: np.ndarray
    level_p_pa: np.ndarray
    level_buoyancy_k: np.ndarray
    candidates: tuple[ParcelCandidateLNB, ...]
    regions: tuple[BuoyancyRegion, ...]
    p_launch_pa: float
    p_lcl_pa: float
    p_lfc_pa: float
    p_outflow_pa: float
    t_outflow_k: float
    cape_j_kg: float


@dataclass(frozen=True)
class CandidateBranchCurve:
    """Continuous candidate-LNB branch ``c`` across eyewall pressure ``p_rmw``."""

    p_rmw_pa: np.ndarray
    work_j_kg: np.ndarray
    f_pa: np.ndarray
    p_outflow_pa: np.ndarray
    t_outflow_k: float
    selected_mask: np.ndarray
    role: str  # "shallow", "deep", "single", or "mid"


@dataclass(frozen=True)
class FixedPointScanCurves:
    """Eyewall fixed-point residual ``F(p_rmw) = G(p_rmw) - p_rmw`` and candidate branches."""

    p_rmw_pa: np.ndarray
    f_pa: np.ndarray
    g_pa: np.ndarray
    p_outflow_pa: np.ndarray
    t_outflow_k: np.ndarray
    cape_star_j_kg: np.ndarray
    cape_boundary_j_kg: np.ndarray
    jump_indices: np.ndarray
    branches: tuple[CandidateBranchCurve, ...] = ()


def _bolton_dewpoint(ev: float, thermo: ThermoConstants) -> float:
    """Invert Bolton (1980) ``e_s(T) = ev`` for ``T`` (K); ``nan`` beyond the formula's pole."""
    ln_ratio = math.log(ev / thermo.es0)
    denom = thermo.bolton_a - ln_ratio
    return thermo.t_freeze + thermo.bolton_b * ln_ratio / denom if denom > 0.0 else math.nan


def _dewpoint_from_mixing_ratio(
    p_pa: np.ndarray, r_kg: np.ndarray, thermo: ThermoConstants
) -> np.ndarray:
    """Environmental dewpoint (K) from mixing ratio; ``nan`` where the inputs are unusable."""
    td = np.full_like(p_pa, np.nan, dtype=np.float64)
    for i, (pv, rv) in enumerate(zip(p_pa.tolist(), r_kg.tolist(), strict=True)):
        if math.isfinite(pv) and math.isfinite(rv) and pv > 0.0 and rv > 0.0:
            ev = rv * pv / (thermo.eps + rv)
            if 0.0 < ev < pv:
                td[i] = _bolton_dewpoint(ev, thermo)
    return td


def _entropy_conserving_lcl_pa(
    t_parcel: float, r_parcel: float, p_parcel: float, thermo: ThermoConstants
) -> float:
    """Find lifting condensation level pressure (Pa) where ``s_parcel == s_sat(T_sat(r, p), p)``."""
    finite = math.isfinite(t_parcel) and math.isfinite(r_parcel) and math.isfinite(p_parcel)
    if not finite or r_parcel <= 0.0 or p_parcel <= 0.0:
        return math.nan
    if vapor_pressure(r_parcel, p_parcel, thermo) >= saturation_vapor_pressure(t_parcel, thermo):
        return p_parcel
    s_parcel = total_entropy(t_parcel, r_parcel, p_parcel, thermo)
    lo, hi = 1.0, p_parcel
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        ev_m = vapor_pressure(r_parcel, mid, thermo)
        t_sat = _bolton_dewpoint(ev_m, thermo) if 0.0 < ev_m < mid else math.nan
        if math.isnan(t_sat):
            lo = mid
            continue
        s_sat = (
            (thermo.cpd + r_parcel * thermo.cl) * math.log(t_sat)
            - thermo.rd * math.log(mid - ev_m)
            + latent_heat(t_sat, thermo) * r_parcel / t_sat
        )
        if s_parcel < s_sat:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class _Parcel:
    """Entropy-conserving parcel marched upward from its launch level via ``step_parcel_level``.

    ``t`` and ``r_vapor`` start at the equilibrated launch state and then hold the latest
    converged level, which warm-starts the next solve exactly as in ``lift_parcel_prepared``.
    """

    def __init__(
        self, t: float, r: float, p: float, pseudo_adiabatic: bool, thermo: ThermoConstants
    ) -> None:
        self.p_launch = p
        self.log_p = math.log(p)
        self.thermo = thermo
        entropy = total_entropy(t, r, p, thermo)
        kappa_dry = thermo.rd / thermo.cpd
        kappa_moist = (thermo.rd + r * thermo.rv) / (thermo.cpd + r * thermo.cpv)
        self._launch = (t, r, p, self.log_p, entropy, kappa_dry, kappa_moist)
        self._r_launch = r
        self._pseudo_adiabatic = pseudo_adiabatic
        self.t, self.r_vapor, _ = equilibrate_parcel_launch(t, r, p, entropy, thermo)

    def step(self, p: float, log_p: float) -> bool:
        """Advance to pressure ``p``; on non-convergence keep the previous ``T`` and ``r_v``."""
        t, r_vapor, converged = step_parcel_level(
            p, log_p, *self._launch, self.t, self.r_vapor, self.log_p, self.thermo
        )
        if converged:
            self.t, self.r_vapor = t, r_vapor
        self.log_p = log_p
        return converged

    def density_temperature(self) -> float:
        """Parcel ``T_rho`` (K) at the current level (condensate-loaded unless pseudo-adiabatic)."""
        r_total = self.r_vapor if self._pseudo_adiabatic else self._r_launch
        return density_temperature(self.t, r_total, self.r_vapor, self.thermo)


class _LevelAscent(NamedTuple):
    """Parcel buoyancy at the launch pressure and at every sounding level above it."""

    p: list[float]
    buoyancy: list[float]
    tv_env: list[float]
    candidates: list[ParcelCandidateLNB]
    regions: list[BuoyancyRegion]


def _opposite_signs(a: float, b: float) -> bool:
    return (a > 0.0 and b < 0.0) or (a < 0.0 and b > 0.0)


def _buoyancy_region(seg_p: list[float], seg_b: list[float], rd: float) -> BuoyancyRegion | None:
    """Build the signed work polygon spanned by buoyancy nodes between two ``b = 0`` crossings."""
    arr_p = np.asarray(seg_p, dtype=np.float64)
    arr_b = np.asarray(seg_b, dtype=np.float64)
    if float(np.max(np.abs(arr_b))) < 1e-9:
        return None
    log_lo, log_hi = np.log(arr_p[:-1]), np.log(arr_p[1:])
    dln = log_lo - log_hi
    b_pair = arr_b[:-1] + arr_b[1:]
    weights = np.abs(b_pair) * dln  # label anchor: |work|-weighted mean of log(p)
    total_weight = float(np.sum(weights))
    if total_weight > 0.0:
        p_mid = math.exp(float(np.sum(0.5 * (log_lo + log_hi) * weights) / total_weight))
    else:
        p_mid = math.sqrt(arr_p[0] * arr_p[-1])
    is_positive = float(np.sum(arr_b)) >= 0.0
    work = float(np.sum(0.5 * rd * dln * b_pair))
    return BuoyancyRegion(is_positive, arr_p, arr_b, work, p_mid)


def _work_regions(
    node_p: list[float], node_b: list[float], p_top: float, rd: float
) -> list[BuoyancyRegion]:
    """Split buoyancy nodes at each ``b = 0`` into signed work polygons, stopping at ``p_top``."""
    regions: list[BuoyancyRegion | None] = []
    seg_p, seg_b = [node_p[0]], [node_b[0]]
    for pm, bm in zip(node_p[1:], node_b[1:], strict=True):
        if pm < p_top - 1e-7:
            break
        seg_p.append(pm)
        seg_b.append(bm)
        if bm == 0.0:
            regions.append(_buoyancy_region(seg_p, seg_b, rd))
            seg_p, seg_b = [pm], [0.0]
    if len(seg_p) >= 2:
        regions.append(_buoyancy_region(seg_p, seg_b, rd))
    return [reg for reg in regions if reg is not None]


def _lift_through_levels(parcel: _Parcel, env: Environment) -> _LevelAscent:
    """Lift a freshly launched ``parcel`` through ``env``, keeping every level.

    Mirrors ``lift_parcel_prepared`` but returns buoyancy at the launch pressure and each level
    above it, every candidate LNB (the maximum-work one flagged as selected), and the signed
    work polygons below the highest candidate LNB.
    """
    p_env, log_p_env, t_env, tv_env = (a.tolist() for a in (env.p, env.log_p, env.T, env.Tv))
    p_parcel, rd = parcel.p_launch, parcel.thermo.rd
    nlvl = len(p_env)
    jmin = next((j for j in range(nlvl) if p_env[j] <= p_parcel), nlvl)
    if jmin == nlvl:
        return _LevelAscent([], [], [], [], [])

    # Interpolate environmental density temperature and temperature to the launch pressure.
    tv_launch = tv_env[jmin]
    t_lower = t_env[jmin]
    if jmin > 0:
        w = (parcel.log_p - log_p_env[jmin]) / (log_p_env[jmin - 1] - log_p_env[jmin])
        tv_launch += w * (tv_env[jmin - 1] - tv_env[jmin])
        t_lower += w * (t_env[jmin - 1] - t_env[jmin])

    b_lower = parcel.density_temperature() - tv_launch
    log_p_lower = parcel.log_p
    work = 0.0
    levels = _LevelAscent([p_parcel], [b_lower], [tv_launch], [], [])
    node_p, node_b = [p_parcel], [b_lower]  # levels plus exact b = 0 crossings
    for j in range(jmin, nlvl):
        pj, log_pj = p_env[j], log_p_env[j]
        if pj == p_parcel:
            t_lower = t_env[j]
            continue
        if not parcel.step(pj, log_pj):
            break
        b_upper = parcel.density_temperature() - tv_env[j]
        depth = log_p_lower - log_pj
        if _opposite_signs(b_lower, b_upper):
            frac = b_lower / (b_lower - b_upper)
            node_p.append(pj * math.exp((1.0 - frac) * depth))
            node_b.append(0.0)

        work_next, peak, frac_lnb = integrate_layer_buoyancy(work, b_lower, b_upper, depth, rd)
        if not math.isnan(frac_lnb) and peak > 0.0:
            p_lnb = pj * math.exp((1.0 - frac_lnb) * depth)
            t_out = t_lower + frac_lnb * (t_env[j] - t_lower)
            levels.candidates.append(ParcelCandidateLNB(p_lnb, t_out, peak, False, False))

        work = work_next
        levels.p.append(pj)
        levels.buoyancy.append(b_upper)
        levels.tv_env.append(tv_env[j])
        node_p.append(pj)
        node_b.append(b_upper)
        log_p_lower = log_pj
        b_lower = b_upper
        t_lower = t_env[j]

    if b_lower > 0.0 and work > 0.0:  # still buoyant at the sounding top
        levels.candidates.append(ParcelCandidateLNB(p_env[-1], t_lower, work, True, False))

    cands = levels.candidates
    if cands:
        best = max(range(len(cands)), key=lambda i: cands[i].work_j_kg)
        cands[best] = replace(cands[best], is_selected=True)
        p_highest_lnb = min(c.p_lnb_pa for c in cands)
        levels.regions.extend(_work_regions(node_p, node_b, p_highest_lnb, rd))
    return levels


def trace_parcel_profile(
    *,
    t_parcel: float,
    r_parcel: float,
    p_parcel: float,
    env: Environment,
    pseudo_adiabatic: bool = False,
    thermo: ThermoConstants = EMANUEL_THERMO,
    substeps: int = 4,
) -> ParcelProfileCurves | None:
    """Trace parcel ascent curves matching BE02's piecewise-linear-in-log(p) work integral.

    Parcel ``T`` and ``T_rho`` are evaluated along the entropy-conserving adiabat on a refined
    log-pressure grid for smooth Skew-T rendering, while ``buoyancy_k`` and ``work_j_kg`` follow
    the exact layer-by-layer log-pressure linear interpolation used by ``lift_parcel_prepared``
    (including exact ``b = 0`` crossings), ensuring ``work_j_kg`` at ``p_outflow`` equals
    ``CAPE*`` to floating-point round-off on any sounding resolution.
    """
    ascent = lift_parcel_prepared(
        t_parcel, r_parcel, p_parcel, env, pseudo_adiabatic=pseudo_adiabatic, thermo=thermo
    )
    if ascent.status >= PARCEL_FAILURE_MIN or len(env.p) < 2 or p_parcel <= env.p[-1]:
        return None
    launch = (t_parcel, r_parcel, p_parcel, pseudo_adiabatic, thermo)
    levels = _lift_through_levels(_Parcel(*launch), env)
    if len(levels.p) < 2:
        return None

    # Refine each layer in log(p): (p, linear b, linear env T_rho) nodes incl. b = 0 crossings.
    n_sub = max(1, int(substeps))
    nodes = [(float(levels.p[0]), levels.buoyancy[0], levels.tv_env[0])]
    for m in range(1, len(levels.p)):
        log_p_lo, log_p_hi = math.log(levels.p[m - 1]), math.log(levels.p[m])
        b_lo, b_hi = levels.buoyancy[m - 1], levels.buoyancy[m]
        tve_lo, tve_hi = levels.tv_env[m - 1], levels.tv_env[m]

        fracs = [s / n_sub for s in range(1, n_sub)]
        if _opposite_signs(b_lo, b_hi):
            f_zero = b_lo / (b_lo - b_hi)
            if all(abs(f_zero - fr) > 1e-12 for fr in fracs):
                fracs.append(f_zero)
                fracs.sort()
        for fr in [*fracs, 1.0]:
            if fr == 1.0:
                nodes.append((levels.p[m], b_hi, tve_hi))
                continue
            p_cur = math.exp(log_p_lo + fr * (log_p_hi - log_p_lo))
            b_cur = b_lo + fr * (b_hi - b_lo)
            b_cur = 0.0 if abs(b_cur) < 1e-15 else b_cur
            nodes.append((p_cur, b_cur, tve_lo + fr * (tve_hi - tve_lo)))

    columns = zip(*nodes, strict=True)
    p_grid, buoy_grid, tv_env_grid = (np.array(col, dtype=np.float64) for col in columns)
    t_par_grid = np.empty_like(p_grid)
    tv_par_grid = np.empty_like(p_grid)
    work_grid = np.zeros_like(p_grid)
    parcel = _Parcel(*launch)
    work = 0.0
    for k, (pk, b_k, _) in enumerate(nodes):
        log_pk = math.log(pk)
        depth = parcel.log_p - log_pk
        parcel.step(pk, log_pk)
        t_par_grid[k] = parcel.t
        tv_par_grid[k] = parcel.density_temperature()
        if k > 0:
            work = integrate_layer_buoyancy(work, nodes[k - 1][1], b_k, depth, thermo.rd)[0]
            work_grid[k] = work

    return ParcelProfileCurves(
        p_pa=p_grid,
        t_parcel_k=t_par_grid,
        tv_parcel_k=tv_par_grid,
        tv_env_k=tv_env_grid,
        buoyancy_k=buoy_grid,
        work_j_kg=work_grid,
        level_p_pa=np.asarray(levels.p, dtype=np.float64),
        level_buoyancy_k=np.asarray(levels.buoyancy, dtype=np.float64),
        candidates=tuple(levels.candidates),
        regions=tuple(levels.regions),
        p_launch_pa=p_parcel,
        p_lcl_pa=_entropy_conserving_lcl_pa(t_parcel, r_parcel, p_parcel, thermo),
        p_lfc_pa=float(ascent.p_lfc),
        p_outflow_pa=float(ascent.p_outflow),
        t_outflow_k=float(ascent.t_outflow),
        cape_j_kg=float(ascent.cape),
    )


class _BranchTrack:
    """One candidate LNB followed across consecutive scan pressures."""

    def __init__(self, n_points: int, p_lnb: float) -> None:
        self.work = np.full(n_points, np.nan)
        self.f = np.full(n_points, np.nan)
        self.p_outflow = np.full(n_points, np.nan)
        self.selected = np.zeros(n_points, dtype=bool)
        self.t_outflow: list[float] = []
        self.last_k = -99
        self.last_p_lnb = p_lnb


def _build_candidate_branches(
    p_seq: np.ndarray, cape_boundary: np.ndarray, cape_star: np.ndarray, ctx: ColumnContext
) -> tuple[CandidateBranchCurve, ...]:
    """Track candidate LNBs across ``p_seq`` and build continuous ``W_c(p)`` and ``F_c(p)``."""
    n_pts = len(p_seq)
    env, opts, thermo = ctx.env, ctx.opts, ctx.thermo
    tracks: list[_BranchTrack] = []
    for k in range(n_pts):
        pk = float(p_seq[k])
        p_launch = min(pk, float(env.p[0]))
        if p_launch <= max(ctx.es_sst, ctx.ev_surface):
            continue
        r_sat = calc_mixing_ratio(ctx.es_sst, p_launch, thermo)
        tv_surf = 0.5 * (float(env.Tv[0]) + density_temperature(ctx.sst, r_sat, r_sat, thermo))
        parcel = _Parcel(ctx.sst, r_sat, p_launch, opts.pseudo_adiabatic, thermo)

        claimed: set[int] = set()
        for cand in _lift_through_levels(parcel, env).candidates:
            # Continue the nearest live, unclaimed track within 0.20 in ln(p_lnb), else start one.
            best_t = -1
            best_dist = 0.20
            for t_i, trk in enumerate(tracks):
                if t_i in claimed or trk.last_k < k - 2:
                    continue
                dist = abs(math.log(cand.p_lnb_pa / trk.last_p_lnb))
                if dist < best_dist:
                    best_dist = dist
                    best_t = t_i
            if best_t == -1:
                best_t = len(tracks)
                tracks.append(_BranchTrack(n_pts, cand.p_lnb_pa))
            claimed.add(best_t)
            trk = tracks[best_t]
            trk.last_k = k
            trk.last_p_lnb = cand.p_lnb_pa
            trk.work[k] = cand.work_j_kg
            trk.p_outflow[k] = cand.p_lnb_pa
            trk.t_outflow.append(cand.t_outflow_k)
            trk.selected[k] = cand.is_selected

            # Candidate-branch residual F_c(p) = G_c(p) - p using BE02 pressure_drop() with
            # CAPE*(p) = max_j W_j(p) and candidate outflow temperature T_{O,c}(p):
            cape_b = float(cape_boundary[k]) if math.isfinite(cape_boundary[k]) else 0.0
            cape_s = max(0.0, cand.work_j_kg)
            if math.isfinite(cape_star[k]):
                cape_s = float(cape_star[k])
            rat = (ctx.sst / cand.t_outflow_k) if opts.dissipative_heating else 1.0
            status = PARCEL_TOP_TRUNCATED if cand.is_top_truncated else PARCEL_OK
            # Only the CAPEs, ``rat`` and ``tv_surface`` enter pressure_drop(); the outflow level
            # is recorded and the remaining RmwState fields (the LFCs) are fillers.
            outflow = (cand.t_outflow_k, cand.p_lnb_pa, math.nan, math.nan, status)
            state = RmwState(cape_b, cape_s, rat, tv_surf, *outflow, 0, True)
            g_c = pressure_drop(state, ctx.cape_ambient, ctx.p_msl, opts.ck_cd, thermo.rd, 0.5)
            trk.f[k] = g_c - pk

    # Keep tracks seen at least twice, ordered from shallow (high outflow pressure) to deep.
    valid = [trk for trk in tracks if int(np.sum(np.isfinite(trk.work))) >= 2]
    valid.sort(key=lambda trk: float(np.nanmedian(trk.p_outflow)), reverse=True)
    branches: list[CandidateBranchCurve] = []
    for i, trk in enumerate(valid):
        if len(valid) == 1:
            role = "single"
        elif i == 0:
            role = "shallow"
        else:
            role = "deep" if i == len(valid) - 1 else "mid"
        t_outflow = float(np.mean(trk.t_outflow))
        curves = (p_seq.copy(), trk.work, trk.f, trk.p_outflow, t_outflow, trk.selected, role)
        branches.append(CandidateBranchCurve(*curves))
    return tuple(branches)


class _ScanPoint(NamedTuple):
    """One residual evaluation, in ``FixedPointScanCurves`` field order (``nan`` where invalid)."""

    p_rmw_pa: float
    f_pa: float
    g_pa: float
    p_outflow_pa: float
    t_outflow_k: float
    cape_star_j_kg: float
    cape_boundary_j_kg: float


def _scan_point(p_rmw: float, f: float, g: float, state: RmwState) -> _ScanPoint:
    cape_star, cape_boundary = state.cape_saturated, state.cape_boundary
    return _ScanPoint(p_rmw, f, g, state.p_outflow, state.t_outflow, cape_star, cape_boundary)


def _bisect_outflow_jump(ctx: ColumnContext, prev: _ScanPoint, cur: _ScanPoint) -> list[_ScanPoint]:
    """Bisect an outflow-level jump between two scan points down to its two edges.

    Returns the high-pressure edge then the low-pressure edge, or ``[]`` when the outflow
    level does not jump between ``prev`` and ``cur`` or the residual stays continuous.
    """
    po_prev, po_cur = prev.p_outflow_pa, cur.p_outflow_pa
    both_finite = math.isfinite(po_prev) and math.isfinite(po_cur)
    if both_finite:
        is_jump = abs(math.log(po_cur / po_prev)) > 0.015
    else:
        is_jump = math.isfinite(po_prev) != math.isfinite(po_cur)
    if not (is_jump and math.isfinite(prev.f_pa) and math.isfinite(cur.f_pa)):
        return []

    p_a, p_b = cur.p_rmw_pa, prev.p_rmw_pa
    for _ in range(38):
        p_mid = 0.5 * (p_a + p_b)
        po_mid = _eval_ctx_residual(p_mid, ctx)[1].p_outflow
        if both_finite and math.isfinite(po_mid):
            on_prev_side = abs(po_mid - po_prev) < 0.25 * abs(po_cur - po_prev)
        else:
            on_prev_side = math.isfinite(po_mid) == math.isfinite(po_prev)
        if on_prev_side:
            p_b = p_mid
        else:
            p_a = p_mid
    f_a, state_a = _eval_ctx_residual(p_a, ctx)
    f_b, state_b = _eval_ctx_residual(p_b, ctx)
    if abs(f_b - f_a) > 1.0:
        return [
            _scan_point(p_b, f_b, f_b + p_b, state_b),
            _scan_point(p_a, f_a, f_a + p_a, state_a),
        ]
    return []


def _auto_scan_floor_pa(ctx: ColumnContext, options: PotentialIntensityOptions) -> float:
    """Choose a lower scan pressure that frames the returned equilibria (or hypercane turnover)."""
    msl, env = ctx.p_msl, ctx.env
    sounding: dict[str, Any] = {"p": env.p, "t": env.T, "mixing_ratio": env.R}
    solve = partial(
        potential_intensity, sst=ctx.sst, msl=msl, **sounding, thermo=ctx.thermo, diagnostics=True
    )
    res_u = solve(options=replace(options, equilibrium="upper"))
    res_l = solve(options=replace(options, equilibrium="lower"))
    if res_u.status == PotentialIntensityStatus.HYPERCANE_NO_EQUILIBRIUM:
        return max(ctx.p_floor, 0.45 * msl)
    if res_l.ok and res_l.diagnostics is not None:
        drop = max(msl - float(res_l.diagnostics.p_rmw), 150.0)
        return msl - min(max(1.85 * drop, 320.0), msl - ctx.p_floor)
    return max(ctx.p_floor, msl - 2500.0)


def scan_fixed_point_curve(
    *,
    sst: float,
    msl: float,
    env: Environment,
    options: PotentialIntensityOptions = _DEFAULT_OPTIONS,
    thermo: ThermoConstants = EMANUEL_THERMO,
    p_min_scan_pa: float | None = None,
    n_points: int = 200,
) -> FixedPointScanCurves | None:
    """Scan ``F(p_rmw) = G(p_rmw) - p_rmw`` and candidate branches across ``[p_lo, msl]``."""
    if not (math.isfinite(sst) and math.isfinite(msl)) or len(env.p) < 2:
        return None
    if sst <= 100.0 or sst >= 373.15 or msl <= 0.0:
        return None
    es_sst = saturation_vapor_pressure(sst, thermo)
    ev_surf = vapor_pressure(float(env.R[0]), msl, thermo)
    if max(es_sst, ev_surf) >= min(msl, float(env.p[0])):
        return None
    asc_amb = lift_parcel_prepared(
        float(env.T[0]), float(env.R[0]), float(env.p[0]), env, options.pseudo_adiabatic, thermo
    )
    if asc_amb.status >= PARCEL_FAILURE_MIN:
        return None
    kopts = options._to_kernel_options()
    p_floor = float(compute_p_floor(es_sst, ev_surf, env, kopts.p_rmw_min, thermo))
    if p_floor >= msl:
        return None
    cape_amb = float(asc_amb.cape)
    ctx = ColumnContext(sst, es_sst, ev_surf, env, cape_amb, msl, p_floor, kopts, thermo)
    if p_min_scan_pa is None:
        p_min_scan_pa = _auto_scan_floor_pa(ctx, options)

    grid: list[_ScanPoint] = []
    for p_rmw in np.linspace(msl, max(p_floor, float(p_min_scan_pa)), n_points).tolist():
        f_val, state = _eval_ctx_residual(p_rmw, ctx)
        if state.ok:
            g_val = pressure_drop(state, cape_amb, msl, kopts.ck_cd, thermo.rd, 0.5)
            grid.append(_scan_point(p_rmw, f_val, g_val, state))
        else:
            grid.append(_ScanPoint(p_rmw, *([math.nan] * 6)))

    # Insert the two bisected edges of every outflow-level jump between neighbouring grid points.
    points = grid[:1]
    jump_indices: list[int] = []
    for prev, cur in zip(grid, grid[1:], strict=False):
        edges = _bisect_outflow_jump(ctx, prev, cur)
        if edges:
            points.extend(edges)
            jump_indices.append(len(points) - 1)
        points.append(cur)

    curves = {
        name: np.array([point[i] for point in points], dtype=np.float64)
        for i, name in enumerate(_ScanPoint._fields)
    }
    branches = _build_candidate_branches(
        curves["p_rmw_pa"], curves["cape_boundary_j_kg"], curves["cape_star_j_kg"], ctx
    )
    jumps = np.asarray(jump_indices, dtype=np.int64)
    return FixedPointScanCurves(**curves, jump_indices=jumps, branches=branches)
