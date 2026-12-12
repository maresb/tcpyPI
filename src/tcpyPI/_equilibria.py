"""Which equilibria does a column have? A fast uniqueness proof and two exhaustive sweeps.

An equilibrium is a ``[+, -]`` sign change of ``F(p) = G(p) - p``. ``predict_root`` finds one;
this module settles whether it is the only one, using the bounds of ``_bounds.py``:

- :func:`is_only_equilibrium` is the common path. It shows ``F > 0`` from the floor up to a
  point ``a`` just below the candidate, ``F < 0`` from the top down to a point ``b`` above it
  (most often the top itself), and ``G' < 1`` on ``[a, b]``, where ``F`` is therefore strictly
  decreasing and has a single root.
- :func:`highest_equilibrium` and :func:`lowest_equilibrium` handle the rare column for which
  that proof does not go through, among them every column with several equilibria.

``docs/solver_mathematics.md`` states the bounds and proves the three procedures correct.
"""

from __future__ import annotations

from typing import NamedTuple

from ._bounds import (
    OutflowSlopes,
    exact_g_interval_bounds,
    fast_g_lower_bound,
    g_lower_bound_without_ascent,
    g_slope_bounds,
    g_slope_bounds_by_outflow,
    launch_pressure_cap,
    needs_full_cape_bounds,
)
from ._column import (
    _ROOT_TOL_PA,
    ColumnContext,
    Point,
    RefinedRoot,
    SearchOutcome,
    SearchResult,
    _exhausted,
    _found,
    _refine_eyewall_root,
    _search_failure,
    evaluate_point,
)
from ._numba import njit
from .status import (
    STATUS_OK,
    STATUS_SOLVER_NONCONVERGENCE,
    TIER_EXCEPTIONAL,
    TIER_GLOBAL,
    TIER_ORDINARY,
    TIER_REFINED,
)

# --- Uniqueness proof ---
# Window ratios b / a tried, widest first, by the ascent-free exclusion from the floor.
_ASCENT_FREE_WINDOW_RATIOS: tuple[float, float, float, float] = (2.5, 1.5, 1.2, 1.08)
# Distance below the root (as a fraction of the pressure) at which the slope bound is first tried;
# it holds over a wider stretch without dissipative heating, where T_out does not enter.
_SLOPE_TRY_FRAC: float = 0.045
_SLOPE_TRY_FRAC_NO_DISSIPATION: float = 0.12
# After a failed slope bound, the next one waits until the wider of the two gaps beside the root
# shrank this much; the proof gives up after this many failures.
_SLOPE_RETRY_SHRINK: float = 0.4
_MAX_SLOPE_TRIES: int = 4
# An exclusion step that gains less than this fraction of the remaining gap (or 1 Pa) has stalled.
_STALL_FRAC: float = 0.05
_MAX_EXCLUSION_STEPS: int = 40
# Largest |r0 - G(p_cap)| (Pa) for which a candidate above p_cap is the constant-zone root.
_CONSTANT_ZONE_ROOT_TOL_PA: float = 1e-6

# --- Sweeps ---
# First cell as a fraction of the pressure.
_SWEEP_FIRST_CELL: float = 0.05
# A cell no wider than the root tolerance cannot be resolved further and is decided by the signs
# of F at its two ends; an outflow switch is located to the same width.
_SWEEP_MIN_CELL_PA: float = _ROOT_TOL_PA
_MAX_SWITCH_BISECTIONS: int = 64
# Narrowing a cell usually leaves an outflow switch outside it. A switch is located only in a
# cell narrower than this (Pa), which the sweep reaches when it is held up at the switch. The
# value trades evaluations against bounds and does not affect the result.
_SWEEP_SWITCH_CELL_PA: float = 1.0
# A slope-cone step is taken when it clears at least this fraction of the cell.
_SWEEP_MIN_CONE_FRAC: float = 0.25
# Factor by which a cell that gave nothing is narrowed. The slope bound is tried on cells up to
# twice as wide as the last one it settled, and on none wider than this fraction of one it did not.
_SWEEP_SHRINK: float = 0.25
_SWEEP_MAX_STEPS: int = 20000


@njit
def is_only_equilibrium(
    r0: float, f_msl: float, ctx: ColumnContext
) -> tuple[bool, float, float, int]:
    """Try to prove that ``r0`` is the only equilibrium on ``[p_floor, p_msl]``.

    Returns ``(proved, a, b, tier)``. In either case ``F > 0`` on ``[p_floor, a)`` and ``F < 0`` on
    ``(b, min(p_msl, p_cap)]``; ``proved=False`` means undecided, never that a second
    equilibrium exists.
    """
    tier = TIER_ORDINARY
    env = ctx.env
    opts = ctx.opts
    p_msl = ctx.p_msl
    p_cap = launch_pressure_cap(env, opts)
    a, b = ctx.p_floor, min(p_msl, p_cap)
    if a >= b:
        return False, a, b, tier

    # Above p_cap the launch is capped, so G is constant there and F falls with slope -1:
    # that zone holds the root G(p_cap) if it lies inside, and no root otherwise.
    g_const = f_msl + p_msl
    in_const_zone = r0 >= p_cap
    if in_const_zone:
        if abs(r0 - g_const) > _CONSTANT_ZONE_ROOT_TOL_PA:
            return False, a, b, tier
        top = p_cap
    else:
        if p_msl > p_cap and g_const >= p_cap:
            return False, a, b, tier
        top = r0

    a = _exclude_without_ascent(a, top, ctx)
    if in_const_zone and a >= top:
        return True, a, b, tier

    # Advance only from below. A negative CAPE weight requires the full enclosure
    # even here. Otherwise a single ascent per parcel suffices at each step.
    slope_try = _SLOPE_TRY_FRAC if opts.dissipative_heating else _SLOPE_TRY_FRAC_NO_DISSIPATION
    for step in range(_MAX_EXCLUSION_STEPS):
        if not in_const_zone and top - a <= slope_try * b:
            return _prove_by_slope(a, top, b, _MAX_EXCLUSION_STEPS - step, tier, ctx)

        if needs_full_cape_bounds(ctx):
            tier = TIER_REFINED
        advance = _advance_lower(a, top, ctx)
        a = advance.pressure
        if not advance.ok:
            return False, a, b, tier
        if in_const_zone and advance.cleared:
            return True, a, b, tier
        if advance.stalled:
            if in_const_zone:
                return False, a, b, tier
            _, dg_hi, ok = g_slope_bounds(a, b, ctx, uniqueness=True)
            return ok and dg_hi < 1.0, a, b, TIER_REFINED
    return False, a, b, tier


@njit
def _exclude_without_ascent(a: float, top: float, ctx: ColumnContext) -> float:
    """Clear deep intervals using only the launch state and the environment."""
    t_warmest = ctx.env.T[0]
    for j in range(len(ctx.env.T)):
        t_warmest = max(t_warmest, ctx.env.T[j])

    # F > 0 on [a, e] whenever the lower bound on G exceeds e.
    while a < top:
        advanced = False
        for ratio in _ASCENT_FREE_WINDOW_RATIOS:
            e = min(top, ratio * a)
            if g_lower_bound_without_ascent(a, e, t_warmest, ctx) > e:
                a = e
                advanced = True
                break
        if not advanced:
            break
    return a


class _Advance(NamedTuple):
    pressure: float
    cleared: bool
    stalled: bool
    ok: bool


@njit
def _advance_lower(a: float, top: float, ctx: ColumnContext) -> _Advance:
    """G >= g on [a, top] proves F > 0 below g. A strict excess clears top too."""
    g, ok = fast_g_lower_bound(a, top, ctx)
    if not ok:
        return _Advance(a, cleared=False, stalled=False, ok=False)
    stalled = g - a <= max(1.0, _STALL_FRAC * (top - a))
    return _Advance(max(a, min(g, top)), cleared=g > top, stalled=stalled, ok=True)


@njit
def _prove_by_slope(
    a: float, top: float, b: float, remaining: int, tier: int, ctx: ColumnContext
) -> tuple[bool, float, float, int]:
    """Try G' < 1 on the remaining bracket. Tighten both sides only after a failed test.

    Only interval bounds remove pressure ranges. A stall or an exhausted budget
    passes the remaining bracket to the sweeps.
    """
    tries = 0
    w_try = max(top - a, b - top)
    for _ in range(remaining):
        tried = max(top - a, b - top) <= w_try
        if tried:
            dg_lo, dg_hi, ok = g_slope_bounds(a, b, ctx, uniqueness=True)
            if ok and dg_hi < 1.0:
                return True, a, b, tier
            tries += 1
            if tries == _MAX_SLOPE_TRIES or (ok and dg_lo >= 1.0):
                return False, a, b, tier
            tier = TIER_REFINED
            w_try = _SLOPE_RETRY_SHRINK * max(top - a, b - top)
        if top - a > w_try:
            advance = _advance_lower(a, top, ctx)
            a, stalled = advance.pressure, advance.stalled
            if not advance.ok:
                return False, a, b, tier
        else:
            _, g, ok_g = exact_g_interval_bounds(top, b, ctx)
            if not ok_g:
                return False, a, b, tier
            stalled = b - g <= max(1.0, _STALL_FRAC * (b - top))
            b = min(b, max(g, top))
        if stalled:
            if tried:
                return False, a, b, tier
            _, dg_hi, ok = g_slope_bounds(a, b, ctx, uniqueness=True)
            return ok and dg_hi < 1.0, a, b, tier
    return False, a, b, tier


@njit
def _bound_failure(a: float, b: float, ctx: ColumnContext, evals: int, tier: int) -> SearchResult:
    """Charge both endpoints and report a failing evaluation if there is one."""
    for p in (a, b):
        state = evaluate_point(p, ctx).state
        if not state.ok:
            return _search_failure(state.failure_status, evals + 2, tier)
    return _search_failure(STATUS_SOLVER_NONCONVERGENCE, evals + 2, tier)


class _Switch(NamedTuple):
    """Evaluated endpoints in pressure order, with any failed midpoint reported separately."""

    below: Point
    above: Point
    failure_status: int
    evaluations: int


@njit
def _outflow_switch_sides(
    lo: Point, hi: Point, slopes: OutflowSlopes, ctx: ColumnContext
) -> _Switch:
    """Close ``[lo, hi]`` onto the outflow switch between two evaluated points.

    The outflow levels at ``lo`` and ``hi`` lie on opposite sides of ``p_split``, and the cell
    holds a single switch (``g_slope_bounds_by_outflow``), so bisecting on the side finds it.
    ``F`` jumps there and can be positive on a wedge beside it that is narrower than any cell,
    so the sweeps check both sides. ``slopes.lower`` and ``slopes.upper`` bound ``G'`` over
    the launches whose outflow pressure lies above and below ``p_split``.

    The bisection ends when the bracket is as narrow as the root tolerance, or earlier once
    ``|F|`` at each end exceeds what ``F`` can change by across the bracket on that side of the
    switch: ``F`` then keeps the sign of its end value on either piece. It does not end early
    while ``F(lo) > 0 > F(hi)``, where the switch itself is the equilibrium and is wanted to the
    root tolerance.
    """
    lo_side = lo.state.p_outflow > slopes.p_split
    lower, upper = slopes.lower, slopes.upper
    m_lower = max(abs(lower[0] - 1.0), abs(lower[1] - 1.0))
    m_upper = max(abs(upper[0] - 1.0), abs(upper[1] - 1.0))
    m_lo, m_hi = (m_lower, m_upper) if lo_side else (m_upper, m_lower)
    evals = 0
    for _ in range(_MAX_SWITCH_BISECTIONS):
        w = hi.p - lo.p
        mid = 0.5 * (lo.p + hi.p)
        if w <= _SWEEP_MIN_CELL_PA or mid <= lo.p or mid >= hi.p:
            break
        if abs(lo.f) > m_lo * w and abs(hi.f) > m_hi * w and not (lo.f > 0.0 > hi.f):
            break
        evals += 1
        point = evaluate_point(mid, ctx)
        if not point.state.ok:
            return _Switch(lo, hi, point.state.failure_status, evals)
        if (point.state.p_outflow > slopes.p_split) == lo_side:
            lo = point
        else:
            hi = point
    return _Switch(lo, hi, STATUS_OK, evals)


@njit
def highest_equilibrium(
    surface: Point, p_neg: float, hint: SearchResult, ctx: ColumnContext
) -> SearchResult:
    """Highest equilibrium on ``[p_floor, p_msl]`` by a downward sweep.

    ``F < 0`` is known on ``(p_neg, min(p_msl, p_cap)]`` (pass ``p_msl`` if nothing is known).
    The sweep keeps ``F < 0`` on ``(d, p_msl]`` and lowers ``d`` through cells ``[c, d]``:

    - the upper bound ``g`` on ``G`` over the cell lies below ``c``: the cell is cleared;
    - ``G' < 1`` on the cell: ``F(c) < 0`` clears it, and otherwise it holds the equilibrium
      (``hint`` itself when that lies inside);
    - ``G' >= m`` on the cell: ``F(p) <= F(d) + (1 - m)(d - p)`` clears a stretch below ``d``;
    - the cell is no wider than the root tolerance: the signs of ``F`` at its ends decide it;
    - otherwise ``F < 0`` on ``(g, d]``, and the next cell is narrower.

    ``F`` jumps where the outflow level switches between two blocks of layers. Narrowing a cell
    usually leaves such a switch outside it; a sweep that is held up at one reaches cells below
    ``_SWEEP_SWITCH_CELL_PA``. Such a cell, if it can hold one switch only, is settled exactly:
    if the outflow levels at its two ends lie in different blocks the switch is located, ``F``
    is evaluated on both sides of it, and the cell ends there, so that the slope bound of one
    block applies to it.
    """
    tier = TIER_GLOBAL
    lo = ctx.p_floor
    if lo > surface.p:
        return _exhausted(0, tier)
    if abs(surface.f) <= _ROOT_TOL_PA:
        root = RefinedRoot(surface.p, surface.f, surface.state, surface.state, False)
        return _found(root, 0, tier)

    # Above the launch cap G is constant and its fixed point is known directly.
    cap = launch_pressure_cap(ctx.env, ctx.opts)
    negative = surface
    if surface.p > cap:
        g_const = surface.f + surface.p
        if g_const >= max(cap, lo):
            root = RefinedRoot(g_const, 0.0, surface.state, surface.state, False)
            return _found(root, 0, tier)
        if lo >= cap:
            return _exhausted(0, tier)
        negative = Point(cap, g_const - cap, g_const, surface.state)

    # d is the advancing boundary. The last evaluated negative point may lie above it.
    d = min(negative.p, p_neg)
    have_d = d == negative.p
    h = _SWEEP_FIRST_CELL * d
    w_slope = d
    switch = None
    w_switch = h
    evals = 0
    for _ in range(_SWEEP_MAX_STEPS):
        if d <= lo:
            if not have_d:
                floor = evaluate_point(lo, ctx)
                evals += 1
                if not floor.state.ok:
                    return _search_failure(floor.state.failure_status, evals, tier)
                if floor.f >= 0.0:
                    return _refine_eyewall_root(floor, negative, ctx, evals, tier)
            return _exhausted(evals, tier)

        if switch is not None and d <= switch.above.p:
            # F < 0 down to the switch. Check both sides before stepping across.
            if switch.above.f >= 0.0:
                return _refine_eyewall_root(switch.above, negative, ctx, evals, tier)
            if switch.below.f >= 0.0:
                return _refine_eyewall_root(switch.below, switch.above, ctx, evals, tier)
            negative = switch.below
            d, have_d = negative.p, True
            switch = None
            h = w_slope = w_switch
            continue

        c = max(lo, d - h)
        left, have_left = negative, False
        if switch is not None and c <= switch.above.p:
            left = switch.above
            c, have_left = left.p, True
        w = d - c
        _, g_max, ok = exact_g_interval_bounds(c, d, ctx)
        if not ok:
            return _bound_failure(c, d, ctx, evals, tier)
        if g_max < c:
            d, have_d = c, False
            h *= 2.0
            continue

        tiny = w <= _SWEEP_MIN_CELL_PA
        decreasing = False
        if tiny or w <= w_slope:
            slopes = g_slope_bounds_by_outflow(c, d, ctx, allow_switch=w <= _SWEEP_SWITCH_CELL_PA)
            dg_lo, dg_hi = slopes.lower
            smooth = slopes.branches == 1
            if slopes.branches == 2:
                tier = TIER_EXCEPTIONAL

            # Both switch location and a slope-cone step need an evaluated right end.
            need_right = slopes.branches == 2 or (smooth and not (dg_hi < 1.0 or tiny))
            if need_right and not have_d:
                right = evaluate_point(d, ctx)
                evals += 1
                if not right.state.ok:
                    return _search_failure(right.state.failure_status, evals, tier)
                if right.f >= 0.0:
                    return _refine_eyewall_root(right, negative, ctx, evals, tier)
                negative, have_d = right, True

            if slopes.branches == 2:
                if not have_left:
                    left = evaluate_point(c, ctx)
                    have_left = True
                    evals += 1
                    if not left.state.ok:
                        return _search_failure(left.state.failure_status, evals, tier)
                lower = negative.state.p_outflow > slopes.p_split
                if (left.state.p_outflow > slopes.p_split) != lower:
                    switch = _outflow_switch_sides(left, negative, slopes, ctx)
                    evals += switch.evaluations
                    if switch.failure_status != STATUS_OK:
                        return _search_failure(switch.failure_status, evals, tier)
                    w_switch = w
                    left = switch.above
                    c = left.p
                    w = d - c
                    tiny = w <= _SWEEP_MIN_CELL_PA
                if not lower:
                    dg_lo, dg_hi = slopes.upper
                smooth = True

            decreasing = smooth and dg_hi < 1.0
            if not (decreasing or tiny):
                reach = 0.0
                if smooth:
                    reach = w if dg_lo >= 1.0 else min(w, -negative.f / (1.0 - dg_lo))
                if reach >= _SWEEP_MIN_CONE_FRAC * w:
                    if reach >= w:
                        h *= 2.0
                    d, have_d = max(c, d - reach), False
                    w_slope = 2.0 * w
                    continue
                w_slope = _SWEEP_SHRINK * w

        if decreasing or tiny:
            if not decreasing:
                tier = TIER_EXCEPTIONAL
            if not have_left:
                left = evaluate_point(c, ctx)
                evals += 1
                if not left.state.ok:
                    return _search_failure(left.state.failure_status, evals, tier)
            if left.f < 0.0:
                if not (decreasing or have_d):
                    right = evaluate_point(d, ctx)
                    evals += 1
                    if not right.state.ok:
                        return _search_failure(right.state.failure_status, evals, tier)
                    if right.f >= 0.0:
                        return _refine_eyewall_root(right, negative, ctx, evals, tier)
                d, have_d = c, True
                negative = left
                h *= 2.0
                w_slope = 2.0 * w
                continue
            if decreasing and hint.outcome == SearchOutcome.FOUND and c <= hint.root.p_rmw <= d:
                return _found(hint.root, evals, tier)
            if not have_d:
                right = evaluate_point(d, ctx)
                evals += 1
                if not right.state.ok:
                    return _search_failure(right.state.failure_status, evals, tier)
                if right.f < 0.0:
                    negative = right
            return _refine_eyewall_root(left, negative, ctx, evals, tier)

        # F < 0 on (g_max, d]. Keep the next cell at least as wide as this gain.
        h = _SWEEP_SHRINK * w
        if g_max < d:
            h = max(h, d - g_max)
            d, have_d = g_max, False
    return _search_failure(STATUS_SOLVER_NONCONVERGENCE, evals, tier)


@njit
def lowest_equilibrium(
    a: float, limit: float, hint: SearchResult, ctx: ColumnContext
) -> SearchResult:
    """Lowest equilibrium in ``(a, limit]`` by an upward sweep; ``limit`` must not exceed ``p_cap``.

    The mirror image of :func:`highest_equilibrium`, except that ``F`` may be negative at ``a``:
    the sweep then first crosses the stretch on which ``F <= 0`` and looks for the equilibrium
    only above the point where ``F`` turns positive.
    """
    tier = TIER_GLOBAL
    if a >= limit:
        return _exhausted(0, tier)
    anchor = evaluate_point(a, ctx)
    evals = 1
    if not anchor.state.ok:
        return _search_failure(anchor.state.failure_status, evals, tier)
    if anchor.f == 0.0:
        # A zero at the floor qualifies only when F is negative just above it.
        next_point = evaluate_point(min(limit, a + _SWEEP_MIN_CELL_PA), ctx)
        evals += 1
        if not next_point.state.ok:
            return _search_failure(next_point.state.failure_status, evals, tier)
        if next_point.f < 0.0:
            return _found(
                RefinedRoot(a, anchor.f, anchor.state, next_point.state, False), evals, tier
            )

    # The sign of the last evaluated point holds up to the moving boundary a.
    have_a = True
    h = _SWEEP_FIRST_CELL * a
    w_slope = limit
    switch = None
    w_switch = h
    for _ in range(_SWEEP_MAX_STEPS):
        if a >= limit:
            return _exhausted(evals, tier)
        positive = anchor.f > 0.0
        if switch is not None and a >= switch.below.p:
            if positive and switch.below.f <= 0.0:
                return _refine_eyewall_root(anchor, switch.below, ctx, evals, tier)
            if switch.below.f > 0.0 and switch.above.f <= 0.0:
                return _refine_eyewall_root(switch.below, switch.above, ctx, evals, tier)
            anchor = switch.above
            a, have_a = anchor.p, True
            switch = None
            h = w_slope = w_switch
            continue

        e = min(limit, a + h)
        right, have_right = anchor, False
        if switch is not None and e >= switch.below.p:
            right = switch.below
            e, have_right = right.p, True
        w = e - a
        g_min, g_max, ok = exact_g_interval_bounds(a, e, ctx)
        if not ok:
            return _bound_failure(a, e, ctx, evals, tier)
        same_sign = g_min > e if positive else g_max < a
        if same_sign:
            a, have_a = e, False
            h *= 2.0
            continue

        tiny = w <= _SWEEP_MIN_CELL_PA
        decreasing = False
        monotone = False
        if tiny or w <= w_slope:
            slopes = g_slope_bounds_by_outflow(a, e, ctx, allow_switch=w <= _SWEEP_SWITCH_CELL_PA)
            dg_lo, dg_hi = slopes.lower
            smooth = slopes.branches == 1
            if slopes.branches == 2:
                tier = TIER_EXCEPTIONAL
                if not have_a:
                    left = evaluate_point(a, ctx)
                    evals += 1
                    if not left.state.ok:
                        return _search_failure(left.state.failure_status, evals, tier)
                    if positive and left.f <= 0.0:
                        return _refine_eyewall_root(anchor, left, ctx, evals, tier)
                    anchor, have_a, positive = left, True, left.f > 0.0
                if not have_right:
                    right = evaluate_point(e, ctx)
                    have_right = True
                    evals += 1
                    if not right.state.ok:
                        return _search_failure(right.state.failure_status, evals, tier)
                lower = anchor.state.p_outflow > slopes.p_split
                if (right.state.p_outflow > slopes.p_split) != lower:
                    switch = _outflow_switch_sides(anchor, right, slopes, ctx)
                    evals += switch.evaluations
                    if switch.failure_status != STATUS_OK:
                        return _search_failure(switch.failure_status, evals, tier)
                    w_switch = w
                    right = switch.below
                    e = right.p
                    w = e - a
                    tiny = w <= _SWEEP_MIN_CELL_PA
                if not lower:
                    dg_lo, dg_hi = slopes.upper
                smooth = True

            if smooth and not positive and dg_hi <= 1.0:
                a, have_a = e, False  # F cannot increase from F(a) <= 0
                h *= 2.0
                w_slope = 2.0 * w
                continue
            decreasing = smooth and dg_hi < 1.0
            monotone = decreasing if positive else smooth and dg_lo > 1.0
            if not (monotone or tiny):
                reach = 0.0
                if smooth:
                    if not have_a:
                        left = evaluate_point(a, ctx)
                        evals += 1
                        if not left.state.ok:
                            return _search_failure(left.state.failure_status, evals, tier)
                        if positive and left.f <= 0.0:
                            return _refine_eyewall_root(anchor, left, ctx, evals, tier)
                        anchor, have_a, positive = left, True, left.f > 0.0
                    # F(p) keeps the sign of F(a) within reach above a.
                    if positive:
                        reach = w if dg_lo >= 1.0 else min(w, anchor.f / (1.0 - dg_lo))
                    elif dg_hi > 1.0:
                        reach = min(w, -anchor.f / (dg_hi - 1.0))
                if reach >= _SWEEP_MIN_CONE_FRAC * w:
                    if reach >= w:
                        h *= 2.0
                    a, have_a = min(e, a + reach), False
                    w_slope = 2.0 * w
                    continue
                w_slope = _SWEEP_SHRINK * w

        if monotone or tiny:
            if not monotone:
                tier = TIER_EXCEPTIONAL
            if not have_right:
                right = evaluate_point(e, ctx)
                evals += 1
                if not right.state.ok:
                    return _search_failure(right.state.failure_status, evals, tier)
            if not (monotone or have_a):
                left = evaluate_point(a, ctx)
                evals += 1
                if not left.state.ok:
                    return _search_failure(left.state.failure_status, evals, tier)
                if positive and left.f <= 0.0:
                    return _refine_eyewall_root(anchor, left, ctx, evals, tier)
                anchor, have_a, positive = left, True, left.f > 0.0
            if right.f > 0.0 or not positive:
                anchor = right
                a, have_a = e, True
                h *= 2.0
                w_slope = 2.0 * w
                continue
            if decreasing and hint.outcome == SearchOutcome.FOUND and a <= hint.root.p_rmw <= e:
                return _found(hint.root, evals, tier)
            if not have_a:
                left = evaluate_point(a, ctx)
                evals += 1
                if not left.state.ok:
                    return _search_failure(left.state.failure_status, evals, tier)
                if left.f > 0.0:
                    anchor = left
            return _refine_eyewall_root(anchor, right, ctx, evals, tier)

        # In a positive stretch F > 0 on [a, g_min).
        h = _SWEEP_SHRINK * w
        if positive and g_min > a:
            h = max(h, g_min - a)
            a, have_a = g_min, False
    return _search_failure(STATUS_SOLVER_NONCONVERGENCE, evals, tier)
