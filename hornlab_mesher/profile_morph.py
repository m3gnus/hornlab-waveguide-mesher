from __future__ import annotations

from .errors import ath_refusal, control_refusal

import math
from typing import Any, Callable, Literal, Mapping, NamedTuple

import numpy as np

from .profile_common import (_is_true, _osse_radius, _osse_radius_by_coverage, _parse_number_list, eval_param,
                             _normalise_formula)
from .text_import import (
    uses_current_ath_axial_sampling, uses_text_import_geometry, uses_v2_text_import_geometry,
    uses_v5_text_import_geometry,
)

# ATH V2026-09a clamps these morph inputs, with a warning, before building.
ATH_MIN_MORPH_RATE = 1.01
ATH_MAX_MORPH_FIXED_PART = 0.99
ATH_MAX_MORPH_TARGET_MM = 1000.0


def _guiding_curve_type(params: Mapping[str, Any], p: float) -> int:
    return int(round(eval_param(params.get("gcurveType"), p, 0.0)))


def _guiding_curve_active(params: Mapping[str, Any], p: float) -> bool:
    return _guiding_curve_type(params, p) in {1, 2} and eval_param(params.get("gcurveWidth"), p, 0.0) > 0.0


def _guiding_curve_target_radius(p: float, params: Mapping[str, Any]) -> float:
    curve_type = _guiding_curve_type(params, p)
    width = eval_param(params.get("gcurveWidth"), p, 0.0)
    if curve_type == 0 or width <= 0.0:
        return 0.0
    aspect = eval_param(params.get("gcurveAspectRatio"), p, 1.0)
    if aspect <= 0.0:
        raise control_refusal("gcurveAspectRatio must be positive", 'Guiding curve aspect ratio', 'Enter a positive Guiding curve aspect ratio.', message='Guiding curve aspect ratio is zero or negative.')

    rotation = math.radians(eval_param(params.get("gcurveRot"), p, 0.0))
    pr = p - rotation
    cos_p = math.cos(pr)
    sin_p = math.sin(pr)

    if curve_type == 1:
        # ATH documents GCurve.SE.n >= 2; smaller values are clamped to 2.
        exponent = max(2.0, eval_param(params.get("gcurveSeN"), p, 3.0))
        a = width / 2.0
        b = a * aspect
        term = abs(cos_p / a) ** exponent + abs(sin_p / b) ** exponent
        return term ** (-1.0 / exponent)

    if curve_type != 2:
        raise ValueError(f"unsupported GCurve type {curve_type}")

    sf = _parse_number_list(params.get("gcurveSf", params.get("gcurveSF")))
    if 1 < len(sf) < 6:
        # A 2-5 value list is a truncated superformula and used to fall back to
        # the GCurve.SF.* fields unseen. A single value means "not given":
        # Waveguide Generator writes ``GCurve.SF = 0`` and sends it back as the
        # string "0" after a save/reopen, with the SF.a..n3 fields in force.
        raise control_refusal(f"GCurve.SF needs six values (a, b, m, n1, n2, n3), got {len(sf)}", 'Guiding curve mode', 'Enter six values for the Guiding curve superformula.', message='The guiding curve superformula needs six numbers.')
    if uses_v5_text_import_geometry(params):
        return _ath_superformula_radius(p, rotation, width / 2.0, aspect, params, sf)

    if len(sf) >= 6:
        sf_a, sf_b, sf_m1, sf_n1, sf_n2, sf_n3 = sf[:6]
        sf_m2 = sf_m1
    else:
        sf_a = eval_param(params.get("gcurveSfA"), p, 1.0)
        sf_b = eval_param(params.get("gcurveSfB"), p, 1.0)
        sf_m1 = eval_param(params.get("gcurveSfM1"), p, 4.0)
        raw_m2 = params.get("gcurveSfM2")
        sf_m2 = eval_param(raw_m2, p, sf_m1) if raw_m2 is not None else sf_m1
        sf_n1 = eval_param(params.get("gcurveSfN1"), p, 2.0)
        sf_n2 = eval_param(params.get("gcurveSfN2"), p, 2.0)
        sf_n3 = eval_param(params.get("gcurveSfN3"), p, 2.0)
    sf_a = max(abs(sf_a), 1.0e-12)
    sf_b = max(abs(sf_b), 1.0e-12)
    sf_n1 = max(abs(sf_n1), 1.0e-12)
    t1 = abs(math.cos((sf_m1 * pr) / 4.0) / sf_a) ** sf_n2
    t2 = abs(math.sin((sf_m2 * pr) / 4.0) / sf_b) ** sf_n3
    r_norm = (t1 + t2) ** (-1.0 / sf_n1)
    sx = width / 2.0
    sy = sx * aspect
    return math.hypot(r_norm * cos_p * sx, r_norm * sin_p * sy)


def _ath_superformula_radius(
    p: float, rotation: float, half_width: float, aspect: float, params: Mapping[str, Any],
    listed: list[float],
) -> float:
    """Guiding curve 2 as ATH builds it, in V2025-06 and V2026-09a alike.

    ``GCurve.Width`` is the width along the x axis after ``GCurve.Rot``: ATH
    scales the superformula by the mean of its radii at 0 and 180 degrees.
    The aspect ratio then acts on the fixed y axis, not on the turned one.
    Every coefficient that is not given is 1. Twelve curves, each with a
    rotation and an aspect ratio, agree with ATH within 1e-6 mm.
    """
    if len(listed) >= 6:
        sf_a, sf_b, sf_m1, sf_n1, sf_n2, sf_n3 = listed[:6]
        sf_m2 = sf_m1
    else:
        sf_a, sf_b, sf_m1, sf_m2, sf_n1, sf_n2, sf_n3 = (
            eval_param(params.get(f"gcurveSf{name}"), p, 1.0) for name in ("A", "B", "M1", "M2", "N1", "N2", "N3"))

    def radius(angle: float) -> float:
        return (abs(math.cos(sf_m1 * angle / 4.0) / sf_a) ** sf_n2
                + abs(math.sin(sf_m2 * angle / 4.0) / sf_b) ** sf_n3) ** (-1.0 / sf_n1)

    try:
        axis = 0.5 * (radius(-rotation) + radius(math.pi - rotation))
        target = radius(p - rotation) / axis * half_width * math.hypot(math.cos(p), aspect * math.sin(p))
    except (ArithmeticError, ValueError):
        target = math.nan
    if not math.isfinite(target):
        raise ath_refusal("GCurve.SF gives no finite curve")
    return target


_COVERAGE_ANGLE_MIN = 0.5
_COVERAGE_ANGLE_MAX = 89.0


def _coverage_bracket(params: Mapping[str, Any]) -> tuple[float, float, int]:
    """Where to look for the coverage angle, and how often to halve it.

    ATH takes any angle from 0 up to 90 degrees. Other designs keep the
    narrower range and the coarser solution they were saved with.
    """

    if uses_v5_text_import_geometry(params):
        return 0.0, 90.0 - 1.0e-6, 50
    return _COVERAGE_ANGLE_MIN, _COVERAGE_ANGLE_MAX, 24


class CoverageInversion(NamedTuple):
    """Result of solving the OSSE coverage angle against a guiding curve.

    ``saturated`` names the bracket end the target fell outside of, or is
    ``None`` when the guiding curve was actually met. The bisection is over a
    fixed ``[0.5, 89]`` degree bracket (0 to 90 for an ATH import), and ``_osse_radius`` is monotonically
    increasing in the coverage angle, so a target outside ``[r(0.5), r(89)]``
    is unreachable: the solver then returns the nearest bracket end and the
    mouth silently lands somewhere other than the guiding curve. Callers that
    can report to the user should surface :func:`coverage_angle_saturation`
    instead of letting that pass unnoticed.
    """

    angle_deg: float
    saturated: Literal["min", "max"] | None
    achieved_radius: float
    target_radius: float
    #: Axial station the inversion was solved at. Equals the main length only
    #: when ``gcurveDist`` puts the guiding curve at the mouth, so the achieved
    #: radius is NOT a mouth radius in general.
    station_z: float = 0.0
    at_mouth: bool = True


def _probe_osse_coverage_bracket(
    target_radius: float,
    z_main: float,
    p: float,
    params: Mapping[str, Any],
    *,
    a0_deg: float,
    r0_main: float,
    at_mouth: bool = True,
) -> CoverageInversion | None:
    """Bracket-end verdict for the coverage inversion, without the bisection.

    Returns a saturated :class:`CoverageInversion` when the requested radius
    falls strictly outside ``[r(0.5), r(89)]``, and ``None`` when it does not
    -- either because the target is reachable, or because the radius is
    undefined at a bracket end and no verdict is supportable. ``None`` is
    therefore "nothing to report", not "reachable".

    Two radius evaluations instead of the full inversion's 26. The saturated
    branch of :func:`_invert_osse_coverage_angle` never bisects either, so this
    loses nothing there; what it saves is the *healthy* case, which is the one
    a sweep pays for on every frame. Measured: 5 us per azimuth against 36 us
    for the full inversion, which is what makes a fine-grained azimuth sweep
    affordable in the preview.
    """

    lowest, highest, _halvings = _coverage_bracket(params)
    r_low = _osse_radius_or_nan(
        lowest, z_main, p, params, a0_deg=a0_deg, r0_main=r0_main
    )
    r_high = _osse_radius_or_nan(
        highest, z_main, p, params, a0_deg=a0_deg, r0_main=r0_main
    )
    if not math.isfinite(r_low) or not math.isfinite(r_high):
        return None
    # Strict comparisons: a target exactly equal to a bracket end is reachable
    # AT that end, not outside it.
    if target_radius < r_low:
        return CoverageInversion(
            lowest, "min", r_low, target_radius, z_main, at_mouth
        )
    if target_radius > r_high:
        return CoverageInversion(
            highest, "max", r_high, target_radius, z_main, at_mouth
        )
    return None


def _osse_radius_or_nan(
    a_deg: float,
    z_main: float,
    p: float,
    params: Mapping[str, Any],
    *,
    a0_deg: float,
    r0_main: float,
) -> float:
    # A negative radicand inside _osse_radius (reachable with a negative a0
    # at a small coverage angle) raises rather than returning a non-finite
    # value. The JS engine gets NaN there and abandons the step, so swallow
    # it to the same NaN instead of turning a probe into a crash: the probe
    # visits angles the bisection alone would never have reached.
    try:
        return _osse_radius(
            z_main, p, params, r0=r0_main, a_deg=a_deg, a0_deg=a0_deg
        )
    except (ValueError, OverflowError, ZeroDivisionError):
        return math.nan


def _invert_osse_coverage_angle(
    target_radius: float,
    z_main: float,
    p: float,
    params: Mapping[str, Any],
    *,
    a0_deg: float,
    r0_main: float,
    at_mouth: bool = True,
) -> CoverageInversion:
    try:
        radius_of = _osse_radius_by_coverage(z_main, p, params, r0=r0_main, a0_deg=a0_deg)
    except (ValueError, OverflowError, ZeroDivisionError):
        def radius_of(a_deg: float) -> float:
            return math.nan

    def radius_at(a_deg: float) -> float:
        try:
            return radius_of(a_deg)
        except (ValueError, OverflowError, ZeroDivisionError):
            return math.nan  # as _osse_radius_or_nan

    def bisect(low: float, high: float) -> float:
        for _ in range(halvings):
            mid = 0.5 * (low + high)
            radius = radius_at(mid)
            if not math.isfinite(radius):
                break
            if radius < target_radius:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    low, high, halvings = _coverage_bracket(params)
    # Probe the bracket ends before bisecting: the bisection alone cannot tell
    # "converged onto the target" from "ran into the bracket end", and the
    # latter is wrong geometry rather than an approximation of the requested
    # one. Two extra evaluations per azimuth, hoisted with the inversion.
    #
    # A None here means either "reachable" or "undefined at a bracket end". In
    # the second case the probe supports no verdict at all, so falling through
    # to the plain bisection and reporting no diagnosis is right for both:
    # claiming saturation off the back of a NaN would put one in front of the
    # user.
    saturated = _probe_osse_coverage_bracket(
        target_radius,
        z_main,
        p,
        params,
        a0_deg=a0_deg,
        r0_main=r0_main,
        at_mouth=at_mouth,
    )
    if saturated is not None:
        return saturated

    angle = bisect(low, high)
    return CoverageInversion(
        angle, None, radius_at(angle), target_radius, z_main, at_mouth
    )


def _solve_coverage_from_guiding_curve(
    p: float,
    params: Mapping[str, Any],
    *,
    main_length: float,
    a0_deg: float,
    r0_main: float,
    probe_only: bool = False,
    radius_offset: Callable[[float], float] | None = None,
) -> CoverageInversion | None:
    """Solve the coverage angle against the guiding curve at azimuth ``p``.

    ``probe_only`` skips the bisection and answers only "is the guiding curve
    out of reach here": it returns a saturated result or ``None``, never a
    solved angle. Callers that sweep many azimuths purely to look for
    saturation should use it -- it is the difference between 36 us and 5 us per
    azimuth, because the bisection is paid on exactly the healthy azimuths that
    have nothing to report.
    """

    if not _guiding_curve_active(params, p):
        return None
    target_radius = _guiding_curve_target_radius(p, params)
    if target_radius <= 0.0:
        return None
    dist = eval_param(params.get("gcurveDist"), p, 1.0)
    target_z = main_length * dist if 0.0 < dist <= 1.0 else dist
    if target_z <= 0.0 or not math.isfinite(target_z):
        target_z = main_length
    target_z = min(main_length, target_z)
    # Terms the sampler adds on top of the OS-SE radius (the ``h`` bulge) are
    # known at the guiding-curve station, so solve for the OS-SE radius that
    # lands the *final* wall on the curve. Without this an ``h`` bulge moved
    # the wall off the guiding curve by up to ``h`` millimetres, unreported.
    offset = 0.0 if radius_offset is None else float(radius_offset(target_z))
    solve = (
        _probe_osse_coverage_bracket if probe_only else _invert_osse_coverage_angle
    )
    solved = solve(
        target_radius - offset,
        target_z,
        p,
        params,
        a0_deg=a0_deg,
        r0_main=r0_main,
        at_mouth=math.isclose(target_z, main_length, rel_tol=1e-12, abs_tol=1e-9),
    )
    if solved is None or offset == 0.0:
        return solved
    return solved._replace(
        achieved_radius=solved.achieved_radius + offset,
        target_radius=solved.target_radius + offset,
    )


def _coverage_angle_from_guiding_curve(
    p: float,
    params: Mapping[str, Any],
    *,
    main_length: float,
    a0_deg: float,
    r0_main: float,
    radius_offset: Callable[[float], float] | None = None,
) -> float | None:
    solved = _solve_coverage_from_guiding_curve(
        p,
        params,
        main_length=main_length,
        a0_deg=a0_deg,
        r0_main=r0_main,
        radius_offset=radius_offset,
    )
    return None if solved is None else solved.angle_deg


def coverage_angle_saturation(
    p: float,
    params: Mapping[str, Any],
    *,
    main_length: float,
    a0_deg: float,
    r0_main: float,
    location: str | None = None,
    radius_offset: Callable[[float], float] | None = None,
) -> str | None:
    """Human-readable reason the guiding curve could not be met at ``p``.

    ``None`` when there is no guiding curve or the mouth lands on it. The
    message names the actionable direction, because the failure mode users hit
    is a length that has grown past the point where any coverage angle can
    still reach the requested mouth: past that point every other parameter
    stops changing the mouth at all.

    ``location`` overrides the "at phi=N deg" clause for callers that probed
    several azimuths and know the miss is not confined to this one.
    """

    solved = _solve_coverage_from_guiding_curve(
        p,
        params,
        main_length=main_length,
        a0_deg=a0_deg,
        r0_main=r0_main,
        radius_offset=radius_offset,
    )
    if solved is None or solved.saturated is None:
        return None
    where = location or f"phi={math.degrees(p) % 360.0:.1f} deg"
    if solved.saturated == "min":
        remedy = "shorten the horn (Length), reduce the termination shape s, or widen the guiding curve"
    else:
        remedy = "lengthen the horn (Length) or narrow the guiding curve"
    # The inversion is solved where the guiding curve sits, which is the mouth
    # only when GCurve.Dist is 1. Naming the mid-horn radius a "mouth radius"
    # would send the user chasing a number they cannot measure -- and the v1
    # schema still defaults GCurve.Dist to 0.5, so that is the common case.
    if solved.at_mouth:
        station = "the mouth radius"
    else:
        station = f"the radius at the guiding-curve distance (z={solved.station_z:.1f} mm)"
    return (
        f"guiding curve unreachable at {where}: the coverage angle "
        f"is pinned at {solved.angle_deg:g} deg, so {station} is "
        f"{solved.achieved_radius:.1f} mm instead of the requested "
        f"{solved.target_radius:.1f} mm; {remedy}"
    )



def _morph_target_shape(params: Mapping[str, Any], p: float) -> int:
    return int(round(eval_param(params.get("morphTarget"), p, 0.0)))


def _validate_static_morph_target(params: Mapping[str, Any]) -> None:
    """Reject a numeric morph target that cannot name a supported shape."""

    raw_target = params.get("morphTarget", 0.0)
    try:
        static_target = float(raw_target)
    except (TypeError, ValueError):
        return
    if not math.isfinite(static_target):
        raise ValueError(f"morphTarget must be finite, got {raw_target!r}")
    if int(round(static_target)) not in {0, 1, 2, 3}:
        raise ValueError(
            "morphTarget must resolve to one of the valid values "
            f"0, 1, 2, or 3; got {raw_target!r}"
        )


def _morph_active(params: Mapping[str, Any], p: float) -> bool:
    return _morph_target_shape(params, p) in {1, 2, 3}


def _rounded_rect_radius(phi: float, half_width: float, half_height: float, corner_radius: float) -> float:
    abs_cos = abs(math.cos(phi))
    abs_sin = abs(math.sin(phi))
    if abs_cos < 1.0e-9:
        return half_height
    if abs_sin < 1.0e-9:
        return half_width

    r = min(max(corner_radius, 0.0), half_width, half_height)
    if r <= 1.0e-9:
        return min(half_width / abs_cos, half_height / abs_sin)

    y_at_x = (half_width * abs_sin) / abs_cos
    if y_at_x <= half_height - r + 1.0e-9:
        return half_width / abs_cos
    x_at_y = (half_height * abs_cos) / abs_sin
    if x_at_y <= half_width - r + 1.0e-9:
        return half_height / abs_sin

    cx = half_width - r
    cy = half_height - r
    b = -2.0 * (abs_cos * cx + abs_sin * cy)
    c = cx * cx + cy * cy - r * r
    disc = max(0.0, b * b - 4.0 * c)
    return (-b + math.sqrt(disc)) / 2.0


def _rounded_rect_radii(
    phi: np.ndarray, half_width: float, half_height: float, corner_radius: float
) -> np.ndarray:
    """The array form of :func:`_rounded_rect_radius` over a whole ring.

    The semi-axes and the corner radius are properties of the axial station, so
    only ``phi`` varies here. Every branch of the scalar function is evaluated
    as a mask and the same four cases are selected in the same priority order,
    which makes the two bit-identical: the arithmetic is the same expression in
    the same association, and the degenerate-axis branches are chosen rather
    than computed.

    The two quotients divide by a denominator clamped to 1.0 where the scalar
    would have returned before dividing. That keeps a near-zero cosine from
    raising a spurious overflow whose value is discarded anyway; where the
    quotient is selected, its denominator is untouched.
    """

    angles = np.asarray(phi, dtype=np.float64)
    abs_cos = np.abs(np.cos(angles))
    abs_sin = np.abs(np.sin(angles))

    cos_degenerate = abs_cos < 1.0e-9
    sin_degenerate = abs_sin < 1.0e-9
    safe_cos = np.where(cos_degenerate, 1.0, abs_cos)
    safe_sin = np.where(sin_degenerate, 1.0, abs_sin)

    width_over_cos = half_width / safe_cos
    height_over_sin = half_height / safe_sin

    r = min(max(corner_radius, 0.0), half_width, half_height)
    if r <= 1.0e-9:
        result = np.minimum(width_over_cos, height_over_sin)
    else:
        cx = half_width - r
        cy = half_height - r
        b = -2.0 * (abs_cos * cx + abs_sin * cy)
        c = cx * cx + cy * cy - r * r
        disc = np.maximum(0.0, b * b - 4.0 * c)
        corner_arc = (-b + np.sqrt(disc)) / 2.0

        y_at_x = (half_width * abs_sin) / safe_cos
        x_at_y = (half_height * abs_cos) / safe_sin
        result = np.where(
            y_at_x <= half_height - r + 1.0e-9,
            width_over_cos,
            np.where(
                x_at_y <= half_width - r + 1.0e-9, height_over_sin, corner_arc
            ),
        )

    # Applied last, and cosine last of all, so that the priority matches the
    # scalar's two leading returns.
    result = np.where(sin_degenerate, half_width, result)
    return np.where(cos_degenerate, half_height, result)


def _ath_no_shrink_active(params: Mapping[str, Any]) -> bool:
    return (uses_v2_text_import_geometry(params) and _morph_target_shape(params, 0.0) == 1
            and _normalise_formula(params.get("type", "OSSE")) in {"OSSE", "R-OSSE"}
            and not _is_true(params.get("morphAllowShrinkage")))


def _resolve_morph_half_dimensions(
    params: Mapping[str, Any],
    phi: float,
    raw_half_width: float,
    raw_half_height: float,
    *,
    round_implicit_up: bool,
) -> tuple[float, float]:
    """Target half-dimensions: configured, implicit, and the no-shrink floor.

    The one rule the OSSE-family grid and both FREEFORM morph paths share.
    ``Morph.TargetWidth/Height`` are full widths; a zero width takes the raw
    mouth extent, rounded up to whole millimetres when ``round_implicit_up``
    (implicit native rectangle/circle targets). Native no-shrink targets are
    floored at the raw extents. The versioned text import uses exact raw mouth
    radius for circles. V2 rectangles resolve their sampled no-shrink boundary
    in the shared grid owner; other inward import targets retain their refusal.
    """

    imported = uses_text_import_geometry(params)
    if imported and _morph_target_shape(params, phi) == 2:
        # The sampler supplies the largest raw mouth radius for both values.
        # Imported circles ignore TargetWidth/Height and do not round it up.
        radius = max(raw_half_width, raw_half_height)
        return radius, radius
    width = eval_param(params.get("morphWidth"), phi, 0.0)
    height = eval_param(params.get("morphHeight"), phi, 0.0)
    if uses_current_ath_axial_sampling(params):
        # "Morph.TargetWidth set too big, using 1000" (ATH V2026-09a).
        width = min(width, ATH_MAX_MORPH_TARGET_MM)
        height = min(height, ATH_MAX_MORPH_TARGET_MM)
    if round_implicit_up and uses_current_ath_axial_sampling(params):
        # ATH V2026-09a takes the next whole millimetre above the mouth, so a
        # whole-millimetre mouth (R-OSSE R = 150) gains one: 151 (GridExport).
        implicit_width = float(math.floor(raw_half_width) + 1.0)
        implicit_height = float(math.floor(raw_half_height) + 1.0)
    elif round_implicit_up:
        implicit_width = float(math.ceil(raw_half_width - 1.0e-9))
        implicit_height = float(math.ceil(raw_half_height - 1.0e-9))
    else:
        implicit_width = raw_half_width
        implicit_height = raw_half_height
    half_width = width / 2.0 if width > 0.0 else implicit_width
    half_height = height / 2.0 if height > 0.0 else implicit_height
    ath_boundary_expansion = (
        uses_v2_text_import_geometry(params) and _morph_target_shape(params, phi) == 1
        and _normalise_formula(params.get("type", "OSSE")) in {"OSSE", "R-OSSE"}
    )
    if imported and not ath_boundary_expansion and not _is_true(params.get("morphAllowShrinkage")) and (
        half_width < raw_half_width - 1.0e-9 or half_height < raw_half_height - 1.0e-9
    ):
        raise control_refusal("Imported Morph.AllowShrinkage=0 with smaller target dimensions has no qualified construction; "
            "use Morph.AllowShrinkage=1 for the specified target or author a native no-shrink configuration", 'Allow shrinkage', 'Increase Target width and Target height, or enable Allow shrinkage in the ATH text.', message='The imported no-shrink morph cannot use a target smaller than its mouth.')
    if not imported and not _is_true(params.get("morphAllowShrinkage")):
        half_width = max(half_width, raw_half_width)
        half_height = max(half_height, raw_half_height)
    return half_width, half_height


#: A wall this little above its target is still on it: ATH enlarges a mouth for any more.
_MOUTH_ROUNDING_MM = 5.0e-12


def ath_mouth_deficit(
    params: Mapping[str, Any], angles: np.ndarray, raw_mouth: np.ndarray,
    half_width: float, half_height: float,
) -> np.ndarray:
    """How far the bare mouth stands out of its target at each angle; below 0 inside it."""

    target = np.asarray([
        _morph_target_radius_at_angle(
            float(radius), float(phi), params,
            implicit_half_width=half_width, implicit_half_height=half_height,
        ) for phi, radius in zip(angles, raw_mouth)
    ])
    return raw_mouth - target


def _ath_no_shrink_half_dimensions(
    params: Mapping[str, Any], angles: np.ndarray, raw_mouth: np.ndarray,
    half_width: float, half_height: float,
) -> tuple[float, float]:
    """ATH's sampled boundary expansion, before rebuilding the angle layout.

    A radial inward move contributes a separate x/y deficit. ATH adds twice
    each largest positive deficit to that target half-size, then resamples.
    Even a requested axis larger than its raw extent can therefore grow.
    It looks for the x deficit where x is positive and for the y deficit where
    y is positive, and enlarges nothing without an x deficit. Versions before V5
    searched the whole mouth.
    """
    deficit = ath_mouth_deficit(params, angles, raw_mouth, half_width, half_height)
    along_x, along_y = np.cos(angles), np.sin(angles)
    if uses_v5_text_import_geometry(params):
        deficit = np.where(deficit > _MOUTH_ROUNDING_MM, deficit, 0.0)
    else:
        along_x, along_y = np.abs(along_x), np.abs(along_y)
    dx = max(0.0, float(np.max(deficit * along_x)))
    dy = max(0.0, float(np.max(deficit * along_y)))
    if uses_v5_text_import_geometry(params) and dx == 0.0:
        dy = 0.0  # a mouth too small only at x <= 0 keeps its target
    return half_width + 2.0 * dx, half_height + 2.0 * dy


def _configured_morph_half_dimension(
    value: Any,
    phi: float,
    *,
    fallback_radius: float,
    implicit_half_dimension: float | None = None,
) -> float:
    # A resolved half-dimension from the grid builder wins over the raw config
    # value: it already folds in implicit-extent derivation and the
    # no-shrinkage dimension floor.
    if implicit_half_dimension is not None and implicit_half_dimension > 0.0:
        return float(implicit_half_dimension)
    dimension = eval_param(value, phi, 0.0)
    if dimension <= 0.0:
        return max(0.0, float(fallback_radius))
    return dimension / 2.0


def _circle_morph_target_radius(
    current_radius: float,
    phi: float,
    params: Mapping[str, Any],
    *,
    implicit_half_width: float | None = None,
    implicit_half_height: float | None = None,
) -> float:
    half_width = _configured_morph_half_dimension(
        params.get("morphWidth"),
        phi,
        fallback_radius=current_radius,
        implicit_half_dimension=implicit_half_width,
    )
    half_height = _configured_morph_half_dimension(
        params.get("morphHeight"),
        phi,
        fallback_radius=current_radius,
        implicit_half_dimension=implicit_half_height,
    )
    return max(half_width, half_height)


def _morph_target_radius_at_angle(
    current_radius: float,
    phi: float,
    params: Mapping[str, Any],
    *,
    implicit_half_width: float | None = None,
    implicit_half_height: float | None = None,
) -> float:
    target = _morph_target_shape(params, phi)
    if target == 0:
        return current_radius
    if target == 2:
        if uses_text_import_geometry(params):
            return max(current_radius, implicit_half_width or 0.0, implicit_half_height or 0.0)
        return _circle_morph_target_radius(
            current_radius,
            phi,
            params,
            implicit_half_width=implicit_half_width,
            implicit_half_height=implicit_half_height,
        )
    if target not in {1, 3}:
        raise ValueError(f"unsupported Morph target {target}")
    half_width = _configured_morph_half_dimension(
        params.get("morphWidth"),
        phi,
        fallback_radius=current_radius,
        implicit_half_dimension=implicit_half_width,
    )
    half_height = _configured_morph_half_dimension(
        params.get("morphHeight"),
        phi,
        fallback_radius=current_radius,
        implicit_half_dimension=implicit_half_height,
    )
    if target == 3:
        if half_width <= 0.0 or half_height <= 0.0:
            raise control_refusal("superellipse Morph target dimensions must be positive", 'Morph target', 'Enter positive Target width and Target height.', message='The superellipse morph has a zero or negative target dimension.')
        exponent = min(
            16.0,
            max(2.0, eval_param(params.get("morphExponent"), phi, 2.0)),
        )
        abs_cos = abs(math.cos(phi))
        abs_sin = abs(math.sin(phi))
        phase = math.fmod(phi, math.pi)
        if abs(phase) == math.pi / 2.0:
            return half_height
        if phase == 0.0:
            return half_width
        if exponent == 2.0:
            if half_width == half_height:
                return half_width
            return (half_width * half_height) / math.sqrt(
                (half_height * abs_cos) ** 2
                + (half_width * abs_sin) ** 2
            )
        width_term = (abs_cos / half_width) ** exponent
        height_term = (abs_sin / half_height) ** exponent
        relative_snap = np.finfo(float).eps
        if width_term <= relative_snap * height_term:
            return half_height
        if height_term <= relative_snap * width_term:
            return half_width
        return (width_term + height_term) ** (-1.0 / exponent)
    corner = eval_param(params.get("morphCorner"), phi, 0.0)
    return _rounded_rect_radius(phi, half_width, half_height, corner)


def _superellipse_radii(
    phi: Any, half_width: float, half_height: float, exponent: float
) -> np.ndarray:
    """Array form of the superellipse Morph target over a whole ring."""

    angles = np.asarray(phi, dtype=np.float64)
    abs_cos = np.abs(np.cos(angles))
    abs_sin = np.abs(np.sin(angles))
    phase = np.fmod(angles, math.pi)
    vertical_axis = np.abs(phase) == math.pi / 2.0
    horizontal_axis = phase == 0.0

    if exponent == 2.0:
        if half_width == half_height:
            return np.full(angles.shape, half_width, dtype=np.float64)
        radii = (half_width * half_height) / np.sqrt(
            (half_height * abs_cos) ** 2
            + (half_width * abs_sin) ** 2
        )
    else:
        width_term = (abs_cos / half_width) ** exponent
        height_term = (abs_sin / half_height) ** exponent
        radii = (width_term + height_term) ** (-1.0 / exponent)
        relative_snap = np.finfo(float).eps
        vertical_axis |= width_term <= relative_snap * height_term
        horizontal_axis |= height_term <= relative_snap * width_term

    radii = np.where(horizontal_axis, half_width, radii)
    return np.where(vertical_axis, half_height, radii)


def _morph_rate(params: Mapping[str, Any], phi: float) -> float:
    """``Morph.Rate`` at ``phi``; a negative rate is refused.

    ATH documents a minimum of 1, but rates in ``[0, 1)`` are a deliberate
    Waveguide Generator feature (0 jumps straight to the target), so only the
    meaningless negative range is rejected: there the blend exponent turns the
    clamped progress into factors above one and the wall overshoots the target.
    A current ATH import takes ATH's floor instead, as ATH builds it.
    """

    rate = eval_param(params.get("morphRate"), phi, 3.0)
    if not rate >= 0.0:
        raise control_refusal(f"Morph.Rate must be >= 0, got {rate:g} at phi={math.degrees(phi) % 360.0:.1f} deg", 'Morph rate', 'Enter a nonnegative Morph rate, or change its expression to stay nonnegative.', message='Morph rate becomes negative around the mouth.')
    if uses_current_ath_axial_sampling(params):
        # ATH V2026-09a: "Morph.Rate set too small, using 1.01" below 1.01.
        return max(rate, ATH_MIN_MORPH_RATE)
    return rate


def ath_morph_fixed_part(params: Mapping[str, Any], phi: float) -> float:
    """``Morph.FixedPart`` for a current ATH import, which ATH caps at 0.99."""

    return min(eval_param(params.get("morphFixed"), phi, 0.0), ATH_MAX_MORPH_FIXED_PART)


def _continuous_morph_start(params: Mapping[str, Any], phi: float) -> float:
    """``Morph.FixedPart`` as FREEFORM uses it: unsnapped, clamped to ``[0, 1)``.

    FREEFORM's ``t`` is a continuous axial position, so the start is not
    snapped to a grid station (that is an ATH axial-table artefact).
    """

    configured = eval_param(params.get("morphFixed"), phi, 0.0)
    return min(math.nextafter(1.0, 0.0), max(0.0, configured))


def _morph_factor(
    t: float,
    phi: float,
    params: Mapping[str, Any],
    *,
    morph_start: float | None = None,
) -> float:
    if not _morph_active(params, phi):
        return 0.0
    if morph_start is None:
        morph_start = eval_param(params.get("morphFixed"), phi, 0.0)
    if t <= morph_start:
        return 0.0
    rate = _morph_rate(params, phi)
    denom = max(1.0e-9, 1.0 - morph_start)
    return min(1.0, max(0.0, (t - morph_start) / denom)) ** rate


def _morph_factors(
    t_values: Any,
    phi: float,
    params: Mapping[str, Any],
    *,
    morph_start: float | None = None,
) -> np.ndarray:
    """Array form of :func:`_morph_factor` along one meridian.

    Only ``t`` varies here: whether the morph is active at all, its rate and
    its start are properties of the azimuth, so the grid builder resolves them
    once per meridian instead of once per grid point.
    """

    t = np.asarray(t_values, dtype=np.float64)
    if not _morph_active(params, phi):
        return np.zeros_like(t)
    if morph_start is None:
        morph_start = eval_param(params.get("morphFixed"), phi, 0.0)
    factors = np.zeros_like(t)
    blending = t > morph_start
    if not blending.any():
        # Preserve the scalar function's lazy contract: a dormant morph never
        # evaluates morphRate. Imported ATH files can therefore retain a stale
        # or unsupported rate expression when morphFixed covers every sample.
        return factors
    rate = _morph_rate(params, phi)
    denom = max(1.0e-9, 1.0 - morph_start)
    factors[blending] = (
        np.minimum(1.0, np.maximum(0.0, (t[blending] - morph_start) / denom))
        ** rate
    )
    return factors


def ath_quarter_intervals(points_per_quadrant: int, corner_segments: int) -> tuple[int, int]:
    """ATH's intervals of a quarter mouth: those of the corner, and what is left for its two sides.

    The corner takes ``Mesh.CornerSegments - 1``, at least three, before the
    sides get any. With fewer than that ATH writes a broken mouth; the second
    number is then below 0.
    """

    corner = max(3, int(corner_segments) - 1)
    return corner, int(points_per_quadrant) - corner


class _RoundedRectQuadrantLayout(NamedTuple):
    """Interval budget for one quadrant of a rounded-rectangle morph target."""

    theta1: float
    theta2: float
    corner_radius: float
    arc_segments: int
    side1_segments: int
    side2_segments: int


def _rounded_rect_quadrant_layout(
    points_per_quadrant: int,
    half_width: float,
    half_height: float,
    corner_radius: float,
    ath_corner_segments: int | None = None,
    ath_exact_sides: bool = False,
) -> _RoundedRectQuadrantLayout | None:
    """Resolve the quadrant interval budget, or ``None`` for a uniform quadrant.

    ``None`` means the sampler degenerates to a plain azimuth ``linspace`` (no
    corner radius, or a fully round target): there is no fixed-structure arc,
    so those quadrants refine normally with the angular budget.

    ``ath_corner_segments`` selects ATH V2026-09a's rule for imports: the arc
    gets ``max(3, CornerSegments - 1)`` intervals and a wall-span share ending
    in .5 rounds up, also when symmetric spans leave it a rounding error short (GridExport probes: CornerSegments 0-4 give three, 5 four,
    8 seven, 12 eleven). Without it the arc keeps three intervals and the
    split rounds half to even, as native designs always have.
    ``ath_exact_sides`` (new imports) gives the sides what the arc leaves, down
    to nothing, as ATH does. A side without an interval ends on the arc's next point.
    ATH uses the same rule when the corner takes up the whole of one side.
    """

    points_per_quadrant = max(1, int(points_per_quadrant))
    corner_radius = min(max(float(corner_radius), 0.0), half_width, half_height)
    if corner_radius <= 1.0e-9:
        return None

    theta1 = math.atan2(half_height - corner_radius, half_width)
    theta2 = math.atan2(half_height, half_width - corner_radius)
    arc_segments, exact_sides = ath_quarter_intervals(
        points_per_quadrant, 0 if ath_corner_segments is None else ath_corner_segments)
    side_segments = max(2, exact_sides)
    span1 = theta1
    span2 = math.pi / 2.0 - theta2
    # A corner equal to a half-dimension removes one straight span entirely.
    # Do not force an interval onto that zero-length span: it would emit two
    # identical azimuths. Keep the fixed angular budget by assigning its
    # interval to the remaining span, or to the arc for a fully round target.
    collapsed_side1 = corner_radius >= half_height
    collapsed_side2 = corner_radius >= half_width
    if collapsed_side1 and collapsed_side2:
        return None
    if (collapsed_side1 or collapsed_side2) and points_per_quadrant == 1:
        return None

    def first_side_share(segments: int) -> float:
        return segments * span1 / max(span1 + span2, 1.0e-12)

    if ath_exact_sides and exact_sides >= 0:
        side1_segments = int(math.floor(first_side_share(exact_sides) + 0.5 + 1.0e-9))
        return _RoundedRectQuadrantLayout(
            theta1=theta1, theta2=theta2, corner_radius=corner_radius, arc_segments=arc_segments,
            side1_segments=side1_segments, side2_segments=exact_sides - side1_segments)
    if collapsed_side1 or collapsed_side2:
        # Keep the normal three arc intervals when the angular budget permits;
        # low-resolution grids reserve one interval for the surviving wall.
        arc_segments = min(arc_segments, points_per_quadrant - 1)
    if collapsed_side1:
        side1_segments = 0
        side2_segments = points_per_quadrant - arc_segments
    elif collapsed_side2:
        side1_segments = points_per_quadrant - arc_segments
        side2_segments = 0
    else:
        share = first_side_share(side_segments)
        side1_segments = max(
            1,
            int(round(share)) if ath_corner_segments is None else int(math.floor(share + 0.5 + 1.0e-9)),
        )
        side2_segments = max(1, side_segments - side1_segments)
    return _RoundedRectQuadrantLayout(
        theta1=theta1,
        theta2=theta2,
        corner_radius=corner_radius,
        arc_segments=arc_segments,
        side1_segments=side1_segments,
        side2_segments=side2_segments,
    )


def rounded_rect_corner_arc_span(
    points_per_quadrant: int,
    half_width: float,
    half_height: float,
    corner_radius: float,
) -> tuple[float, float] | None:
    """Azimuth span ``[theta1, theta2]`` covered by the fixed corner arc.

    ``None`` when this target has no fixed-structure arc. The acoustic sampling
    loop uses the span to tell corner intervals (whose chord only shrinks when
    the arc itself is subdivided) apart from ordinary wall intervals.
    """

    layout = _rounded_rect_quadrant_layout(
        points_per_quadrant, half_width, half_height, corner_radius
    )
    if layout is None:
        return None
    return (layout.theta1, layout.theta2)


def _rounded_rect_quadrant_angles(
    points_per_quadrant: int,
    half_width: float,
    half_height: float,
    corner_radius: float,
    corner_segments: int,
    *,
    arc_subdivision: int = 1,
    ath_current: bool = False,
    ath_exact_sides: bool = False,
) -> np.ndarray:
    """First-quadrant azimuth samples for a rounded-rectangle morph target.

    The corner arc is sampled at intervals equal in arc parameter. Natively, and
    in older ATH, there are three -- both wall-tangency endpoints plus interior
    points at 30/60 degrees -- whatever ``Mesh.CornerSegments`` says, verified
    against the ATH m2-clone (CornerSegments 4) and solana (CornerSegments 1)
    reference grids. ``ath_current`` applies ATH V2026-09a's import rule
    instead, where ``corner_segments`` sets the arc count (see
    :func:`_rounded_rect_quadrant_layout`). The remaining segments are uniform
    in azimuth on the two wall spans, split proportionally to their angular
    extents.

    ``arc_subdivision`` splits every arc interval into that many equal
    sub-intervals, leaving the wall budget untouched. It defaults to 1, so the
    public/ATH sampling is unchanged; the acoustic control-grid fit raises it,
    and so does one consumer outside this repository -- see
    ``profile_sampling._morph_corner_arc_subdivision`` for both, and for what
    they rely on. It exists because ATH's fixed arc intervals pin the corner
    chord (``2*R*sin(15 deg)`` for three) no matter how large the angular budget
    grows. Splitting each into ``k`` equal intervals keeps ATH's arc profiles as
    an exact subset (every ``k``-th index reproduces the same arc parameter).
    """
    points_per_quadrant = max(1, int(points_per_quadrant))
    corner_radius = min(max(float(corner_radius), 0.0), half_width, half_height)
    layout = _rounded_rect_quadrant_layout(
        points_per_quadrant,
        half_width,
        half_height,
        corner_radius,
        ath_corner_segments=corner_segments if ath_current else None,
        ath_exact_sides=ath_exact_sides,
    )
    if layout is None:
        return np.linspace(0.0, math.pi / 2.0, points_per_quadrant + 1, dtype=np.float64)

    theta1 = layout.theta1
    theta2 = layout.theta2
    side1_segments = layout.side1_segments
    side2_segments = layout.side2_segments
    arc_segments = layout.arc_segments * max(1, int(arc_subdivision))

    angles: list[float] = []
    if side1_segments:
        for i in range(side1_segments + 1):
            angles.append(theta1 * i / side1_segments)
    else:
        angles.append(0.0)
    cx = half_width - corner_radius
    cy = half_height - corner_radius
    for i in range(1, arc_segments + 1):
        corner_phi = (i / arc_segments) * math.pi / 2.0
        angles.append(math.atan2(cy + corner_radius * math.sin(corner_phi), cx + corner_radius * math.cos(corner_phi)))
    for i in range(1, side2_segments + 1):
        angles.append(theta2 + (math.pi / 2.0 - theta2) * i / side2_segments)
    if ath_exact_sides and not side2_segments:
        angles[-1] = math.pi / 2.0  # the quadrant ends on its axis
    return np.asarray(angles, dtype=np.float64)
