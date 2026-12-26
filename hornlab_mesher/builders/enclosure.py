"""Rear enclosure builder for point-grid waveguides.

Supports closed-domain waveguides (``quadrants=1234``) with:

* ``HornEnclosure.plan_type`` ``∈ {1, 2, 3}`` — rounded rectangle, ellipse,
  superellipse (exponent from ``plan_n``).
* ``HornEnclosure.edge_type`` ``∈ {1, 2}`` — rounded fillet (3 profile
  thru-section) or chamfer (single ruled surface).

Open-domain rounded-rectangle sectors share the same sector builder used by
the closed-domain four-sector path.

The pure XY-plane geometry math (rounded-rect, ellipse, superellipse
samplers) is vendored from ``Waveguide-Generator/server/solver/waveguide_enclosure.py``
without modification.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from ..errors import UserRefusal
from ..geometry import HornEnclosure
from ._occ import require_gmsh

logger = logging.getLogger(__name__)


class EnclosureBaffleError(UserRefusal):
    """The resolved mouth leaves insufficient baffle beside a built wall."""

    def __init__(self, message):
        problem, separator, step = message.rpartition(". ")
        if not separator:
            problem, step = message, "Increase a Left, Right, Top or Bottom margin in Enclosure."
        super().__init__("Enclosure margins", problem.rstrip(".") + ".", step,
                         diagnostic=message)

    def __reduce__(self):
        return (type(self), (str(self),), self.__dict__ | {"args": self.args})



# Minimum front-baffle ring (mm), also kept clear of the edge roundover.
# When ``enc_edge`` approaches the smallest enclosure margin the
# ring collapses to a sub-millimetre sliver that OCC silently drops, tearing the
# front-baffle-to-side-wall seam open — an off-symmetry-plane free edge that
# fails the solver's open-edge guard. The roundover is clamped so at least this
# much (or a small fraction of the margin, whichever is larger) survives.
_MIN_BAFFLE_CLEARANCE_MM = 0.1
_BAFFLE_CLEARANCE_FRACTION = 0.05

# Below this roundover radius (mm) a rounded-rectangle sector is built as a true
# sharp box instead. ``enc_edge=0`` collapses the front/back roundover inset
# points onto the outer points, so the roundover/corner "arcs" degenerate to
# zero-length lines OCC rejects ("Could not create line"). The threshold is a
# nanometre — far below OCC's point-merge tolerance, so no real roundover is
# ever misrouted, while every degenerate one takes the sharp path.
_SHARP_SECTOR_EDGE_EPS = 1.0e-6


def _clamp_edge_roundover(
    edge_mm: float,
    margin_edge_limit: float,
    half_w: float,
    half_h: float,
) -> float:
    """Clamp the enclosure edge roundover so the box stays meshable.

    The roundover may not exceed the smallest enclosure margin, the half-width,
    or the half-height. Crucially, when ``edge_mm`` approaches the smallest
    margin (e.g. ``enc_edge == enc_space``) the flat-baffle ring between the
    outer wall and the roundover collapses to a sub-millimetre sliver that OCC
    silently drops — tearing the front-baffle-to-side-wall seam open off the
    symmetry plane. Keep a real flat-baffle clearance below the margin, not just
    an exact-tangency epsilon. Returns ``0.0`` (sharp corner) when no positive
    roundover survives the clamp.
    """
    clamped = max(
        0.0,
        min(float(edge_mm), float(margin_edge_limit), float(half_w) - 0.1, float(half_h) - 0.1),
    )
    if margin_edge_limit > 0.0:
        baffle_clearance = max(
            _MIN_BAFFLE_CLEARANCE_MM,
            margin_edge_limit * _BAFFLE_CLEARANCE_FRACTION,
        )
        clamped = min(clamped, max(0.0, margin_edge_limit - baffle_clearance))
    return clamped


def _round_extent_outward_mm(value: float, positive_tolerance: float = 1.0e-9) -> float:
    """Round a mouth extent outward to a whole millimetre, ATH-style.

    ATH sizes the enclosure box from the mouth extents rounded outward to whole
    millimetres BEFORE adding the spacing, in the origin frame (verified against
    ath.exe: mouth 139.26 + spacing 30.5 -> half-extent 170.5 = 140 + 30.5, and
    a fractional Mesh.VerticalOffset translates the already-rounded box). The
    1e-9 guard keeps float noise like 140.0000001 from rounding to 141.
    """
    if value >= 0.0:
        return float(math.ceil(value - positive_tolerance))
    return float(math.floor(value + 1.0e-9))


def _front_baffle_rings(
    bounds: Mapping[str, float], *, closed: bool, symmetry_planes: tuple[str, ...],
) -> dict[str, float]:
    """Clearance beside physical walls; symmetry cuts have no baffle."""
    rings = {
        "right": bounds["bx1"] - bounds["x_max"],
        "top": bounds["by1"] - bounds["y_max"],
    }
    if closed or "x" not in symmetry_planes:
        rings["left"] = bounds["x_min"] - bounds["bx0"]
    if closed or "y" not in symmetry_planes:
        rings["bottom"] = bounds["y_min"] - bounds["by0"]
    return rings


def first_profile_end_z(
    inner_points: NDArray[np.float64], y_origin_offset_mm: float = 0.0,
) -> float:
    """Axial position of the mouth edge at p = 0, straight to the right."""
    mouth = np.asarray(inner_points, dtype=np.float64)[:, -1, :]
    angle = np.arctan2(mouth[:, 1] - float(y_origin_offset_mm), mouth[:, 0])
    return float(mouth[int(np.argmin(np.abs(angle))), 2])


def enclosure_box_bounds(
    inner_points: NDArray[np.float64],
    enclosure: HornEnclosure,
    *,
    closed: bool,
    symmetry_planes: tuple[str, ...] = (),
    y_origin_offset_mm: float = 0.0,
    warn_prefix: str | None = "",
    surface_fit: str | None = None,
    preserve_grid: bool = False,
    boundary_recipe: Any = None,
) -> dict[str, float]:
    """Measure and validate the enclosure for a build or preview entry point."""
    bounds = measure_enclosure_box_bounds(
        inner_points, enclosure, closed=closed, symmetry_planes=symmetry_planes,
        y_origin_offset_mm=y_origin_offset_mm, warn_prefix=warn_prefix,
    )
    if not closed:
        if "x" in symmetry_planes and bounds["x_min"] < -1.0e-6:
            raise ValueError("x symmetry plane requested but mouth points cross x=0")
        if "y" in symmetry_planes and bounds["y_min"] - float(y_origin_offset_mm) < -1.0e-6:
            raise ValueError("y symmetry plane requested but mouth points cross y=0")
    rings = _front_baffle_rings(bounds, closed=closed, symmetry_planes=symmetry_planes)
    front_ring_min = min(rings.values())
    if front_ring_min < _MIN_BAFFLE_CLEARANCE_MM and not math.isclose(
        front_ring_min, _MIN_BAFFLE_CLEARANCE_MM, rel_tol=0.0, abs_tol=1.0e-12
    ):
        # Exactly the cases the baffle check used to reject take the new
        # topology. Accepted designs retain the existing bounds and builder.
        _validate_flush_enclosure(
            inner_points, enclosure, closed=closed, symmetry_planes=symmetry_planes,
            y_origin_offset_mm=y_origin_offset_mm, surface_fit=surface_fit,
            preserve_grid=preserve_grid, boundary_recipe=boundary_recipe,
        )
        bounds["flush_mount"] = True
        bounds["clamped_edge"] = 0.0
        bounds["edge_depth"] = 0.0
        if surface_fit is not None:
            _set_flush_rim_bounds(
                bounds, inner_points, closed=closed,
                symmetry_planes=symmetry_planes,
                y_origin_offset_mm=y_origin_offset_mm,
                surface_fit=surface_fit, preserve_grid=preserve_grid,
                depth_margin_mm=enclosure.depth_margin_mm,
                boundary_recipe=boundary_recipe,
            )
    return bounds


def _validate_flush_enclosure(
    inner_points: NDArray[np.float64], enclosure: HornEnclosure, *, closed: bool,
    symmetry_planes: tuple[str, ...], y_origin_offset_mm: float,
    surface_fit: str | None, preserve_grid: bool, boundary_recipe: Any,
) -> None:
    """Refuse flush designs that cannot form a valid rear enclosure."""
    if enclosure.woofers:
        raise EnclosureBaffleError(
            "A flush enclosure has no front baffle for a woofer. "
            "Remove the woofer or add an enclosure margin."
        )

    points = np.array(inner_points, dtype=np.float64, copy=True)
    points[:, :, 1] -= float(y_origin_offset_mm)
    radii = np.linalg.norm(points[:, :, :2], axis=2)
    tolerance = max(1.0e-6, float(np.max(radii)) * 1.0e-9)
    if np.any(radii[:, :-1] > radii[:, -1, None] + tolerance):
        raise EnclosureBaffleError(
            "This horn is wider behind the mouth than at the rim, so a flush "
            "box would cut through it. Add an enclosure margin."
        )
    if surface_fit is None:
        return

    from ._occ import sample_patch_boundary
    from .point_grid_surfaces import (
        _bspline_patch_phi_groups, _open_sector_count, _snap_open_symmetry_grid,
    )

    points = _snap_open_symmetry_grid(points, closed=closed, symmetry_planes=symmetry_planes)
    groups = _bspline_patch_phi_groups(
        len(points), closed=closed,
        n_sectors=_open_sector_count(closed=closed, symmetry_planes=symmetry_planes),
    )
    if boundary_recipe is not None:
        from ..corner_wall import _angular_poles
        points = _angular_poles(points, groups, boundary_recipe)
        surface_fit, preserve_grid = "approximate", False
    rim_parts = []
    for group in groups:
        # Check at least sixteen samples per authored angular interval. A
        # backwards polar step identifies the folded reduced-domain rims
        # that can duplicate triangles at the rear seam.
        count = max(65, 16 * (len(group) - 1) + 1)
        rim = sample_patch_boundary(
            points, group, np.linspace(0.0, 1.0, count),
            surface_fit=surface_fit, preserve_grid=preserve_grid,
        )
        if not closed:
            angle = np.unwrap(np.arctan2(rim[:, 1], rim[:, 0]))
            if np.any(np.diff(angle) < -1.0e-10):
                raise EnclosureBaffleError(
                    "This mouth rim folds back around the horn, so a reduced "
                    "flush enclosure cannot be meshed reliably. Change the "
                    "mouth shape or add an enclosure margin."
                )
            for axis, name in ((0, "x"), (1, "y")):
                if name in symmetry_planes and np.min(rim[:, axis]) < -1.0e-6:
                    raise EnclosureBaffleError(
                        "This mouth rim crosses a symmetry plane, so a reduced "
                        "flush enclosure cannot be meshed reliably. Change the "
                        "mouth shape or add an enclosure margin."
                    )
        rim_parts.append(rim[:-1])
    if closed:
        from ..freeform import _polyline_self_intersects_2d
        if _polyline_self_intersects_2d(np.vstack(rim_parts)[:, :2], closed=True):
            raise EnclosureBaffleError(
                "This mouth rim crosses itself, so a flush enclosure cannot "
                "be built. Change the mouth shape or add an enclosure margin."
            )


def _set_flush_rim_bounds(
    bounds: dict[str, float], inner_points: NDArray[np.float64], *,
    closed: bool, symmetry_planes: tuple[str, ...], y_origin_offset_mm: float,
    surface_fit: str, preserve_grid: bool, depth_margin_mm: float,
    boundary_recipe: Any = None,
) -> None:
    """Measure the same fitted mouth curves that the flush sides extend."""
    from ._occ import (
        grid_v_parameters, interpolating_surface_poles, patch_boundary_bounds,
    )
    from .point_grid_surfaces import (
        _bspline_patch_phi_groups, _open_sector_count, _snap_open_symmetry_grid,
    )

    off = float(y_origin_offset_mm)
    points = np.array(inner_points, dtype=np.float64, copy=True)
    points[:, :, 1] -= off
    points = _snap_open_symmetry_grid(points, closed=closed, symmetry_planes=symmetry_planes)
    groups = _bspline_patch_phi_groups(
        len(points), closed=closed,
        n_sectors=_open_sector_count(closed=closed, symmetry_planes=symmetry_planes),
    )
    if boundary_recipe is not None:
        from ..corner_wall import _angular_poles
        points = _angular_poles(points, groups, boundary_recipe)
        surface_fit = "approximate"
        preserve_grid = False
    extrema = [patch_boundary_bounds(
        points, group, surface_fit=surface_fit, preserve_grid=preserve_grid,
    ) for group in groups]
    lower = np.min([pair[0] for pair in extrema], axis=0)
    upper = np.max([pair[1] for pair in extrema], axis=0)
    x_open = not closed and "x" in symmetry_planes
    y_open = not closed and "y" in symmetry_planes
    bx0 = 0.0 if x_open else float(lower[0])
    bx1 = float(upper[0])
    by0 = off if y_open else float(lower[1]) + off
    by1 = float(upper[1]) + off
    z_front = float(upper[2])
    # A rolled-back or azimuth-varying mouth can be behind the throat.
    # Keep every axial side ruling positive and the rear behind the horn.
    rearmost = min(float(lower[2]), float(np.min(points[:, :, 2])))
    if surface_fit == "interpolate" and not preserve_grid:
        # Interpolation can overshoot the sampled z coordinates between rings.
        # B-splines stay within their control-pole convex hull, so use the
        # lowest pole of every actual angular patch as a conservative bound.
        # Reduced quadrant-patch walls use a different shared axial parameter
        # weighting; include both possibilities so this measurement also owns
        # the bound for that variant without changing the builder's fit.
        axial_parameters = [grid_v_parameters(points),
                            grid_v_parameters(points, closed=closed)]
        for group in groups:
            patch = np.ascontiguousarray(points[group].transpose(1, 0, 2))
            for v_params in axial_parameters:
                poles, _, _ = interpolating_surface_poles(
                    patch, degree_u=min(3, len(group) - 1),
                    degree_v=min(3, points.shape[1] - 1), v_params=v_params,
                )
                rearmost = min(rearmost, float(np.min(poles[:, :, 2])))
    z_back = min(float(bounds["z_back"]), rearmost - max(1.0, float(depth_margin_mm)))
    bounds.update({
        "bx0": bx0, "bx1": bx1, "by0": by0, "by1": by1,
        "x_min": float(lower[0]), "x_max": float(upper[0]),
        "y_min": float(lower[1]) + off, "y_max": float(upper[1]) + off,
        "cx": 0.5 * (bx0 + bx1), "cy": 0.5 * (by0 + by1),
        "half_w": bx1 if x_open else 0.5 * (bx1 - bx0),
        "half_h": by1 - off if y_open else 0.5 * (by1 - by0),
        "z_front": z_front, "z_back": z_back, "enc_depth": z_front - z_back,
    })


def measure_enclosure_box_bounds(
    inner_points: NDArray[np.float64],
    enclosure: HornEnclosure,
    *,
    closed: bool,
    symmetry_planes: tuple[str, ...] = (),
    y_origin_offset_mm: float = 0.0,
    warn_prefix: str | None = "",
) -> dict[str, float]:
    """Measure mouth-derived box bounds, roundover clamp, and edge depth.

    Single source of truth for both the mesh build and the viewport preview
    (the viewport used to re-implement this and drifted on the cut-side
    spacing exclusion, the mirrored half-extent, and the baffle clearance).
    ``y_origin_offset_mm`` is the rigid +y placement already applied to
    ``inner_points`` (the viewport places points before building); extents are
    rounded in the origin frame so a placed preview matches the mesh terminal,
    which builds at the origin and translates afterwards. This function makes
    no validity decision: callers measuring an envelope or sizing a resampled
    display mouth may use it directly. Build/preview entry points must use
    ``enclosure_box_bounds`` to validate the original design first.
    ``warn_prefix=None`` silences clamp warnings during acceptance-only preflight;
    display sizing will report its own clamps once.
    """

    mouth_pts = inner_points[:, -1, :]
    off = float(y_origin_offset_mm)
    x_min = float(mouth_pts[:, 0].min())
    x_max = float(mouth_pts[:, 0].max())
    y_min = float(mouth_pts[:, 1].min())
    y_max = float(mouth_pts[:, 1].max())
    z_front = float(mouth_pts[:, 2].max())
    if enclosure.front_at_first_profile:
        z_front = first_profile_end_z(inner_points, off)

    z_throat = float(np.min(inner_points[:, 0, 2]))
    horn_length = z_front - z_throat
    min_enc_depth = horn_length + float(enclosure.depth_margin_mm)
    enc_depth = float(enclosure.depth_mm)
    if enc_depth < min_enc_depth:
        if warn_prefix is not None:
            logger.warning(
                "[hornlab-mesher] %senc_depth (%.2f mm) < horn length (%.2f mm) + margin (%.2f mm); "
                "clamping to %.2f mm.",
                warn_prefix, enc_depth, horn_length, enclosure.depth_margin_mm, min_enc_depth,
            )
        enc_depth = min_enc_depth
    z_back = z_front - enc_depth

    plane_set = set(symmetry_planes)
    x_open = not closed and "x" in plane_set
    y_open = not closed and "y" in plane_set
    # Open cut planes are exact (no spacing, no rounding); wall sides take the
    # outward-rounded extent plus the spacing.
    bx0 = 0.0 if x_open else _round_extent_outward_mm(x_min) - float(enclosure.space_l_mm)
    # Measured LFSource ATH output retains positive-side floating point
    # ceil at integral morphed cardinals (+220 -> +221), while its negative
    # side remains -220. Keep this compatibility rule opt-in; native and
    # horn-only enclosure bytes retain the established guarded rounding.
    positive_tolerance = 0.0 if enclosure.ath_lf_envelope else 1.0e-9
    bx1 = _round_extent_outward_mm(x_max, positive_tolerance) + float(enclosure.space_r_mm)
    by0 = y_min if y_open else _round_extent_outward_mm(y_min - off) + off - float(enclosure.space_b_mm)
    by1 = _round_extent_outward_mm(y_max - off, positive_tolerance) + off + float(enclosure.space_t_mm)

    if enclosure.dim_mm is not None:
        px, py, nx, ny = enclosure.dim_mm
        bx0, bx1 = (0.0 if x_open else -nx), px
        by0, by1 = (off if y_open else off - ny), off + py

    bounds = {
        "bx0": bx0,
        "bx1": bx1,
        "by0": by0,
        "by1": by1,
        "z_front": z_front,
        "z_back": z_back,
        "cx": 0.5 * (bx0 + bx1),
        "cy": 0.5 * (by0 + by1),
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
    }
    front_ring_min = min(_front_baffle_rings(
        bounds, closed=closed, symmetry_planes=symmetry_planes,
    ).values())

    # Roundover limits must describe the *physical* (mirror-completed) box:
    # on reduced domains the cut plane at x=0 / y=0 is not a wall, so the
    # mirrored half-extent is bx1 / by1 itself, and the spacings on the cut
    # side are never applied and must not participate in the margin clamp
    # (otherwise a quarter build of a design clamps the roundover harder than
    # the identical full build — or forces a sharp box when the unused
    # cut-side spacing is 0).
    half_w = float(bx1) if x_open else 0.5 * (bx1 - bx0)
    half_h = float(by1 - off) if y_open else 0.5 * (by1 - by0)
    applied_spacings = [float(enclosure.space_r_mm), float(enclosure.space_t_mm)]
    if not x_open:
        applied_spacings.append(float(enclosure.space_l_mm))
    if not y_open:
        applied_spacings.append(float(enclosure.space_b_mm))
    margin_edge_limit = max(0.0, min(applied_spacings))
    if enclosure.dim_mm is not None:
        margin_edge_limit = max(0.0, front_ring_min)
    requested_edge = float(enclosure.edge_mm)
    clamped_edge = _clamp_edge_roundover(requested_edge, margin_edge_limit, half_w, half_h)
    if warn_prefix is not None and requested_edge > clamped_edge + 1.0e-9:
        logger.warning(
            "[hornlab-mesher] %senc_edge (%.2f mm) exceeds enclosure limits; "
            "clamping to %.2f mm (spacing limit %.2f mm, half extents %.2f x %.2f mm).",
            warn_prefix,
            requested_edge,
            clamped_edge,
            margin_edge_limit,
            half_w,
            half_h,
        )
    edge_depth = min(clamped_edge, max(0.0, enc_depth * 0.5))

    return {
        **bounds,
        "enc_depth": enc_depth,
        "half_w": half_w,
        "half_h": half_h,
        "margin_edge_limit": margin_edge_limit,
        "front_ring_min_mm": front_ring_min,
        "clamped_edge": clamped_edge,
        "edge_depth": edge_depth,
    }


def _point_on_segment_xy(
    point: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    tolerance: float = 1.0e-6,
) -> bool:
    ab = b - a
    ap = point - a
    length = float(np.linalg.norm(ab))
    if length <= tolerance:
        return float(np.linalg.norm(ap)) <= tolerance
    cross = abs(float(ab[0] * ap[1] - ab[1] * ap[0]))
    if cross > tolerance * max(1.0, length):
        return False
    dot = float(np.dot(ap, ab))
    return -tolerance <= dot <= float(np.dot(ab, ab)) + tolerance


def _point_in_or_on_polygon_xy(
    point: NDArray[np.float64],
    polygon: NDArray[np.float64],
    *,
    tolerance: float = 1.0e-6,
) -> bool:
    poly = np.asarray(polygon, dtype=np.float64)
    p = np.asarray(point, dtype=np.float64)
    if poly.shape[0] < 3:
        return False
    for idx in range(poly.shape[0]):
        if _point_on_segment_xy(p, poly[idx], poly[(idx + 1) % poly.shape[0]], tolerance=tolerance):
            return True

    inside = False
    x = float(p[0])
    y = float(p[1])
    prev = poly[-1]
    for current in poly:
        yi = float(current[1])
        yj = float(prev[1])
        if (yi > y) != (yj > y):
            denom = yj - yi
            if abs(denom) > tolerance:
                x_intersect = float(current[0]) + (y - yi) * (float(prev[0]) - float(current[0])) / denom
                if x <= x_intersect + tolerance:
                    inside = not inside
        prev = current
    return inside


def _open_mouth_polygon_xy(
    mouth_xy: NDArray[np.float64],
    *,
    tolerance: float = 1.0e-6,
) -> NDArray[np.float64]:
    mouth = np.asarray(mouth_xy, dtype=np.float64)
    if mouth.shape[0] < 2:
        return mouth

    first = mouth[0]
    last = mouth[-1]
    first_on_x = abs(float(first[0])) <= tolerance
    first_on_y = abs(float(first[1])) <= tolerance
    last_on_x = abs(float(last[0])) <= tolerance
    last_on_y = abs(float(last[1])) <= tolerance
    endpoints_on_different_cut_planes = (first_on_x and last_on_y) or (
        first_on_y and last_on_x
    )
    if endpoints_on_different_cut_planes:
        return np.vstack([mouth, np.zeros((1, 2), dtype=np.float64)])
    return mouth


def _point_inside_mouth_opening(
    point_xy: NDArray[np.float64],
    mouth_xy: NDArray[np.float64],
    *,
    meridian_index: int,
    closed: bool,
    tolerance: float = 1.0e-6,
) -> bool:
    if closed:
        return _point_in_or_on_polygon_xy(point_xy, mouth_xy, tolerance=tolerance)

    polygon = _open_mouth_polygon_xy(mouth_xy, tolerance=tolerance)
    return _point_in_or_on_polygon_xy(point_xy, polygon, tolerance=tolerance)


def _front_baffle_contact_points(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    z_front: float,
    tolerance: float = 1.0e-6,
) -> list[NDArray[np.float64]]:
    da = float(a[2] - z_front)
    db = float(b[2] - z_front)
    if abs(da) <= tolerance and abs(db) <= tolerance:
        return [a, b]
    if abs(da) <= tolerance:
        return [a]
    if abs(db) <= tolerance:
        return [b]
    if da * db > 0.0:
        return []
    t = (z_front - float(a[2])) / (float(b[2]) - float(a[2]))
    if -tolerance <= t <= 1.0 + tolerance:
        return [a + (b - a) * float(np.clip(t, 0.0, 1.0))]
    return []


def _reject_front_baffle_wall_intersections(
    inner_points: NDArray[np.float64],
    *,
    closed: bool,
    tolerance: float = 1.0e-6,
    z_front: float | None = None,
) -> None:
    points = np.asarray(inner_points, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3 or points.shape[1] < 3:
        return

    mouth_pts = points[:, -1, :]
    mouth_xy = np.asarray(mouth_pts[:, :2], dtype=np.float64)
    if z_front is None:
        z_front = float(mouth_pts[:, 2].max())
    for meridian_idx in range(points.shape[0]):
        # Exclude the terminal segment to the mouth ring itself; that segment is
        # meant to attach to the annular baffle opening.
        for station_idx in range(points.shape[1] - 2):
            a = points[meridian_idx, station_idx]
            b = points[meridian_idx, station_idx + 1]
            for contact in _front_baffle_contact_points(a, b, z_front=z_front, tolerance=tolerance):
                if not _point_inside_mouth_opening(
                    contact[:2],
                    mouth_xy,
                    meridian_index=meridian_idx,
                    closed=closed,
                    tolerance=tolerance,
                ):
                    x, y = (float(v) for v in contact[:2])
                    raise NotImplementedError(
                        "build_enclosure_box: the horn wall touches the front-baffle "
                        f"plane (z={z_front:.3f} mm) outside the mouth opening at "
                        f"xy=({x:.3f}, {y:.3f}) mm. The baffle would bisect the "
                        "wall (deep rollback / curled-in lip). Build it "
                        "free-standing (enc_depth=0) instead."
                    )


# ---------------------------------------------------------------------------
# Pure XY-plane geometry math (no gmsh) — vendored from WG.
# ---------------------------------------------------------------------------

def sample_rounded_rect(
    *,
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    corner_radius: float,
    edge_type: int,
    z: float,
    n_per_edge: int = 3,
    n_per_corner: int = 4,
) -> NDArray[np.float64]:
    """Sample CCW points on a rounded rectangle at axial ``z``."""

    half_w = 0.5 * (bx1 - bx0)
    half_h = 0.5 * (by1 - by0)
    r = max(0.0, min(float(corner_radius), half_w - 0.1, half_h - 0.1))
    has_corners = r > 1e-3

    pts: list[tuple[float, float]] = []

    def add_edge(x0: float, y0: float, x1: float, y1: float) -> None:
        for i in range(n_per_edge + 1):
            t = i / (n_per_edge + 1)
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    def add_corner(acx: float, acy: float, start_a: float, end_a: float) -> None:
        for i in range(n_per_corner):
            t = i / n_per_corner
            a = start_a + t * (end_a - start_a)
            if edge_type == 2:
                sx = acx + r * math.cos(start_a)
                sy = acy + r * math.sin(start_a)
                ex = acx + r * math.cos(end_a)
                ey = acy + r * math.sin(end_a)
                pts.append((sx + t * (ex - sx), sy + t * (ey - sy)))
            else:
                pts.append((acx + r * math.cos(a), acy + r * math.sin(a)))

    if has_corners:
        add_corner(bx1 - r, by0 + r, -math.pi / 2.0, 0.0)
        add_edge(bx1, by0 + r, bx1, by1 - r)
        add_corner(bx1 - r, by1 - r, 0.0, math.pi / 2.0)
        add_edge(bx1 - r, by1, bx0 + r, by1)
        add_corner(bx0 + r, by1 - r, math.pi / 2.0, math.pi)
        add_edge(bx0, by1 - r, bx0, by0 + r)
        add_corner(bx0 + r, by0 + r, math.pi, 1.5 * math.pi)
        add_edge(bx0 + r, by0, bx1 - r, by0)
    else:
        corners = [(bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)]
        for i in range(4):
            x0, y0 = corners[i]
            x1, y1 = corners[(i + 1) % 4]
            add_edge(x0, y0, x1, y1)

    out = np.empty((len(pts), 3), dtype=np.float64)
    for i, (x, y) in enumerate(pts):
        out[i, 0] = x
        out[i, 1] = y
        out[i, 2] = z
    return out


def sample_superellipse(
    *,
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    n: float,
    z: float,
    n_points: int = 28,
) -> NDArray[np.float64]:
    """Sample CCW points on a superellipse ``|x/a|^n + |y/b|^n = 1`` at axial ``z``."""

    ecx = 0.5 * (bx1 + bx0)
    ecy = 0.5 * (by1 + by0)
    a = 0.5 * (bx1 - bx0)
    b = 0.5 * (by1 - by0)

    exp = 2.0 / float(n)

    def sgn_pow(val: float, e: float) -> float:
        av = abs(val)
        if av < 1e-15:
            return 0.0
        return math.copysign(av ** e, val)

    pts: list[tuple[float, float]] = []
    for i in range(n_points):
        theta = 2.0 * math.pi * i / n_points
        x = ecx + a * sgn_pow(math.cos(theta), exp)
        y = ecy + b * sgn_pow(math.sin(theta), exp)
        pts.append((x, y))

    out = np.empty((len(pts), 3), dtype=np.float64)
    for i, (x, y) in enumerate(pts):
        out[i, 0] = x
        out[i, 1] = y
        out[i, 2] = z
    return out


def sample_ellipse(
    *,
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    z: float,
    n_points: int = 28,
) -> NDArray[np.float64]:
    """Sample CCW points on an axis-aligned ellipse inscribed in the box."""

    return sample_superellipse(
        bx0=bx0, bx1=bx1, by0=by0, by1=by1, n=2.0, z=z, n_points=n_points
    )


def sample_enclosure_plan(
    *,
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    corner_radius: float,
    edge_type: int,
    z: float,
    plan_type: int = 1,
    plan_n: float = 2.0,
    n_per_edge: int = 3,
    n_per_corner: int = 4,
) -> NDArray[np.float64]:
    """Dispatch to the correct plan shape sampler for enclosure front/back/edges.

    ``plan_type`` selects: 1 = rounded rectangle, 2 = ellipse, 3 = superellipse.
    The ``corner_radius`` / ``edge_type`` arguments are only meaningful for
    plan 1 — for plan 2/3 they are ignored (matches WG's ``_sample_enclosure_plan``).
    """

    if int(plan_type) == 2:
        return sample_ellipse(bx0=bx0, bx1=bx1, by0=by0, by1=by1, z=z)
    if int(plan_type) == 3:
        return sample_superellipse(
            bx0=bx0, bx1=bx1, by0=by0, by1=by1, n=float(plan_n), z=z
        )
    return sample_rounded_rect(
        bx0=bx0,
        bx1=bx1,
        by0=by0,
        by1=by1,
        corner_radius=corner_radius,
        edge_type=edge_type,
        z=z,
        n_per_edge=n_per_edge,
        n_per_corner=n_per_corner,
    )


# ---------------------------------------------------------------------------
# Gmsh helpers (mesher style — go through require_gmsh()).
# ---------------------------------------------------------------------------

# Oriented (start_point, end_point) per curve tag, recorded where this module
# creates the curve. ``_ordered_curve_loop`` needs endpoints, and reading them
# back with ``gmsh.model.getBoundary`` requires a synchronized model -- so it
# used to call ``occ.synchronize()`` once per curve loop. That resync is
# O(model size), and it is not an occasional fallback: OCC's ``addCurveLoop``
# has no ``reorient`` argument (only the built-in kernel's does), so the
# ``except TypeError`` path below runs on every enclosure build. Measured on
# ``250728solana`` (16,668 triangles): 44 loops, 0.761 s, 30% of the whole
# build, and the share grows with model size.
#
# Curves this module did not author -- the wall's mouth curves -- are seeded in
# ``build_enclosure_box`` while the model is already synchronized. Anything
# still unknown falls back to the old ``getBoundary`` read, so correctness does
# not depend on the registry being complete.
_CURVE_ENDPOINTS: dict[int, tuple[int, int]] = {}


def _reset_curve_endpoints() -> None:
    """Drop recorded endpoints. Tags are only valid within one gmsh model."""

    _CURVE_ENDPOINTS.clear()


def _record_curve(curve_tag: int, start_point: int, end_point: int) -> int:
    """Record an authored curve's oriented endpoints and return its tag."""

    _CURVE_ENDPOINTS[int(curve_tag)] = (int(start_point), int(end_point))
    return int(curve_tag)


def _seed_curve_endpoints(curve_tags: list[int]) -> None:
    """Record endpoints for curves authored elsewhere.

    Requires a prior ``occ.synchronize()``. Reading each curve's boundary is
    cheap; it is the resync that is not, so doing this once beats letting
    ``_ordered_curve_loop`` resync per loop.
    """

    gmsh = require_gmsh()
    for curve_tag in curve_tags:
        tag = int(curve_tag)
        if abs(tag) in _CURVE_ENDPOINTS:
            continue
        boundary = gmsh.model.getBoundary(
            [(1, tag)], oriented=False, combined=False
        )
        point_tags = [int(t) for dim, t in boundary if int(dim) == 0]
        if len(point_tags) != 2:
            # Leave it unknown; _curve_endpoints raises with a better message.
            continue
        if tag < 0:
            point_tags.reverse()
        _CURVE_ENDPOINTS[abs(tag)] = (point_tags[0], point_tags[1])


def _make_wire(
    points: NDArray[np.float64], *, closed: bool = True
) -> tuple[int, list[int], tuple[int, int]]:
    """Build a single-BSpline wire through ``points``.

    Returns ``(wire_tag, curve_tags, (first_pt, last_pt))``.
    """

    gmsh = require_gmsh()
    n = int(points.shape[0])
    pt_tags = [
        int(gmsh.model.occ.addPoint(float(points[i, 0]), float(points[i, 1]), float(points[i, 2])))
        for i in range(n)
    ]
    first_pt = pt_tags[0]
    last_pt = pt_tags[-1]
    if closed:
        pt_tags.append(pt_tags[0])
    spline = int(gmsh.model.occ.addBSpline(pt_tags))
    # A closed wire's spline returns to its first point; an open one ends at the
    # last. ``pt_tags`` already carries the closing repeat, so read it back.
    _record_curve(spline, pt_tags[0], pt_tags[-1])
    wire = int(gmsh.model.occ.addWire([spline]))
    return wire, [spline], (first_pt, last_pt)


def _add_curve_loop_from_curves(curve_tags: list[int]) -> int:
    # The OCC kernel's addCurveLoop takes (curveTags, tag) only -- `reorient`
    # exists on the built-in geo kernel alone -- so the curves must arrive
    # already ordered and oriented. Order them here rather than relying on
    # callers to hand them over in loop order.
    gmsh = require_gmsh()
    try:
        return int(gmsh.model.occ.addCurveLoop(_ordered_curve_loop(curve_tags)))
    except RuntimeError:
        return int(gmsh.model.occ.addCurveLoop([int(c) for c in curve_tags]))


def _add_reversed_curve_loop_from_curves(curve_tags: list[int]) -> int:
    gmsh = require_gmsh()
    reversed_tags = [-int(c) for c in reversed(curve_tags)]
    try:
        return int(gmsh.model.occ.addCurveLoop(_ordered_curve_loop(reversed_tags)))
    except RuntimeError:
        return int(gmsh.model.occ.addCurveLoop(reversed_tags))


def _curve_endpoints(
    curve_tag: int, endpoints: Mapping[int, tuple[int, int]] | None = None
) -> tuple[int, int]:
    tag = int(curve_tag)
    # gmsh reverses the reported endpoints for a negative tag even with
    # ``oriented=False``, so the registry must reverse them too.
    source = _CURVE_ENDPOINTS if endpoints is None else endpoints
    known = source.get(abs(tag))
    if known is not None:
        return known if tag >= 0 else (known[1], known[0])

    gmsh = require_gmsh()
    boundary = gmsh.model.getBoundary([(1, tag)], oriented=False, combined=False)
    point_tags = [int(t) for dim, t in boundary if int(dim) == 0]
    if len(point_tags) != 2:
        raise RuntimeError(f"could not resolve endpoints for curve {curve_tag}")
    return point_tags[0], point_tags[1]


def _ordered_curve_loop(
    curve_tags: list[int], endpoints: Mapping[int, tuple[int, int]] | None = None
) -> list[int]:
    """Order and orient curve tags for Gmsh builds without addCurveLoop(reorient).

    ``endpoints`` lets a caller that recorded its own curves order a loop from
    that map alone. It is consulted instead of the module registry, never as
    well as it, so a builder outside ``build_enclosure_box``'s reset lifecycle
    cannot read stale tags left by an earlier model.
    """

    gmsh = require_gmsh()
    tags = [int(c) for c in curve_tags]
    if not tags:
        return tags

    # Only resync when some endpoint has to be read back from the model. With
    # every curve recorded at creation this never fires, which is the point:
    # the resync is O(model size) and this runs once per curve loop.
    source = _CURVE_ENDPOINTS if endpoints is None else endpoints
    if any(abs(tag) not in source for tag in tags):
        gmsh.model.occ.synchronize()

    def chain_from(start: int, rest: list[int]) -> list[int] | None:
        loop_start, current_end = _curve_endpoints(start, endpoints)
        ordered = [start]
        remaining = list(rest)

        while remaining:
            for index, curve in enumerate(remaining):
                curve_start, curve_end = _curve_endpoints(curve, endpoints)
                if curve_start == current_end:
                    ordered.append(curve)
                    current_end = curve_end
                    remaining.pop(index)
                    break
                if curve_end == current_end:
                    ordered.append(-curve)
                    current_end = curve_start
                    remaining.pop(index)
                    break
            else:
                return None

        if current_end != loop_start:
            return None
        return ordered

    for index, curve in enumerate(tags):
        rest = tags[:index] + tags[index + 1 :]
        ordered = chain_from(curve, rest)
        if ordered is not None:
            return ordered
        ordered = chain_from(-curve, rest)
        if ordered is not None:
            return ordered

    raise RuntimeError("could not order curves into a closed loop")


def _require_baffle_keeps_mouth_curves(
    front_tag: int, mouth_curves: list[int]
) -> None:
    """Fail if OCC re-authored the baffle's mouth hole instead of using it.

    ``addPlaneSurface`` accepts a "curve loop" whose curves do not chain
    end-to-end and then quietly keeps one of them, rebuilding the rest. The
    wall's patch boundaries do not share endpoint vertices, so a multi-curve
    mouth is exactly that case. The face still looks right -- it traces the same
    rim -- but it is meshed on its own coarser nodes, leaving a slit around the
    whole mouth that only shows up as a wrong, near-omnidirectional solve.

    Checked here rather than left to the mesh-level contract so the error names
    the surface that lost the rim.
    """

    if len(mouth_curves) < 2:
        return
    gmsh = require_gmsh()
    gmsh.model.occ.synchronize()
    kept = {
        abs(int(tag))
        for dim, tag in gmsh.model.getBoundary(
            [(2, int(front_tag))], oriented=False, combined=False
        )
        if int(dim) == 1
    }
    dropped = [int(c) for c in mouth_curves if abs(int(c)) not in kept]
    if dropped:
        raise RuntimeError(
            "front baffle dropped horn mouth curves "
            f"{dropped} of {[int(c) for c in mouth_curves]}: OCC rebuilt the "
            "mouth hole instead of sharing the wall's rim, which leaves a slit "
            "around the mouth and solves the closed box as an open one. Only "
            "the rounded-rectangle plan (enclosure plan_type=1) has the "
            "per-sector front baffle that shares the wall's mouth curves; use "
            "it, or give the wall mouth curves that chain end to end (shared "
            "endpoint vertices) so the generic baffle can keep them."
        )


def _add_ruled_section(loop_a: int, loop_b: int) -> list[tuple[int, int]]:
    gmsh = require_gmsh()
    return list(
        gmsh.model.occ.addThruSections(
            [int(loop_b), int(loop_a)],
            makeSolid=False,
            makeRuled=True,
        )
    )


def _classify_enclosure_surfaces(
    dimtags: list[tuple[int, int]], *, z_front: float, z_back: float
) -> dict[str, list[int]]:
    """Split enclosure surfaces into front/back/side by axial bounding box."""

    gmsh = require_gmsh()
    front: list[int] = []
    back: list[int] = []
    sides: list[int] = []
    eps = max(1e-6, abs(z_front - z_back) * 1e-3)

    for dim, tag in dimtags:
        if int(dim) != 2:
            continue
        _, _, z0, _, _, z1 = gmsh.model.getBoundingBox(int(dim), int(tag))
        if abs(z0 - z_front) <= eps and abs(z1 - z_front) <= eps:
            front.append(int(tag))
        elif abs(z0 - z_back) <= eps and abs(z1 - z_back) <= eps:
            back.append(int(tag))
        else:
            sides.append(int(tag))

    return {"front": front, "back": back, "sides": sides}


def _build_rounded_rectangle_enclosure_sector(
    *,
    mouth_curves: list[int],
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    z_front: float,
    z_back: float,
    edge_depth: float,
    front_mesh_size: float,
    back_mesh_size: float,
    edge_type: int = 1,
    sign_x: float = 1.0,
    sign_y: float = 1.0,
    axis_x: float = 0.0,
    axis_y: float = 0.0,
) -> dict[str, Any]:
    """Build one rounded-rectangle enclosure sector bounded by symmetry axes."""

    gmsh = require_gmsh()
    endpoints = gmsh.model.getBoundary([(1, int(c)) for c in mouth_curves], oriented=False, combined=False)
    point_tags = [int(tag) for dim, tag in endpoints if int(dim) == 0]
    if len(point_tags) < 2:
        raise RuntimeError("could not resolve open-domain mouth endpoints")

    point_tags = list(dict.fromkeys(point_tags))
    coords = {tag: np.asarray(gmsh.model.getValue(0, tag, []), dtype=np.float64) for tag in point_tags}
    sx = 1.0 if sign_x >= 0.0 else -1.0
    sy = 1.0 if sign_y >= 0.0 else -1.0
    ax = float(axis_x)
    ay = float(axis_y)
    mouth_x = min(point_tags, key=lambda tag: (abs(float(coords[tag][1]) - ay), -sx * float(coords[tag][0])))
    mouth_y = min(point_tags, key=lambda tag: (abs(float(coords[tag][0]) - ax), -sy * float(coords[tag][1])))

    r = max(0.0, float(edge_depth))
    ox = float(bx1) if sx > 0.0 else float(bx0)
    oy = float(by1) if sy > 0.0 else float(by0)
    fx = ox - sx * r
    fy = oy - sy * r
    zf = float(z_front)
    zfo = zf - r
    zb = float(z_back)
    zbo = zb + r

    def pt(x: float, y: float, z: float, size: float) -> int:
        return int(gmsh.model.occ.addPoint(float(x), float(y), float(z), float(size)))

    def line(a: int, b: int) -> int:
        return _record_curve(int(gmsh.model.occ.addLine(int(a), int(b))), a, b)

    def arc(a: int, c: int, b: int) -> int:
        return _record_curve(
            int(gmsh.model.occ.addCircleArc(int(a), int(c), int(b))), a, b
        )

    sector_edge_type = int(edge_type)

    def roundover_edge(a: int, c: int, b: int) -> int:
        return line(a, b) if (sector_edge_type == 2 or r <= 0.0) else arc(a, c, b)

    def surface(curves: list[int], *, plane: bool = False) -> tuple[int, int]:
        loop = _add_curve_loop_from_curves(curves)
        if plane:
            try:
                return (2, int(gmsh.model.occ.addPlaneSurface([loop])))
            except Exception:
                pass
        return (2, int(gmsh.model.occ.addSurfaceFilling(loop)))

    # Sharp box edge (enc_edge=0): the rounded construction below insets the
    # front/back rims by ``r`` (fx=ox-sx*r, zfo=zf-r, ...). With r==0 those inset
    # points coincide with the outer points, so the roundover and corner "arcs"
    # become zero-length lines OCC rejects with "Could not create line". A sharp
    # box is a legitimate request, so build its four real faces directly — front
    # baffle, two side walls meeting at the shared sharp vertical corner edge,
    # and back cap — and omit the degenerate roundover/corner surfaces. Face
    # windings reproduce the rounded path's outward normals (+z front, +x/+y
    # side walls, -z back); front and back reuse the rounded loops verbatim.
    if r <= _SHARP_SECTOR_EDGE_EPS:
        origin_back = pt(ax, ay, zb, back_mesh_size)
        sx_px_f = pt(ox, ay, zf, front_mesh_size)
        sx_px_b = pt(ox, ay, zb, back_mesh_size)
        sx_py_f = pt(ax, oy, zf, front_mesh_size)
        sx_py_b = pt(ax, oy, zb, back_mesh_size)
        sx_c_f = pt(ox, oy, zf, front_mesh_size)
        sx_c_b = pt(ox, oy, zb, back_mesh_size)

        l_mouth_x = line(mouth_x, sx_px_f)
        l_mouth_y = line(mouth_y, sx_py_f)
        l_front_x = line(sx_px_f, sx_c_f)
        l_front_y = line(sx_py_f, sx_c_f)
        l_back_x = line(sx_px_b, sx_c_b)
        l_back_y = line(sx_py_b, sx_c_b)
        l_back_x_axis = line(sx_px_b, origin_back)
        l_back_y_axis = line(origin_back, sx_py_b)
        v_x_axis = line(sx_px_f, sx_px_b)
        v_y_axis = line(sx_py_f, sx_py_b)
        v_corner = line(sx_c_f, sx_c_b)

        front = surface(
            [int(c) for c in mouth_curves] + [l_mouth_y, l_front_y, -l_front_x, -l_mouth_x],
            plane=True,
        )
        x_side = surface([v_x_axis, l_back_x, -v_corner, -l_front_x], plane=True)
        y_side = surface([l_front_y, v_corner, -l_back_y, -v_y_axis], plane=True)
        back = surface([l_back_x_axis, l_back_y_axis, l_back_y, -l_back_x], plane=True)

        return {
            "dimtags": [front, x_side, y_side, back],
            "front": [front[1]],
            "back": [back[1]],
            "sides": [x_side[1], y_side[1]],
            "front_edges": [],
            "back_edges": [],
            "bounds": {
                "bx0": float(bx0),
                "bx1": float(bx1),
                "by0": float(by0),
                "by1": float(by1),
                "z_front": z_front,
                "z_back": z_back,
                "cx": 0.5 * (float(bx0) + float(bx1)),
                "cy": 0.5 * (float(by0) + float(by1)),
            },
        }

    origin_back = pt(ax, ay, zb, back_mesh_size)
    px_f = pt(fx, ay, zf, front_mesh_size)
    px_o_f = pt(ox, ay, zfo, front_mesh_size)
    px_o_b = pt(ox, ay, zbo, back_mesh_size)
    px_b = pt(fx, ay, zb, back_mesh_size)
    py_f = pt(ax, fy, zf, front_mesh_size)
    py_o_f = pt(ax, oy, zfo, front_mesh_size)
    py_o_b = pt(ax, oy, zbo, back_mesh_size)
    py_b = pt(ax, fy, zb, back_mesh_size)
    c_f = pt(fx, fy, zf, front_mesh_size)
    c_x_f = pt(ox, fy, zfo, front_mesh_size)
    c_y_f = pt(fx, oy, zfo, front_mesh_size)
    c_x_b = pt(ox, fy, zbo, back_mesh_size)
    c_y_b = pt(fx, oy, zbo, back_mesh_size)
    c_b = pt(fx, fy, zb, back_mesh_size)

    cx_axis_f = pt(fx, ay, zfo, front_mesh_size)
    cx_axis_b = pt(fx, ay, zbo, back_mesh_size)
    cy_axis_f = pt(ax, fy, zfo, front_mesh_size)
    cy_axis_b = pt(ax, fy, zbo, back_mesh_size)
    corner_front_center = pt(fx, fy, zfo, front_mesh_size)
    corner_back_center = pt(fx, fy, zbo, back_mesh_size)

    l_mouth_x = line(mouth_x, px_f)
    l_front_x = line(px_f, c_f)
    l_front_y = line(py_f, c_f)
    l_mouth_y = line(mouth_y, py_f)
    front = surface([int(c) for c in mouth_curves] + [l_mouth_y, l_front_y, -l_front_x, -l_mouth_x], plane=True)

    l_x_front_outer = line(px_o_f, c_x_f)
    l_x_outer = line(px_o_f, px_o_b)
    l_x_outer_corner = line(c_x_f, c_x_b)
    l_x_back_outer = line(px_o_b, c_x_b)
    l_x_back_inset = line(px_b, c_b)
    l_back_x_axis = line(px_b, origin_back)
    l_back_y_axis = line(origin_back, py_b)
    l_back_y_inset = line(py_b, c_b)
    l_y_front_outer = line(py_o_f, c_y_f)
    l_y_outer = line(py_o_f, py_o_b)
    l_y_outer_corner = line(c_y_f, c_y_b)
    l_y_back_outer = line(py_o_b, c_y_b)

    a_x_front_axis = roundover_edge(px_f, cx_axis_f, px_o_f)
    a_x_front_corner = roundover_edge(c_f, corner_front_center, c_x_f)
    a_x_back_axis = roundover_edge(px_o_b, cx_axis_b, px_b)
    a_x_back_corner = roundover_edge(c_x_b, corner_back_center, c_b)
    a_y_front_axis = roundover_edge(py_f, cy_axis_f, py_o_f)
    a_y_front_corner = roundover_edge(c_f, corner_front_center, c_y_f)
    a_y_back_axis = roundover_edge(py_o_b, cy_axis_b, py_b)
    a_y_back_corner = roundover_edge(c_y_b, corner_back_center, c_b)
    a_corner_front = roundover_edge(c_x_f, corner_front_center, c_y_f)
    a_corner_back = roundover_edge(c_x_b, corner_back_center, c_y_b)

    x_front_edge = surface([a_x_front_axis, l_x_front_outer, -a_x_front_corner, -l_front_x])
    x_side = surface([l_x_outer, l_x_back_outer, -l_x_outer_corner, -l_x_front_outer], plane=True)
    x_back_edge = surface([a_x_back_axis, l_x_back_inset, -a_x_back_corner, -l_x_back_outer])
    back = surface([l_back_x_axis, l_back_y_axis, l_back_y_inset, -l_x_back_inset], plane=True)
    y_front_edge = surface([a_y_front_axis, l_y_front_outer, -a_y_front_corner, -l_front_y])
    corner_front = surface([a_x_front_corner, a_corner_front, -a_y_front_corner])
    corner_side = surface([l_x_outer_corner, a_corner_back, -l_y_outer_corner, -a_corner_front])
    corner_back = surface([a_x_back_corner, -a_y_back_corner, -a_corner_back])
    y_back_edge = surface([a_y_back_axis, l_back_y_inset, -a_y_back_corner, -l_y_back_outer])
    y_side = surface([l_y_outer, l_y_back_outer, -l_y_outer_corner, -l_y_front_outer], plane=True)

    dimtags = [
        front,
        x_front_edge,
        x_side,
        x_back_edge,
        back,
        y_front_edge,
        corner_front,
        corner_side,
        corner_back,
        y_back_edge,
        y_side,
    ]
    tags = [tag for _, tag in dimtags]
    front_edges = [x_front_edge[1], y_front_edge[1], corner_front[1]]
    back_edges = [x_back_edge[1], y_back_edge[1], corner_back[1]]
    return {
        "dimtags": dimtags,
        "front": [front[1]],
        "back": [back[1]],
        "sides": [tag for tag in tags if tag not in {front[1], back[1], *front_edges, *back_edges}],
        "front_edges": front_edges,
        "back_edges": back_edges,
        "bounds": {
            "bx0": float(bx0),
            "bx1": float(bx1),
            "by0": float(by0),
            "by1": float(by1),
            "z_front": z_front,
            "z_back": z_back,
            "cx": 0.5 * (float(bx0) + float(bx1)),
            "cy": 0.5 * (float(by0) + float(by1)),
        },
    }


def _quadrant_for_curve(
    curve_tag: int,
    *,
    axis_x: float = 0.0,
    axis_y: float = 0.0,
) -> tuple[float, float]:
    gmsh = require_gmsh()
    x0, y0, _z0, x1, y1, _z1 = gmsh.model.getBoundingBox(1, int(curve_tag))
    cx = 0.5 * (float(x0) + float(x1))
    cy = 0.5 * (float(y0) + float(y1))
    sx = 1.0 if cx >= float(axis_x) else -1.0
    sy = 1.0 if cy >= float(axis_y) else -1.0
    return sx, sy


def _baffle_seam_crosses_mouth(
    mouth_curves: list[int], *, along: int, axis: float, edge: float,
) -> bool:
    """Whether a straight baffle seam would cut through the horn mouth.

    The two sectors of a half model meet on a seam from the mouth to the box
    edge at ``edge`` on axis ``along``. It ends at ``axis`` on the other axis,
    but starts where two mouth curves join, which on an off-centre mouth is
    elsewhere. The mouth may bulge across that slanted line, and a baffle
    sector bounded by both then crosses itself and cannot be meshed.
    """

    gmsh = require_gmsh()
    across = 1 - along
    ends = [
        np.asarray(gmsh.model.getValue(0, point, []))
        for curve in mouth_curves for point in _curve_endpoints(curve)
    ]
    start = min(
        (end for end in ends if end[along] * edge > 0.0),
        key=lambda end: (abs(end[across] - axis), -abs(end[along])),
        default=None,
    )
    if start is None:
        return False
    rise = float(axis) - start[across]
    if abs(rise) <= 1.0e-6:
        return False
    for curve in mouth_curves:
        low, high = gmsh.model.getParametrizationBounds(1, curve)
        parameters = np.linspace(low[0], high[0], 257)
        points = np.asarray(gmsh.model.getValue(1, curve, parameters)).reshape(-1, 3)
        t = (points[:, across] - start[across]) / rise
        seam = start[along] + t * (edge - start[along])
        outside = (points[:, along] - seam) * np.sign(edge) > 1.0e-6
        if np.any(outside & (t > 0.0) & (t <= 1.0) & (points[:, along] * edge > 0.0)):
            return True
    return False


def _merge_enclosure_parts(parts: list[dict[str, Any]], bounds: dict[str, float]) -> dict[str, Any]:
    return {
        "dimtags": [dimtag for part in parts for dimtag in part["dimtags"]],
        "front": [tag for part in parts for tag in part["front"]],
        "back": [tag for part in parts for tag in part["back"]],
        "sides": [tag for part in parts for tag in part["sides"]],
        "front_edges": [tag for part in parts for tag in part["front_edges"]],
        "back_edges": [tag for part in parts for tag in part["back_edges"]],
        "bounds": bounds,
    }


def _build_flush_enclosure(
    mouth_curves: list[int], bounds: dict[str, float],
) -> dict[str, Any]:
    """Continue the wall's actual mouth curves straight to the rear plane."""
    from ._occ import _make_planar_fill_from_loop_curves, extreme_boundary_loop_curves
    from .point_grid_surfaces import _SharedSurfaceBuilder

    gmsh = require_gmsh()
    occ = gmsh.model.occ
    rear_curves = []
    for curve in mouth_curves:
        curve = abs(int(curve))
        rear = occ.copy([(1, curve)])
        # Project the actual curve onto the rear plane. This preserves its XY
        # exactly even when the mouth is not planar; every ruled side then
        # continues straight backwards from the horn's own boundary.
        occ.affineTransform(rear, [1, 0, 0, 0, 0, 1, 0, 0,
                                   0, 0, 0, float(bounds["z_back"])])
        rear_curves.extend(rear)

    # Adjacent wall patches own separate but coincident endpoint vertices.
    # Join the projected rear curves first so a single rear face can share all
    # of them. A radial fan can cross the fitted rim when a curve folds past a
    # symmetry axis, leaving all enclosure faces unmeshable.
    if len(rear_curves) > 1:
        _, mapping = occ.fragment(rear_curves[:1], rear_curves[1:])
        if any(len(item) != 1 or int(item[0][0]) != 1 for item in mapping):
            raise RuntimeError("flush rear curves intersect beyond their shared endpoints")
        rear_curves = [item[0] for item in mapping]
    occ.synchronize()
    end_points = gmsh.model.getBoundary(rear_curves, combined=True, oriented=False)
    closed = not any(int(dim) == 0 for dim, _ in end_points)

    parts = []
    cap_curves = []
    lofts = []
    side_builder = _SharedSurfaceBuilder()
    for curve, rear in zip(mouth_curves, rear_curves):
        curve = abs(int(curve))
        if gmsh.model.getType(1, curve) == "Line":
            # Preserve straight grid chords as planar faces. OCC's ruled
            # B-spline strip parameterization can fan a narrow, deep side
            # into slivers that the mesh quality filter removes.
            front_ends = _curve_endpoints(curve)
            rear_ends = _curve_endpoints(int(rear[1]))
            front_start = np.asarray(gmsh.model.getValue(0, front_ends[0], []))
            rear_xyz = [np.asarray(gmsh.model.getValue(0, tag, [])) for tag in rear_ends]
            if np.linalg.norm(front_start[:2] - rear_xyz[0][:2]) > np.linalg.norm(
                front_start[:2] - rear_xyz[1][:2]
            ):
                rear_ends = rear_ends[::-1]
            parts.append(side_builder.surface([
                curve, side_builder.line_tags(front_ends[1], rear_ends[1]),
                int(rear[1]), side_builder.line_tags(rear_ends[0], front_ends[0]),
            ]))
            # These are the plane's own shared rear edges. Coarse wall fills
            # can widen their OCC tolerance boxes beyond the cap selector's
            # flatness threshold, without moving the actual curves.
            cap_curves.append(int(rear[1]))
            continue
        front_wire = int(occ.addWire([curve]))
        rear_wire = int(occ.addWire([int(rear[1])]))
        loft = _add_ruled_section(front_wire, rear_wire)
        lofts.append(loft)
        parts.extend(loft)
    sides = [(int(dim), int(tag)) for dim, tag in parts if int(dim) == 2]
    if not sides:
        raise RuntimeError("could not build flush enclosure sides")
    gmsh.model.occ.synchronize()
    # A loft can re-author its rear curve, so retain its actual boundary.
    # Extract each patch separately to keep disjoint curved portions when
    # a mouth also contains straight segments.
    for loft in lofts:
        cap_curves.extend(extreme_boundary_loop_curves(loft, use_min=True))
    back = _make_planar_fill_from_loop_curves(cap_curves, closed=closed)
    return {
        "dimtags": [*sides, *back],
        "front": [],
        "back": [tag for _, tag in back],
        "sides": [tag for _, tag in sides],
        "front_edges": [],
        "back_edges": [],
        "bounds": bounds,
    }


def _terminal_mouth_curves(
    inner_dimtags: list[tuple[int, int]], inner_points: NDArray[np.float64],
) -> list[int]:
    """Find the actual terminal mouth edges, including preserved-grid edges.

    A rollback wall can extend forward of its mouth along the symmetry cuts,
    and a mouth can be nonplanar, so the highest boundary is not the owner:
    where the horn's depth varies around the mouth, it holds only some of the
    mouth's curves, and a front baffle built on those is not closed.
    """
    gmsh = require_gmsh()
    boundary = gmsh.model.getBoundary(inner_dimtags, combined=True, oriented=False)
    terminal = np.asarray(inner_points, dtype=np.float64)[:, -1, :]
    result = []
    for dim, tag in boundary:
        if int(dim) != 1:
            continue
        endpoints = gmsh.model.getBoundary([(1, abs(int(tag)))], combined=False,
                                           oriented=False)
        points = [gmsh.model.getValue(0, int(point), []) for dim, point in endpoints
                  if int(dim) == 0]
        if points and all(
            float(np.linalg.norm(terminal - np.asarray(point), axis=1).min()) <= 1.0e-5
            for point in points
        ):
            result.append(abs(int(tag)))
    return result


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_enclosure_box(
    *,
    inner_dimtags: list[tuple[int, int]],
    inner_points: NDArray[np.float64],
    enclosure: HornEnclosure,
    closed: bool = True,
    symmetry_planes: tuple[str, ...] = (),
    surface_fit: str | None = None,
    preserve_grid: bool = False,
    boundary_recipe: Any = None,
) -> dict[str, Any]:
    """Build a closed-domain rear enclosure around the horn mouth.

    Thin wrapper: it confines the curve-endpoint registry to a single build.
    Tags are only meaningful within one gmsh model, so an entry that outlived
    this call would be read back against whatever model came next -- a fresh
    model reuses tags from 1, so the collision is silent and produces a
    wrongly ordered loop rather than an error.
    """

    _reset_curve_endpoints()
    try:
        return _build_enclosure_box(
            inner_dimtags=inner_dimtags,
            inner_points=inner_points,
            enclosure=enclosure,
            closed=closed,
            symmetry_planes=symmetry_planes,
            surface_fit=surface_fit,
            preserve_grid=preserve_grid,
            boundary_recipe=boundary_recipe,
        )
    finally:
        _reset_curve_endpoints()


def _build_enclosure_box(
    *,
    inner_dimtags: list[tuple[int, int]],
    inner_points: NDArray[np.float64],
    enclosure: HornEnclosure,
    closed: bool = True,
    symmetry_planes: tuple[str, ...] = (),
    surface_fit: str | None = None,
    preserve_grid: bool = False,
    boundary_recipe: Any = None,
) -> dict[str, Any]:
    """Build a closed-domain rear enclosure around the horn mouth.

    Returns a dict mirroring WG's ``_build_enclosure_box`` output:

    .. code-block:: text

        {
            "dimtags":      [(2, t), ...],   # every enclosure surface
            "front":        [tags],           # front baffle
            "back":         [tags],           # back cap
            "sides":        [tags],           # side wall (between roundovers)
            "front_edges":  [tags],           # front roundover surfaces
            "back_edges":   [tags],           # back roundover surfaces
            "bounds":       {bx0, bx1, by0, by1, z_front, z_back, cx, cy},
        }

    Raises ``NotImplementedError`` for unsupported plan/edge/open-domain
    combinations. Implemented edge values are ``1`` rounded fillet and ``2``
    chamfer. The baffle builder supports only plan ``1`` (rounded rectangle).
    Flush enclosures use the horn mouth as the plan for all three plan values.
    """

    if int(enclosure.plan_type) not in (1, 2, 3):
        raise NotImplementedError(
            f"HornEnclosure.plan_type={enclosure.plan_type} not yet supported "
            "by hornlab-mesher (only plan_type ∈ {1, 2, 3} implemented)."
        )
    if int(enclosure.edge_type) not in (1, 2):
        raise NotImplementedError(
            f"HornEnclosure.edge_type={enclosure.edge_type} not yet supported "
            "by hornlab-mesher (only edge_type ∈ {1, 2} implemented)."
        )
    bounds = enclosure_box_bounds(
        inner_points,
        enclosure,
        closed=closed,
        symmetry_planes=tuple(symmetry_planes),
        surface_fit=surface_fit,
        preserve_grid=preserve_grid,
        boundary_recipe=boundary_recipe,
    )
    if closed and int(enclosure.plan_type) in (2, 3) and not bounds.get("flush_mount"):
        # Only the rounded rectangle has a watertight closed-enclosure builder.
        # Its four-sector route shares the wall's own mouth curves per quadrant;
        # every other plan falls to the generic ring loft, whose single-plane
        # front baffle makes OCC re-author the mouth hole and leaves a slit all
        # the way round it (measured: 246 free edges up to 1.1 mm on a 242x396
        # chamfered box), so the closed domain silently solves as an open one.
        # ``_require_baffle_keeps_mouth_curves`` catches that downstream, but a
        # deep OCC-shaped failure is not the message this caller needs.
        #
        # Generalising ``_build_rounded_rectangle_enclosure_sector`` is not the
        # fix: it hardcodes rectangular axis and corner geometry throughout.
        raise NotImplementedError(
            f"HornEnclosure.plan_type={enclosure.plan_type} is not supported for "
            "closed enclosures by hornlab-mesher: only the rounded-rectangle "
            "plan (plan_type=1) has a watertight closed-enclosure builder today. "
            "The ellipse (2) and superellipse (3) plans would leave a slit "
            "around the horn mouth and solve the closed box as an open one. Use "
            "plan_type=1, or build without an enclosure."
        )
    if not inner_dimtags:
        raise ValueError("build_enclosure_box requires non-empty inner_dimtags")

    gmsh = require_gmsh()

    # The front baffle is an annular face in the z_front plane whose hole is
    # bounded by the actual mouth loop. A rolled-back lip that stays inside the
    # hole legitimately protrudes through it, but a wall contact outside the
    # hole would be bisected by the front face and still weld watertight enough
    # that downstream checks cannot see the self-intersection.
    x_min = bounds["x_min"]
    x_max = bounds["x_max"]
    bx0, bx1, by0, by1 = bounds["bx0"], bounds["bx1"], bounds["by0"], bounds["by1"]
    z_front, z_back = bounds["z_front"], bounds["z_back"]
    clamped_edge = bounds["clamped_edge"]
    edge_depth = bounds["edge_depth"]

    plane_set = set(symmetry_planes)
    x_open = not closed and "x" in plane_set
    y_open = not closed and "y" in plane_set
    front_mesh_size = float(enclosure.front_mesh_size_mm or 0.0)
    back_mesh_size = float(enclosure.back_mesh_size_mm or 0.0)

    mouth_curves = _terminal_mouth_curves(inner_dimtags, inner_points)
    if not mouth_curves:
        raise RuntimeError("could not resolve inner-wall mouth boundary curves")
    if bounds.get("flush_mount"):
        return _build_flush_enclosure(mouth_curves, bounds)
    _reject_front_baffle_wall_intersections(
        inner_points, closed=closed,
        z_front=z_front if enclosure.front_at_first_profile else None,
    )
    # The wall authored these, so record them here -- the model is synchronized
    # (``_terminal_mouth_curves`` requires it) and this is the last point
    # at which that is true for free.
    _seed_curve_endpoints(mouth_curves)
    if not closed:
        if int(enclosure.plan_type) != 1:
            raise NotImplementedError("Open-domain enclosure currently supports only rounded-rectangle plan_type=1.")
        sector_axis_x = 0.0 if x_open else 0.5 * (x_min + x_max)
        sector_axis_y = 0.0 if y_open else 0.5 * (bounds["y_min"] + bounds["y_max"])
        # An off-centre mouth can bulge across the seam to the middle of the
        # box. A coarse mesh may still step over a slight crossing, so the
        # mesher divides at the origin, as the full model does, only when the
        # mesh came out incomplete.
        if enclosure.divide_at_origin:
            sector_axis_x = sector_axis_y = 0.0
        elif (
            not x_open and _baffle_seam_crosses_mouth(
                mouth_curves, along=1, axis=sector_axis_x, edge=by1 - edge_depth)
        ) or (
            not y_open and _baffle_seam_crosses_mouth(
                mouth_curves, along=0, axis=sector_axis_y, edge=bx1 - edge_depth)
        ):
            bounds["seam_crosses_mouth"] = True
        # A reduced grid covers one or two quadrants: quarter -> Q1; half about
        # the xz plane (quadrants 12) -> Q1+Q2; half about the yz plane
        # (quadrants 14) -> Q1+Q4. Build one rounded-rectangle sector per
        # quadrant that carries mouth curves and merge them. Adjacent half-model
        # sectors meet on the off-cut axis (x=0 for an xz half, y=0 for a yz
        # half); their coincident seam geometry welds into a watertight internal
        # edge, leaving free edges only on the real symmetry cut plane(s). A
        # single quarter sector keeps both of its axis edges on the cut planes.
        quadrant_keys = ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
        grouped: dict[tuple[float, float], list[int]] = {key: [] for key in quadrant_keys}
        for curve in mouth_curves:
            grouped[
                _quadrant_for_curve(curve, axis_x=sector_axis_x, axis_y=sector_axis_y)
            ].append(int(curve))
        present = [key for key in quadrant_keys if grouped[key]]
        if not present:
            raise RuntimeError("could not group open-domain mouth curves into quadrants")
        parts = [
            _build_rounded_rectangle_enclosure_sector(
                mouth_curves=grouped[key],
                bx0=bx0,
                bx1=bx1,
                by0=by0,
                by1=by1,
                z_front=z_front,
                z_back=z_back,
                edge_depth=edge_depth,
                front_mesh_size=front_mesh_size,
                back_mesh_size=back_mesh_size,
                edge_type=int(enclosure.edge_type),
                sign_x=key[0],
                sign_y=key[1],
                axis_x=sector_axis_x,
                axis_y=sector_axis_y,
            )
            for key in present
        ]
        return _merge_enclosure_parts(parts, bounds)
    # Both rounded-rectangle edge styles take the four-sector route. The generic
    # ring-loft path below fills the front baffle with a single plane surface
    # carrying the mouth as an inner loop, and OCC drops all but one of the
    # wall's four mouth curves from that face: the baffle then re-discretises
    # the rim on its own coarser nodes and leaves a slit around the whole mouth
    # (a 242x396 mm chamfered box: 246 free edges, up to 1.1 mm wide), so the
    # closed domain solves as an open box. The sector builder shares the wall's
    # mouth curves per quadrant, and already rules the chamfer (edge_type 2) as
    # a straight bevel, which is why every reduced domain is watertight today.
    #
    # The early plan_type guard above already rejected the closed ellipse and
    # superellipse plans for exactly this reason, so the fall-through below is
    # now only reached by a plan_type=1 mouth that did not group into all four
    # quadrants -- a single-curve mouth, which OCC can keep intact.
    if int(enclosure.plan_type) == 1 and int(enclosure.edge_type) in (1, 2):
        grouped: dict[tuple[float, float], list[int]] = {
            (1.0, 1.0): [],
            (-1.0, 1.0): [],
            (-1.0, -1.0): [],
            (1.0, -1.0): [],
        }
        for curve in mouth_curves:
            grouped[_quadrant_for_curve(curve)].append(int(curve))
        if all(grouped[key] for key in grouped):
            parts = [
                _build_rounded_rectangle_enclosure_sector(
                    mouth_curves=grouped[key],
                    bx0=bx0,
                    bx1=bx1,
                    by0=by0,
                    by1=by1,
                    z_front=z_front,
                    z_back=z_back,
                    edge_depth=edge_depth,
                    front_mesh_size=front_mesh_size,
                    back_mesh_size=back_mesh_size,
                    edge_type=int(enclosure.edge_type),
                    sign_x=key[0],
                    sign_y=key[1],
                )
                for key in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
            ]
            return _merge_enclosure_parts(parts, bounds)
    mouth_loop = _add_curve_loop_from_curves(mouth_curves)

    # Minimum BSpline corner radius: an interpolating BSpline through a true
    # rectangle (corner_radius=0) rounds corners by several mm. A tiny radius
    # keeps has_corners=True so the arc-sampler produces points the BSpline
    # can track accurately.
    min_bspline_r = 0.1

    # --- Front baffle: enclosure plan shape with horn-mouth hole. ---
    ring0_pts = sample_enclosure_plan(
        bx0=bx0 + clamped_edge,
        bx1=bx1 - clamped_edge,
        by0=by0 + clamped_edge,
        by1=by1 - clamped_edge,
        corner_radius=min_bspline_r,
        edge_type=int(enclosure.edge_type),
        z=z_front,
        plan_type=int(enclosure.plan_type),
        plan_n=float(enclosure.plan_n),
    )
    # Defensive: the outer ring must lie exactly in the z_front plane so the
    # two-loop addPlaneSurface call below doesn't silently fall back to
    # addSurfaceFilling (which diverges from ATH by warping the hole-cut face).
    ring0_pts[:, 2] = z_front
    ring0_wire, ring0_curves, _ring0_eps = _make_wire(ring0_pts, closed=True)
    ring0_loop = int(gmsh.model.occ.addCurveLoop([int(c) for c in ring0_curves]))
    front_tag = int(gmsh.model.occ.addPlaneSurface([ring0_loop, mouth_loop]))
    _require_baffle_keeps_mouth_curves(front_tag, mouth_curves)

    generated: list[tuple[int, int]] = [(2, front_tag)]
    front_edges: list[tuple[int, int]] = []
    back_edges: list[tuple[int, int]] = []
    current_profile = ring0_wire

    def make_ring(z: float, radial_t: float) -> tuple[int, list[int], tuple[int, int]]:
        d = clamped_edge * (1.0 - radial_t)
        r = max(min_bspline_r, clamped_edge * radial_t)
        pts = sample_enclosure_plan(
            bx0=bx0 + d,
            bx1=bx1 - d,
            by0=by0 + d,
            by1=by1 - d,
            corner_radius=r,
            edge_type=int(enclosure.edge_type),
            z=z,
            plan_type=int(enclosure.plan_type),
            plan_n=float(enclosure.plan_n),
        )
        return _make_wire(pts, closed=True)

    # --- Front roundover (inset -> outer at z = z_front - edge_depth). ---
    # Rounded mode (edge_type=1): 3 profiles with ruled thru-sections between
    # consecutive pairs (inset -> mid -> outer).
    # Chamfer mode (edge_type=2): single ruled surface inset -> outer at full
    # axial + radial offset.
    if edge_depth > 0.0:
        if int(enclosure.edge_type) == 1:
            prev_wire = current_profile
            for t in (0.5, 1.0):
                angle = t * (math.pi / 2.0)
                axial_t = 1.0 - math.cos(angle)
                radial_t = math.sin(angle)
                z_ring = z_front - axial_t * edge_depth
                ring_wire, _, _ = make_ring(z_ring, radial_t)
                section = _add_ruled_section(prev_wire, ring_wire)
                generated.extend(section)
                front_edges.extend(section)
                prev_wire = ring_wire
            current_profile = prev_wire
        else:
            ring_wire, _, _ = make_ring(z_front - edge_depth, 1.0)
            section = _add_ruled_section(current_profile, ring_wire)
            generated.extend(section)
            front_edges.extend(section)
            current_profile = ring_wire

    # --- Side walls: straight ruled surface from front-outer to back-outer. ---
    z_outer_back = z_back + edge_depth if edge_depth > 0.0 else z_back
    back_outer_pts = sample_enclosure_plan(
        bx0=bx0,
        bx1=bx1,
        by0=by0,
        by1=by1,
        corner_radius=clamped_edge,
        edge_type=int(enclosure.edge_type),
        z=z_outer_back,
        plan_type=int(enclosure.plan_type),
        plan_n=float(enclosure.plan_n),
    )
    back_outer_wire, back_outer_curves, back_outer_eps = _make_wire(
        back_outer_pts, closed=True
    )
    generated.extend(_add_ruled_section(current_profile, back_outer_wire))
    current_profile = back_outer_wire
    current_curves = back_outer_curves
    # --- Back roundover (mirror image of front: outer -> inset at z_back). ---
    if edge_depth > 0.0:
        if int(enclosure.edge_type) == 1:
            prev_wire = current_profile
            for t in (0.5, 1.0):
                angle = t * (math.pi / 2.0)
                axial_t = math.sin(angle)
                radial_t = math.cos(angle)
                z_ring = z_back + (1.0 - axial_t) * edge_depth
                ring_wire, ring_curves, ring_eps = make_ring(z_ring, radial_t)
                section = _add_ruled_section(prev_wire, ring_wire)
                generated.extend(section)
                back_edges.extend(section)
                prev_wire = ring_wire
                current_curves = ring_curves
            current_profile = prev_wire
        else:
            ring_wire, ring_curves, ring_eps = make_ring(z_back, 0.0)
            section = _add_ruled_section(current_profile, ring_wire)
            generated.extend(section)
            back_edges.extend(section)
            current_profile = ring_wire
            current_curves = ring_curves

    # --- Back cap: planar surface from final inset wire at z_back. ---
    back_cap_loop = _add_reversed_curve_loop_from_curves(current_curves)
    try:
        back_cap = int(gmsh.model.occ.addPlaneSurface([back_cap_loop]))
    except Exception:
        back_cap = int(gmsh.model.occ.addSurfaceFilling(current_profile))
    generated.append((2, back_cap))

    gmsh.model.occ.synchronize()

    dimtags = [(2, int(tag)) for dim, tag in generated if int(dim) == 2]
    front_edge_tags = {int(tag) for _, tag in front_edges}
    back_edge_tags = {int(tag) for _, tag in back_edges}
    all_edge_tags = front_edge_tags | back_edge_tags

    split = _classify_enclosure_surfaces(dimtags, z_front=z_front, z_back=z_back)
    front_edge_surfaces = [tag for tag in split["sides"] if tag in front_edge_tags]
    back_edge_surfaces = [tag for tag in split["sides"] if tag in back_edge_tags]
    side_surfaces = [tag for tag in split["sides"] if tag not in all_edge_tags]

    return {
        "dimtags": dimtags,
        "front": split["front"],
        "back": split["back"],
        "sides": side_surfaces,
        "front_edges": front_edge_surfaces,
        "back_edges": back_edge_surfaces,
        "bounds": bounds,
    }
