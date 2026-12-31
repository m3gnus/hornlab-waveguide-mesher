from __future__ import annotations

import math

import numpy as np

from ..geometry import PointGridHornGeometry
from ._occ import (
    SURFACE_FIT_INTERPOLATE,
    extreme_boundary_loop_curves,
    make_planar_fill_from_boundary,
    require_gmsh,
    throat_boundary_curve,
)
from .point_grid_surfaces import (
    _GeoSurfaceBuilder,
    _SharedSurfaceBuilder,
    _phi_segments,
    _source_cap_phi_groups,
    _spline_span_phi_groups,
)

SOURCE_SHAPE_FLAT_DISC = 0
SOURCE_SHAPE_ROUNDED_CAP = 1
SUPPORTED_SOURCE_SHAPES = {SOURCE_SHAPE_FLAT_DISC, SOURCE_SHAPE_ROUNDED_CAP}


def _source_shape(geometry: PointGridHornGeometry) -> int:
    return int(geometry.source_shape)


def _validate_source_shape(geometry: PointGridHornGeometry) -> int:
    shape = _source_shape(geometry)
    if shape not in SUPPORTED_SOURCE_SHAPES:
        raise NotImplementedError(
            f"PointGridHornGeometry.source_shape={shape} is not supported "
            "by hornlab-mesher (supported: 0=flat disc, 1=rounded cap)."
        )
    return shape


def _geo_radial_source_curves(
    builder: _GeoSurfaceBuilder,
    inner_points: np.ndarray,
    *,
    pole_tag: int,
    sphere_center_tag: int,
    cap_height: float,
    indices: list[int] | None = None,
) -> dict[int, int]:
    n_phi = inner_points.shape[0]
    radial_indices = sorted(set(indices)) if indices is not None else range(n_phi)
    if cap_height <= 1.0e-12:
        return {
            i: builder.line_tags(builder.point("inner", i, 0), pole_tag)
            for i in radial_indices
        }

    return {
        i: builder.circle_arc(builder.point("inner", i, 0), sphere_center_tag, pole_tag)
        for i in radial_indices
    }


_CAP_CONSTRAINT_RING_FRACTIONS = (1.0 / 3.0, 2.0 / 3.0)
_CAP_CONSTRAINT_AZIMUTHS = 12
# Where the sectors of a cap on a throat that is not round are split. Further out the
# ridges between them grow; further in, the least number of segments a curve gets
# packs the middle with small triangles.
_CAP_SPLIT_FRACTION = 0.65
# Relative; far above rounding, far below any throat authored out of round.
_ROUND_THROAT_TOLERANCE = 1.0e-9


def _cap_constraint_points(
    sphere_center: np.ndarray,
    *,
    radius: float,
    throat_radius: float,
    sign: float,
    directions: list[tuple[float, float]],
    fractions: tuple[float, ...] = _CAP_CONSTRAINT_RING_FRACTIONS,
) -> list[tuple[float, float, float]]:
    """Points on the source cap, on rings between the pole and the rim.

    Each direction is an azimuth and the throat's radius there over its mean
    radius: 1 puts the points on the source sphere.
    """

    rim_angle = math.asin(max(-1.0, min(1.0, throat_radius / radius)))
    points = []
    for fraction in fractions:
        polar = rim_angle * fraction
        ring_radius = radius * math.sin(polar)
        ring_z = float(sphere_center[2]) + sign * radius * math.cos(polar)
        points.extend(
            (
                float(sphere_center[0] + ring_radius * stretch * math.cos(azimuth)),
                float(sphere_center[1] + ring_radius * stretch * math.sin(azimuth)),
                ring_z,
            )
            for azimuth, stretch in directions
        )
    return points


def _throat_outline(
    ring: np.ndarray, center: np.ndarray, throat_radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth of each throat point and its radius over the mean; 1 when round."""

    offsets = np.asarray(ring, dtype=np.float64)[:, :2] - np.asarray(center)[:2]
    azimuths = np.unwrap(np.arctan2(offsets[:, 1], offsets[:, 0]))
    stretches = np.hypot(offsets[:, 0], offsets[:, 1]) / throat_radius
    if np.all(np.abs(stretches - 1.0) <= _ROUND_THROAT_TOLERANCE):
        stretches = np.ones(len(stretches))
    return azimuths, stretches


def _closed_cap_directions(
    ring: np.ndarray, center: np.ndarray, throat_radius: float
) -> list[tuple[float, float]]:
    """Evenly spaced directions inside a closed cap, following the throat's outline."""

    azimuths, stretches = _throat_outline(ring, center, throat_radius)
    around = [math.tau * step / _CAP_CONSTRAINT_AZIMUTHS for step in range(_CAP_CONSTRAINT_AZIMUTHS)]
    return [
        (azimuth, float(np.interp(azimuth, azimuths, stretches, period=math.tau)))
        for azimuth in around
    ]


def _open_cap_directions(
    ring: np.ndarray, center: np.ndarray, throat_radius: float
) -> tuple[tuple[float, float], list[tuple[float, float]], tuple[float, float]]:
    """Directions of an open cap's first border, its inside and its last border.

    The inside is spaced as on the closed cap. The points follow the throat's
    own outline, so on a throat that is not round they stay within it.
    """

    azimuths, stretches = _throat_outline(ring, center, throat_radius)
    first, last = float(azimuths[0]), float(azimuths[-1])
    if last < first:  # np.interp wants rising azimuths
        rising, along = azimuths[::-1], stretches[::-1]
    else:
        rising, along = azimuths, stretches
    sweep = last - first
    steps = max(2, round(_CAP_CONSTRAINT_AZIMUTHS * abs(sweep) / math.tau))
    inside = [first + sweep * step / steps for step in range(1, steps)]
    return (
        (first, float(stretches[0])),
        [(azimuth, float(np.interp(azimuth, rising, along))) for azimuth in inside],
        (last, float(stretches[-1])),
    )


def _open_cap_constraint_points(
    ring: np.ndarray,
    sphere_center: np.ndarray,
    *,
    radius: float,
    throat_radius: float,
    sign: float,
) -> list[tuple[float, float, float]]:
    """Points inside an open sector cap; filled through its border alone it sags."""

    _, inside, _ = _open_cap_directions(ring, sphere_center, throat_radius)
    return _cap_constraint_points(
        sphere_center, radius=radius, throat_radius=throat_radius, sign=sign,
        directions=inside,
    )


def _add_source_cap_radials(
    builder: _SharedSurfaceBuilder,
    ring: np.ndarray,
    center: np.ndarray,
    geometry: PointGridHornGeometry,
    *,
    throat_radius: float,
    cap_height: float,
    sign: float,
) -> tuple[dict[int, int], list[int]]:
    """Curves from the rim to the pole, and the points a domed open cap passes through.

    A flat cap has a line per rim point it needs and no such points. A domed
    cap comes here only when it is open; the closed one is filled on the
    wall's rim (:func:`_occ_rounded_cap_on_wall_rim`).
    """

    n_phi = len(ring)
    pole = np.array(center, dtype=np.float64)
    pole[2] += sign * cap_height
    pole_tag = builder.add_point(pole)
    if cap_height <= 1.0e-12:
        indices = range(n_phi) if geometry.closed else (0, n_phi - 1)
        return {
            i: builder.line_tags(builder.point("inner", i, 0), pole_tag) for i in indices
        }, []

    radius = max(_source_cap_radius(throat_radius, geometry), throat_radius * 1.001)
    sphere_center = np.array(center, dtype=np.float64)
    sphere_center[2] += sign * (cap_height - radius)
    sphere = {"radius": radius, "throat_radius": throat_radius, "sign": sign}
    first, _, last = _open_cap_directions(ring, sphere_center, throat_radius)
    radials = {}
    for i, direction in ((0, first), (n_phi - 1, last)):
        between = _cap_constraint_points(sphere_center, directions=[direction], **sphere)
        radials[i] = builder.interpolating_spline_tags([
            builder.point("inner", i, 0),
            *(builder.add_point(point) for point in reversed(between)),
            pole_tag,
        ])
    return radials, [
        builder.add_point(point)
        for point in _open_cap_constraint_points(ring, sphere_center, **sphere)
    ]


def _occ_rounded_cap_on_wall_rim(
    wall_dimtags: list[tuple[int, int]],
    geometry: PointGridHornGeometry,
    *,
    ring: np.ndarray,
    center: np.ndarray,
    throat_radius: float,
    cap_height: float,
    throat_use_min: bool = True,
    source_axis_sign: float = 1.0,
) -> list[tuple[int, int]]:
    """Rounded source cap filled directly on the wall's throat boundary curves.

    Sharing the wall's own OCC edges is what welds the cap-throat seam
    watertight: both surfaces mesh the same curve once, so the seam cannot
    accumulate two mismatched node rings. A rim authored independently (an
    exact sphere carve, or a re-built BSpline) meshes its own nodes and leaves
    a free-edge crack around the throat. Interior constraint points pin the
    filling to the analytic source sphere; on a throat that is not round they
    follow the outline of ``ring``, the throat's points. The rim itself follows
    the wall edge, which chords the exact throat at grid resolution.
    """

    if throat_radius <= 1.0e-9 or cap_height <= 1.0e-12:
        return []

    gmsh = require_gmsh()
    gmsh.model.occ.synchronize()
    curves = extreme_boundary_loop_curves(
        wall_dimtags, source_axis="z", use_min=throat_use_min, plane=float(center[2])
    )
    if not curves:
        return []

    radius = max(_source_cap_radius(throat_radius, geometry), throat_radius * 1.001)
    sign = float(source_axis_sign) * (-1.0 if int(geometry.source_curv) == -1 else 1.0)
    sphere_center = np.array(center, dtype=np.float64)
    sphere_center[2] += sign * (cap_height - radius)
    pole = np.array(center, dtype=np.float64)
    pole[2] += sign * cap_height

    constraint_tags = [
        int(gmsh.model.occ.addPoint(float(pole[0]), float(pole[1]), float(pole[2])))
    ]
    constraint_tags.extend(
        int(gmsh.model.occ.addPoint(*point))
        for point in _cap_constraint_points(
            sphere_center, radius=radius, throat_radius=throat_radius, sign=sign,
            directions=_closed_cap_directions(ring, sphere_center, throat_radius),
        )
    )

    loop = int(gmsh.model.occ.addCurveLoop([int(tag) for tag in curves]))
    surf = int(gmsh.model.occ.addSurfaceFilling(loop, pointTags=constraint_tags))
    return [(2, surf)]


def _add_geo_outline_cap_surfaces(
    builder: _GeoSurfaceBuilder,
    ring: np.ndarray,
    center: np.ndarray,
    geometry: PointGridHornGeometry,
    *,
    throat_radius: float,
    cap_height: float,
    mesh_size: float,
) -> list[tuple[int, int]]:
    """Domed cap on a throat that is not round; empty when the throat is round.

    A sphere patch cannot end on such a rim without a crease, so each wall span
    gets a sector that follows the throat's outline. A ring splits the sectors:
    filled from pole to rim in one piece, neighbours bulge and meet in a ridge.
    """

    azimuths, stretches = _throat_outline(ring, center, throat_radius)
    spans = _spline_span_phi_groups(len(ring), closed=geometry.closed)
    if np.all(stretches == 1.0) or len(spans) < 2:
        return []

    radius = max(_source_cap_radius(throat_radius, geometry), throat_radius * 1.001)
    sign = -1.0 if int(geometry.source_curv) == -1 else 1.0
    pole = np.array(center, dtype=np.float64)
    pole[2] += sign * cap_height
    sphere_center = np.array(center, dtype=np.float64)
    sphere_center[2] += sign * (cap_height - radius)
    pole_tag = builder.add_point(pole, mesh_size=mesh_size)

    def on_dome(i: int, fraction: float) -> int:
        point, = _cap_constraint_points(
            sphere_center, radius=radius, throat_radius=throat_radius, sign=sign,
            directions=[(float(azimuths[i]), float(stretches[i]))], fractions=(fraction,),
        )
        return builder.add_point(point, mesh_size=mesh_size)

    def border(i: int, start: tuple[float, int], end: tuple[float, int]) -> int:
        step = (end[0] - start[0]) / 3.0
        between = [on_dome(i, start[0] + step * number) for number in (1, 2)]
        return int(builder.geo.addSpline([start[1], *between, end[1]]))

    split = [on_dome(i, _CAP_SPLIT_FRACTION) for i in range(len(ring))]
    outer, inner = {}, {}
    for i in sorted({index for span in spans for index in (span[0], span[-1])}):
        middle = (_CAP_SPLIT_FRACTION, split[i])
        outer[i] = border(i, (1.0, builder.point("inner", i, 0)), middle)
        inner[i] = border(i, middle, (0.0, pole_tag))
    surfaces = []
    for span in spans:
        first, last = span[0], span[-1]
        rim = builder.spline([("inner", i, 0) for i in span])
        arc = int(builder.geo.addSpline([split[i] for i in span]))
        surfaces.append(builder.surface([rim, outer[last], -arc, -outer[first]]))
        surfaces.append(builder.surface([arc, inner[last], -inner[first]]))
    builder.has_outline_cap = True
    return surfaces


def _add_geo_source_cap_surfaces(
    builder: _GeoSurfaceBuilder,
    inner_points: np.ndarray,
    geometry: PointGridHornGeometry,
    *,
    mesh_size: float,
) -> list[tuple[int, int]]:
    shape = _validate_source_shape(geometry)
    n_phi = inner_points.shape[0]
    ring = inner_points[:, 0, :]
    center = np.mean(ring, axis=0)
    center[2] = float(np.mean(ring[:, 2]))
    throat_radius = _throat_radius(inner_points, closed=geometry.closed)
    cap_height = _source_cap_height(throat_radius, geometry) if shape == SOURCE_SHAPE_ROUNDED_CAP else 0.0

    if cap_height > 1.0e-12 and throat_radius > 1.0e-9:
        axis = center if geometry.closed else np.array([0.0, 0.0, center[2]])
        outline_cap = _add_geo_outline_cap_surfaces(
            builder, ring, axis, geometry,
            throat_radius=throat_radius, cap_height=cap_height, mesh_size=mesh_size,
        )
        if outline_cap:
            return outline_cap

    if geometry.closed:
        pole = np.array(center, dtype=np.float64)
        sign = -1.0 if int(geometry.source_curv) == -1 else 1.0
        pole[2] += sign * cap_height
        pole_tag = builder.add_point(pole, mesh_size=mesh_size)
        sphere_center_tag = -1
        if cap_height > 1.0e-12:
            radius = max(_source_cap_radius(throat_radius, geometry), throat_radius * 1.001)
            sphere_center = np.array(center, dtype=np.float64)
            sphere_center[2] += sign * (cap_height - radius)
            sphere_center_tag = builder.add_point(sphere_center, mesh_size=mesh_size)
        # The cap rim must reuse the wall's own throat-edge splines (spline
        # cache): a rim curve of its own -- even one tracing the identical
        # throat circle -- meshes its own 1D nodes and leaves a free-edge
        # crack around the throat. The cap still partitions on the coarser
        # source-cap sectors (ATH builds 4 cap surfaces), so each sector's
        # rim is stitched from the wall spans it covers.
        wall_spans = _spline_span_phi_groups(n_phi, closed=True)
        sector_spans = [[span] for span in wall_spans]
        cap_groups = _source_cap_phi_groups(n_phi, closed=True)
        if len(wall_spans) == 2 * len(cap_groups) and all(
            wall_spans[2 * k][0] == group[0] and wall_spans[2 * k + 1][-1] == group[-1]
            for k, group in enumerate(cap_groups)
        ):
            sector_spans = [
                [wall_spans[2 * k], wall_spans[2 * k + 1]]
                for k in range(len(cap_groups))
            ]
        endpoints = [
            index for spans in sector_spans for index in (spans[0][0], spans[-1][-1])
        ]
        radial_curves = _geo_radial_source_curves(
            builder,
            inner_points,
            pole_tag=pole_tag,
            sphere_center_tag=sphere_center_tag,
            cap_height=cap_height,
            indices=endpoints,
        )
        cap: list[tuple[int, int]] = []
        for spans in sector_spans:
            start = spans[0][0]
            end = spans[-1][-1]
            rim = [builder.spline([("inner", i, 0) for i in span]) for span in spans]
            boundary = [*rim, radial_curves[end], -radial_curves[start]]
            if cap_height > 1.0e-12:
                cap.append(
                    builder.surface(boundary, sphere_center_tag=sphere_center_tag)
                )
            else:
                cap.append(builder.surface(boundary))
        return cap

    center[0] = 0.0
    center[1] = 0.0

    # A rounded cap with zero height (flat auto source) shares the flat-disc
    # construction; the arc-based path below cannot represent it.
    if shape == SOURCE_SHAPE_FLAT_DISC or cap_height <= 1.0e-12:
        center_tag = builder.add_point(center, mesh_size=mesh_size)
        radial_lines = {
            i: builder.line_tags(center_tag, builder.point("inner", i, 0))
            for i in range(n_phi)
        }
        boundary = [
            radial_lines[0],
            *[
                builder.spline([("inner", i, 0) for i in indices])
                for indices in _spline_span_phi_groups(n_phi, closed=False)
            ],
            -radial_lines[n_phi - 1],
        ]
        return [builder.surface(boundary)]

    if throat_radius <= 1.0e-9:
        return []
    radius = max(_source_cap_radius(throat_radius, geometry), throat_radius * 1.001)
    cap_height = _source_cap_height(throat_radius, geometry)
    sign = -1.0 if int(geometry.source_curv) == -1 else 1.0

    pole = np.array(center, dtype=np.float64)
    pole[2] += sign * cap_height
    sphere_center = np.array(center, dtype=np.float64)
    sphere_center[2] += sign * (cap_height - radius)

    pole_tag = builder.add_point(pole, mesh_size=mesh_size)
    sphere_center_tag = builder.add_point(sphere_center, mesh_size=mesh_size)
    arc_start = builder.circle_arc(
        pole_tag,
        sphere_center_tag,
        builder.point("inner", 0, 0),
    )
    arc_end = builder.circle_arc(
        pole_tag,
        sphere_center_tag,
        builder.point("inner", n_phi - 1, 0),
    )
    boundary = [
        arc_start,
        *[
            builder.spline([("inner", i, 0) for i in indices])
            for indices in _spline_span_phi_groups(n_phi, closed=False)
        ],
        -arc_end,
    ]
    return [builder.surface(boundary, sphere_center_tag=sphere_center_tag)]


def _add_occ_source_cap_surfaces(
    builder: _SharedSurfaceBuilder,
    inner_points: np.ndarray,
    geometry: PointGridHornGeometry,
    *,
    boundary_phi_groups: list[list[int]] | None = None,
    throat_use_min: bool = True,
    source_axis_sign: float = 1.0,
    wall_dimtags: list[tuple[int, int]] | None = None,
    throat_interpolate_u: bool | None = None,
) -> list[tuple[int, int]]:
    shape = _validate_source_shape(geometry)
    n_phi = inner_points.shape[0]
    ring = inner_points[:, 0, :]
    center = np.mean(ring, axis=0)
    center[2] = float(np.mean(ring[:, 2]))
    if not geometry.closed:
        center[0] = 0.0
        center[1] = 0.0
    throat_radius = _throat_radius(inner_points, closed=geometry.closed)
    cap_height = _source_cap_height(throat_radius, geometry) if shape == SOURCE_SHAPE_ROUNDED_CAP else 0.0
    sign = float(source_axis_sign) * (-1.0 if int(geometry.source_curv) == -1 else 1.0)
    if geometry.closed and shape == SOURCE_SHAPE_ROUNDED_CAP and cap_height > 1.0e-12:
        if wall_dimtags is None:
            raise ValueError(
                "a closed rounded source cap requires wall_dimtags: the cap is "
                "filled on the wall's own throat boundary curves so the seam "
                "welds watertight"
            )
        return _occ_rounded_cap_on_wall_rim(
            wall_dimtags,
            geometry,
            ring=ring,
            center=center,
            throat_radius=throat_radius,
            cap_height=cap_height,
            throat_use_min=throat_use_min,
            source_axis_sign=source_axis_sign,
        )

    if geometry.closed and cap_height <= 1.0e-12 and wall_dimtags is not None:
        # A flat closed cap has no pole to fan to, so the fan below would author
        # a fresh throat rim through the wall's own coordinates. That rim is a
        # different OCC curve, meshes its own nodes, and leaves a slit at the
        # throat -- the source boundary stops sealing to the wall. Fill on the
        # wall's boundary instead, as the bare flat-disc path already does.
        require_gmsh().model.occ.synchronize()
        filled = make_planar_fill_from_boundary(
            wall_dimtags, source_axis="z", use_min=throat_use_min, closed=True,
            plane=float(center[2]),
        )
        if filled:
            return filled

    radial_lines, through = _add_source_cap_radials(
        builder, ring, center, geometry,
        throat_radius=throat_radius, cap_height=cap_height, sign=sign,
    )

    cap: list[tuple[int, int]] = []
    if geometry.closed:
        # Align the cap's rim spans with the wall patch boundaries when the
        # caller provides them; a diverging span split re-authors the throat
        # curve and the two coincident rims mesh mismatched node rings.
        spans = (
            boundary_phi_groups
            if boundary_phi_groups is not None
            else _source_cap_phi_groups(n_phi, closed=True)
        )
        for indices in spans:
            start = indices[0]
            end = indices[-1]
            phi_curve = builder.bspline_tags([builder.point("inner", i, 0) for i in indices])
            if start == end:
                # Single wrapped span: the rim is one closed curve.
                cap.append(builder.surface([phi_curve]))
                continue
            cap.append(builder.surface([phi_curve, radial_lines[end], -radial_lines[start]]))
        return cap

    # Open sector cap: the cap's throat boundary must reuse the same phi spans
    # as the inner wall so the two surfaces produce an identical throat curve
    # and weld into a watertight seam. When the enclosure builds a BSpline-patch
    # wall it passes that wall's exact ``boundary_phi_groups`` here; the cap's
    # own ``_source_cap_phi_groups`` split would diverge from the wall and leave
    # an off-plane open-edge ring at the throat that the native reduced-domain
    # solve rejects. Every other path (preserved faceted wall, non-enclosure
    # caps) uses the cap's own spans.
    spans = (
        boundary_phi_groups
        if boundary_phi_groups is not None
        else _source_cap_phi_groups(n_phi, closed=False)
    )
    boundary: list[int] = []
    for indices in spans:
        boundary.append(
            _throat_rim_curve(
                builder,
                inner_points,
                list(indices),
                geometry,
                interpolate_u=throat_interpolate_u,
            )
        )
    if boundary:
        cap.append(builder.surface([*boundary, radial_lines[n_phi - 1], -radial_lines[0]],
                                   through=through))
    return cap


def _throat_rim_curve(
    builder: _SharedSurfaceBuilder,
    inner_points: np.ndarray,
    indices: list[int],
    geometry: PointGridHornGeometry,
    *,
    interpolate_u: bool | None = None,
) -> int:
    """The wall patch's own throat edge, re-authored to the same geometry.

    An open sector cap cannot fill on the wall's OCC curves the way a closed one
    does -- its loop is closed by the two radial curves, which start from the
    cap builder's own points -- so it authors a coincident rim instead and lets
    ``mesh.removeDuplicateNodes`` weld the seam. That welds only while the two
    curves *are* the same curve. A plain pole B-spline through the ring points
    is the wall's edge under ``surface_fit = "approximate"`` and is not under
    ``"interpolate"``, where the wall's edge carries the interpolating poles;
    the mismatch left a free-edge ring at the source on every reduced-domain
    build. Author whichever curve the wall actually has.

    ``interpolate_u`` is the wall builder's *actual* u-fit decision for this
    grid, which the caller must pass through when it differs from a plain
    ``geometry.surface_fit`` lookup (for example, a freestanding wall forces
    the interpolating fit on an axisymmetric cross-section even under
    ``surface_fit = "approximate"``, to keep the meridian circular). When the
    caller has no such override, ``None`` falls back to the previous
    ``geometry.surface_fit`` lookup so every other build path stays
    byte-identical.
    """

    ring_tags = [builder.point("inner", i, 0) for i in indices]
    wall_interpolates = (
        interpolate_u
        if interpolate_u is not None
        else geometry.surface_fit == SURFACE_FIT_INTERPOLATE
    )
    if not wall_interpolates:
        return builder.bspline_tags(ring_tags)

    poles, (knots, multiplicities), degree = throat_boundary_curve(
        inner_points, list(indices)
    )
    # A clamped interpolating spline reproduces its end data, so the first and
    # last poles are the ring points themselves; reusing their tags keeps the
    # rim's endpoints shared with the radial curves that close the loop.
    pole_tags = [ring_tags[0]]
    pole_tags.extend(builder.add_point(pole) for pole in poles[1:-1])
    pole_tags.append(ring_tags[-1])
    return builder.bspline_with_knots(
        pole_tags,
        degree=degree,
        knots=knots,
        multiplicities=multiplicities,
    )


def _source_cap_radius(
    throat_radius: float,
    geometry: PointGridHornGeometry,
) -> float:
    if geometry.source_radius_mm and geometry.source_radius_mm > 0.0:
        return float(geometry.source_radius_mm)
    if geometry.source_auto_angle_deg is not None:
        angle = math.radians(float(geometry.source_auto_angle_deg))
        if abs(math.sin(angle)) > 1.0e-9:
            return abs(float(throat_radius) / math.sin(angle))
        # ATH matches the auto cap to the throat opening angle; a zero
        # angle means an infinite wavefront radius, i.e. a flat source.
        return math.inf
    return 3.75 * float(throat_radius)


def _source_cap_height(throat_radius: float, geometry: PointGridHornGeometry) -> float:
    if _source_shape(geometry) != SOURCE_SHAPE_ROUNDED_CAP or throat_radius <= 1.0e-9:
        return 0.0
    radius = _source_cap_radius(throat_radius, geometry)
    if not math.isfinite(radius):
        return 0.0
    radius = max(radius, throat_radius * 1.001)
    return radius - math.sqrt(max(0.0, radius * radius - throat_radius * throat_radius))


def _throat_radius(inner_points: np.ndarray, *, closed: bool) -> float:
    ring = inner_points[:, 0, :]
    center = np.mean(ring, axis=0)
    if not closed:
        center[0] = 0.0
        center[1] = 0.0
    radial = ring[:, :2] - center[:2]
    radii = np.linalg.norm(radial, axis=1)
    return float(np.mean(radii[radii > 1.0e-9])) if np.any(radii > 1.0e-9) else 0.0


def _add_source_surfaces(
    builder: _SharedSurfaceBuilder,
    inner_points: np.ndarray,
    geometry: PointGridHornGeometry,
    *,
    wall_dimtags: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    shape = _validate_source_shape(geometry)
    n_phi = inner_points.shape[0]
    closed = bool(geometry.closed)
    ring = inner_points[:, 0, :]
    center = np.mean(ring, axis=0)
    if not closed:
        center[0] = 0.0
        center[1] = 0.0
    center[2] = float(np.mean(ring[:, 2]))

    radial = ring - center
    radial[:, 2] = 0.0
    radii = np.linalg.norm(radial[:, :2], axis=1)
    throat_radius = float(np.mean(radii[radii > 1.0e-9])) if np.any(radii > 1.0e-9) else 0.0
    if throat_radius <= 1.0e-9:
        return []

    cap_height = 0.0
    if shape == SOURCE_SHAPE_ROUNDED_CAP:
        cap_height = _source_cap_height(throat_radius, geometry)
    sign = -1.0 if int(geometry.source_curv) == -1 else 1.0
    if closed and shape == SOURCE_SHAPE_ROUNDED_CAP and cap_height > 1.0e-12:
        if wall_dimtags is None:
            raise ValueError(
                "a closed rounded source cap requires wall_dimtags: the cap is "
                "filled on the wall's own throat boundary curves so the seam "
                "welds watertight"
            )
        return _occ_rounded_cap_on_wall_rim(
            wall_dimtags,
            geometry,
            ring=ring,
            center=center,
            throat_radius=throat_radius,
            cap_height=cap_height,
        )

    radial_lines, through = _add_source_cap_radials(
        builder, ring, center, geometry,
        throat_radius=throat_radius, cap_height=cap_height, sign=sign,
    )

    surfaces: list[tuple[int, int]] = []
    cap_boundary: list[int] = []
    for i in _phi_segments(n_phi, closed=closed):
        ni = (i + 1) % n_phi
        cap_boundary.append(builder.line(("inner", i, 0), ("inner", ni, 0)))
        if closed:
            surfaces.append(
                builder.surface(
                    [
                        cap_boundary[-1],
                        radial_lines[ni],
                        -radial_lines[i],
                    ]
                )
            )
    if not closed and cap_boundary:
        surfaces.append(builder.surface([*cap_boundary, radial_lines[n_phi - 1], -radial_lines[0]],
                                        through=through))
    return surfaces
