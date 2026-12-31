from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import (
    MESH_ALGORITHM_AUTOMATIC,
    MESH_ALGORITHM_FRONTAL_DELAUNAY,
    BuiltGeometry,
    PointGridHornGeometry,
)
from ..tags import PhysicalGroup
from ..rear_compatibility import geometry_rear_ring
from ._occ import (
    SURFACE_FIT_INTERPOLATE,
    make_planar_fill_from_boundary,
    require_gmsh,
)
from .point_grid_sources import (
    _add_occ_source_cap_surfaces,
    _add_geo_source_cap_surfaces,
    _add_source_surfaces,
)
from .point_grid_surfaces import (
    _GeoSurfaceBuilder,
    _SharedSurfaceBuilder,
    _add_geo_spline_span_mouth_rim_surfaces,
    _add_geo_spline_span_rear_cap,
    _add_grid_wall_surfaces,
    _add_occ_bspline_patch_wall_surfaces,
    _add_mouth_rim_surfaces,
    _add_rear_cap,
    _add_spline_span_wall_surfaces,
    _bspline_patch_phi_groups,
    _snap_open_symmetry_grid,
    _validated_grid,
)


def _freestanding_mouth_closure_points(
    inner_mouth: np.ndarray,
    outer_mouth: np.ndarray,
) -> np.ndarray:
    """Return the ruled end-face profile between corresponding mouth points.

    ``wall_thickness_mm`` defines an offset outer shell; it does not define a
    separate lip radius. The freestanding mouth therefore closes that shell
    with the straight span from each inner-mouth point to its corresponding
    outer-mouth point. Stacking the endpoints gives the full-3D surface
    builders one pure geometry contract.
    """

    inner = np.asarray(inner_mouth, dtype=np.float64)
    outer = np.asarray(outer_mouth, dtype=np.float64)
    if inner.shape != outer.shape or inner.ndim not in {1, 2}:
        raise ValueError(
            "freestanding mouth rings must have matching point-array shapes"
        )
    if inner.shape[-1] not in {2, 3}:
        raise ValueError("freestanding mouth points must be 2D meridian or 3D points")
    if not np.all(np.isfinite(inner)) or not np.all(np.isfinite(outer)):
        raise ValueError("freestanding mouth points must be finite")
    return np.stack((inner, outer), axis=-2)


def _grid_is_axisymmetric(points: np.ndarray) -> bool:
    """Whether stations are coaxial circles, independently of rigid placement."""

    grid = np.asarray(points, dtype=np.float64)
    if grid.ndim != 3 or grid.shape[-1] != 3 or grid.shape[0] < 3:
        return False
    # A reduced circular arc's centroid is not its center. Fit the throat
    # circle in local coordinates, then require every station to share that
    # same transverse center; a shifted or elliptical mouth must still fail.
    throat = grid[:, 0, :2]
    origin = throat.mean(axis=0)
    local = throat - origin
    center, _residual, rank, _singular = np.linalg.lstsq(
        2.0 * (local[1:] - local[0]),
        np.sum(local[1:] ** 2, axis=1) - np.sum(local[0] ** 2),
        rcond=None,
    )
    if rank < 2:
        return False
    centered = grid[..., :2] - (origin + center)
    radial = np.hypot(centered[..., 0], centered[..., 1])
    return bool(
        np.allclose(radial, radial[0:1, :], rtol=1.0e-10, atol=1.0e-8)
        and np.allclose(
            grid[..., 2], grid[0:1, :, 2], rtol=1.0e-10, atol=1.0e-8
        )
    )


def _restored_outer_throat_points(
    inner_points: np.ndarray,
    outer_points: np.ndarray,
    *,
    wall_thickness_mm: float,
) -> np.ndarray:
    """Undo the legacy point-grid throat clamp before adding the rear return.

    WG's legacy payload path flattened the outer throat ring to
    ``inner_z - wallThickness`` as a shortcut for the rear plate. ATH builds
    the outer shell at the throat and then adds a normal/backward rear return.
    """

    out = np.array(outer_points, dtype=np.float64, copy=True)
    expected = inner_points[:, 0, 2] - float(wall_thickness_mm)
    if np.allclose(out[:, 0, 2], expected, rtol=0.0, atol=1.0e-6):
        out[:, 0, 2] = inner_points[:, 0, 2]
    return out


def _outer_wall_axial_ring_indices(inner_points: np.ndarray) -> list[int]:
    """Select axial rings used by the outer return wall.

    The throat ring is always present. Intermediate rings are retained until
    the horn reaches the mouth-side maximum-z plane, avoiding a degenerate
    outer-wall strip at the mouth rim.
    """
    z_by_ring = np.mean(inner_points[:, :, 2], axis=0)
    max_z = float(np.max(z_by_ring))
    tol = max(1.0e-3, 1.0e-8 * max(1.0, abs(max_z)))
    return [
        j for j in range(1, inner_points.shape[1]) if float(z_by_ring[j]) < max_z - tol
    ]


def _ring_curvature_radius_mm(ring_xy: np.ndarray, *, closed: bool) -> np.ndarray:
    """Local curvature radius at each point of a cross-section ring.

    The circumradius of each consecutive triple. Three collinear points give an
    infinite radius, which is what a flat run of a section should contribute:
    no constraint. On an open (symmetry-reduced) ring the two ends have no
    triple, so they are left unconstrained rather than wrapped across the cut.
    """

    points = np.asarray(ring_xy, dtype=np.float64)
    count = points.shape[0]
    radius = np.full(points.shape[:-1], np.inf, dtype=np.float64)
    if count < 3:
        return radius

    previous = np.roll(points, 1, axis=0)
    following = np.roll(points, -1, axis=0)
    first = points - previous
    second = following - points
    third = following - previous
    side_a = np.linalg.norm(first, axis=-1)
    side_b = np.linalg.norm(second, axis=-1)
    side_c = np.linalg.norm(third, axis=-1)
    twice_area = np.abs(
        first[..., 0] * third[..., 1] - first[..., 1] * third[..., 0]
    )
    np.divide(
        side_a * side_b * side_c,
        2.0 * twice_area,
        out=radius,
        where=twice_area > 0.0,
    )
    if not closed:
        radius[0] = np.inf
        radius[-1] = np.inf
    return radius


def _meridian_curvature_radius_mm(meridian: np.ndarray) -> np.ndarray:
    """Local curvature radius along each meridian of a point grid.

    The three-dimensional circumradius of each consecutive triple *along the
    length direction*, which is the osculating radius of the meridian curve --
    the quantity a mouth roundover turns at. ``_ring_curvature_radius_mm``
    measures the orthogonal direction and cannot see a rollback at all: at the
    mouth rim of an R-OSSE the ring is a 150 mm circle while the meridian turns
    at under 4 mm.

    The ends of a meridian have no triple and are left unconstrained; a
    meridian is never closed, so there is nothing to wrap around.
    """

    points = np.asarray(meridian, dtype=np.float64)
    radius = np.full(points.shape[:-1], np.inf, dtype=np.float64)
    if points.shape[-2] < 3:
        return radius

    first = points[..., 1:-1, :] - points[..., :-2, :]
    second = points[..., 2:, :] - points[..., 1:-1, :]
    third = points[..., 2:, :] - points[..., :-2, :]
    twice_area = np.linalg.norm(np.cross(first, third), axis=-1)
    np.divide(
        np.linalg.norm(first, axis=-1)
        * np.linalg.norm(second, axis=-1)
        * np.linalg.norm(third, axis=-1),
        2.0 * twice_area,
        out=radius[..., 1:-1],
        where=twice_area > 0.0,
    )
    return radius


def _mouth_clearance_metadata(
    geometry: PointGridHornGeometry, inner_points: np.ndarray
) -> dict[str, Any]:
    """Publish what the density stage needs to keep the bore off the shell.

    The sibling of the outer-wall block below, for the other end of the horn
    and the other surface. The rear guard bounds the outer shell's AZIMUTHAL
    chord, because near the throat the shell's rings are small. At the mouth
    the rings are at their largest and that bound never bites, yet an R-OSSE
    rollback turns the MERIDIAN through more than a right angle inside a few
    millimetres. One element sized by ``mouth_res_mm`` then chords the whole
    rollback, and the chord -- which belongs to the acoustic surface, not to
    the shell -- passes clean through the outer wall behind it.

    Reported per length station as ``(cross-section distance from the axis,
    tightest meridian radius)``, because the constraint is radial here and not
    axial: a rollback returns in the axial coordinate, so the rim and the flare
    share an axial band and no axial bound can separate them. They never share
    a radius.
    """

    points = np.asarray(inner_points, dtype=np.float64)
    curvature = _meridian_curvature_radius_mm(points).min(axis=0)
    radial = np.hypot(points[..., 0], points[..., 1]).min(axis=0)
    return {
        "wallThicknessMm": float(geometry.wall_thickness_mm),
        "stationMinMeridianCurvatureRadiusMm": [float(v) for v in curvature],
        "stationMinRadialMm": [float(v) for v in radial],
        # The axial span of each station, so the density stage can tell which
        # stations the throat-to-mouth interpolation already satisfies. It
        # must: the throat's own meridian turns at 14.7 mm on a stock R-OSSE
        # and would otherwise flatten the fit to a near-constant, pinning the
        # whole bore at the rim's size for a defect that lives at the rim.
        "stationMinAxialMm": [float(v) for v in points[..., 2].min(axis=0)],
        "stationMaxAxialMm": [float(v) for v in points[..., 2].max(axis=0)],
    }


def _wall_clearance_metadata(
    geometry: PointGridHornGeometry, outer_points: np.ndarray
) -> dict[str, Any]:
    """Publish what the density stage needs to keep the shell off the bore.

    ``configure_density`` only receives a ``BuiltGeometry``, which knows nothing
    about wall thickness -- yet the wall is exactly the clearance budget a
    coarsely faceted outer shell spends. Passing it through metadata keeps the
    builder/density split intact and leaves every other builder untouched: no
    block means no cap, and the sizing is byte-identical to before.

    What each ring contributes is its tightest CURVATURE radius, not its
    smallest distance from the axis. The two are the same only for a circular
    ring centred on the axis. A rounded rectangle's nearest point is the middle
    of a flat side, which curves not at all, while its corner fillet may be a
    twentieth of that radius -- measured on 100 mm half-extents with a 5 mm
    fillet, distance from the axis licenses a chord 4.9x coarser than the
    corner can carry.
    """

    probe = getattr(geometry, "outer_clearance_points_mm", None)
    # A discretisation-scale curvature probe, not the minimum curvature of the
    # refined spline. Preserve the existing guard at the same user resolution.
    points = outer_points if probe is None else np.asarray(probe, dtype=np.float64)
    curvature = _ring_curvature_radius_mm(
        points[..., :2], closed=bool(geometry.closed)
    )
    ring_curvature = curvature.min(axis=0)
    finite = ring_curvature[np.isfinite(ring_curvature)]
    return {
        "wallThicknessMm": float(geometry.wall_thickness_mm),
        "minOuterCurvatureRadiusMm": float(finite.min()) if finite.size else 0.0,
        "ringMinCurvatureRadiusMm": [float(value) for value in ring_curvature],
        "ringMaxAxialMm": [float(value) for value in points[..., 2].max(axis=0)],
        **({"curvatureSampling": "accepted-acoustic-net",
            "clearanceProbePhiProfiles": int(points.shape[0]),
            "fitPhiProfiles": int(outer_points.shape[0])} if probe is not None else {}),
    }


def _build_freestanding_point_grid(geometry: PointGridHornGeometry) -> BuiltGeometry:
    inner_points = _validated_grid(geometry.inner_points, name="inner_points")
    if geometry.outer_points is None:
        raise ValueError("freestanding point-grid build requires outer_points")
    outer_points = _validated_grid(geometry.outer_points, name="outer_points")
    outer_points = _restored_outer_throat_points(
        inner_points,
        outer_points,
        wall_thickness_mm=float(geometry.wall_thickness_mm),
    )
    if geometry.topology_mode == "acoustic" and not geometry.preserve_grid:
        return _build_acoustic_freestanding_point_grid(
            geometry,
            inner_points,
            outer_points,
        )
    if geometry.wg_topology:
        return _build_wg_freestanding_point_grid(
            geometry,
            inner_points,
            outer_points,
        )

    n_phi, n_len, _ = inner_points.shape
    rear_points = geometry_rear_ring(geometry, inner_points, outer_points)
    outer_topology = np.empty((n_phi, n_len + 1, 3), dtype=np.float64)
    outer_topology[:, 0, :] = rear_points
    outer_topology[:, 1:, :] = outer_points
    mouth_closure = _freestanding_mouth_closure_points(
        inner_points[:, -1, :], outer_topology[:, -1, :]
    )

    builder = _SharedSurfaceBuilder()
    builder.add_grid("inner", inner_points)
    builder.add_grid("outer", outer_topology)

    wall = _add_grid_wall_surfaces(
        builder,
        "inner",
        n_phi=n_phi,
        n_len=n_len,
        closed=geometry.closed,
    )
    outer_wall = _add_grid_wall_surfaces(
        builder,
        "outer",
        n_phi=n_phi,
        n_len=outer_topology.shape[1],
        closed=geometry.closed,
        reverse=True,
    )
    mouth_dimtags = _add_mouth_rim_surfaces(
        builder,
        n_phi=mouth_closure.shape[0],
        n_len=n_len,
        outer_len=outer_topology.shape[1],
        closed=geometry.closed,
    )
    rear_cap = _add_rear_cap(
        builder,
        rear_points,
        grid_name="outer",
        n_phi=n_phi,
        closed=geometry.closed,
        apex=getattr(geometry, "ath_warped_rear_apex", None),
    )
    throat = _add_source_surfaces(builder, inner_points, geometry, wall_dimtags=wall)

    wall_tags = [tag for _, tag in wall]
    outer_tags = [tag for _, tag in outer_wall]
    mouth_tags = [tag for _, tag in mouth_dimtags]
    rear_tags = [tag for _, tag in rear_cap]
    throat_tags = [tag for _, tag in throat]
    rigid_wall_tags = [
        *wall_tags,
        *outer_tags,
        *mouth_tags,
        *rear_tags,
    ]

    z0 = float(np.mean(inner_points[:, 0, 2]))
    z1 = float(np.mean(inner_points[:, -1, 2]))
    return BuiltGeometry(
        surface_groups={
            int(PhysicalGroup.RIGID_WALL): rigid_wall_tags,
            int(PhysicalGroup.PRIMARY_SOURCE): throat_tags,
        },
        axial_bounds_mm=(z0, z1),
        source_axis="z",
        mesh_surface_groups={
            "inner": wall_tags,
            "throat_disc": throat_tags,
            "outer": outer_tags,
            "mouth": mouth_tags,
            "rear": rear_tags,
            "rear_cap": rear_tags,
        },
        symmetry_snap_axes=() if geometry.closed else tuple(geometry.symmetry_planes),
        symmetry_snap_tol_mm=1.0,
        mesh_algorithm=MESH_ALGORITHM_FRONTAL_DELAUNAY,
        metadata={
            "outerWallClearance": _wall_clearance_metadata(geometry, outer_points),
            "mouthRimClearance": _mouth_clearance_metadata(geometry, inner_points),
        },
    )


def _build_acoustic_freestanding_point_grid(
    geometry: PointGridHornGeometry,
    inner_points: np.ndarray,
    outer_points: np.ndarray,
) -> BuiltGeometry:
    """Freestanding shell with geometry samples decoupled from BEM topology."""

    inner_points = _snap_open_symmetry_grid(
        inner_points, closed=geometry.closed, symmetry_planes=geometry.symmetry_planes
    )
    outer_points = _snap_open_symmetry_grid(
        outer_points, closed=geometry.closed, symmetry_planes=geometry.symmetry_planes
    )
    n_phi = inner_points.shape[0]
    outer_indices = _outer_wall_axial_ring_indices(inner_points)
    rear_points = geometry_rear_ring(geometry, inner_points, outer_points)
    outer_topology = np.empty((n_phi, len(outer_indices) + 2, 3), dtype=np.float64)
    outer_topology[:, 0, :] = rear_points
    outer_topology[:, 1, :] = outer_points[:, 0, :]
    for out_j, src_j in enumerate(outer_indices, start=2):
        outer_topology[:, out_j, :] = outer_points[:, src_j, :]
    mouth_closure = _freestanding_mouth_closure_points(
        inner_points[:, -1, :], outer_topology[:, -1, :]
    )

    phi_groups = _bspline_patch_phi_groups(
        n_phi,
        closed=geometry.closed,
        n_sectors=(2 if getattr(geometry, "quadrant_patch_fit", False) and not geometry.closed
                   and len(geometry.symmetry_planes) == 1 else 1),
    )
    axisymmetric = _grid_is_axisymmetric(inner_points)
    inner_wall = _add_occ_bspline_patch_wall_surfaces(
        inner_points,
        closed=geometry.closed,
        phi_groups=phi_groups,
        surface_fit=geometry.surface_fit,
        quadrant_patch_fit=getattr(geometry, "quadrant_patch_fit", False),
        # Explicit ``approximate`` may approximate the meridian direction, but
        # must not turn a circular cross-section into an azimuth-dependent one.
        interpolate_u=axisymmetric,
    )
    # The outer shell keeps the approximating axial pole fit regardless of
    # ``surface_fit``. ``outer_topology`` splices the rear rim onto the wall as
    # a deliberate sharp corner (z jumps from the rear plane back to the throat
    # plane), and a cubic axial interpolant overshoots such a corner — on the
    # stock OSSE it dips the rear boundary to z = -9.09 mm instead of the
    # -6.00 mm rear plane, which stops the rear cap's planar-extreme detection
    # from ever finding its loop. Angular interpolation is safe and necessary:
    # without it a nominally circular mouth ring bows inward between samples,
    # so the 3D closure would no longer follow a surface of revolution.
    outer_wall = _add_occ_bspline_patch_wall_surfaces(
        outer_topology,
        closed=geometry.closed,
        phi_groups=phi_groups,
        interpolate_u=(axisymmetric or geometry.surface_fit == "interpolate"),
    )
    gmsh = require_gmsh()
    gmsh.model.occ.synchronize()

    def boundary_curve_nearest_points(
        surface: tuple[int, int], target_points: np.ndarray
    ) -> int:
        target = np.asarray(target_points, dtype=np.float64)
        target_box = np.concatenate((np.min(target, axis=0), np.max(target, axis=0)))
        candidates = [
            int(tag)
            for dim, tag in gmsh.model.getBoundary(
                [surface], oriented=False, combined=False
            )
            if int(dim) == 1
        ]
        if not candidates:
            raise RuntimeError("freestanding wall patch has no boundary curves")
        return min(
            candidates,
            key=lambda tag: float(
                np.sum(
                    np.abs(
                        np.asarray(gmsh.model.getBoundingBox(1, tag), dtype=np.float64)
                        - target_box
                    )
                )
            ),
        )

    mouth: list[tuple[int, int]] = []
    for indices, inner_surface, outer_surface in zip(
        phi_groups, inner_wall, outer_wall, strict=True
    ):
        inner_curve = boundary_curve_nearest_points(
            inner_surface, mouth_closure[np.asarray(indices), 0, :]
        )
        outer_curve = boundary_curve_nearest_points(
            outer_surface, mouth_closure[np.asarray(indices), 1, :]
        )
        inner_wire = int(gmsh.model.occ.addWire([inner_curve], checkClosed=False))
        outer_wire = int(gmsh.model.occ.addWire([outer_curve], checkClosed=False))
        mouth.extend(
            (int(dim), int(tag))
            for dim, tag in gmsh.model.occ.addThruSections(
                [inner_wire, outer_wire],
                makeSolid=False,
                makeRuled=True,
            )
            if int(dim) == 2
        )

    apex = getattr(geometry, "ath_warped_rear_apex", None)
    if apex is None:
        rear_cap = make_planar_fill_from_boundary(
            outer_wall, source_axis="z", use_min=True, closed=geometry.closed,
            split_open_sectors=getattr(geometry, "quadrant_patch_fit", False),
            plane=float(np.mean(rear_points[:, 2])),
        )
    else:
        # Use the actual shell boundary curves so the warped fan shares
        # every seam with the analytic outer shell.
        center = int(gmsh.model.occ.addPoint(*map(float, apex)))
        spokes = {}
        rear_cap = []
        for surface, indices in zip(outer_wall, phi_groups):
            curve = boundary_curve_nearest_points(surface, rear_points[indices])
            endpoints = gmsh.model.getBoundary([(1, curve)], oriented=True)
            a, b = abs(int(endpoints[0][1])), abs(int(endpoints[-1][1]))
            for vertex in (a, b):
                if vertex not in spokes:
                    spokes[vertex] = int(gmsh.model.occ.addLine(center, vertex))
            loop = int(gmsh.model.occ.addCurveLoop([spokes[a], curve, -spokes[b]]))
            rear_cap.append((2, int(gmsh.model.occ.addSurfaceFilling(loop))))
    cap_builder = _SharedSurfaceBuilder()
    cap_builder.add_grid("inner", inner_points)
    throat = _add_occ_source_cap_surfaces(
        cap_builder,
        inner_points,
        geometry,
        boundary_phi_groups=phi_groups,
        wall_dimtags=inner_wall,
        # The inner wall above interpolates whenever the grid is axisymmetric
        # (regardless of ``surface_fit``) or ``surface_fit`` is interpolate:
        # that is its effective u-fit, and the cap's throat rim must be the
        # same curve. Deriving it from ``surface_fit`` alone would mesh two
        # different node rings and tear the throat seam (freestanding +
        # reduced domain + ``surface_fit = "approximate"``).
        throat_interpolate_u=(
            axisymmetric or geometry.surface_fit == SURFACE_FIT_INTERPOLATE
        ),
    )
    gmsh.model.occ.synchronize()

    wall_tags = [int(tag) for _, tag in inner_wall]
    outer_tags = [int(tag) for _, tag in outer_wall]
    mouth_tags = [int(tag) for _, tag in mouth]
    rear_tags = [int(tag) for _, tag in rear_cap]
    throat_tags = [int(tag) for _, tag in throat]
    rigid_wall_tags = [*wall_tags, *outer_tags, *mouth_tags, *rear_tags]
    z0 = float(np.mean(inner_points[:, 0, 2]))
    z1 = float(np.mean(inner_points[:, -1, 2]))
    return BuiltGeometry(
        surface_groups={
            int(PhysicalGroup.RIGID_WALL): rigid_wall_tags,
            int(PhysicalGroup.PRIMARY_SOURCE): throat_tags,
        },
        axial_bounds_mm=(z0, z1),
        source_axis="z",
        mesh_surface_groups={
            "inner": wall_tags,
            "throat_disc": throat_tags,
            "outer": outer_tags,
            "mouth": mouth_tags,
            "rear": rear_tags,
            "rear_cap": rear_tags,
        },
        symmetry_snap_axes=() if geometry.closed else tuple(geometry.symmetry_planes),
        symmetry_snap_tol_mm=1.0,
        mesh_algorithm=MESH_ALGORITHM_FRONTAL_DELAUNAY,
        metadata={
            "meshTopologyMode": "acoustic",
            "outerWallClearance": _wall_clearance_metadata(geometry, outer_points),
            "mouthRimClearance": _mouth_clearance_metadata(geometry, inner_points),
        },
    )


def _build_wg_freestanding_point_grid(
    geometry: PointGridHornGeometry,
    inner_points: np.ndarray,
    outer_points: np.ndarray,
) -> BuiltGeometry:
    inner_points = _snap_open_symmetry_grid(
        inner_points, closed=geometry.closed, symmetry_planes=geometry.symmetry_planes
    )
    outer_points = _snap_open_symmetry_grid(
        outer_points, closed=geometry.closed, symmetry_planes=geometry.symmetry_planes
    )

    n_phi, inner_len, _ = inner_points.shape
    outer_indices = _outer_wall_axial_ring_indices(inner_points)
    rear_points = geometry_rear_ring(geometry, inner_points, outer_points)
    outer_topology = np.empty((n_phi, len(outer_indices) + 2, 3), dtype=np.float64)
    outer_topology[:, 0, :] = rear_points
    outer_topology[:, 1, :] = outer_points[:, 0, :]
    for out_j, src_j in enumerate(outer_indices, start=2):
        outer_topology[:, out_j, :] = outer_points[:, src_j, :]
    mouth_closure = _freestanding_mouth_closure_points(
        inner_points[:, -1, :], outer_topology[:, -1, :]
    )

    builder = _GeoSurfaceBuilder()
    # These per-point sizes are inert: density.py sets MeshSizeFromPoints=0
    # and element sizing comes from the Restrict fields.
    inner_mesh_sizes = np.full(inner_points.shape[:2], 8.0, dtype=np.float64)
    inner_mesh_sizes[:, 0] = 5.0
    builder.add_grid("inner", inner_points, mesh_size=inner_mesh_sizes)
    builder.add_grid("outer", outer_topology, mesh_size=25.0)

    wall = _add_spline_span_wall_surfaces(
        builder,
        "inner",
        n_phi=n_phi,
        n_len=inner_len,
        closed=geometry.closed,
    )
    outer_wall = _add_spline_span_wall_surfaces(
        builder,
        "outer",
        n_phi=n_phi,
        n_len=outer_topology.shape[1],
        closed=geometry.closed,
        reverse=True,
    )
    mouth_dimtags = _add_geo_spline_span_mouth_rim_surfaces(
        builder,
        n_phi=mouth_closure.shape[0],
        inner_len=inner_len,
        outer_len=outer_topology.shape[1],
        closed=geometry.closed,
    )
    rear_cap = _add_geo_spline_span_rear_cap(
        builder,
        rear_points,
        n_phi=n_phi,
        closed=geometry.closed,
        mesh_size=25.0,
        apex=getattr(geometry, "ath_warped_rear_apex", None),
    )
    throat = _add_geo_source_cap_surfaces(
        builder,
        inner_points,
        geometry,
        mesh_size=5.0,
    )
    require_gmsh().model.geo.synchronize()

    wall_tags = [tag for _, tag in wall]
    outer_tags = [tag for _, tag in outer_wall]
    mouth_tags = [tag for _, tag in mouth_dimtags]
    rear_tags = [tag for _, tag in rear_cap]
    throat_tags = [tag for _, tag in throat]
    rigid_wall_tags = [*wall_tags, *outer_tags, *mouth_tags, *rear_tags]

    z0 = float(np.mean(inner_points[:, 0, 2]))
    z1 = float(np.mean(inner_points[:, -1, 2]))
    return BuiltGeometry(
        surface_groups={
            int(PhysicalGroup.RIGID_WALL): rigid_wall_tags,
            int(PhysicalGroup.PRIMARY_SOURCE): throat_tags,
        },
        axial_bounds_mm=(z0, z1),
        source_axis="z",
        mesh_surface_groups={
            "inner": wall_tags,
            "throat_disc": throat_tags,
            "outer": outer_tags,
            "mouth": mouth_tags,
            "rear": rear_tags,
            "rear_cap": rear_tags,
        },
        symmetry_snap_axes=() if geometry.closed else tuple(geometry.symmetry_planes),
        # An outline cap has nodes within 1 mm of the pole and, on a fine mesh, of the
        # throat's corners; the wide snap would pull them across onto the plane.
        symmetry_snap_tol_mm=1.0e-6 if builder.has_outline_cap else 1.0,
        mesh_algorithm=MESH_ALGORITHM_AUTOMATIC,
        metadata={
            "outerWallClearance": _wall_clearance_metadata(geometry, outer_points),
            "mouthRimClearance": _mouth_clearance_metadata(geometry, inner_points),
        },
    )


def _build_ath_import_surfaces(geometry, *, surface_builder=None):
    """Fan and ring lofts on ATH's authored grid, including the returning lip.

    Both topology modes retain the measured stations: acoustic fitting must
    not resample the body and thereby change the lip angle or rear selection.
    Spline spans share ring curves with the fan, band and source. The legacy
    preserve-grid variant instead shares straight per-profile edges.
    """
    from .point_grid_surfaces import _spline_span_phi_groups, _phi_segments
    inner = _snap_open_symmetry_grid(
        geometry.inner_points, closed=geometry.closed, symmetry_planes=geometry.symmetry_planes)
    rear = geometry.ath_rear_points
    if rear is not None:
        rear = _snap_open_symmetry_grid(
            rear, closed=geometry.closed, symmetry_planes=geometry.symmetry_planes)
    faceted = geometry.topology_mode == "legacy" and (geometry.preserve_grid or not geometry.wg_topology)
    builder = _SharedSurfaceBuilder() if faceted else (surface_builder or _GeoSurfaceBuilder())
    builder.add_grid("inner", inner)
    n_phi, n_len, _ = inner.shape
    wall_function = _add_grid_wall_surfaces if faceted else _add_spline_span_wall_surfaces
    wall = wall_function(builder, "inner", n_phi=n_phi, n_len=n_len, closed=geometry.closed)
    throat = (_add_source_surfaces(builder, inner, geometry, wall_dimtags=wall) if faceted
              else _add_geo_source_cap_surfaces(builder, inner, geometry, mesh_size=0))
    outer, cap, mouth = [], [], []
    if rear is not None:
        if faceted:
            builder.add_grid("outer", rear)
        else:
            sizes = np.full(rear.shape[:2], geometry.ath_rear_resolution_mm)
            if geometry.ath_rear_shape == 3:
                sizes[:, -1] = 1.2 * geometry.ath_mouth_resolution_mm
            builder.add_grid("outer", rear, mesh_size=sizes)
        coincident_front = np.array_equal(rear[:, -1], inner[:, -1])
        if coincident_front:
            # FrontOffset=0 needs a shared rim, not a zero-area front band.
            for i in range(n_phi):
                builder.points[("outer", i, rear.shape[1] - 1)] = builder.point("inner", i, n_len - 1)
        outer = wall_function(builder, "outer", n_phi=n_phi, n_len=rear.shape[1],
                              closed=geometry.closed, reverse=True)
        # Each sector is a fan to the observed apex, never a horizontal fill.
        center = (builder.add_point(geometry.ath_rear_apex) if faceted else
                  builder.add_point(geometry.ath_rear_apex, mesh_size=geometry.ath_rear_resolution_mm))
        spokes = {i: builder.line_tags(center, builder.point("outer", i, 0)) for i in range(n_phi)}
        groups = ([[i, (i + 1) % n_phi] for i in _phi_segments(n_phi, closed=geometry.closed)]
                  if faceted else _spline_span_phi_groups(n_phi, closed=geometry.closed))
        for indices in groups:
            ring = (builder.line(("outer", indices[0], 0), ("outer", indices[-1], 0)) if faceted
                    else builder.spline([("outer", i, 0) for i in indices]))
            cap.append(builder.surface([spokes[indices[0]], ring, -spokes[indices[-1]]]))
        if coincident_front:
            mouth = []
        elif faceted:
            mouth = _add_mouth_rim_surfaces(builder, n_phi=n_phi, n_len=n_len,
                                          outer_len=rear.shape[1], closed=geometry.closed)
        else:
            mouth = _add_geo_spline_span_mouth_rim_surfaces(builder, n_phi=n_phi, inner_len=n_len,
                                                         outer_len=rear.shape[1], closed=geometry.closed)
    mouth_curves = ([abs(builder.line(("inner", i, n_len - 1),
                                     ("inner", (i + 1) % n_phi, n_len - 1)))
                     for i in _phi_segments(n_phi, closed=geometry.closed)] if faceted else
                    [abs(builder.spline([("inner", i, n_len - 1) for i in indices]))
                     for indices in _spline_span_phi_groups(n_phi, closed=geometry.closed)])
    if faceted:
        require_gmsh().model.occ.synchronize()
    else:
        require_gmsh().model.geo.synchronize()
    wall_tags, outer_tags, cap_tags, mouth_tags, throat_tags = (
        [int(tag) for _, tag in surfaces] for surfaces in (wall, outer, cap, mouth, throat))
    open_points, open_normals = None, None
    if rear is None:
        from ..normals import open_shell_wall_orientation_references
        open_points, open_normals = open_shell_wall_orientation_references(inner, closed=geometry.closed)
    return BuiltGeometry(
        open_shell_wall_points_mm=open_points, open_shell_wall_normals=open_normals,
        surface_groups={int(PhysicalGroup.RIGID_WALL): [*wall_tags, *outer_tags, *cap_tags, *mouth_tags],
                        int(PhysicalGroup.PRIMARY_SOURCE): throat_tags},
        # The returning rim is not the front-most axial plane.
        axial_bounds_mm=(float(np.min(inner[..., 2])), float(np.max(inner[..., 2]))),
        source_axis="z", mesh_surface_groups={"inner": wall_tags, "outer": outer_tags,
            "mouth": mouth_tags, "rear": cap_tags, "rear_cap": cap_tags, "throat_disc": throat_tags},
        symmetry_snap_axes=() if geometry.closed else tuple(geometry.symmetry_planes),
        symmetry_snap_tol_mm=1e-6, mesh_algorithm=MESH_ALGORITHM_AUTOMATIC,
        metadata={"meshTopologyMode": geometry.topology_mode,
                  "athImportSamplingAuthority": "authored-grid",
                  "surfaceAreasMm2": ({} if faceted else _ath_import_surface_areas([*wall, *outer, *cap, *mouth, *throat])),
                  "athRearShape": geometry.ath_rear_shape,
                  "athMouthCurveTags": mouth_curves,
                  "athRearVertexTags": ([] if rear is None else
                      [builder.point("outer", i, j) for i in range(n_phi) for j in range(rear.shape[1])] + [center]),
                  **({"mouthRoundoverMeshSizeMm": min(geometry.ath_lip_radius_mm / 3,
                        float(np.min(np.linalg.norm(np.diff(inner[:, geometry.ath_body_rows - 1:], axis=1), axis=-1))))
                     } if geometry.ath_lip_radius_mm else {})},
    )


def _ath_import_surface_areas(surfaces):
    """Integrate GEO patch areas for the pre-mesh budget, without a mesh job.

    Bounding-box products count the transverse box once per thin ring loft;
    with an authored lip grid that can overstate the bore area severalfold.
    Tensor Gauss quadrature measures the actual parametric patch instead.
    """
    gmsh = require_gmsh()
    nodes, weights = np.polynomial.legendre.leggauss(12)
    quadrature_weights = np.outer(weights, weights).reshape(-1)
    areas = {}
    for _, tag in surfaces:
        try:
            low, high = (np.asarray(bound, dtype=float) for bound in gmsh.model.getParametrizationBounds(2, tag))
            half = (high - low) / 2
            u = (high[0] + low[0]) / 2 + half[0] * nodes
            v = (high[1] + low[1]) / 2 + half[1] * nodes
            uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
            # GEO's derivative uses a very short numerical chord, losing area
            # digits even on a plane. A fourth-order stencil at a longer
            # parameter step avoids that cancellation without changing geometry.
            steps = (high - low) * 1e-4
            queries = np.broadcast_to(uv, (2, 4, len(uv), 2)).copy()
            for axis in range(2):
                queries[axis, :, :, axis] += np.array([-2, -1, 1, 2])[:, None] * steps[axis]
            values = np.asarray(gmsh.model.getValue(2, tag, queries.reshape(-1).tolist())).reshape(2, 4, len(uv), 3)
            derivatives = np.einsum("s,aspc->apc", [1, -8, 8, -1], values) / (12 * steps[:, None, None])
            jacobian = np.linalg.norm(np.cross(derivatives[0], derivatives[1]), axis=1)
            area = float(np.dot(quadrature_weights, jacobian) * np.prod(half))
        except (ValueError, RuntimeError):
            continue  # The generic conservative estimate remains available.
        if np.isfinite(area) and area > 0:
            areas[int(tag)] = area
    return areas
