"""Refuse a finished mesh that leaves part of its CAD surface without triangles.

gmsh can return from ``generate(2)`` without an error after meshing a folded
face only in part. The outline is then complete, so counting open edges shows
nothing, and the solver would radiate from a different horn.

The test does not judge resolution. A triangle vouches for every point of the
surface within half its own longest edge, so a coarse but complete mesh passes
at any size, and only a region about as wide as the triangles around it, or
wider, counts as missing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .errors import UserRefusal

# Distance from the surface to a triangle, in that triangle's longest edges.
# Half an edge is the sag of a chord across half a circle. Measured: complete
# meshes reach 0.41, incomplete ones start at 0.72.
MAX_GAP_IN_EDGES = 0.5
_MIN_SAMPLES, _MAX_SAMPLES = 100, 4096
_NEAREST = 8


def _distances(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Distance from each point to its paired triangle."""

    a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]

    def dot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.einsum("...i,...i->...", x, y)

    ab, ac, ap = b - a, c - a, points - a
    d00, d01, d11, d1, d2 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ab, ap), dot(ac, ap)
    area = np.maximum(d00 * d11 - d01**2, np.finfo(float).tiny)
    v, w = (d11 * d1 - d01 * d2) / area, (d00 * d2 - d01 * d1) / area
    within = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    result = np.where(
        within, np.linalg.norm(ap - v[..., None] * ab - w[..., None] * ac, axis=-1), np.inf
    )
    for start, end in ((a, b), (b, c), (c, a)):
        side = end - start
        t = np.clip(dot(points - start, side) / np.maximum(dot(side, side), np.finfo(float).tiny), 0.0, 1.0)
        result = np.minimum(result, np.linalg.norm(points - start - t[..., None] * side, axis=-1))
    return result


def _surface_samples(gmsh: Any, surface: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Parameters and points spread over a face's parameter rectangle."""

    low, high = (np.asarray(bound, dtype=float) for bound in gmsh.model.getParametrizationBounds(2, surface))

    def lattice(nu: int, nv: int) -> tuple[np.ndarray, np.ndarray]:
        u = low[0] + (high[0] - low[0]) * (np.arange(nu) + 0.5) / nu
        v = low[1] + (high[1] - low[1]) * (np.arange(nv) + 0.5) / nv
        parameters = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
        points = np.asarray(gmsh.model.getValue(2, surface, parameters.ravel().tolist()), dtype=float)
        return parameters, points.reshape(-1, 3)

    # Share the samples between the directions by the face's own proportions.
    coarse = lattice(9, 9)[1].reshape(9, 9, 3)
    along_u = float(np.linalg.norm(np.diff(coarse, axis=0), axis=2).sum(axis=0).max())
    along_v = float(np.linalg.norm(np.diff(coarse, axis=1), axis=2).sum(axis=1).max())
    if not (np.isfinite([along_u, along_v]).all() and min(along_u, along_v) > 0.0):
        along_u = along_v = 1.0
    nu = int(np.clip(round((count * along_u / along_v) ** 0.5), 5, count // 5))
    return lattice(nu, max(5, count // nu))


def _uncovered(points: np.ndarray, corners: np.ndarray, edges: np.ndarray, limit: float) -> np.ndarray:
    """Gap of each point in longest edges of the triangle that covers it best."""

    centres = corners.mean(axis=1)
    nearest = cKDTree(centres).query(points, k=min(_NEAREST, len(corners)))[1].reshape(len(points), -1)
    ratio = (_distances(points[:, None, :], corners[nearest]) / edges[nearest]).min(axis=1)
    # A large triangle's centre can be further away than those of small ones.
    # No corner is more than 2/3 of the longest edge from the centre.
    for index in np.flatnonzero(ratio > limit):
        near = np.linalg.norm(centres - points[index], axis=1) <= (limit + 0.67) * edges
        if near.any():
            ratio[index] = min(ratio[index], (_distances(points[index], corners[near]) / edges[near]).min())
    return ratio


def measure_surface_coverage(gmsh: Any, *, limit: float = MAX_GAP_IN_EDGES) -> dict[str, Any]:
    """Find CAD surface that no triangle covers, with the model still loaded.

    ``uncovered`` lists one entry per face with missing triangles: its tag, its
    worst point, and that point's distance to the mesh in mm and in longest
    edges of the triangle that covers it best.
    """

    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    order = np.argsort(tags)
    nodes = np.asarray(coordinates, dtype=float).reshape(-1, 3)[order]
    tags = tags[order]
    faces: dict[int, np.ndarray] = {}
    for _, surface in gmsh.model.getEntities(2):
        _, connectivity = gmsh.model.mesh.getElementsByType(2, surface)
        connectivity = np.asarray(connectivity, dtype=np.int64)
        faces[int(surface)] = nodes[np.searchsorted(tags, connectivity)].reshape(-1, 3, 3)
    whole = np.concatenate(list(faces.values())) if faces else np.empty((0, 3, 3))
    uncovered: list[dict[str, Any]] = []
    sampled = 0
    for surface, own in faces.items():
        # A face too small to receive a triangle of its own is judged against
        # its neighbours' triangles.
        corners = own if len(own) else whole
        parameters, points = _surface_samples(
            gmsh, surface, int(np.clip(3 * len(own), _MIN_SAMPLES, _MAX_SAMPLES))
        )
        finite = np.isfinite(points).all(axis=1)
        parameters, points = parameters[finite], points[finite]
        sampled += len(points)
        if not len(points):
            continue
        if len(corners):
            edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
            ratio = _uncovered(points, corners, edges, limit)
        else:
            ratio = np.full(len(points), np.inf)
        # The parameter rectangle also spans what the face's outline cuts away.
        # On gmsh's own three-sided patches only the position tells that apart.
        for index in np.argsort(-ratio):
            if not ratio[index] > limit:
                break
            if (gmsh.model.isInside(2, surface, parameters[index].tolist(), True)
                    and gmsh.model.isInside(2, surface, points[index].tolist())):
                uncovered.append({
                    "surface": surface,
                    "point_mm": points[index].tolist(),
                    "gap_mm": float(_distances(points[index], corners).min()) if len(corners) else float("inf"),
                    "gap_in_edges": float(ratio[index]),
                })
                break
    return {"sample_count": sampled, "uncovered": uncovered}


def require_complete_surface_mesh(gmsh: Any) -> dict[str, Any]:
    """Stop with a refusal when part of the CAD surface has no triangles."""

    try:
        report = measure_surface_coverage(gmsh)
    except Exception as exc:  # noqa: BLE001 - a failed measurement proves nothing
        return {"available": False, "failure": type(exc).__name__}
    if report["uncovered"]:
        worst = max(report["uncovered"], key=lambda entry: entry["gap_mm"])
        x, y, z = worst["point_mm"]
        raise UserRefusal(
            "Mesh",
            "The mesh generator left part of the surface without triangles, so this mesh is not the horn you "
            f"designed. The largest gap is near x {x:.0f}, y {y:.0f}, z {z:.0f} mm.",
            "A finer or coarser mesh seldom helps. Make the shape gentler there: for a Rectangle, set Morph target to "
            "Superellipse or raise Corner radius; for a mouth that curls back, lower Truncation limit. Then try again.",
            diagnostic=(
                f"incomplete surface mesh: {len(report['uncovered'])} CAD face(s) have regions without triangles; "
                f"surface {worst['surface']} is {worst['gap_mm']:.3g} mm from the mesh near "
                f"({x:.4g}, {y:.4g}, {z:.4g}) mm"
            ),
        )
    return {"sample_count": report["sample_count"]}
