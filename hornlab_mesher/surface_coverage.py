"""Refuse a mesh that misses part of its CAD surface.

gmsh judges an edge by its straight length. Where a wall doubles back, an edge
straight across the fold is short although the wall between its ends is long,
so gmsh keeps it. ``generate(2)`` then returns without an error, every triangle
is there and the rim is complete, but the mesh cuts the fold off and the solver
would radiate from a different horn. Open edges cannot show that.

The limit is a gap wider than the triangles around it, not a resolution
requirement, so a coarse mesh is never refused for being coarse.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .errors import UserRefusal

logger = logging.getLogger(__name__)

# Distance from the surface to a triangle, in that triangle's longest edges.
# Coarse chords across a tightly rolled lip reach 0.72.
MAX_GAP_IN_EDGES = 1.0
_MIN_SAMPLES, _MAX_SAMPLES = 100, 4096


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


def _longest_edges(corners: np.ndarray) -> np.ndarray:
    return np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)


def _gaps_in_edges(points: np.ndarray, corners: np.ndarray, limit: float) -> np.ndarray:
    """Gap of each point in longest edges of the triangle that covers it best.

    Exact above ``limit``; below it any triangle within the limit will do.
    """

    edges, centres = _longest_edges(corners), corners.mean(axis=1)
    tree = cKDTree(centres)
    nearest = tree.query(points, k=min(8, len(corners)))[1].reshape(len(points), -1)
    ratio = (_distances(points[:, None, :], corners[nearest]) / edges[nearest]).min(axis=1)
    # A large triangle's centre can be further away than those of small ones,
    # so open points look at every triangle that could cover them. No corner
    # is more than 2/3 of the longest edge from the centre.
    left = np.flatnonzero(ratio > limit)
    for index, near in zip(left, tree.query_ball_point(points[left], (limit + 0.67) * edges.max())):
        if near:
            ratio[index] = min(ratio[index], (_distances(points[index], corners[near]) / edges[near]).min())
    return ratio


def _triangles_by_surface(gmsh: Any) -> dict[int, np.ndarray]:
    """Corner coordinates of every CAD face's triangles."""

    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    order = np.argsort(tags)
    nodes = np.asarray(coordinates, dtype=float).reshape(-1, 3)[order]
    faces: dict[int, np.ndarray] = {}
    for _, surface in gmsh.model.getEntities(2):
        _, connectivity = gmsh.model.mesh.getElementsByType(2, surface)
        connectivity = np.asarray(connectivity, dtype=np.int64)
        faces[int(surface)] = nodes[np.searchsorted(tags[order], connectivity)].reshape(-1, 3, 3)
    return faces


def _inside_test(gmsh: Any, surface: int):
    """A test whether a sample of the parameter rectangle belongs to the face."""

    if gmsh.model.getType(2, surface) != "Surface":
        return lambda parameters: bool(gmsh.model.isInside(2, surface, parameters.tolist(), True))
    # That test accepts everything on gmsh's own curved patches, and
    # three-sided ones use only half of their parameter square.
    three_sided = len(gmsh.model.getBoundary([(2, surface)], oriented=False)) == 3
    low, high = (np.asarray(bound, dtype=float) for bound in gmsh.model.getParametrizationBounds(2, surface))

    def inside(parameters: np.ndarray) -> bool:
        u, v = (parameters - low) / (high - low)
        return not three_sided or v <= u

    return inside


def measure_surface_coverage(gmsh: Any, *, limit: float = MAX_GAP_IN_EDGES) -> dict[str, Any]:
    """Find CAD surface that the mesh misses, with the model still loaded.

    ``uncovered`` lists one entry per face with a gap: its tag, its worst
    point, and that point's distance to the mesh in mm and in longest edges of
    the triangle that covers it best.
    """

    faces = _triangles_by_surface(gmsh)
    whole = np.concatenate(list(faces.values())) if faces else np.empty((0, 3, 3))
    uncovered: list[dict[str, Any]] = []
    sampled = 0
    for surface, own in faces.items():
        parameters, points = _surface_samples(
            gmsh, surface, int(np.clip(3 * len(own), _MIN_SAMPLES, _MAX_SAMPLES))
        )
        finite = np.isfinite(points).all(axis=1)
        parameters, points = parameters[finite], points[finite]
        sampled += len(points)
        if not len(points):
            continue
        corners = own
        if not len(own) and len(whole):
            # Only a face smaller than its neighbours' triangles may have none.
            beside = whole[cKDTree(whole.mean(axis=1)).query(points[:1], k=1)[1]]
            if np.linalg.norm(np.ptp(points, axis=0)) <= _longest_edges(beside).max():
                corners = whole
        ratio = _gaps_in_edges(points, corners, limit) if len(corners) else np.full(len(points), np.inf)
        inside = _inside_test(gmsh, surface)
        for index in np.argsort(-ratio):
            if not ratio[index] > limit:
                break
            if inside(parameters[index]):
                uncovered.append({
                    "surface": surface,
                    "point_mm": points[index].tolist(),
                    "gap_mm": float(_distances(points[index], corners).min()) if len(corners) else float("inf"),
                    "gap_in_edges": float(ratio[index]),
                })
                break
    return {"sample_count": sampled, "uncovered": uncovered}


def require_complete_surface_mesh(gmsh: Any) -> dict[str, Any]:
    """Stop with a refusal when the mesh misses part of the CAD surface."""

    try:
        report = measure_surface_coverage(gmsh)
    except Exception as exc:  # noqa: BLE001 - a failed measurement proves nothing
        logger.warning("[hornlab-mesher] mesh completeness could not be checked: %s: %s", type(exc).__name__, exc)
        return {"available": False, "failure": type(exc).__name__}
    if report["uncovered"]:
        worst = max(report["uncovered"], key=lambda entry: entry["gap_mm"])
        x, y, z = worst["point_mm"]
        raise UserRefusal(
            "Mesh",
            "The mesh cuts off part of the surface, so it is not the horn you designed. "
            f"The largest gap is near x {x:.0f}, y {y:.0f}, z {z:.0f} mm.",
            "Make the shape gentler there: for a Rectangle, set Morph target to Superellipse or raise Corner radius; "
            "for a mouth that curls back, lower Truncation limit. Then try again.",
            diagnostic=(
                f"incomplete surface mesh: {len(report['uncovered'])} CAD face(s) are partly missing; "
                f"surface {worst['surface']} is {worst['gap_mm']:.3g} mm from the mesh near "
                f"({x:.4g}, {y:.4g}, {z:.4g}) mm"
            ),
        )
    return {"sample_count": report["sample_count"]}
