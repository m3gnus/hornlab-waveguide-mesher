"""Mesh folds completely, and refuse a mesh that still misses its CAD surface.

gmsh judges an edge by its straight length. Where a wall doubles back, an edge
straight across the fold is short although the wall between its ends is long,
so gmsh keeps it. ``generate(2)`` then returns without an error, every triangle
is there and the rim is complete, but the mesh cuts the fold off and the solver
would radiate from a different horn. Open edges cannot show that.

Neither step judges resolution. ``mesh_cut_folds`` adds points only where edges
cut across a fold, and ``require_complete_surface_mesh`` refuses only a gap
wider than the triangles around it, so a coarse mesh is never refused for being
coarse.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .errors import UserRefusal

logger = logging.getLogger(__name__)

# Distance from the surface to a triangle, in that triangle's longest edges.
# Coarse chords across a tightly rolled lip reach 0.72.
MAX_GAP_IN_EDGES = 1.0
# A fold is cut when a gap exceeds half an edge and an edge on that face spans
# more than this many times its own length of wall. That edge must also span
# more wall than gmsh would leave unsplit at the requested size: on a tight lip
# a mesh as coarse as requested has such edges too, and is left alone.
CUT_GAP_IN_EDGES = 0.5
CUT_DETOUR = 2.1
CUT_SPAN_IN_SIZES = 1.4
# Guide points reach a little beyond the cut and stand half an edge apart. At
# 0.6 some coarse folds stay cut; 0.4 adds triangles without closing more.
_PIN_GAP_IN_EDGES = 0.25
_PIN_SPACING_IN_EDGES = 0.5
_PIN_LATTICE = 201
_PIN_ROUNDS = 3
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


def _longest_detour(gmsh: Any, surface: int, pinned: dict[int, np.ndarray], shortest_mm: float) -> float:
    """Largest ratio of wall length to straight length over a face's edges.

    Edges that span at most ``shortest_mm`` of wall do not count.
    ``pinned`` holds the parameters of the guide points already on the face,
    which gmsh does not report.
    """

    connectivity = np.asarray(gmsh.model.mesh.getElementsByType(2, surface)[1], dtype=np.int64).reshape(-1, 3)
    tags, _, parameters = gmsh.model.mesh.getNodes(2, surface, True, True)
    where = dict(zip((int(tag) for tag in tags), np.asarray(parameters, dtype=float).reshape(-1, 2)))
    where.update((int(gmsh.model.mesh.getNodes(0, point)[0][0]), at) for point, at in pinned.items())
    pairs = {tuple(sorted((int(a), int(b)))) for row in connectivity for a, b in zip(row, np.roll(row, 1))}
    ends = np.array([(where[a], where[b]) for a, b in pairs if a in where and b in where]).reshape(-1, 2, 2)
    low, high = (np.asarray(bound, dtype=float) for bound in gmsh.model.getParametrizationBounds(2, surface))
    for axis in (0, 1):
        # Where a face closes on itself, the ends of an edge beside the seam
        # may carry parameters from opposite sides.
        borders = np.repeat(np.linspace(low, high, 9)[None], 2, axis=0)
        borders[0, :, axis], borders[1, :, axis] = low[axis], high[axis]
        first, last = np.asarray(gmsh.model.getValue(2, surface, borders.ravel().tolist())).reshape(2, -1, 3)
        if np.linalg.norm(first - last, axis=1).max() < 1e-3:
            ends = ends[np.abs(ends[:, 0, axis] - ends[:, 1, axis]) <= 0.5 * (high - low)[axis]]
    if not len(ends):
        return 1.0
    steps = np.linspace(0.0, 1.0, 17)[None, :, None]
    line = ends[:, None, 0] * (1.0 - steps) + ends[:, None, 1] * steps
    wall = np.asarray(gmsh.model.getValue(2, surface, line.ravel().tolist()), dtype=float).reshape(-1, 17, 3)
    length = np.linalg.norm(np.diff(wall, axis=1), axis=2).sum(axis=1)
    straight = np.linalg.norm(wall[:, 0] - wall[:, -1], axis=1)
    counted = (straight > 0.0) & (length > shortest_mm)
    return float((length[counted] / straight[counted]).max(initial=1.0))


def _guide_points(gmsh: Any, surface: int, corners: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Parameters and positions of points on the cut part of a face.

    The triangles beside the cut set their spacing.
    """

    low, high = (np.asarray(bound, dtype=float) for bound in gmsh.model.getParametrizationBounds(2, surface))
    fine = [np.linspace(low[axis], high[axis], _PIN_LATTICE) for axis in (0, 1)]

    def evaluate(parameters: np.ndarray) -> np.ndarray:
        values = gmsh.model.getValue(2, surface, parameters.ravel().tolist())
        return np.asarray(values, dtype=float).reshape(-1, 3)

    points = evaluate(np.stack(np.meshgrid(*fine, indexing="ij"), axis=-1))
    if not np.isfinite(points).all():
        return []
    cut = _gaps_in_edges(points, corners, CUT_GAP_IN_EDGES) > CUT_GAP_IN_EDGES
    if not cut.any():
        return []
    # The mesh beside the cut already has the size the user asked for there.
    beside = cKDTree(corners.mean(axis=1)).query(points[cut])[1]
    spacing = _PIN_SPACING_IN_EDGES * float(np.median(_longest_edges(corners)[beside]))
    inside = _inside_test(gmsh, surface)

    def centres(steps: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Values at the centres of equal steps along the wall."""
        along = np.concatenate([[0.0], np.cumsum(steps)])
        count = max(1, int(np.ceil(along[-1] / spacing)))
        return np.interp((np.arange(count) + 0.5) * along[-1] / count, along, values)

    choices = []
    for axis in (0, 1):
        # Lines a step apart where they are farthest apart, each with its own
        # number of points, so points do not crowd where the wall is narrow.
        grid = np.moveaxis(points.reshape(_PIN_LATTICE, _PIN_LATTICE, 3), axis, 0)
        between = np.linalg.norm(np.diff(grid, axis=0), axis=2).max(axis=1)
        parameters = []
        for line in centres(between, np.arange(_PIN_LATTICE, dtype=float)):
            steps = np.linalg.norm(np.diff(grid[int(round(line))], axis=0), axis=1)
            across = centres(steps, fine[1 - axis])
            fixed = np.full(len(across), np.interp(line, np.arange(_PIN_LATTICE), fine[axis]))
            parameters.append(np.column_stack([fixed, across] if axis == 0 else [across, fixed]))
        parameters = np.concatenate(parameters)
        candidates = evaluate(parameters)
        wanted = np.flatnonzero(_gaps_in_edges(candidates, corners, _PIN_GAP_IN_EDGES) > _PIN_GAP_IN_EDGES)
        choices.append([(parameters[index], candidates[index]) for index in wanted if inside(parameters[index])])
    return min(choices, key=len)


def remove_flat_leftovers(gmsh: Any) -> None:
    """Drop triangles that merging duplicate nodes made flat.

    gmsh can add its own node on top of a guide point. Merging the two folds
    a triangle onto its neighbour, or collapses one to a line. Neither encloses
    anything, and the triangles around them already meet.
    """

    for _, surface in gmsh.model.getEntities(2):
        elements, connectivity = gmsh.model.mesh.getElementsByType(2, surface)
        if not len(elements):
            continue
        corners = np.sort(np.asarray(connectivity, dtype=np.int64).reshape(-1, 3), axis=1)
        _, group, count = np.unique(corners, axis=0, return_inverse=True, return_counts=True)
        flat = (count[group.ravel()] == 2) | (corners[:, :-1] == corners[:, 1:]).any(axis=1)
        if flat.any():
            gmsh.model.mesh.removeElements(2, surface, np.asarray(elements)[flat].tolist())


def mesh_cut_folds(gmsh: Any, generate: Callable[[], None], sizes_mm: Mapping[int, float]) -> int:
    """Mesh again with guide points on folds the mesh cut off.

    ``sizes_mm`` holds the coarsest requested size per face, where it is less
    than the model's coarsest.
    Returns how many points that took. A mesh without a cut fold is left
    exactly as it is.
    """

    pinned: dict[int, dict[int, np.ndarray]] = {}
    coarsest = gmsh.option.getNumber("Mesh.MeshSizeMax")
    # Closing a slight cut can open one beside it, so look again.
    for _ in range(_PIN_ROUNDS):
        try:
            # A gap that would be refused is closed whatever its edges span.
            cut = {entry["surface"]: 0.0 if entry["gap_in_edges"] > MAX_GAP_IN_EDGES
                   else CUT_SPAN_IN_SIZES * sizes_mm.get(entry["surface"], coarsest)
                   for entry in measure_surface_coverage(gmsh, limit=CUT_GAP_IN_EDGES)["uncovered"]}
            faces = _triangles_by_surface(gmsh) if cut else {}
            found = [(surface, _guide_points(gmsh, surface, faces[surface])) for surface, shortest in cut.items()
                     if len(faces[surface])
                     and _longest_detour(gmsh, surface, pinned.get(surface, {}), shortest) > CUT_DETOUR]
        except Exception as exc:  # noqa: BLE001 - the finished mesh is still judged
            logger.warning("[hornlab-mesher] cut folds could not be looked for: %s: %s", type(exc).__name__, exc)
            break
        found = [(surface, points) for surface, points in found if len(points)]
        if not found:
            break
        # On models built with gmsh's own kernel, OCC would number its points
        # from 1 again and ``embed`` would take an old point of that number.
        gmsh.model.occ.setMaxTag(0, max(tag for _, tag in gmsh.model.getEntities(0)))
        for surface, points in found:
            pinned.setdefault(surface, {}).update((gmsh.model.occ.addPoint(*point), at) for at, point in points)
        gmsh.model.mesh.clear()
        try:
            gmsh.model.occ.synchronize()
            for surface, tags in pinned.items():
                gmsh.model.mesh.embed(0, list(tags), 2, surface)
            generate()
        except Exception as exc:  # noqa: BLE001 - go back to the mesh without guide points
            logger.warning("[hornlab-mesher] cut folds could not be meshed: %s: %s", type(exc).__name__, exc)
            gmsh.model.mesh.removeEmbedded([(2, surface) for surface in pinned], 0)
            gmsh.model.removeEntities([(0, tag) for tags in pinned.values() for tag in tags])
            gmsh.model.mesh.clear()
            generate()
            return 0
    return sum(len(tags) for tags in pinned.values())


def require_complete_surface_mesh(gmsh: Any) -> dict[str, Any]:
    """Stop with a refusal when the mesh misses part of the CAD surface.

    Returns the build metadata to add: nothing, unless the check could not run.
    """

    try:
        report = measure_surface_coverage(gmsh)
    except Exception as exc:  # noqa: BLE001 - a failed measurement proves nothing
        logger.warning("[hornlab-mesher] mesh completeness could not be checked: %s: %s", type(exc).__name__, exc)
        return {"surface_coverage": {"available": False, "failure": type(exc).__name__}}
    if report["uncovered"]:
        worst = max(report["uncovered"], key=lambda entry: entry["gap_mm"])
        x, y, z = worst["point_mm"]
        raise UserRefusal(
            "Mesh",
            "The mesh cuts off part of the surface, so it is not the horn you designed. "
            f"The largest gap is near x {x:.0f}, y {y:.0f}, z {z:.0f} mm.",
            "Make the shape gentler there, then try again. For a Rectangle, setting Morph target to Superellipse or "
            "raising Corner radius can help; for a mouth that curls back, lowering Truncation limit can.",
            diagnostic=(
                f"incomplete surface mesh: {len(report['uncovered'])} CAD face(s) are partly missing; "
                f"surface {worst['surface']} is {worst['gap_mm']:.3g} mm from the mesh near "
                f"({x:.4g}, {y:.4g}, {z:.4g}) mm"
            ),
        )
    return {}
