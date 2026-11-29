"""Caller-neutral OCC preparation helpers for imported STEP surface models.

The caller owns every group name and role string.  This module only reasons
about OCC surface tags, mirrored geometry, and exact boolean parentage.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import occ_face_index
from ._lazy_gmsh import LazyGmsh

# The mirror check itself lives in .symmetry; these names stay importable
# from here for existing callers.
from .symmetry import (
    CAD_MIRROR_NOTE_REL,
    DEFAULT_MAX_FAILURE_SAMPLES,
    DEFAULT_SYMMETRY_SNAP_BAND_MM as DEFAULT_SYMMETRY_SNAP_BAND_MM,
    SYMMETRY_AXIS_FOR_PLANE,
    TOLERANCES,
    MirrorMatches,
    feature_mismatch_reason,
    PlaneSymmetryVerdict,
    evaluate_mirror_symmetry,
    snap_symmetry_plane_vertices as snap_symmetry_plane_vertices,
)


gmsh: Any = LazyGmsh(globals())


#: The mirror test's tolerance: the one CAD mirror-matching policy
#: (``symmetry.TOLERANCES["fitted"]``, also the straddle span).
DEFAULT_AUTO_CUT_TOLERANCE_REL = TOLERANCES["fitted"].relative
DEFAULT_AUTO_CUT_GRID = 7
#: The cut's own geometric band, relative to the diagonal: how far a cut
#: piece may lie from its parent's carrier (parentage and coverage claims),
#: the hair a curve may poke past a plane, the band that aligns cut-boundary
#: vertices and finds faces lying in a cut plane, and the forward
#: tessellation's resolution. Not a mirror test: it stays at the value the cut
#: has always used, so a plane accepted before is cut exactly as before.
AUTO_CUT_BAND_REL = 5.0e-4
AUTO_CUT_TRIM_NUDGE_REL = 1.0e-3
AUTO_CUT_BOX_PAD_REL = 0.1
AUTO_CUT_MAX_FAILURE_SAMPLES = DEFAULT_MAX_FAILURE_SAMPLES
AUTO_CUT_ROLE_BOUNDARY_EDGE_FRACTION = 0.005


class TriangleCutRefused(RuntimeError):
    """The triangle-surface cut cannot be done safely; the model stays uncut."""


@dataclass(frozen=True)
class OccSurfaceSelector:
    """An explicit selection of OCC surface entity tags."""

    surface_tags: tuple[int, ...]

    def __init__(self, surface_tags: Iterable[int]) -> None:
        object.__setattr__(self, "surface_tags", tuple(int(tag) for tag in surface_tags))


@dataclass(frozen=True)
class OccSurfaceRole:
    """An opaque role name supplied and interpreted only by the caller."""

    name: str


@dataclass(frozen=True)
class OccSurfaceGroup:
    """A caller-named surface selection carrying an opaque caller role."""

    name: str
    selector: OccSurfaceSelector
    role: OccSurfaceRole


@dataclass(frozen=True)
class OccAutoCutResult:
    """Geometry, group, and diagnostic result of an OCC auto-cut."""

    planes: tuple[str, ...]
    groups: tuple[OccSurfaceGroup, ...]
    parent_to_children: dict[int, list[int]]
    report: dict[str, object]

    def group(self, name: str) -> OccSurfaceGroup:
        matches = [group for group in self.groups if group.name == name]
        if len(matches) != 1:
            raise KeyError(f"expected exactly one surface group named {name!r}")
        return matches[0]


def millimetres_to_step_units(value_mm: float, unit_scale_to_m: float) -> float:
    """Convert a physical millimetre tolerance to imported STEP units."""
    if unit_scale_to_m <= 0.0:
        raise ValueError("unit_scale_to_m must be positive")
    # Scale factor first: for millimetre coordinates it is exactly 1.0, so a
    # millimetre value comes back bit-for-bit unchanged.
    return float(value_mm) * (1.0e-3 / float(unit_scale_to_m))


def remap_surface_tags(
    surfaces: Iterable[int], parent_to_children: dict[int, list[int]]
) -> list[int]:
    """Follow surface tags through an OCC boolean parent-to-children map."""
    remapped: list[int] = []
    seen: set[int] = set()
    for surface in surfaces:
        for child in parent_to_children.get(int(surface), []):
            if child not in seen:
                seen.add(child)
                remapped.append(child)
    return remapped


def _param_inside(surface: int, u: float, v: float) -> bool:
    try:
        return int(gmsh.model.isInside(2, surface, [u, v], parametric=True)) > 0
    except Exception:
        # Trim membership is evidence for accepting a symmetry cut. If OCC
        # cannot answer, treating uncertainty as "inside" lets a failed sample
        # help prove symmetry and can remove real geometry. Abstain instead.
        return False


def _params_inside(
    surface: int, uv: list[float], trim: occ_face_index.FaceTrim | None = None
) -> list[bool]:
    """``_param_inside`` for each (u, v) pair, asking OCC once first
    (``occ_face_index.params_inside``; with ``trim``, the face's verified
    trim polygons answer the points they are certain of).

    ``gmsh.model.isInside`` answers how many of the points handed to it lie
    inside the trim, not which (see ``tessellation.parametric_trim_mask``).
    One call over the whole grid settles an untrimmed face (all inside) and a
    grid that misses the face (none); any other answer, or an exception, falls
    back to exactly the per-point ``_param_inside`` calls this replaces. OCC
    classifies point by point inside that call too, so a mixed grid is not
    split further: halving it re-classifies every point at each level, which
    measured twice as slow as asking per point.
    """

    return occ_face_index.params_inside(surface, uv, trim, _param_inside)


def sample_occ_surface_points(
    surface: int, *, grid: int, trims: dict[int, Any] | None = None
) -> np.ndarray:
    """Point-sample the actual trimmed OCC face, not its untrimmed extension.

    ``trims`` (surface -> ``occ_face_index.FaceTrim``, filled on demand) lets
    the face's own trim polygons answer the trim queries; the samples are the
    same either way.
    """
    return _sample_occ_surface(surface, grid=grid, trims=trims)[0]


def _sample_occ_surface(
    surface: int, *, grid: int, trims: dict[int, Any] | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """``sample_occ_surface_points`` and the samples' (u, v), when they have one."""
    if grid < 2:
        raise ValueError("grid must be at least 2")
    try:
        bounds_min, bounds_max = gmsh.model.getParametrizationBounds(2, surface)
        umin, vmin = float(bounds_min[0]), float(bounds_min[1])
        umax, vmax = float(bounds_max[0]), float(bounds_max[1])
    except Exception:
        umin = umax = vmin = vmax = 0.0
    if umax > umin and vmax > vmin:
        for factor in (1, 4):
            n = max(2, grid * factor)
            uv: list[float] = []
            for i in range(n):
                u = umin + (i + 0.5) * (umax - umin) / n
                for j in range(n):
                    v = vmin + (j + 0.5) * (vmax - vmin) / n
                    uv.extend((u, v))
            # The same grid, in the same order, as one point at a time: the
            # block classification only saves OCC round trips.
            if trims is None:
                inside = _params_inside(surface, uv)
            else:
                trim = trims.get(surface)
                if trim is None:
                    trim = trims[surface] = occ_face_index.FaceTrim.build(surface)
                inside = _params_inside(surface, uv, trim)
            kept = [
                value
                for index, flag in enumerate(inside) if flag
                for value in (uv[2 * index], uv[2 * index + 1])
            ]
            if kept:
                coords = gmsh.model.getValue(2, surface, kept)
                return (np.asarray(coords, dtype=float).reshape(-1, 3),
                        np.asarray(kept, dtype=float).reshape(-1, 2))
    return _sample_occ_surface_boundary_points(surface, grid=grid), None


def _sample_occ_surface_boundary_points(surface: int, *, grid: int) -> np.ndarray:
    points: list[float] = []
    try:
        boundary = gmsh.model.getBoundary(
            [(2, surface)], combined=False, oriented=False, recursive=False
        )
    except Exception:
        boundary = []
    for dim, curve in boundary:
        if dim != 1:
            continue
        try:
            bounds_min, bounds_max = gmsh.model.getParametrizationBounds(1, abs(curve))
            tmin, tmax = float(bounds_min[0]), float(bounds_max[0])
            if not tmax > tmin:
                continue
            params = [tmin + (i + 0.5) * (tmax - tmin) / grid for i in range(grid)]
            points.extend(gmsh.model.getValue(1, abs(curve), params))
        except Exception:
            continue
    if not points:
        points = [float(value) for value in gmsh.model.occ.getCenterOfMass(2, surface)]
    return np.asarray(points, dtype=float).reshape(-1, 3)


def _parametric_point_on_face(surface: int, parametric: Iterable[float]) -> bool:
    par = [float(value) for value in parametric]
    if len(par) < 2:
        return False
    u, v = par[0], par[1]
    if _param_inside(surface, u, v):
        return True
    try:
        bounds_min, bounds_max = gmsh.model.getParametrizationBounds(2, surface)
    except Exception:
        return False
    umin, vmin = float(bounds_min[0]), float(bounds_min[1])
    umax, vmax = float(bounds_max[0]), float(bounds_max[1])
    du = AUTO_CUT_TRIM_NUDGE_REL * (umax - umin)
    dv = AUTO_CUT_TRIM_NUDGE_REL * (vmax - vmin)
    umid, vmid = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
    u2 = min(max(u + (du if umid >= u else -du), umin), umax)
    v2 = min(max(v + (dv if vmid >= v else -dv), vmin), vmax)
    return _param_inside(surface, u2, v2)


def _closest_on_model(
    point: np.ndarray,
    *,
    candidates: list[int],
    bboxes: dict[int, tuple[float, ...]],
    tolerance: float,
    nearest_contributions: dict[int, float] | None = None,
    preferred: frozenset[int] | set[int] | None = None,
    exit_at: float = -1.0,
) -> tuple[float, float, list[int]]:
    """Distances from ``point`` to the candidate faces: ``(matched, nearest, hits)``.

    ``matched`` is the least distance among faces within ``tolerance`` whose
    trim holds the projection (``hits``, in candidate order), ``nearest`` the
    least distance or box gap of any face; ``-1.0`` when there is none.

    ``preferred`` faces (the sample's own role) are projected first, and once
    one of them is a hit no farther than ``exit_at`` the rest are skipped. That
    answer is then exactly as good as the full scan for a mirror test: the
    sample is a hit on a face of its own role either way, and its matched
    distance (at most ``exit_at``, the largest residual already recorded)
    cannot change the test's largest residual. ``exit_at < 0`` scans every
    face. Results are reduced in candidate order, so NaN handling is the
    original scan's.
    """
    px, py, pz = (float(value) for value in point)
    order = candidates
    if preferred:
        order = [surface for surface in candidates if surface in preferred] + [
            surface for surface in candidates if surface not in preferred
        ]
    records: dict[int, tuple[float, bool]] = {}
    for surface in order:
        bbox = bboxes.get(surface)
        if bbox is None:
            continue
        gap = float(
            np.linalg.norm(
                [
                    max(bbox[0] - px, px - bbox[3], 0.0),
                    max(bbox[1] - py, py - bbox[4], 0.0),
                    max(bbox[2] - pz, pz - bbox[5], 0.0),
                ]
            )
        )
        if gap > tolerance:
            records[surface] = (gap, False)
            continue
        try:
            closest, parametric = gmsh.model.getClosestPoint(2, surface, [px, py, pz])
        except Exception:
            continue
        distance = float(np.linalg.norm(np.asarray(closest) - np.asarray([px, py, pz])))
        hit = not (distance > tolerance or not _parametric_point_on_face(surface, parametric))
        records[surface] = (distance, hit)
        if hit and preferred and surface in preferred and 0.0 <= exit_at and distance <= exit_at:
            break
    matched_distance = -1.0
    nearest = -1.0
    matched: list[int] = []
    for surface in candidates:
        record = records.get(surface)
        if record is None:
            continue
        distance, hit = record
        if nearest_contributions is not None:
            nearest_contributions[surface] = distance
        if nearest < 0.0 or distance < nearest:
            nearest = distance
        if not hit:
            continue
        matched.append(surface)
        if matched_distance < 0.0 or distance < matched_distance:
            matched_distance = distance
    return matched_distance, nearest, matched


class _OccMirrorIndex:
    """Conservative broad phase for the existing ordered face scan.

    All boxes within tolerance must be visited, even after a zero-distance
    hit: coincident faces can carry different caller roles. Farther boxes
    contribute only their gap to ``nearest`` in the original scan. They
    cannot change it once a local candidate gives a distance <= tolerance;
    otherwise we recover the omitted gap diagnostics in original order.
    """

    def __init__(self, candidates, bboxes, tolerance):
        self.candidates = candidates
        self.bboxes = bboxes
        self.tolerance = tolerance
        self.tree = None
        self.tags = [tag for tag in candidates if tag in bboxes]
        if not self.tags or not np.isfinite(tolerance) or tolerance < 0:
            return
        boxes = np.asarray([bboxes[tag] for tag in self.tags], dtype=float)
        if not np.all(np.isfinite(boxes)) or np.any(boxes[:, :3] > boxes[:, 3:]):
            return
        centers = boxes[:, :3] * 0.5 + boxes[:, 3:] * 0.5
        half_width = float(np.max(np.maximum(
            centers - boxes[:, :3], boxes[:, 3:] - centers
        )))
        self.scale = max(float(np.max(np.abs(boxes))), 1.0)
        self.boxes = boxes
        self.radius = half_width + tolerance
        if not np.isfinite(self.radius):
            return
        # Lazy by package contract. Other facet indices use triangle overlap
        # predicates and geometric margins; neither applies to this scan.
        from scipy.spatial import cKDTree

        self.tree = cKDTree(centers)

    def candidates_for_points(self, points):
        if self.tree is None or not np.all(np.isfinite(points)):
            return [self.candidates] * len(points)
        # Outward padding is only a broad-phase roundoff guard. The original
        # scalar norm below still decides membership at the unchanged tolerance.
        scale = np.maximum(np.max(np.abs(points), axis=1), self.scale)
        guard = 16 * np.finfo(float).eps * (scale + self.radius)
        radii = np.nextafter(self.radius + guard, np.inf)
        try:
            rows = self.tree.query_ball_point(points, radii, p=np.inf, eps=0)
        except ValueError:
            # Finite extreme coordinates can overflow tree distance bounds.
            # The scalar scan already defines the diagnostic for those inputs.
            return [self.candidates] * len(points)
        nearby = []
        for point, row, margin in zip(points, rows, guard):
            indices = np.asarray(sorted(row), dtype=int)
            boxes = self.boxes[indices]
            # A large face can inflate the tree radius. Reject its broad-phase
            # false positives in bulk, conservatively on each coordinate. The
            # scalar Euclidean norm remains the final membership predicate.
            keep = np.all(np.maximum(boxes[:, :3] - point, point - boxes[:, 3:])
                          <= self.tolerance + margin, axis=1)
            nearby.append([self.tags[index] for index in indices[keep]])
        return nearby

    def closest(self, point, candidates, *, preferred=None, exit_at=-1.0):
        contributions: dict[int, float] = {}
        result = _closest_on_model(
            point, candidates=candidates, bboxes=self.bboxes, tolerance=self.tolerance,
            nearest_contributions=contributions, preferred=preferred, exit_at=exit_at,
        )
        if candidates is self.candidates or 0 <= result[1] <= self.tolerance:
            return result
        # Never retry a projection or trim query: an OCC exception must remain
        # a failed sample, even if a second call would succeed. Omitted boxes
        # are beyond tolerance, so the existing scan reads only their gaps.
        # Reduce all contributions in original order, including NaN behavior.
        fast = self._nearest_with_omitted_gaps(point, candidates, contributions)
        if fast is not None:
            return result[0], fast, result[2]
        local = set(candidates)
        nearest = -1.0
        for surface in self.candidates:
            if surface in local:
                if surface not in contributions:
                    continue
                distance = contributions[surface]
            else:
                distance = _closest_on_model(
                    point, candidates=[surface], bboxes=self.bboxes,
                    tolerance=self.tolerance,
                )[1]
                if distance < 0.0:
                    continue
            if nearest < 0.0 or distance < nearest:
                nearest = distance
        return result[0], nearest, result[2]


    def _nearest_with_omitted_gaps(self, point, candidates, contributions):
        """The scan's ``nearest`` over the local contributions and every
        omitted box's gap, without a Python call per omitted box.

        The gaps are screened in bulk; only the boxes whose screened gap is
        within a relative 1e-9 of the least are measured with the scan's own
        formula, so the least is the scan's value bit for bit. Anything the
        bulk screen cannot vouch for -- a NaN, a gap within tolerance (which
        the scan would project) -- returns ``None`` and the scan runs as it
        always has.
        """

        local = set(candidates)
        values = [contributions[surface] for surface in candidates if surface in contributions]
        if any(not np.isfinite(value) for value in values):
            return None
        omitted = [surface for surface in self.candidates
                   if surface not in local and surface in self.bboxes]
        nearest = min(values) if values else -1.0
        if not omitted:
            return nearest
        boxes = np.asarray([self.bboxes[surface] for surface in omitted], dtype=float)
        gaps = _box_gaps(np.asarray(point, dtype=float)[None, :], boxes)[0]
        if not np.all(np.isfinite(gaps)) or np.any(gaps <= self.tolerance * (1.0 + 1.0e-9)):
            return None
        least = float(np.min(gaps))
        for index in np.flatnonzero(gaps <= least * (1.0 + 1.0e-9)):
            exact = _closest_on_model(
                point, candidates=[omitted[int(index)]], bboxes=self.bboxes,
                tolerance=self.tolerance,
            )[1]
            if nearest < 0.0 or exact < nearest:
                nearest = exact
        return nearest


class _OccMirrorTarget:
    """The trimmed OCC faces as a mirror target: exact closest-point projection."""

    def __init__(self, candidates, bboxes, tolerance, role_boundaries, roles=None):
        self.candidates = candidates
        self.bboxes = bboxes
        self.tolerance = tolerance
        self.role_boundaries = role_boundaries
        self._index = None
        # Faces by caller role, so a sample's own role is projected first.
        self._by_role: dict[str, frozenset[int]] = {}
        self._roles = roles
        if roles:
            for face, role in roles.items():
                self._by_role.setdefault(role, set()).add(face)  # type: ignore[attr-defined]
            self._by_role = {role: frozenset(faces) for role, faces in self._by_role.items()}
        # The largest residual the evaluator has recorded so far for this
        # plane: the same running maximum over the hits this target returned.
        self._largest_residual = -1.0

    @property
    def index(self):
        # Built on the first match only: a plane the model does not straddle,
        # or a bad plane or role, is decided before any broad phase.
        if self._index is None:
            self._index = _OccMirrorIndex(self.candidates, self.bboxes, self.tolerance)
        return self._index

    def match(self, surface, mirrored):
        nearby = self.index.candidates_for_points(mirrored)
        preferred = (
            self._by_role.get(self._roles[surface])
            if self._roles and surface in self._roles else None
        )
        found = []
        for point, local in zip(mirrored, nearby):
            row = self.index.closest(
                point, local, preferred=preferred, exit_at=self._largest_residual
            )
            found.append(row)
            if row[2] and not np.isnan(row[0]) and row[0] > self._largest_residual:
                self._largest_residual = row[0]
        return MirrorMatches(
            np.asarray([row[0] for row in found], dtype=float),
            np.asarray([row[1] for row in found], dtype=float),
            hits=[row[2] for row in found],
            context=nearby,
        )

    def role_seam_allows(self, surface, point, mirrored, hits, context):
        return (self.role_boundaries is not None
                and self.role_boundaries.allows(
                    surface, point, mirrored, hits, context, self.tolerance))


#: One-sided small features (R1). A mirrored sample must land on a face of
#: its role that faces the same way, within this |cos| (60 degrees): a hole's
#: wall lying within tolerance of a plate faces 90 degrees away.
FEATURE_NORMAL_ALIGNMENT = 0.5
#: Edges where the faces meet at more than this angle (degrees) are sharp,
#: and so are free and non-manifold edges; samples of every sharp edge must
#: mirror onto some edge of the model.
FEATURE_EDGE_ANGLE_DEG = 30.0
#: A crease inside a face must keep its jump over this many halvings of the
#: probe interval (a smooth bend's turn halves with each).
FEATURE_CREASE_HALVINGS = 6
#: Samples along each sharp edge: at least this many, and one per this
#: fraction of the model diagonal.
FEATURE_EDGE_MIN_SAMPLES = 8
FEATURE_EDGE_SPACING_REL = 0.01
FEATURE_EDGE_MAX_SAMPLES = 20000


class _FeatureEdges:
    """The model's sharp edges, sampled, and every edge as a target.

    Built once per model. ``check(plane)`` mirrors the sharp-edge samples and
    counts those farther than tolerance from every edge of the model: a hole
    or boss on one side has sharp edges whose mirror images lie in the middle
    of a face. Seams, splits within one smooth surface and tangent edges are
    not sharp, so a symmetric model with asymmetric face splits passes.
    When ``roles`` are given, curves shared by faces of different roles (role
    boundaries) are also sampled and measured against matching role boundaries
    for the residual only.
    """

    def __init__(self, surfaces: Iterable[int], *, diagonal: float, tolerance: float,
                 quiet: float = 0.0, roles: Mapping[int, str] | None = None) -> None:
        selected = {int(surface) for surface in surfaces}
        self.faces = sorted(selected)
        self.face_boxes = np.asarray([gmsh.model.getBoundingBox(2, face) for face in self.faces],
                                     dtype=float).reshape(-1, 6)
        uses: dict[int, list[int]] = {}
        for surface in selected:
            try:
                boundary = gmsh.model.getBoundary(
                    [(2, surface)], combined=False, oriented=False, recursive=False)
            except Exception:
                continue
            for dim, curve in boundary:
                if dim == 1:
                    uses.setdefault(abs(int(curve)), []).append(surface)
        self.tolerance = float(tolerance)
        # Matched edge samples report their distance (``check``) when it may
        # be above ``quiet``: the polylines resolve to that finer scale.
        self.quiet = float(quiet)
        self.resolution = min(self.tolerance, self.quiet) if self.quiet > 0 else self.tolerance
        spacing = max(FEATURE_EDGE_SPACING_REL * diagonal, 1.0e-12)
        self.spacing = spacing
        points: list[np.ndarray] = []
        owners: list[int] = []
        role_points: list[np.ndarray] = []
        role_sample_groups: list[np.ndarray] = []
        role_group_ids: dict[frozenset[str], int] = {}
        curve_role_groups: list[int] = []
        segments_a: list[np.ndarray] = []
        segments_b: list[np.ndarray] = []
        chords: list[np.ndarray] = []
        self.curves: list[int] = []
        for curve, faces in sorted(uses.items()):
            try:
                lo, hi = gmsh.model.getParametrizationBounds(1, curve)
                t0, t1 = float(lo[0]), float(hi[0])
                if not t1 > t0:
                    continue
                polyline, chord = self._polyline(curve, t0, t1)
            except Exception:
                continue
            self.curves.append(curve)
            segments_a.append(polyline[:-1])
            segments_b.append(polyline[1:])
            chords.append(np.full(len(polyline) - 1, chord))
            length = float(np.sum(np.linalg.norm(np.diff(polyline, axis=0), axis=1)))
            count = int(max(FEATURE_EDGE_MIN_SAMPLES, min(200, math.ceil(length / spacing))))
            params = t0 + (np.arange(count) + 0.5) * (t1 - t0) / count
            sharp = self._sharp(curve, faces, params)
            curve_roles = (
                frozenset(roles[face] for face in set(faces) if face in roles)
                if roles is not None
                else frozenset()
            )
            role_group = 0
            if len(curve_roles) > 1:
                role_group = role_group_ids.setdefault(curve_roles, len(role_group_ids) + 1)
            curve_role_groups.append(role_group)
            has_sharp = bool(np.any(sharp))
            if has_sharp or role_group > 0:
                values = np.asarray(gmsh.model.getValue(1, curve, params.tolist()), dtype=float).reshape(-1, 3)
                if has_sharp:
                    points.append(values[sharp])
                    owners.extend([curve] * int(np.count_nonzero(sharp)))
                if role_group > 0:
                    role_points.append(values)
                    role_sample_groups.append(np.full(len(values), role_group, dtype=int))
        self.points, owner_array = self._subsample(
            np.concatenate(points) if points else np.zeros((0, 3)),
            np.asarray(owners, dtype=int))
        self.owners = [int(owner) for owner in owner_array]
        self.role_points, self.role_sample_groups = self._subsample(
            np.concatenate(role_points) if role_points else np.zeros((0, 3)),
            np.concatenate(role_sample_groups) if role_sample_groups else np.zeros(0, dtype=int))
        self.a = np.concatenate(segments_a) if segments_a else np.zeros((0, 3))
        self.b = np.concatenate(segments_b) if segments_b else np.zeros((0, 3))
        self.segment_curve = np.concatenate([
            np.full(len(a), curve) for curve, a in zip(self.curves, segments_a)
        ]) if segments_a else np.zeros(0, dtype=int)
        self.segment_chord = np.concatenate(chords) if chords else np.zeros(0)
        self.segment_role_group = np.concatenate([
            np.full(len(a), group, dtype=int) for group, a in zip(curve_role_groups, segments_a)
        ]) if segments_a else np.zeros(0, dtype=int)
        self._tree = None

    @staticmethod
    def _subsample(points: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """At most ``FEATURE_EDGE_MAX_SAMPLES`` samples, evenly spread, each
        with its label."""
        if len(points) <= FEATURE_EDGE_MAX_SAMPLES:
            return points, labels
        keep = np.linspace(0, len(points) - 1, FEATURE_EDGE_MAX_SAMPLES).astype(int)
        return points[keep], labels[keep]

    def _polyline(self, curve: int, t0: float, t1: float) -> tuple[np.ndarray, float]:
        if gmsh.model.getType(1, curve) == "Line":
            # Exact from its ends (no curve evaluations), in pieces no longer
            # than the edge samples' spacing so the segment search stays local.
            ends = np.asarray(gmsh.model.getValue(1, curve, [t0, t1]), dtype=float).reshape(-1, 3)
            pieces = max(1, math.ceil(float(np.linalg.norm(ends[1] - ends[0])) / self.spacing))
            steps = np.linspace(0.0, 1.0, pieces + 1)[:, None]
            return ends[0] + steps * (ends[1] - ends[0]), 0.0
        chord = math.inf
        for count in (65, 257, 1025):
            params = np.linspace(t0, t1, count)
            values = np.asarray(gmsh.model.getValue(1, curve, params.tolist()), dtype=float).reshape(-1, 3)
            mids = np.asarray(gmsh.model.getValue(
                1, curve, (0.5 * (params[1:] + params[:-1])).tolist()), dtype=float).reshape(-1, 3)
            chord = float(np.max(np.linalg.norm(mids - 0.5 * (values[1:] + values[:-1]), axis=1)))
            if chord <= 0.125 * self.resolution:
                break
        return values, 2.0 * chord

    @staticmethod
    def _sharp(curve: int, faces: list[int], params: np.ndarray) -> np.ndarray:
        distinct = sorted(set(faces))
        if len(faces) == 1:
            return np.ones(len(params), dtype=bool)          # free edge
        if len(distinct) == 1:
            return np.zeros(len(params), dtype=bool)         # seam of one face
        if len(faces) > 2:
            return np.ones(len(params), dtype=bool)          # non-manifold
        normals = []
        for face in distinct:
            try:
                uv = gmsh.model.reparametrizeOnSurface(1, curve, params.tolist(), face)
                normal = np.asarray(gmsh.model.getNormal(face, list(uv)), dtype=float).reshape(-1, 3)
            except Exception:
                return np.zeros(len(params), dtype=bool)     # cannot tell: no claim
            normals.append(normal)
        lengths = [np.linalg.norm(normal, axis=1) for normal in normals]
        sound = np.isfinite(lengths[0]) & np.isfinite(lengths[1]) & (lengths[0] > 0) & (lengths[1] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            facing = np.abs(np.einsum("ij,ij->i", normals[0], normals[1])) / (lengths[0] * lengths[1])
        # A pole or apex has no normal: no claim there.
        return sound & (facing < math.cos(math.radians(FEATURE_EDGE_ANGLE_DEG)))

    def _bounds(
        self,
        points: np.ndarray,
        *,
        sample_groups: np.ndarray | None = None,
        segment_groups: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per point: the least lower and upper bound of its distance to any
        edge (or any edge in the same group), from the polylines and each
        curve's own chord error."""
        lower = np.full(len(points), np.inf)
        upper = np.full(len(points), np.inf)
        if not len(self.a) or not len(points):
            return lower, upper
        if self._tree is None:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(0.5 * (self.a + self.b))
        pid, sid, dist = occ_face_index.segment_pairs(
            points, self.a, self.b, self.tolerance + float(np.max(self.segment_chord)), self._tree)
        if sample_groups is not None and segment_groups is not None:
            keep = segment_groups[sid] == sample_groups[pid]
            pid, sid, dist = pid[keep], sid[keep], dist[keep]
        np.minimum.at(lower, pid, dist - self.segment_chord[sid])
        np.minimum.at(upper, pid, dist + self.segment_chord[sid])
        return lower, upper

    def check(self, plane: str) -> tuple[int, list[dict[str, object]], int, float]:
        """``(points tested, failure samples (first few), mismatches, residual)``.

        ``residual`` is the largest exact distance from a matched sharp-edge
        sample's mirror image to the nearest edge, counted only above the quiet
        residual (-1.0 otherwise): a one-sided feature whose edges land on
        other edges within the slack shows there. Role boundaries are
        measured separately (``role_residual``).
        """
        axis = SYMMETRY_AXIS_FOR_PLANE[plane]
        edge_residual = -1.0
        failures: list[dict[str, object]] = []
        mismatches = 0
        if len(self.points):
            mirrored = self.points.copy()
            mirrored[:, axis] *= -1
            tol = self.tolerance
            lower, upper = self._bounds(mirrored)
            matched = upper <= tol
            distance = np.where(matched, upper, np.nan)
            for index in np.flatnonzero(~matched & (lower <= tol)):
                distance[index] = self._exact(mirrored[index])
                matched[index] = distance[index] <= tol
            # Only an edge measured farther than the quiet residual from its match
            # counts (the bound may overstate it, so it is measured): below that
            # the face residual stands as it was.
            for index in np.flatnonzero(matched & (distance > self.quiet)):
                exact = min(distance[index], self._exact(mirrored[index]))
                if exact > self.quiet:
                    edge_residual = max(edge_residual, float(exact))
            # A sharp edge may mirror onto a crease inside one face (a C0 knot
            # in a spline): that is an edge in all but topology.
            for index in np.flatnonzero(~matched):
                matched[index] = self._on_crease(mirrored[index])
            failed = np.flatnonzero(~matched)
            mismatches = len(failed)
            failures = [
                {
                    "kind": "edge_mismatch",
                    "curve": int(self.owners[index]),
                    "point_step_units": [float(value) for value in self.points[index]],
                    "mirrored_point_step_units": [float(value) for value in mirrored[index]],
                }
                for index in failed[:AUTO_CUT_MAX_FAILURE_SAMPLES]
            ]
        return len(self.points), failures, mismatches, edge_residual

    def role_residual(self, plane: str) -> float:
        """The largest distance from a mirrored role-boundary sample (a curve
        between faces of two different roles) to the nearest role-boundary
        curve between the same two roles, counted only above the quiet
        residual (-1.0 otherwise). Only the residual: it never refuses a
        plane, and the caller asks only for an accepted one.

        Within tolerance the distance is OCC's, to the nearby curves of that
        pair; beyond it, the polyline distance to every curve of the pair
        (finite and cheap; enough for the note).
        """
        if not len(self.role_points):
            return -1.0
        axis = SYMMETRY_AXIS_FOR_PLANE[plane]
        mirrored = self.role_points.copy()
        mirrored[:, axis] *= -1
        tol = self.tolerance
        lower, upper = self._bounds(
            mirrored,
            sample_groups=self.role_sample_groups,
            segment_groups=self.segment_role_group,
        )
        residual = -1.0
        group_masks: dict[int, np.ndarray] = {}
        for index in np.flatnonzero(upper > self.quiet):
            point = mirrored[index]
            group = int(self.role_sample_groups[index])
            mask = group_masks.get(group)
            if mask is None:
                mask = group_masks[group] = self.segment_role_group == group
            exact = math.inf
            if lower[index] <= tol:
                nearby = self._nearby_curves(point, mask=mask)
                if nearby:
                    exact = self._exact(point, curves=nearby)
            if not (exact <= tol):
                exact = self._polyline_distance(point, mask)
            if math.isfinite(exact) and exact > self.quiet:
                residual = max(residual, float(exact))
        return residual

    def _on_crease(self, point: np.ndarray) -> bool:
        """Whether ``point`` lies within tolerance of a face (inside its trim)
        that is creased there: normals a little way to either side, in either
        parameter direction, differ by more than the sharp-edge angle, and
        keep doing so as that interval is halved (``FEATURE_CREASE_HALVINGS``
        times, keeping the half that turns more). A C0 crease keeps its jump
        however short the interval; a smooth bend, however tight, turns less
        and less, so it is no crease."""
        if not self.faces:
            return False
        gaps = _box_gaps(point[None, :], self.face_boxes)[0]
        for face in [f for f, gap in zip(self.faces, gaps) if gap <= self.tolerance]:
            try:
                closest, parametric = gmsh.model.getClosestPoint(2, face, [float(x) for x in point])
            except Exception:
                continue
            if float(np.linalg.norm(np.asarray(closest, dtype=float) - point)) > self.tolerance:
                continue
            u, v = float(parametric[0]), float(parametric[1])
            if not _parametric_point_on_face(face, [u, v]):
                continue
            try:
                lo, hi = gmsh.model.getParametrizationBounds(2, face)
                derivative = np.asarray(gmsh.model.getDerivative(2, face, [u, v]), dtype=float)
            except Exception:
                continue
            speed_u = float(np.linalg.norm(derivative[:3]))
            speed_v = float(np.linalg.norm(derivative[3:6]))
            for axis, speed in ((0, speed_u), (1, speed_v)):
                if not (speed > 0 and np.isfinite(speed)):
                    continue
                step = 2.0 * self.tolerance / speed
                low = [u, v]
                high = [u, v]
                low[axis] = max(float(lo[axis]), (u, v)[axis] - step)
                high[axis] = min(float(hi[axis]), (u, v)[axis] + step)
                if self._jump(face, axis, low, high):
                    return True
        return False

    @staticmethod
    def _jump(face: int, axis: int, low: list[float], high: list[float]) -> bool:
        """Whether the normal jumps by more than the sharp-edge angle between
        ``low`` and ``high`` (along parameter ``axis``) at every halving."""
        limit = math.cos(math.radians(FEATURE_EDGE_ANGLE_DEG))

        def turn(a: list[float], b: list[float]) -> float | None:
            try:
                normals = np.asarray(gmsh.model.getNormal(face, [*a, *b]), dtype=float).reshape(2, 3)
            except Exception:
                return None
            lengths = np.linalg.norm(normals, axis=1)
            if not (np.all(np.isfinite(lengths)) and np.all(lengths > 0)):
                return None
            return abs(float(np.dot(normals[0], normals[1]))) / float(lengths[0] * lengths[1])

        facing = turn(low, high)
        for _ in range(FEATURE_CREASE_HALVINGS):
            if facing is None or not facing < limit:
                return False
            middle = list(low)
            middle[axis] = 0.5 * (low[axis] + high[axis])
            first, second = turn(low, middle), turn(middle, high)
            if first is None or second is None:
                return False
            if first <= second:
                high, facing = middle, first
            else:
                low, facing = middle, second
        return facing is not None and facing < limit

    def _polyline_distance(self, point: np.ndarray, mask: np.ndarray) -> float:
        """Distance from ``point`` to the nearest polyline segment in ``mask``."""
        a, b = self.a[mask], self.b[mask]
        if not len(a):
            return math.inf
        delta = b - a
        length = np.einsum("ij,ij->i", delta, delta)
        t = np.divide(np.einsum("ij,ij->i", point - a, delta), length,
                      out=np.zeros(len(a)), where=length > 0)
        nearest = a + np.clip(t, 0.0, 1.0)[:, None] * delta
        return float(np.min(np.linalg.norm(nearest - point, axis=1)))

    def _nearby_curves(self, point: np.ndarray, mask: np.ndarray | None = None) -> list[int]:
        if not len(self.a):
            return []
        reach = (self.tolerance + float(np.max(self.segment_chord))) * (1.0 + 1e-9)
        rel = np.linalg.norm(0.5 * (self.a + self.b) - point, axis=1)
        half = 0.5 * np.linalg.norm(self.b - self.a, axis=1)
        near = rel - half <= reach
        if mask is not None:
            near &= mask
        return sorted({int(self.segment_curve[i]) for i in np.flatnonzero(near)})

    def _exact(self, point: np.ndarray, *, curves: Iterable[int] | None = None) -> float:
        """OCC's distance from ``point`` to the nearest edge (its projection is
        bounded to each edge); ``0.0`` -- no claim -- if OCC cannot answer."""
        if curves is None:
            curves = self._nearby_curves(point)
        best = math.inf
        for curve in curves:
            try:
                closest, _parametric = gmsh.model.getClosestPoint(1, curve, [float(x) for x in point])
            except Exception:
                return 0.0
            best = min(best, float(np.linalg.norm(np.asarray(closest, dtype=float) - point)))
        return best


#: Exact OCC projections spent, per rejected plane, on the reported worst
#: off-model distance.
CERTIFIED_PEAK_CHECKS = 24


def _all_inside(face: int, uv: np.ndarray) -> bool:
    """Whether OCC counts every one of these (u, v) inside the face's trim
    (one call); ``False`` when it cannot answer."""
    if not len(uv) or not np.all(np.isfinite(uv)):
        return False
    try:
        return int(gmsh.model.isInside(2, face, uv.ravel().tolist(), parametric=True)) == len(uv)
    except Exception:
        return False


def _box_gaps(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Euclidean gap from each point (P, 3) to each box (F, 6): (P, F)."""
    deltas = np.maximum(np.maximum(boxes[None, :, :3] - points[:, None, :],
                                   points[:, None, :] - boxes[None, :, 3:]), 0.0)
    return np.sqrt(np.einsum("pfk,pfk->pf", deltas, deltas))


class _CertifiedOccMirrorTarget(_OccMirrorTarget):
    """The exact target, asked only what the forward tessellation cannot settle.

    Every mirrored sample is first measured against the tessellated faces
    (``occ_face_index``):

    * a **plane** face of the sample's role is a hit without OCC when the
      triangle's closest point is the perpendicular foot (where OCC projects
      onto a plane), within tolerance and certainly inside the trim -- and,
      with normals, the plane faces the sample's way;
    * a **curved** face the tessellation puts within tolerance is confirmed
      by one batched OCC projection onto that face alone: within tolerance,
      inside the trim, facing the right way;
    * a sample farther than tolerance (plus the trim query's nudge and the
      *measured* chord error) from every face is a miss without OCC;
    * every other sample takes the exact scan of :class:`_OccMirrorTarget`,
      in the original order.

    A miss of the trimmed face is a miss here even where the exact scan's
    trim query would clamp a projection from outside the face's parameter
    box back onto it (the fast check is the stricter there), and stays one
    when its distance is reported.
    """

    def __init__(self, candidates, bboxes, tolerance, role_boundaries, roles, *,
                 samples, axis, face_index, normals=None):
        super().__init__(candidates, bboxes, tolerance, role_boundaries, roles)
        self.samples = samples
        self.axis = axis
        self.face_index = face_index
        # Unit normals of the samples (None for a face sampled on its
        # boundary curves): with them, a hit must also face the same way.
        self.normals = normals
        self._plan: dict[Any, MirrorMatches] | None = None
        self.stats: dict[str, int] = {}

    def match(self, surface, mirrored):
        if self._plan is None:
            self._plan = self._plan_all()
        return self._plan[surface]

    def _exact(self, point):
        local = self.index.candidates_for_points(np.asarray([point]))[0]
        return self.index.closest(point, local)

    @staticmethod
    def _facing(normal, other) -> bool:
        length = float(np.linalg.norm(other))
        if not np.isfinite(length) or length == 0.0:
            return True          # OCC cannot tell: no claim
        return abs(float(np.dot(normal, other))) / length >= FEATURE_NORMAL_ALIGNMENT

    def _carrier(self, face, point):
        """OCC's projection of ``point`` onto ``face``'s carrier: (distance,
        normal, whether the projection lies on the trimmed face)."""
        try:
            closest, parametric = gmsh.model.getClosestPoint(2, face, [float(x) for x in point])
            other = np.asarray(gmsh.model.getNormal(face, [float(parametric[0]), float(parametric[1])]),
                               dtype=float)
        except Exception:
            return None
        distance = float(np.linalg.norm(np.asarray(closest, dtype=float) - point))
        return distance, other, _parametric_point_on_face(face, parametric)

    def _confirm(self, face, points, normals):
        """One batched OCC projection of ``points`` onto curved ``face``:
        per point (hit, distance) -- a hit lies within tolerance, inside the
        trim, and (where a normal is given) faces its way."""
        count = len(points)
        hit = np.zeros(count, dtype=bool)
        distance = np.full(count, np.inf)
        try:
            closest, parametric = gmsh.model.getClosestPoint(2, face, points.ravel().tolist())
            closest = np.asarray(closest, dtype=float).reshape(-1, 3)
            uv = np.asarray(parametric, dtype=float).reshape(-1, 2)
        except Exception:
            return hit, distance
        if closest.shape != (count, 3) or uv.shape != (count, 2):
            return hit, distance
        distance = np.linalg.norm(closest - points, axis=1)
        near = np.flatnonzero(distance <= self.tolerance)
        if not len(near):
            return hit, distance
        trim = self.face_index.meshes[face].trim
        inside = np.zeros(len(near), dtype=bool)
        certain = np.zeros(len(near), dtype=bool)
        if trim is not None and trim.ok and trim.verified:
            inside, certain = trim.classify(uv[near])
            sure = np.flatnonzero(inside & certain)
            if len(sure) and not _all_inside(face, uv[near[sure]]):
                certain[:] = False
        for k in np.flatnonzero(~certain):
            inside[k] = _param_inside(face, float(uv[near[k], 0]), float(uv[near[k], 1]))
        hit[near[inside]] = True
        aim = np.flatnonzero(hit & np.all(np.isfinite(normals), axis=1))
        if len(aim):
            try:
                other = np.asarray(gmsh.model.getNormal(face, uv[aim].ravel().tolist()),
                                   dtype=float).reshape(-1, 3)
            except Exception:
                other = np.zeros((len(aim), 3))
            for k, p in enumerate(aim):
                hit[p] = self._facing(normals[p], other[k])
        return hit, distance

    def _plan_all(self) -> dict[Any, MirrorMatches]:
        order = sorted(self.samples)
        counts = [len(self.samples[surface]) for surface in order]
        owners = np.repeat(np.arange(len(order)), counts)
        points = np.concatenate([self.samples[surface] for surface in order])
        mirrored = points.copy()
        mirrored[:, self.axis] *= -1
        shape = self.normals is not None
        mirrored_normals = np.full((len(points), 3), np.nan)
        if shape:
            start = 0
            for surface, count in zip(order, counts):
                normals = self.normals.get(surface)
                if normals is not None and len(normals) == count:
                    mirrored_normals[start:start + count] = normals
                start += count
            mirrored_normals[:, self.axis] *= -1
        known_normal = np.all(np.isfinite(mirrored_normals), axis=1)
        total = len(mirrored)
        tol = float(self.tolerance)
        roles = self._roles or {}
        own_role = np.asarray([roles.get(order[i]) for i in owners], dtype=object)
        index = self.face_index
        meshes = index.meshes
        near = index.near(mirrored, tol)
        same_role = np.fromiter(
            (roles.get(int(f)) == own_role[p] for p, f in zip(near.point, near.face)),
            dtype=bool, count=len(near.face),
        )
        matched = np.full(total, -1.0)
        nearest = np.full(total, -1.0)
        hits: list[list[int]] = [[] for _ in range(total)]
        passed = np.zeros(total, dtype=bool)
        # 1. Plane hits, proven by the tessellation.
        plane_rows = np.flatnonzero((near.upper <= tol) & same_role)
        if shape and len(plane_rows):
            facing = np.abs(np.einsum("ij,ij->i", mirrored_normals[near.point[plane_rows]],
                                      near.normal[plane_rows]))
            plane_rows = plane_rows[~known_normal[near.point[plane_rows]]
                                    | (near.normal_ok[plane_rows] & (facing >= FEATURE_NORMAL_ALIGNMENT))]
        # OCC must agree that every foot proven inside a face is inside: one
        # count per face (a count of n for n points proves all n).
        for face in np.unique(near.face[plane_rows]):
            rows = plane_rows[near.face[plane_rows] == face]
            if not _all_inside(int(face), near.uv[rows]):
                plane_rows = plane_rows[near.face[plane_rows] != face]
        # 2. Each point's faces nearest first: a proven plane hit settles it;
        # a curved candidate is confirmed by OCC, in rounds batched per face.
        proven = np.zeros(len(near.face), dtype=bool)
        proven[plane_rows] = True
        usable = np.flatnonzero((proven | (near.candidate & same_role)))
        usable = usable[np.lexsort((near.estimate[usable], near.point[usable]))]
        queue: dict[int, list[int]] = {}
        for row in usable:
            queue.setdefault(int(near.point[row]), []).append(int(row))
        plane_hits = confirmed = 0
        while queue:
            batch: dict[int, list[int]] = {}
            for p, rows in list(queue.items()):
                row = rows.pop(0)
                if not rows:
                    del queue[p]
                if proven[row]:
                    passed[p] = True
                    matched[p] = nearest[p] = max(float(near.upper[row]), 0.0)
                    hits[p] = [int(near.face[row])]
                    plane_hits += 1
                    queue.pop(p, None)
                else:
                    batch.setdefault(int(near.face[row]), []).append(p)
            for face, pts in batch.items():
                pts = np.asarray(pts)
                ok, distance = self._confirm(
                    face, mirrored[pts], mirrored_normals[pts] if shape else np.full((len(pts), 3), np.nan))
                for k, p in enumerate(pts):
                    if ok[k]:
                        passed[p] = True
                        matched[p] = nearest[p] = float(distance[k])
                        hits[p] = [face]
                        confirmed += 1
                        queue.pop(int(p), None)
        # 3. Certified misses.
        blocked = np.zeros(total, dtype=bool)
        blocked[near.point[~(near.lower > tol)]] = True
        # A point the index could not place is never a certified miss.
        blocked |= ~np.all(np.isfinite(mirrored), axis=1)
        # Faces the index could not tessellate: only their box can clear them.
        unknown = [face for face in self.candidates if face not in meshes and face in self.bboxes]
        if unknown:
            boxes = np.asarray([self.bboxes[face] for face in unknown], dtype=float)
            blocked |= np.any(~(_box_gaps(mirrored, boxes) > tol), axis=1)
        missed = ~passed & ~blocked
        # 4. The rest: the exact scan, in its order (every face, no early
        # exit when shapes are checked, so every hit's normal is seen).
        exact_done = np.zeros(total, dtype=bool)
        undecided = np.flatnonzero(~passed & ~missed)
        if len(undecided):
            local = self.index.candidates_for_points(mirrored[undecided])
            for row, p in enumerate(undecided):
                preferred = self._by_role.get(roles[order[owners[p]]]) if roles else None
                result = self.index.closest(
                    mirrored[p], local[row], preferred=preferred,
                    exit_at=-1.0 if shape else self._largest_residual,
                )
                matched[p], nearest[p], hits[p] = result[0], result[1], list(result[2])
                exact_done[p] = True
                if result[2] and not np.isnan(result[0]) and result[0] > self._largest_residual:
                    self._largest_residual = result[0]
        misaligned = np.zeros(total, dtype=bool)
        if shape:
            # Per point, once: the faces of its role the tessellation does
            # not clear of it.
            others: dict[int, set[int]] = {}
            for row in np.flatnonzero(same_role & ~(near.lower > tol)):
                others.setdefault(int(near.point[row]), set()).add(int(near.face[row]))
            for p in undecided:
                own = [h for h in hits[p] if roles.get(h) == own_role[p]]
                if not own or not known_normal[p]:
                    continue
                facing = False
                # Its own hits first; then any face of its role that OCC
                # puts within tolerance, its projection inside that face's
                # trim (a sample on a trim curve can project just outside
                # one face and onto the perpendicular face meeting it there).
                for face in [*own, *sorted(others.get(int(p), set()) - set(own))]:
                    answer = self._carrier(face, mirrored[p])
                    if answer is None:
                        facing = True
                        break
                    distance, other, on_face = answer
                    if (distance <= tol and (face in own or on_face)
                            and self._facing(mirrored_normals[p], other)):
                        facing = True
                        break
                misaligned[p] = not facing
        # 5. Misses: exact nearest distances for the reported failures and
        # the worst-looking ones; a certified miss stays a miss.
        reported = np.flatnonzero(missed)
        if len(reported):
            boxes_all = [face for face in self.candidates if face in self.bboxes]
            approx = np.full(total, np.inf)
            if boxes_all:
                boxes = np.asarray([self.bboxes[face] for face in boxes_all], dtype=float)
                column = {face: k for k, face in enumerate(boxes_all)}
                gaps = _box_gaps(mirrored[reported], boxes)
                position = {int(p): k for k, p in enumerate(reported)}
                for f, q, est in zip(near.face, near.point, near.estimate):
                    k = position.get(int(q))
                    c = column.get(int(f))
                    if k is not None and c is not None and gaps[k, c] <= tol:
                        gaps[k, c] = max(float(est), 0.0)
                approx[reported] = np.min(gaps, axis=1)
            failure_order = []
            for p in range(total):
                if missed[p] or (exact_done[p] and (
                        not hits[p] or own_role[p] not in {roles.get(h) for h in hits[p]}
                        or misaligned[p])):
                    failure_order.append(p)
                if len(failure_order) >= DEFAULT_MAX_FAILURE_SAMPLES:
                    break
            worst_first = sorted(reported, key=lambda q: -approx[q])[:CERTIFIED_PEAK_CHECKS]
            measured = np.zeros(total, dtype=bool)
            exact_worst = -1.0
            for p in [*failure_order, *worst_first]:
                if not missed[p] or measured[p]:
                    continue
                result = self._exact(mirrored[p])
                nearest[p] = float(result[1])
                measured[p] = True
                exact_worst = max(exact_worst, float(result[1]))
            for p in np.flatnonzero(missed & ~measured):
                value = float(approx[p]) if np.isfinite(approx[p]) else exact_worst
                nearest[p] = min(value, exact_worst) if exact_worst >= 0.0 else value
        self.stats = {
            "points": int(total),
            "proven_plane_hits": plane_hits,
            "confirmed_hits": confirmed,
            "certified_misses": int(np.count_nonzero(missed)),
            "exact": int(np.count_nonzero(exact_done)),
            **({"misaligned": int(np.count_nonzero(misaligned))} if shape else {}),
        }
        plan: dict[Any, MirrorMatches] = {}
        start = 0
        for surface, count in zip(order, counts):
            stop = start + count
            plan[surface] = MirrorMatches(
                matched[start:stop].copy(), nearest[start:stop].copy(),
                hits=[hits[p] for p in range(start, stop)],
                misaligned=misaligned[start:stop].tolist() if shape else None,
            )
            start = stop
        return plan


def evaluate_occ_plane_symmetry(
    plane: str,
    *,
    samples: dict[int, np.ndarray],
    roles: dict[int, str],
    bboxes: dict[int, tuple[float, ...]],
    tolerance: float,
    span_tolerance: float,
    _role_boundaries: _OccTriangleRoleBoundaries | None = None,
    _face_index: occ_face_index.FaceIndex | None = None,
    _stats: dict[str, int] | None = None,
    _normals: Mapping[int, np.ndarray | None] | None = None,
    _feature_edges: _FeatureEdges | None = None,
) -> PlaneSymmetryVerdict:
    """Require both trimmed geometry and caller-supplied roles to mirror.

    ``_face_index`` (the model's forward tessellation) lets most samples be
    decided without OCC; the verdict's rule and tolerances are the same.
    With ``_normals`` and ``_feature_edges`` the plane must also pass the
    one-sided small-feature check: mirrored samples land on faces facing the
    same way, and sharp edges mirror onto edges.
    """
    target: _OccMirrorTarget
    if _face_index is not None and _role_boundaries is None:
        target = _CertifiedOccMirrorTarget(
            sorted(samples), bboxes, tolerance, None, roles,
            samples=samples, axis=SYMMETRY_AXIS_FOR_PLANE[plane], face_index=_face_index,
            normals=_normals,
        )
    else:
        target = _OccMirrorTarget(sorted(samples), bboxes, tolerance, _role_boundaries, roles)
    verdict = evaluate_mirror_symmetry(
        plane, samples=samples, roles=roles, target=target, tolerance=tolerance,
        span_tolerance=span_tolerance, max_failure_samples=AUTO_CUT_MAX_FAILURE_SAMPLES,
    )
    if _stats is not None and isinstance(target, _CertifiedOccMirrorTarget):
        _stats.update(target.stats)
    straddles = verdict.accepted or verdict.points_off_model or verdict.role_mismatches \
        or verdict.feature_mismatches
    if _feature_edges is not None and verdict.feature_mismatches is not None and straddles:
        tested, edge_failures, edge_mismatches, edge_residual = _feature_edges.check(plane)
        mismatches = verdict.feature_mismatches + edge_mismatches
        room = AUTO_CUT_MAX_FAILURE_SAMPLES - len(verdict.failure_samples)
        verdict = replace(
            verdict,
            accepted=verdict.accepted and edge_mismatches == 0,
            reason=(feature_mismatch_reason(mismatches)
                    if verdict.accepted and edge_mismatches else verdict.reason),
            feature_points_tested=int(verdict.feature_points_tested or 0) + tested,
            # A sharp edge mirrored onto another edge is a residual too.
            max_residual=max(verdict.max_residual, edge_residual),
            feature_mismatches=mismatches,
            failure_samples=verdict.failure_samples + tuple(edge_failures[:max(room, 0)]),
        )
        if _stats is not None:
            _stats["edge_points"] = tested
            _stats["edge_mismatches"] = edge_mismatches
        if verdict.accepted:
            # An offset outline between two roles is a residual too, measured
            # only where it can raise the note: a refused plane keeps its own.
            verdict = replace(verdict, max_residual=max(
                verdict.max_residual, _feature_edges.role_residual(plane)))
    return verdict


def _claim_evidence(parent: int, child: int, *, tolerance: float, grid: int,
                    points: np.ndarray | None = None) -> str:
    """Whether a cut child lies on a copy of the parent it was reported from.

    ``"off"`` is proof that it does not: a sample of the child is further than
    ``tolerance`` from the parent's carrier surface, or lies on the carrier
    outside the parent's trim and further than ``tolerance`` from its trim
    boundary. A real piece of the parent can do neither. ``"on"`` means every
    sample lies on the trimmed parent; ``"unknown"`` means the geometry could
    not decide. ``points`` are the child's samples when the caller already
    has them (``sample_occ_surface_points`` on the same grid).
    """
    if points is None:
        points = sample_occ_surface_points(child, grid=grid)
    if not len(points):
        return "unknown"
    # One batched projection and one inside count settle the usual claims:
    # every sample on the carrier and inside the trim is "on", one farther
    # than tolerance from the carrier is "off" -- the answers the loop below
    # would give. Anything else takes the loop.
    try:
        closest, parametric = gmsh.model.getClosestPoint(2, parent, points.ravel().tolist())
        closest = np.asarray(closest, dtype=float).reshape(-1, 3)
        uv = np.asarray(parametric, dtype=float).reshape(-1, 2)
    except Exception:
        closest = uv = None
    if closest is not None and closest.shape == points.shape and len(uv) == len(points):
        gaps = np.linalg.norm(closest - points, axis=1)
        if np.all(np.isfinite(gaps)):
            if np.any(gaps > tolerance):
                return "off"
            if np.all(np.isfinite(uv)):
                try:
                    count = int(gmsh.model.isInside(2, parent, uv.ravel().tolist(), parametric=True))
                except Exception:
                    count = -1
                if count == len(points):
                    return "on"
    undecided = False
    for point in points:
        try:
            closest, parametric = gmsh.model.getClosestPoint(2, parent, list(point))
        except Exception:
            undecided = True
            continue
        if float(np.linalg.norm(np.asarray(closest) - point)) > tolerance:
            return "off"
        try:
            inside = int(gmsh.model.isInside(2, parent, list(parametric[:2]), parametric=True)) > 0
        except Exception:
            undecided = True
            continue
        if inside:
            continue
        edge = _distance_to_boundary(parent, point)
        if edge is not None and edge > tolerance:
            return "off"
        undecided = True
    return "unknown" if undecided else "on"


def _distance_to_boundary(surface: int, point: np.ndarray) -> float | None:
    try:
        curves = [
            abs(tag)
            for dim, tag in gmsh.model.getBoundary(
                [(2, surface)], combined=False, oriented=False, recursive=False
            )
            if dim == 1
        ]
        distances = [
            float(np.linalg.norm(np.asarray(gmsh.model.getClosestPoint(1, curve, list(point))[0]) - point))
            for curve in curves
        ]
    except Exception:
        return None
    return min(distances) if distances else None


class _ClaimJudge:
    """``_claim_evidence``, answered from the parents' tessellation when it can.

    The parents' forward tessellation (the mirror test's ``FaceIndex``,
    built before the cut from the very faces the copies copy) certifies a
    claim ``"on"`` when every sample of the child is a certified hit on the
    parent, and ``"off"`` when one is certainly farther than tolerance from
    the trimmed parent -- which ``_claim_evidence`` would also call off. Any
    other claim is judged by ``_claim_evidence`` on the parent's copy.

    It caches each child's samples by tag, so one judge serves one cut
    result: a later cut can reuse those tags for other faces.
    """

    def __init__(self, copies: dict[int, int], *, tolerance: float, grid: int,
                 face_index: occ_face_index.FaceIndex | None) -> None:
        self.copies = copies
        self.tolerance = tolerance
        self.grid = grid
        self.face_index = face_index
        self._near: dict[int, Any] = {}
        self._samples: dict[int, np.ndarray] = {}

    def _child(self, child: int):
        if child not in self._near:
            points = self._points(child)
            near = self.face_index.near(points, self.tolerance) if len(points) else None
            self._near[child] = (len(points), near)
        return self._near[child]

    def carrier_gap(self, parent: int, child: int) -> float:
        """The largest distance from the child's samples to the parent's
        carrier surface (OCC); ``inf`` when OCC cannot answer."""
        points = self._points(child)
        if not len(points):
            return math.inf
        try:
            closest, _parametric = gmsh.model.getClosestPoint(
                2, self.copies[parent], points.ravel().tolist())
        except Exception:
            return math.inf
        gaps = np.linalg.norm(np.asarray(closest, dtype=float).reshape(-1, 3) - points, axis=1)
        return float(np.max(gaps)) if np.all(np.isfinite(gaps)) else math.inf

    def _points(self, child: int) -> np.ndarray:
        if child not in self._samples:
            self._samples[child] = _sample_occ_surface(child, grid=self.grid, trims={})[0]
        return self._samples[child]

    def __call__(self, parent: int, child: int) -> str:
        index = self.face_index
        if index is not None and parent in index.meshes:
            count, near = self._child(child)
            if count and near is not None:
                rows = near.face == parent
                on = np.zeros(count, dtype=bool)
                on[near.point[rows & (near.upper <= self.tolerance)]] = True
                if np.all(on):
                    return "on"
                possible = np.zeros(count, dtype=bool)
                possible[near.point[rows & ~(near.lower > self.tolerance)]] = True
                if not np.all(possible):
                    return "off"
        return _claim_evidence(self.copies[parent], child, tolerance=self.tolerance, grid=self.grid,
                               points=self._points(child))


def _verify_cut_parentage(
    mapping: dict[int, list[int]],
    copies: dict[int, int],
    remaining: list[int],
    *,
    tolerance: float,
    grid: int,
    judge: _ClaimJudge | None = None,
) -> tuple[dict[int, list[int]], set[tuple[int, int]], int]:
    """Keep only the out_map claims the geometry does not disprove.

    Gmsh (4.15) frees the tags of removed objects before numbering the new
    pieces of a split surface, so a new piece can take a removed surface's
    tag, and out_map then reports the removed surface as kept under it. Tag
    numbers and bounding boxes cannot tell that from real shared ancestry --
    overlapping or coincident inputs share children -- so each claim is
    checked against a copy of its parent taken before the cut. A claim is
    dropped only on proof; one the geometry cannot decide is kept and
    returned, so the caller can refuse it where it would matter. A surviving
    surface left with no parent is refused.
    """
    cleaned: dict[int, list[int]] = {}
    undecided: set[tuple[int, int]] = set()
    disproved = 0
    for parent, children in mapping.items():
        kept: list[int] = []
        for child in children:
            verdict = (
                judge(parent, child) if judge is not None
                else _claim_evidence(copies[parent], child, tolerance=tolerance, grid=grid)
            )
            if verdict == "off":
                disproved += 1
                continue
            if verdict == "unknown":
                undecided.add((parent, child))
            kept.append(child)
        cleaned[parent] = kept
    claimed = {child for children in cleaned.values() for child in children}
    unclaimed = sorted(set(remaining) - claimed)
    if unclaimed:
        raise RuntimeError(f"OCC cut left surfaces {unclaimed} with no parent")
    return cleaned, undecided, disproved


def _solid_cut_applies(volumes, surfaces: list[int], planes: tuple[str, ...],
                       tolerance: float) -> bool:
    """Whether the model can be cut as its solids rather than face by face.

    Every face must bound exactly one solid (no free sheet; no face shared
    by two solids, which copying the solids would split in two), and none
    may lie in a cut plane (there the solid's cap and the face would
    coincide) -- by its box, or by its normal and centroid where OCC pads
    the box beyond the tolerance.
    """
    if not volumes:
        return False
    axes = [SYMMETRY_AXIS_FOR_PLANE[plane] for plane in planes]
    for surface in surfaces:
        if len(gmsh.model.getAdjacencies(2, surface)[0]) != 1:
            return False
        box = gmsh.model.getBoundingBox(2, surface)
        if any(abs(box[axis]) <= tolerance and abs(box[axis + 3]) <= tolerance for axis in axes):
            return False
        if _lies_in_a_cut_plane(surface, axes, tolerance):
            return False
    return True


def _plane_unit_normal(face: int) -> np.ndarray | None:
    """A flat face's unit normal; ``None`` for a face that is not a plane or
    whose normal OCC cannot give (zero or not finite)."""
    if gmsh.model.getType(2, face) != "Plane":
        return None
    try:
        lo, hi = gmsh.model.getParametrizationBounds(2, face)
        normal = np.asarray(gmsh.model.getNormal(
            face, [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]), dtype=float)
    except Exception:
        return None
    length = float(np.linalg.norm(normal))
    if not (np.isfinite(length) and length > 0):
        return None
    return normal / length


def _lies_in_a_cut_plane(face: int, axes: list[int], hair: float) -> bool:
    """Whether ``face`` is flat and lies in one of the cut planes: its normal
    along that axis and its centroid on the plane (OCC's padded box cannot
    tell)."""
    normal = _plane_unit_normal(face)
    if normal is None:
        return False
    try:
        centre = gmsh.model.occ.getCenterOfMass(2, face)
    except Exception:
        return False
    return any(abs(abs(normal[axis]) - 1.0) <= 1.0e-9 and abs(centre[axis]) <= hair
               for axis in axes)


def _attribute_cut_faces(
    remaining: list[int], parents: list[int], boxes: Mapping[int, tuple[float, ...]],
    planes: tuple[str, ...], *, tolerance: float, judge: _ClaimJudge,
    owners: Mapping[int, str] | None = None,
) -> tuple[dict[int, list[int]], set[tuple[int, int]], list[int]]:
    """Parentage of the faces a solid cut left, from geometry alone.

    A boolean on solids reports no face history. Its caps are found first:
    flat faces lying in a cut plane (no parent lies there: the solid cut is
    not used otherwise). Every other face is claimed by the parents it lies
    on (``judge``: the evidence the face-by-face cut's claims are checked
    with), sure claims before undecided ones, and only by parents whose
    carrier it lies on to a hair -- a piece lies on its own parent's carrier
    exactly, a tangent neighbour only within tolerance. Anything that does
    not settle that way -- no parent, or an undecided claim shared between
    groups -- raises, so the caller cuts face by face instead.
    """
    axes = [SYMMETRY_AXIS_FOR_PLANE[plane] for plane in planes]
    hair = max(1.0e-3 * tolerance, 1.0e-12)
    mapping: dict[int, list[int]] = {parent: [] for parent in parents}
    undecided: set[tuple[int, int]] = set()
    caps: list[int] = []
    for child in remaining:
        box = gmsh.model.getBoundingBox(2, child)
        if _lies_in_a_cut_plane(child, axes, hair):
            caps.append(child)
            continue
        verdicts: dict[int, str] = {}
        for parent in parents:
            other = boxes[parent]
            if any(box[k] > other[k + 3] + tolerance or other[k] > box[k + 3] + tolerance
                   for k in range(3)):
                continue
            verdict = judge(parent, child)
            if verdict != "off":
                verdicts[parent] = verdict
        sure = {parent: verdict for parent, verdict in verdicts.items() if verdict == "on"}
        verdicts = sure or verdicts
        if len(verdicts) > 1:
            verdicts = {parent: verdict for parent, verdict in verdicts.items()
                        if judge.carrier_gap(parent, child) <= hair}
        if not verdicts:
            raise RuntimeError(f"OCC cut left surface {child} with no parent it lies on")
        if owners is not None and any(verdict == "unknown" for verdict in verdicts.values()) \
                and len({owners.get(parent, "") for parent in verdicts}) > 1:
            raise RuntimeError(f"OCC cut left surface {child} claimed undecided across groups")
        for parent, verdict in verdicts.items():
            mapping[parent].append(child)
            if verdict == "unknown":
                undecided.add((parent, child))
    return mapping, undecided, caps


def _remove_temporary_geometry(copies: Iterable[int], box: int | None) -> None:
    """Remove cut faces and the optional clipping box if they still exist."""
    present = {(dim, tag) for dim, tag in gmsh.model.occ.getEntities()}
    doomed = [(2, tag) for tag in copies if (2, tag) in present]
    if box is not None and (3, box) in present:
        doomed.append((3, box))
    if doomed:
        faces = [tag for dim, tag in doomed if dim == 2]
        # OCC's recursive removal of a list visits each face separately. A
        # temporary shell makes the same faces one removal operation, while
        # OCC still preserves boundaries used by surviving entities. Some
        # face combinations cannot form a shell; retain the original removal
        # for those combinations.
        container = None
        if len(faces) > 1:
            try:
                shell = gmsh.model.occ.addSurfaceLoop(faces, sewing=False)
                container = gmsh.model.occ.addVolume([shell])
            except Exception:
                # An OCC call can fail after creating an entity. Release any
                # new volume before falling back to the original cleanup.
                created = [item for item in gmsh.model.occ.getEntities(3)
                           if item not in present]
                if created:
                    gmsh.model.occ.remove(created, recursive=False)
                container = None
        if container is None:
            gmsh.model.occ.remove(doomed, recursive=True)
        else:
            try:
                gmsh.model.occ.remove(
                    [(3, container), *[item for item in doomed if item[0] == 3]],
                    recursive=True,
                )
                # A shell can be created even when OCC will not recursively
                # remove every face in it. Finish with the original operation
                # for any entities that remain.
                present = set(gmsh.model.occ.getEntities())
                if (3, container) in present:
                    gmsh.model.occ.remove([(3, container)], recursive=False)
                    present = set(gmsh.model.occ.getEntities())
                remaining = [item for item in doomed if item in present]
                if remaining:
                    gmsh.model.occ.remove(remaining, recursive=True)
            except Exception:
                # Do not leave the auxiliary volume holding copies if removal
                # fails. Preserve the original exception after best effort.
                try:
                    present = set(gmsh.model.occ.getEntities())
                    if (3, container) in present:
                        gmsh.model.occ.remove([(3, container)], recursive=False)
                        present = set(gmsh.model.occ.getEntities())
                    left = [item for item in doomed if item in present]
                    if left:
                        gmsh.model.occ.remove(left, recursive=True)
                except Exception:
                    pass
                raise
    gmsh.model.occ.synchronize()


def _uncovered_cut_parents(
    mapping: dict[int, list[int]],
    copies: dict[int, int],
    planes: tuple[str, ...],
    *,
    tolerance: float,
    grid: int,
    parent_samples: Mapping[int, np.ndarray] | None = None,
) -> list[int]:
    """Check coverage in the other direction: retained parent onto children.

    Validating child ancestry alone cannot detect a face silently discarded
    by OCC. Use trimmed interior samples, clear of the clipping planes, so
    discarded faces and partially missing parents both trigger recovery.
    ``parent_samples`` are the mirror test's samples of the same parents on
    the same grid: a copy is the same face, so they are its samples too.
    """
    axes = [SYMMETRY_AXIS_FOR_PLANE[plane] for plane in planes]
    missing = []
    for parent, copy in copies.items():
        known = None if parent_samples is None else parent_samples.get(parent)
        points = known if known is not None else sample_occ_surface_points(copy, grid=grid)
        points = points[np.all(points[:, axes] > tolerance, axis=1)]
        if not _covered_by(points, mapping[parent], tolerance):
            missing.append(parent)
    return missing


def _covered_by(points: np.ndarray, faces: list[int], tolerance: float) -> bool:
    """Whether every point is a hit on one of ``faces`` -- within
    ``tolerance`` of it, its projection inside the trim -- as
    ``_closest_on_model`` judges a hit, with one OCC projection per face of
    the points still open near it."""
    open_points = np.ones(len(points), dtype=bool)
    for face in faces:
        if not open_points.any():
            break
        box = np.asarray(gmsh.model.getBoundingBox(2, face), dtype=float)
        gap = np.linalg.norm(np.maximum(np.maximum(box[:3] - points, points - box[3:]), 0.0), axis=1)
        rows = np.flatnonzero(open_points & ~(gap > tolerance))
        if not len(rows):
            continue
        try:
            closest, parametric = gmsh.model.getClosestPoint(2, face, points[rows].ravel().tolist())
            answers = list(zip(np.asarray(closest, dtype=float).reshape(-1, 3),
                               np.asarray(parametric, dtype=float).reshape(len(rows), -1)))
        except Exception:
            answers = []
        if len(answers) != len(rows):
            # One point at a time, as before: a point OCC cannot project is
            # no hit on this face.
            answers = []
            for row in rows:
                try:
                    closest, parametric = gmsh.model.getClosestPoint(2, face, points[row].tolist())
                    answers.append((np.asarray(closest, dtype=float), np.asarray(parametric, dtype=float)))
                except Exception:
                    answers.append(None)
        for row, answer in zip(rows, answers):
            if answer is None:
                continue
            distance = float(np.linalg.norm(answer[0] - points[row]))
            if not (distance > tolerance or not _parametric_point_on_face(face, answer[1])):
                open_points[row] = False
    return not open_points.any()


def _align_cut_boundary_vertices(
    surfaces: list[int], planes: tuple[str, ...], *, tolerance: float, noise: float
) -> int:
    """Align tolerance-matched endpoints with their planar section carriers.

    OCC can retain an old vertex slightly outside the half-space while the
    new section curve lies exactly on the plane. Correct that CAD
    point before meshing; merely widening a mesh snap band would conceal it.
    Check interior positions and tangents at floating-point precision. OCC
    stores even straight sections of converted cylinders as B-splines, so
    the entity type alone cannot establish whether a section is planar.
    """
    aligned = set()
    for _dim, curve in gmsh.model.getBoundary(
        [(2, tag) for tag in surfaces], combined=True, oriented=False
    ):
        vertices = gmsh.model.getBoundary([(1, curve)], oriented=False)
        if not vertices:
            continue
        lo, hi = gmsh.model.getParametrizationBounds(1, curve)
        # At the parameter endpoints Gmsh can return the tolerance-matched
        # topological vertices instead of evaluating the curve's carrier.
        params = np.linspace(lo[0], hi[0], 11)[1:-1].tolist()
        carrier = np.asarray(gmsh.model.getValue(1, curve, params)).reshape(-1, 3)
        tangent = np.asarray(gmsh.model.getDerivative(1, curve, params)).reshape(-1, 3)
        for plane in planes:
            axis = SYMMETRY_AXIS_FOR_PLANE[plane]
            if (np.max(np.abs(carrier[:, axis])) > noise
                    or np.max(np.abs(tangent[:, axis])) * abs(hi[0] - lo[0]) > noise):
                continue
            for _dim, vertex in vertices:
                point = list(gmsh.model.getValue(0, vertex, []))
                if noise < abs(point[axis]) <= tolerance:
                    point[axis] = 0.0
                    gmsh.model.setCoordinates(vertex, *point)
                    aligned.add(vertex)
    return len(aligned)


@dataclass(frozen=True)
class _OccTriangleModel:
    """Validated triangle faces and their shared straight edges."""

    vertices: dict[int, np.ndarray]
    face_edges: dict[int, tuple[int, ...]]
    edge_vertices: dict[int, tuple[int, int]]
    edge_faces: dict[int, tuple[int, ...]]
    face_vertices: dict[int, tuple[int, int, int]]


def _triangle_model(surfaces: list[int]) -> _OccTriangleModel:
    """Prove the opt-in model consists of nonintersecting straight facets.

    A face must be one planar triangle with three straight topological edges.
    Intersections other than shared vertices and edges make it unsafe to keep
    or discard an input face independently of the boolean. In that case the
    caller must use the general OCC path instead.
    """
    face_edges: dict[int, tuple[int, ...]] = {}
    edge_vertices: dict[int, tuple[int, int]] = {}
    edge_faces: dict[int, list[int]] = {}
    face_vertices: dict[int, tuple[int, int, int]] = {}
    vertices: dict[int, np.ndarray] = {}
    for surface in surfaces:
        if gmsh.model.getType(2, surface) != "Plane":
            raise TriangleCutRefused("triangle surface model contains a nonplanar face")
        boundary = gmsh.model.getBoundary(
            [(2, surface)], combined=False, oriented=False, recursive=False
        )
        edges = tuple(abs(tag) for dim, tag in boundary if dim == 1)
        if len(edges) != 3 or len(set(edges)) != 3:
            raise TriangleCutRefused("triangle surface model contains a nontriangle face")
        face_edges[surface] = edges
        degree: dict[int, int] = {}
        for edge in edges:
            edge_faces.setdefault(edge, []).append(surface)
            if edge not in edge_vertices:
                if gmsh.model.getType(1, edge) != "Line":
                    raise TriangleCutRefused("triangle surface model contains a curved edge")
                ends = gmsh.model.getBoundary([(1, edge)], oriented=False)
                tags = tuple(abs(tag) for dim, tag in ends if dim == 0)
                if len(tags) != 2 or tags[0] == tags[1]:
                    raise TriangleCutRefused("triangle surface model has an invalid edge")
                edge_vertices[edge] = tags
                for tag in tags:
                    if tag not in vertices:
                        vertices[tag] = np.asarray(gmsh.model.getValue(0, tag, []), dtype=float)
            for vertex in edge_vertices[edge]:
                degree[vertex] = degree.get(vertex, 0) + 1
        if len(degree) != 3 or any(value != 2 for value in degree.values()):
            raise TriangleCutRefused("triangle surface model has an invalid face boundary")
        face_vertices[surface] = tuple(sorted(degree))
    if any(len(faces) > 2 for faces in edge_faces.values()):
        raise TriangleCutRefused("triangle surface model has a nonmanifold edge")
    if not vertices or any(not np.all(np.isfinite(point)) for point in vertices.values()):
        raise TriangleCutRefused("triangle surface model has invalid vertices")
    facets = np.asarray([[vertices[v] for v in face_vertices[s]] for s in surfaces])
    lengths = np.linalg.norm(facets - np.roll(facets, 1, axis=1), axis=2)
    areas = np.linalg.norm(np.cross(facets[:, 1] - facets[:, 0],
                                    facets[:, 2] - facets[:, 0]), axis=1)
    if (not np.all(np.isfinite(lengths)) or not np.all(np.isfinite(areas))
            or np.any(lengths <= 0) or np.any(areas <= 0)):
        raise TriangleCutRefused("triangle surface model has a degenerate face")
    origin = facets.min(axis=(0, 1))
    scale = float(np.max(facets.max(axis=(0, 1)) - origin))
    if not np.isfinite(scale) or scale <= 0:
        raise TriangleCutRefused("triangle surface model has invalid extent")
    # Reuse the existing conservative facet intersection and contact checks.
    # Normalize so their numerical guards apply independently of model units.
    from .shell_facets import BoundaryIndex, _contact_only

    normalized = (facets - origin) / scale
    for first, second in BoundaryIndex(normalized).hits(normalized):
        if first < second and not _contact_only(normalized[first], normalized[second]):
            raise TriangleCutRefused("triangle surface model contains intersecting faces")
    return _OccTriangleModel(vertices, face_edges, edge_vertices,
                             {edge: tuple(faces) for edge, faces in edge_faces.items()},
                             face_vertices)


class _OccTriangleRoleBoundaries:
    """Role transitions on the validated triangle model's actual edges."""

    def __init__(self, model: _OccTriangleModel, roles: dict[int, str]) -> None:
        self.roles = roles
        self.boundaries: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        self.feature: dict[int, float] = {}
        for surface, edges in model.face_edges.items():
            self.feature[surface] = min(
                float(np.linalg.norm(model.vertices[model.edge_vertices[edge][0]]
                                     - model.vertices[model.edge_vertices[edge][1]]))
                for edge in edges
            )
        for edge, faces in model.edge_faces.items():
            if len(faces) != 2 or roles[faces[0]] == roles[faces[1]]:
                continue
            start, end = (model.vertices[tag] for tag in model.edge_vertices[edge])
            first, second = faces
            self.boundaries.setdefault(first, []).append((roles[second], start, end))
            self.boundaries.setdefault(second, []).append((roles[first], start, end))

    def _distance(self, surface: int, point: np.ndarray, other_roles: set[str]) -> float:
        nearest = float("inf")
        if not np.all(np.isfinite(point)):
            return nearest
        for role, start, end in self.boundaries.get(surface, ()):
            if role not in other_roles:
                continue
            vector = end - start
            squared = float(np.dot(vector, vector))
            if not np.isfinite(squared) or squared <= 0:
                continue
            position = float(np.dot(point - start, vector) / squared)
            if not np.isfinite(position):
                continue
            position = min(1.0, max(0.0, position))
            distance = float(np.linalg.norm(point - (start + position * vector)))
            if distance < nearest:
                nearest = distance
        return nearest

    def allows(
        self, surface: int, point: np.ndarray, mirrored: np.ndarray,
        hits: list[int], candidates: list[int], tolerance: float,
    ) -> bool:
        if not np.isfinite(tolerance) or tolerance <= 0:
            return False
        role = self.roles[surface]
        opposite_roles = {self.roles[hit] for hit in hits}
        for opposite in opposite_roles:
            transition = {opposite}
            source_distance = self._distance(surface, point, transition)
            if not np.isfinite(source_distance):
                continue
            for target in candidates:
                if self.roles[target] != role:
                    continue
                limit = min(tolerance,
                            AUTO_CUT_ROLE_BOUNDARY_EDGE_FRACTION * self.feature[surface],
                            AUTO_CUT_ROLE_BOUNDARY_EDGE_FRACTION * self.feature[target])
                if (source_distance <= limit
                        and self._distance(target, mirrored, transition) <= limit):
                    return True
        return False


def _copy_triangle_faces(surfaces: list[int]) -> list[int]:
    """Copy a batch and clean up any partial result if OCC fails."""
    before = set(gmsh.model.occ.getEntities(2))
    try:
        copied = gmsh.model.occ.copy([(2, surface) for surface in surfaces])
        if len(copied) != len(surfaces) or any(dim != 2 for dim, _ in copied):
            raise RuntimeError("OCC returned incomplete triangle face copies")
        tags = [tag for _, tag in copied]
        if len(set(tags)) != len(surfaces):
            raise RuntimeError("OCC returned duplicate triangle face copies")
        created = set(gmsh.model.occ.getEntities(2)) - before
        if created != {(2, tag) for tag in tags}:
            raise RuntimeError("OCC returned unexpected triangle face copies")
        return tags
    except Exception:
        leaked = [tag for dim, tag in gmsh.model.occ.getEntities(2)
                  if (dim, tag) not in before]
        _remove_temporary_geometry(leaked, None)
        raise


def _verify_triangle_copies(copies: dict[int, int], model: _OccTriangleModel) -> None:
    """Check batch-copy order against each original triangle's vertices."""
    if not copies:
        return
    from .step_mapping import _gmsh_surface_boundaries

    points, _curves = _gmsh_surface_boundaries(list(copies.values()))
    for (parent, _copy), actual in zip(copies.items(), points):
        expected = sorted(tuple(model.vertices[tag]) for tag in model.face_vertices[parent])
        if actual.shape != (3, 3) or sorted(map(tuple, actual)) != expected:
            raise RuntimeError("OCC returned triangle face copies in an unexpected order")


def _cut_solids(
    volumes, lo: list[float], hi: list[float], parents: list[int],
    parent_boxes: Mapping[int, tuple[float, ...]], planes: tuple[str, ...], *,
    tolerance: float, grid: int, judge: _ClaimJudge,
    parent_samples: Mapping[int, np.ndarray] | None,
    owners: Mapping[int, str] | None = None,
) -> tuple[dict[int, list[int]], set[tuple[int, int]], list[int]] | None:
    """Keep the solids' positive side, then leave their faces open there.

    The cut works on a copy of the solids; the originals stay as the
    parents the evidence is checked against. When its result is proven
    (every surviving face a cap or claimed as ``_attribute_cut_faces``
    requires, every retained portion covered) the originals are removed and
    the parentage, undecided claims and surviving faces are returned.
    Otherwise nothing of it is left and ``None`` returned: the originals are
    untouched for the face-by-face cut.
    """
    keep = _entity_snapshot()
    keep_volumes = {tag for _dim, tag in volumes}
    try:
        solids = gmsh.model.occ.copy(list(volumes))
        box = gmsh.model.occ.addBox(lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
        gmsh.model.occ.synchronize()
        gmsh.model.occ.intersect(solids, [(3, box)], removeObject=True, removeTool=True)
        gmsh.model.occ.synchronize()
        result = [item for item in gmsh.model.getEntities(3) if item[1] not in keep_volumes]
        if result:
            gmsh.model.occ.remove(result, recursive=False)
            gmsh.model.occ.synchronize()
        remaining = [tag for _dim, tag in sorted(gmsh.model.getEntities(2)) if tag not in keep[1]]
        mapping, undecided, caps = _attribute_cut_faces(
            remaining, parents, parent_boxes, planes, tolerance=tolerance, judge=judge,
            owners=owners)
        if caps:
            gmsh.model.occ.remove([(2, tag) for tag in caps], recursive=True)
            gmsh.model.occ.synchronize()
        remaining = [tag for tag in remaining if tag not in set(caps)]
        if _uncovered_cut_parents(mapping, {parent: parent for parent in parents}, planes,
                                  tolerance=tolerance, grid=grid, parent_samples=parent_samples):
            raise RuntimeError("OCC solid cut lost retained portions")
    except Exception:
        _discard_new_entities(keep)
        return None
    # Proven: remove the original solids with their own faces.
    gmsh.model.occ.remove(list(volumes), recursive=True)
    gmsh.model.occ.synchronize()
    return mapping, undecided, remaining


#: More suspected contacts than this are not checked pair by pair: the
#: face-by-face cut, which glues them all, is cheaper then.
AUTO_CUT_MAX_CONTACT_PAIRS = 8


def _touches_without_sharing(faces: list[int], hair: float) -> bool:
    """Whether OCC's boolean over every face would glue any of ``faces``
    together other than along curves they already share. Cutting every face
    glues such contacts in its one boolean; a cut that gives OCC the faces
    as one shell would leave them open.

    Pairs of faces that may touch are found first: faces of separate bodies
    (faces joined by no shared curve or point) whose boxes come within
    ``hair`` (a fin on a plate, a wall piercing it, stacked unglued solids);
    within a body, two vertices within ``hair``, a vertex within ``hair`` of
    a curve or a face it does not bound, a curve within ``hair`` of a face
    it does not bound. Each such pair is then given to OCC's boolean on its
    own (``_glued_by_occ``), which says exactly whether that boolean would
    glue them -- ``hair`` only has to be generous. ``True`` also when OCC
    cannot answer, or there are too many pairs to check one by one.

    Out of scope: one connected shell that pierces itself away from every
    probe (two faces of one body crossing between their sampled points).
    That is invalid CAD; the face cut would imprint the crossing, the shell
    cut keeps the same kept area without it."""
    try:
        curves: dict[int, set[int]] = {}
        for face in faces:
            for _d, curve in gmsh.model.getBoundary([(2, face)], combined=False, oriented=False):
                curves.setdefault(abs(curve), set()).add(face)
        points: dict[int, set[int]] = {}
        for curve in curves:
            for _d, point in gmsh.model.getBoundary([(1, curve)], combined=False, oriented=False):
                points.setdefault(abs(point), set()).add(curve)
        point_xyz = {p: np.asarray(gmsh.model.getValue(0, p, []), dtype=float) for p in points}
        curve_boxes = {c: np.asarray(gmsh.model.getBoundingBox(1, c), dtype=float) for c in curves}
        face_boxes = {f: np.asarray(gmsh.model.getBoundingBox(2, f), dtype=float) for f in faces}
    except Exception:
        return True
    if not all(np.all(np.isfinite(value)) for value in
               [*point_xyz.values(), *curve_boxes.values(), *face_boxes.values()]):
        return True
    if any(np.any(box[:3] > box[3:]) for box in [*curve_boxes.values(), *face_boxes.values()]):
        return True
    point_faces = {point: set().union(*(curves[curve] for curve in owners))
                   for point, owners in points.items()}
    suspects: set[tuple[int, int]] = set()

    def suspect(group_a: Iterable[int], group_b: Iterable[int]) -> None:
        for a in group_a:
            for b in group_b:
                if a != b:
                    suspects.add((min(a, b), max(a, b)))

    def near(box: np.ndarray, xyz: np.ndarray) -> bool:
        return bool(np.all(xyz >= box[:3] - hair) and np.all(xyz <= box[3:] + hair))

    def close(dim: int, tag: int, xyz: np.ndarray) -> list[int] | None:
        """Rows of ``xyz`` OCC puts within ``hair`` of the entity; ``None``
        when it cannot say."""
        try:
            closest, parametric = gmsh.model.getClosestPoint(dim, tag, xyz.ravel().tolist())
        except Exception:
            return None
        closest = np.asarray(closest, dtype=float).reshape(-1, 3)
        points_in = np.asarray(xyz, dtype=float).reshape(-1, 3)
        if len(closest) != len(points_in) or len(parametric) % max(len(closest), 1):
            return None
        parametric = np.asarray(parametric, dtype=float).reshape(len(closest), -1)
        rows = []
        for k, point in enumerate(np.asarray(xyz, dtype=float).reshape(-1, 3)):
            gap = float(np.linalg.norm(closest[k] - point))
            if not np.isfinite(gap):
                return None
            if gap <= hair and (dim != 2 or _parametric_point_on_face(tag, parametric[k])):
                rows.append(k)
        return rows

    # Bodies: faces joined by a shared curve or point.
    body = {face: face for face in faces}

    def root(face: int) -> int:
        while body[face] != face:
            body[face] = body[body[face]]
            face = body[face]
        return face

    for owners in [*curves.values(), *point_faces.values()]:
        first, *rest = sorted(owners)
        for other in rest:
            body[root(other)] = root(first)
    members: dict[int, list[int]] = {}
    for face in faces:
        members.setdefault(root(face), []).append(face)
    groups = list(members.values())
    for i, group in enumerate(groups):
        for other in groups[i + 1:]:
            for a in group:
                for b in other:
                    if (np.all(face_boxes[a][:3] <= face_boxes[b][3:] + hair)
                            and np.all(face_boxes[b][:3] <= face_boxes[a][3:] + hair)):
                        suspect([a], [b])
            if len(suspects) > AUTO_CUT_MAX_CONTACT_PAIRS:
                return True

    tags = sorted(point_xyz)
    if len(tags) > 1:
        try:
            from scipy.spatial import cKDTree

            for i, k in cKDTree(np.asarray([point_xyz[t] for t in tags])).query_pairs(hair):
                suspect(point_faces[tags[i]], point_faces[tags[k]])
        except Exception:
            return True
    samples: dict[int, np.ndarray] = {}
    for curve in curves:
        try:
            lo, hi = gmsh.model.getParametrizationBounds(1, curve)
            params = float(lo[0]) + np.array([0.25, 0.5, 0.75]) * (float(hi[0]) - float(lo[0]))
            samples[curve] = np.asarray(gmsh.model.getValue(1, curve, params.tolist()),
                                        dtype=float).reshape(-1, 3)
        except Exception:
            return True
        if not np.all(np.isfinite(samples[curve])):
            return True
    # One OCC projection per entity, of every probe near it.
    for curve, box in curve_boxes.items():
        probes = [point for point, xyz in point_xyz.items()
                  if curve not in points[point] and near(box, point_xyz[point])]
        if probes:
            rows = close(1, curve, np.asarray([point_xyz[p] for p in probes]))
            if rows is None:
                return True
            for k in rows:
                suspect(point_faces[probes[k]], curves[curve])
    for face, box in face_boxes.items():
        probes = [(point_faces[point], xyz) for point, xyz in point_xyz.items()
                  if face not in point_faces[point] and near(box, xyz)]
        probes += [(owners, q) for curve, owners in curves.items() if face not in owners
                   for q in samples[curve] if near(box, q)]
        if probes:
            rows = close(2, face, np.asarray([xyz for _owners, xyz in probes]))
            if rows is None:
                return True
            for k in rows:
                suspect(probes[k][0], [face])
    if len(suspects) > AUTO_CUT_MAX_CONTACT_PAIRS:
        return True
    return any(_glued_by_occ(a, b) for a, b in sorted(suspects))


def _glued_by_occ(a: int, b: int) -> bool:
    """Whether OCC's boolean glues faces ``a`` and ``b`` anywhere beyond the
    curves they share: a copy of the two (one copy, which keeps what they
    share) is fragmented, and it would unless each comes back as one face of
    its own with its area and as many curves and points as before, sharing
    no more of them than before. ``True`` when OCC cannot answer. Nothing of
    the trial is left."""
    keep = _entity_snapshot()

    def union(faces: list[int]) -> tuple[int, int]:
        boundary = [(2, tag) for tag in faces]
        return (len({abs(t) for _d, t in gmsh.model.getBoundary(boundary, combined=False, oriented=False)}),
                len({abs(t) for _d, t in gmsh.model.getBoundary(boundary, combined=False, oriented=False,
                                                                recursive=True)}))

    try:
        pair = [tag for _d, tag in gmsh.model.occ.copy([(2, a), (2, b)])]
        gmsh.model.occ.synchronize()
        before = [(gmsh.model.occ.getMass(2, tag), union([tag])) for tag in pair]
        shared = union(pair)
        _out, out_map = gmsh.model.occ.fragment([(2, pair[0])], [(2, pair[1])])
        gmsh.model.occ.synchronize()
        children = [[tag for dim, tag in entry if dim == 2] for entry in out_map]
        glued = (len(children) != 2 or any(len(entry) != 1 for entry in children)
                 or children[0] == children[1]
                 or union(sum(children, [])) != shared)
        if not glued:
            for (area, counts), (child,) in zip(before, children):
                if (union([child]) != counts
                        or not abs(gmsh.model.occ.getMass(2, child) - area) <= 1.0e-9 * max(abs(area), 1.0)):
                    glued = True
    except Exception:
        glued = True
    # A trial OCC cannot clean up away leaves the model dirty: that raises,
    # rather than letting a later cut mesh the trial's faces.
    _discard_new_entities(keep)
    return glued


def _loose_entities() -> tuple[set[int], set[int]]:
    """The curves and points that bound no face of the model."""
    faces = gmsh.model.getEntities(2)
    used_curves = {abs(tag) for _d, tag in gmsh.model.getBoundary(
        faces, combined=False, oriented=False, recursive=False)}
    used_points = {abs(tag) for _d, tag in gmsh.model.getBoundary(
        faces, combined=False, oriented=False, recursive=True)}
    return ({tag for _d, tag in gmsh.model.getEntities(1)} - used_curves,
            {tag for _d, tag in gmsh.model.getEntities(0)} - used_points)


def _shell_cut_applies(surfaces: list[int], planes: tuple[str, ...], tolerance: float,
                       boxes: Mapping[int, tuple[float, ...]]) -> bool:
    """Whether the faces can be cut as one shell (``_cut_as_one_shell``):
    every face box finite and the right way round, and no face lying in a
    cut plane (where the clipping box's own face would coincide with it)."""
    axes = [SYMMETRY_AXIS_FOR_PLANE[plane] for plane in planes]
    for surface in surfaces:
        box = boxes[surface]
        if not (np.all(np.isfinite(box)) and all(box[k] <= box[k + 3] for k in range(3))):
            return False
        if any(abs(box[axis]) <= tolerance and abs(box[axis + 3]) <= tolerance for axis in axes):
            return False
        if _lies_in_a_cut_plane(surface, axes, tolerance):
            return False
    return True


def _free_curves(faces: Iterable[int]) -> list[int]:
    """The curves bounding exactly one of ``faces``."""
    count: dict[int, int] = {}
    for _d, curve in gmsh.model.getBoundary([(2, face) for face in faces], combined=False,
                                            oriented=False):
        count[abs(curve)] = count.get(abs(curve), 0) + 1
    return sorted(curve for curve, uses in count.items() if uses == 1)


def _curve_samples(curve: int, count: int = 17) -> np.ndarray:
    """``count`` points along a curve's carrier, from a thousandth of its
    parameter range inside each end (at the very ends gmsh can return the
    topological vertex, which OCC may keep a tolerance away from the curve);
    raises when OCC gives none or a non-finite one."""
    lo, hi = gmsh.model.getParametrizationBounds(1, curve)
    inset = 1.0e-3 * (float(hi[0]) - float(lo[0]))
    params = np.linspace(float(lo[0]) + inset, float(hi[0]) - inset, count)
    points = np.asarray(gmsh.model.getValue(1, curve, params.tolist()), dtype=float).reshape(-1, 3)
    if not len(points) or not np.all(np.isfinite(points)):
        raise RuntimeError(f"OCC gave no points along curve {curve}")
    return points


def _curve_polyline(curves: Iterable[int], spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Segments joining evaluated points along each curve, ends included,
    at most ``spacing`` of curve length apart (so a segment strays from its
    arc by far less than ``spacing`` unless the curve bends tighter than
    that); ``occ_face_index``'s point-to-segment distances apply."""
    if not spacing > 0:
        raise ValueError("spacing must be positive")
    starts, ends = [], []
    for curve in curves:
        lo, hi = gmsh.model.getParametrizationBounds(1, curve)
        try:
            length = float(gmsh.model.occ.getMass(1, curve))
        except Exception:
            length = math.inf
        count = int(min(max(64, math.ceil(length / spacing) + 1), 4096)) if math.isfinite(length) else 4096
        params = np.linspace(float(lo[0]), float(hi[0]), count)
        xyz = np.asarray(gmsh.model.getValue(1, curve, params.tolist()), dtype=float).reshape(-1, 3)
        starts.append(xyz[:-1])
        ends.append(xyz[1:])
    if not starts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(starts), np.vstack(ends)


def _lies_along(points: np.ndarray, curves: Iterable[int], reach: float) -> bool:
    """Whether every point lies within ``reach`` of one of ``curves``: by
    OCC's projection, or -- for a curve OCC cannot project onto -- by a
    polyline of it whose points lie at most ``reach`` of length apart."""
    boxes = {curve: np.asarray(gmsh.model.getBoundingBox(1, curve), dtype=float) for curve in curves}
    polylines: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    open_rows = np.ones(len(points), dtype=bool)
    for curve, box in boxes.items():
        rows = np.flatnonzero(open_rows & np.all(points >= box[:3] - reach, axis=1)
                              & np.all(points <= box[3:] + reach, axis=1))
        if not len(rows):
            continue
        try:
            closest, _t = gmsh.model.getClosestPoint(1, curve, points[rows].ravel().tolist())
            gaps = np.linalg.norm(np.asarray(closest, dtype=float).reshape(-1, 3) - points[rows], axis=1)
            if len(gaps) != len(rows):
                raise RuntimeError("OCC projected some points only")
        except Exception:
            if curve not in polylines:
                polylines[curve] = _curve_polyline([curve], reach)
            gaps = occ_face_index._segment_distance(points[rows], *polylines[curve], reach)
        open_rows[rows[gaps <= reach]] = False
        if not open_rows.any():
            return True
    return not open_rows.any()


def _entity_snapshot() -> tuple[set[int], set[int], set[int], set[int]]:
    """The model's volumes, faces, curves and points, by tag (for
    ``_discard_new_entities``)."""
    return tuple({tag for _d, tag in gmsh.model.occ.getEntities(dim)}  # type: ignore[return-value]
                 for dim in (3, 2, 1, 0))


def _discard_new_entities(snapshot: tuple[set[int], set[int], set[int], set[int]]) -> None:
    """Remove every volume, face, curve and point not in ``snapshot``
    (``_entity_snapshot``): what a failed attempt left, loose curves and
    points included. Raises when OCC cannot."""
    gmsh.model.occ.synchronize()
    volumes = [(3, tag) for _d, tag in gmsh.model.occ.getEntities(3) if tag not in snapshot[0]]
    if volumes:
        gmsh.model.occ.remove(volumes, recursive=False)
    for dim, keep in ((2, snapshot[1]), (1, snapshot[2]), (0, snapshot[3])):
        doomed = [(dim, tag) for _d, tag in gmsh.model.occ.getEntities(dim) if tag not in keep]
        if doomed:
            gmsh.model.occ.remove(doomed, recursive=True)
    gmsh.model.occ.synchronize()
    left = [dim for dim, keep in ((3, snapshot[0]), (2, snapshot[1]), (1, snapshot[2]), (0, snapshot[3]))
            if {tag for _d, tag in gmsh.model.occ.getEntities(dim)} - keep]
    if left:
        raise RuntimeError(f"OCC could not remove what a failed cut left (dimensions {left})")


def _cut_as_one_shell(
    surfaces: list[int], lo: list[float], hi: list[float],
    parent_boxes: Mapping[int, tuple[float, ...]], planes: tuple[str, ...], *,
    tolerance: float, grid: int, face_index: occ_face_index.FaceIndex | None,
    parent_samples: Mapping[int, np.ndarray] | None,
    owners: Mapping[int, str] | None = None,
) -> tuple[dict[int, list[int]], set[tuple[int, int]], list[int], list[int]] | None:
    """Cut the faces as one shell: one OCC boolean, whatever the faces.

    Every face given to a boolean as its own argument is intersected with
    every other one -- tangent B-spline neighbours made that seconds on open
    shells -- while the faces of one argument are taken as already meeting
    only along their shared curves. So a copy of all faces (one copy, which
    keeps their shared curves) is wrapped in one volume, open or closed, and
    split by the clipping box in one ``fragment``.

    gmsh reports no face history for a volume's faces (``out_map`` lists
    volumes only, and the copies' tags are reused by pieces), so the pieces
    are told apart by geometry, and anything doubtful fails the attempt
    rather than being kept: a kept piece has no sample and no point along
    its curves below a hair (``1e-3`` of the tolerance) past a plane (OCC
    can leave an input unsplit beside its pieces; that is dropped); pieces of
    the box, pieces beyond a plane and pieces lying in it are removed. The
    rest is claimed by the parents it lies on (``_attribute_cut_faces``,
    the solid cut's evidence) and must cover every parent; no parent may
    keep more area than it had, no piece may be kept twice, and no
    curve may bound more pieces than such curves bounded faces before.

    A face the split loses (a periodic face OCC cannot split, found by the
    coverage check) is converted to rational B-splines in a second attempt,
    which converts no other face; its curves, no longer shared after the
    conversion, are glued back onto the pieces near it
    (``Geometry.OCCBooleanGlue`` full: they meet only along coincident
    curves), which must keep every piece and its area. The result must be as
    sealed as the model, to a hair: every curve bounding one kept piece lies
    in a cut plane or along a curve that bounded one face before, and no two
    such curves lie on each other (a crack). When anything is unproven the
    attempt leaves nothing behind (``_discard_new_entities``) and ``None``
    is returned (the originals are untouched). On success the originals are
    removed and the parentage, undecided claims, kept pieces and converted
    parents are returned.
    """
    axes = [SYMMETRY_AXIS_FOR_PLANE[plane] for plane in planes]
    snapshot = _entity_snapshot()
    keep_faces = snapshot[1]
    span = max(hi[k] - lo[k] for k in range(3))
    noise = 1.0e-9 * span
    hair = max(1.0e-3 * tolerance, 1.0e-12)
    try:
        free_before = _free_curves(surfaces)
        shared_before = _curve_uses(surfaces)
        areas = {surface: float(gmsh.model.occ.getMass(2, surface)) for surface in surfaces}
    except Exception:
        return None
    many_before = sum(1 for uses in shared_before.values() if uses > 2)
    convert: list[int] = []
    for _attempt in range(2):
        try:
            copied = [tag for _d, tag in gmsh.model.occ.copy([(2, surface) for surface in surfaces])]
            if len(copied) != len(surfaces):
                raise RuntimeError("OCC returned incomplete face copies")
            converted_boxes = []
            if convert:
                targets = [tag for surface, tag in zip(surfaces, copied) if surface in convert]
                gmsh.model.occ.convertToNURBS([(2, tag) for tag in targets])
                gmsh.model.occ.synchronize()
                converted_boxes = [np.asarray(gmsh.model.getBoundingBox(2, tag), dtype=float)
                                   for tag in targets]
            shell = gmsh.model.occ.addSurfaceLoop(copied, sewing=False)
            volume = gmsh.model.occ.addVolume([shell])
            box = gmsh.model.occ.addBox(lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
            gmsh.model.occ.synchronize()
            gmsh.model.occ.fragment([(3, volume)], [(3, box)])
            gmsh.model.occ.synchronize()
            gmsh.model.occ.remove(gmsh.model.occ.getEntities(3), recursive=False)
            gmsh.model.occ.synchronize()
            drop = []
            for _d, piece in gmsh.model.getEntities(2):
                if piece in keep_faces:
                    continue
                side = _shell_piece_side(piece, axes, lo, hi, noise, hair, grid)
                if side is None:
                    raise RuntimeError(f"OCC split left surface {piece} on no side of a plane")
                if not side:
                    drop.append(piece)
            if drop:
                gmsh.model.occ.remove([(2, piece) for piece in drop], recursive=True)
                gmsh.model.occ.synchronize()
            if converted_boxes:
                # Only the pieces near a converted face take part in the glue.
                near = [(2, tag) for _d, tag in gmsh.model.getEntities(2) if tag not in keep_faces
                        and any(np.all(np.asarray(gmsh.model.getBoundingBox(2, tag))[:3] <= cb[3:] + hair)
                                and np.all(cb[:3] <= np.asarray(gmsh.model.getBoundingBox(2, tag))[3:] + hair)
                                for cb in converted_boxes)]
                before = (len(near), sum(gmsh.model.occ.getMass(*item) for item in near))
                glue = gmsh.option.getNumber("Geometry.OCCBooleanGlue")
                gmsh.option.setNumber("Geometry.OCCBooleanGlue", 2)
                try:
                    out, _map = gmsh.model.occ.fragment(near, [])
                finally:
                    gmsh.option.setNumber("Geometry.OCCBooleanGlue", glue)
                gmsh.model.occ.synchronize()
                glued = [item for item in out if item[0] == 2]
                after = (len(glued), sum(gmsh.model.occ.getMass(*item) for item in glued))
                # Every piece kept (a dropped sliver is a dropped face) and the
                # area to OCC's quadrature of the re-made boundary curves,
                # which moves by up to 1e-4 here (the periodic test cylinder).
                if after[0] != before[0] or abs(after[1] - before[1]) > 1.0e-3 * max(before[1], 1.0):
                    raise RuntimeError(f"the glue after the B-spline conversion changed the pieces {before} -> {after}")
            remaining = sorted(tag for _d, tag in gmsh.model.getEntities(2) if tag not in keep_faces)
            # What the box left that bounds no face (its own curves and points).
            loose_curves, loose_points = _loose_entities()
            loose = ([(1, tag) for tag in sorted(loose_curves - snapshot[2])]
                     + [(0, tag) for tag in sorted(loose_points - snapshot[3])])
            if loose:
                gmsh.model.occ.remove(loose, recursive=False)
                gmsh.model.occ.synchronize()
            judge = _ClaimJudge({surface: surface for surface in surfaces}, tolerance=tolerance,
                                grid=grid, face_index=face_index)
            mapping, undecided, caps = _attribute_cut_faces(
                remaining, surfaces, parent_boxes, planes, tolerance=tolerance, judge=judge,
                owners=owners)
            if caps:
                raise RuntimeError(f"OCC split left surfaces {caps} in a cut plane")
            uncovered = _uncovered_cut_parents(
                mapping, {surface: surface for surface in surfaces}, planes,
                tolerance=tolerance, grid=grid, parent_samples=parent_samples)
            if uncovered:
                if convert:
                    raise RuntimeError(f"OCC shell cut lost retained portions of surfaces {uncovered}")
                _discard_new_entities(snapshot)
                convert = uncovered
                continue
            _check_shell_pieces(mapping, areas, hair)
            if sum(1 for uses in _curve_uses(remaining).values() if uses > 2) > many_before:
                raise RuntimeError("OCC shell cut made a curve bound more pieces than before")
            _check_shell_sealed(remaining, free_before, axes, hair, tolerance)
        except Exception:
            _discard_new_entities(snapshot)
            return None
        # Proven: the originals go with their own curves and points.
        gmsh.model.occ.remove([(2, surface) for surface in surfaces], recursive=True)
        gmsh.model.occ.synchronize()
        return mapping, undecided, remaining, convert
    return None


def _curve_uses(faces: Iterable[int]) -> dict[int, int]:
    """How many of ``faces`` each of their curves bounds."""
    uses: dict[int, int] = {}
    for _d, curve in gmsh.model.getBoundary([(2, face) for face in faces], combined=False,
                                            oriented=False):
        uses[abs(curve)] = uses.get(abs(curve), 0) + 1
    return uses


def _check_shell_pieces(mapping: Mapping[int, list[int]], areas: Mapping[int, float],
                        hair: float) -> None:
    """No parent keeps more area than it had, and no piece is kept twice
    (two pieces with the same area whose centroids lie within ``hair``);
    raises otherwise."""
    for parent, children in mapping.items():
        kept = sum(float(gmsh.model.occ.getMass(2, child)) for child in children)
        if kept > areas[parent] * (1.0 + 1.0e-6) + 1.0e-9:
            raise RuntimeError(f"OCC shell cut kept more of surface {parent} than it had")
    pieces = sorted({child for children in mapping.values() for child in children})
    shape = {piece: (float(gmsh.model.occ.getMass(2, piece)),
                     np.asarray(gmsh.model.occ.getCenterOfMass(2, piece), dtype=float)) for piece in pieces}
    for index, piece in enumerate(pieces):
        area, centre = shape[piece]
        for other in pieces[index + 1:]:
            if (abs(shape[other][0] - area) <= 1.0e-9 * max(area, 1.0)
                    and float(np.linalg.norm(shape[other][1] - centre)) <= hair):
                raise RuntimeError(f"OCC shell cut kept surfaces {piece} and {other} on each other")


def _check_shell_sealed(pieces: list[int], free_before: list[int], axes: list[int],
                        reach: float, tolerance: float) -> None:
    """Every curve bounding one piece is a piece of a curve that bounded one
    face before (along it within ``reach``, a hair) or a rim: in a cut plane
    within ``tolerance`` (OCC may keep a seam that close as the rim). No two
    curves that are not pieces of curves free before may lie on each other,
    within ``reach``: a crack along a curve two faces shared, wherever it
    runs, has two such sides. Points from just inside each end. Raises
    otherwise."""
    free = _free_curves(pieces)
    samples = {curve: _curve_samples(curve) for curve in free}
    old = {curve: _lies_along(points, free_before, reach) for curve, points in samples.items()}
    for curve, points in samples.items():
        if not (old[curve] or any(np.all(np.abs(points[:, axis]) <= tolerance) for axis in axes)):
            raise RuntimeError(f"OCC shell cut left curve {curve} open off the cut planes")
    # A degenerate curve (a pole: every point the same) is no side of a crack.
    new = [curve for curve in free if not old[curve]
           and float(np.max(np.ptp(samples[curve], axis=0))) > reach]
    boxes = {curve: np.asarray(gmsh.model.getBoundingBox(1, curve), dtype=float) for curve in new}
    for index, curve in enumerate(new):
        for other in new[index + 1:]:
            a, b = boxes[curve], boxes[other]
            if np.any(a[:3] > b[3:] + reach) or np.any(b[:3] > a[3:] + reach):
                continue
            if _lies_along(samples[curve][1:-1], [other], reach):
                raise RuntimeError(f"OCC shell cut left curves {curve} and {other} on each other")


def _shell_piece_side(piece: int, axes: list[int], lo: list[float], hi: list[float],
                      noise: float, hair: float, grid: int) -> bool | None:
    """Whether a face the one-shell split left is a kept piece.

    ``False`` for a piece of the clipping box (a plane on one of the box's
    faces); for a face with a sample or a point along its curves farther
    than ``hair`` past a plane (a piece beyond it, or an input OCC kept
    unsplit beside its pieces); for one lying in a plane. ``True`` for a
    face wholly on the kept side, its centroid above every plane. ``None``
    (doubt: the attempt fails) when the face cannot be sampled or its
    centroid sits on a plane it does not lie in."""
    centre = np.asarray(gmsh.model.occ.getCenterOfMass(2, piece), dtype=float)
    normal = _plane_unit_normal(piece)
    if normal is not None:
        for k in range(3):
            if abs(abs(normal[k]) - 1.0) <= 1.0e-9 and min(abs(centre[k] - lo[k]),
                                                          abs(centre[k] - hi[k])) <= noise:
                return False
    elif gmsh.model.getType(2, piece) == "Plane":
        return None
    box = gmsh.model.getBoundingBox(2, piece)
    reaching = [axis for axis in axes if box[axis] < -hair]
    if reaching:  # OCC's box holds the face: only then can a point of it lie past a plane
        try:
            samples = sample_occ_surface_points(piece, grid=grid)
            edges = [_curve_samples(abs(curve)) for _d, curve in gmsh.model.getBoundary(
                [(2, piece)], combined=False, oriented=False)]
        except Exception:
            return None
        if not len(samples) or not np.all(np.isfinite(samples)):
            return None
        points = np.vstack([samples, *edges]) if edges else samples
        if any(np.any(points[:, axis] < -hair) for axis in reaching):
            return False
    if any(centre[axis] < -noise for axis in axes):
        return False
    if all(centre[axis] > noise for axis in axes):
        return True
    return False if _lies_in_a_cut_plane(piece, axes, noise) else None


def _cut_occ_geometry_to_positive_side(
    planes: tuple[str, ...],
    *,
    bbox: tuple[float, float, float, float, float, float],
    tolerance: float,
    grid: int,
    triangle_model: _OccTriangleModel | None = None,
    parent_samples: Mapping[int, np.ndarray] | None = None,
    face_index: occ_face_index.FaceIndex | None = None,
    solid_cut: bool = True,
    shell_cut: bool = False,
    owners: Mapping[int, str] | None = None,
    report_route: bool = False,
) -> tuple[dict[int, list[int]], set[tuple[int, int]], dict[str, object]]:
    volumes = gmsh.model.getEntities(3)
    surfaces = [tag for _dim, tag in sorted(gmsh.model.getEntities(2))]
    # A model of solids is cut as its solids (stage 4b): OCC then intersects
    # the half-space with each solid, not every face with every other face
    # -- the face-against-face work made the face-by-face cut take seconds.
    # Anything else (open shells, a solid cut that fails) is cut as one shell
    # (``_cut_as_one_shell``: one boolean argument, stage 4c); the
    # face-by-face cut, every face its own argument, is the last resort.
    solid = (solid_cut and triangle_model is None and face_index is not None
             and _solid_cut_applies(volumes, surfaces, planes, tolerance))
    if volumes and not solid:
        gmsh.model.occ.remove(volumes, recursive=False)
        gmsh.model.occ.synchronize()
    parent_boxes = {tag: tuple(gmsh.model.getBoundingBox(2, tag)) for tag in surfaces}
    shell = (shell_cut and triangle_model is None and face_index is not None
             and _shell_cut_applies(surfaces, planes, tolerance, parent_boxes))
    inside: set[int] = set()
    outside: set[int] = set()
    cut_parents = surfaces
    axes = [SYMMETRY_AXIS_FOR_PLANE[plane] for plane in planes]
    if triangle_model is not None:
        # Triangle faces wholly on one side are kept or dropped whole.
        boxes = parent_boxes
        if any(not np.all(np.isfinite(box)) for box in boxes.values()):
            raise TriangleCutRefused("triangle surface model has invalid face bounds")
        outside = {tag for tag in surfaces if any(boxes[tag][axis + 3] < 0 for axis in axes)}
        inside = {tag for tag in surfaces if all(boxes[tag][axis] > 0 for axis in axes)}
        cut_parents = [tag for tag in surfaces if tag not in inside and tag not in outside]
    span = max(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2])
    pad = AUTO_CUT_BOX_PAD_REL * span + 1.0
    lo = [bbox[0] - pad, bbox[1] - pad, bbox[2] - pad]
    hi = [bbox[3] + pad, bbox[4] + pad, bbox[5] + pad]
    for plane in planes:
        lo[SYMMETRY_AXIS_FOR_PLANE[plane]] = 0.0
    # The cut deletes the originals; their parentage claims are checked
    # against these copies. The copies and the clipping box are temporary,
    # and must not outlive this call on any path -- a leftover copy would be
    # meshed as part of the model.
    copies: dict[int, int] = {}
    retry_copies: list[int] = []
    box: int | None = None
    cut_succeeded = False
    try:
        repaired: list[int] = []
        mapping: dict[int, list[int]] = {}
        undecided: set[tuple[int, int]] = set()
        disproved = 0
        remaining: list[int] = []
        cut_surfaces = cut_parents
        routes: list[str] = []
        result = None
        if solid:
            # The originals outlive the attempt, so they are the parents
            # (no copies needed unless it falls back).
            routes.append("solids")
            result = _cut_solids(
                volumes, lo, hi, surfaces, parent_boxes, planes, tolerance=tolerance, grid=grid,
                judge=_ClaimJudge({surface: surface for surface in surfaces}, tolerance=tolerance,
                                  grid=grid, face_index=face_index),
                parent_samples=parent_samples, owners=owners,
            )
            if result is None:
                # The originals are untouched: cut them another way, below.
                gmsh.model.occ.remove(volumes, recursive=False)
                gmsh.model.occ.synchronize()
        # Faces touching without shared topology need the face-by-face cut,
        # whose one boolean over every face glues them; a shell's faces are
        # taken as meeting only along their shared curves.
        if (result is None and shell
                and not _touches_without_sharing(surfaces, max(1.0e-3 * tolerance, 1.0e-12))):
            routes.append("shell")
            shell_result = _cut_as_one_shell(
                surfaces, lo, hi, parent_boxes, planes, tolerance=tolerance, grid=grid,
                face_index=face_index, parent_samples=parent_samples, owners=owners)
            if shell_result is not None:
                mapping, undecided, remaining, repaired = shell_result
                result = (mapping, undecided, remaining)
        if result is not None:
            mapping, undecided, remaining = result[0], result[1], result[2]
            cut_surfaces = []
        else:
            routes.append("faces")
            if triangle_model is None:
                for surface in surfaces:
                    copies[surface] = gmsh.model.occ.copy([(2, surface)])[0][1]
            elif cut_parents:
                copies = dict(zip(cut_parents, _copy_triangle_faces(cut_parents)))
            gmsh.model.occ.synchronize()
            if triangle_model is not None:
                _verify_triangle_copies(copies, triangle_model)
        attempt = 0
        while cut_surfaces:
            # A fresh judge each attempt: the retry's children reuse the tags
            # of the attempt-0 children it removed, so samples cached under
            # those tags would describe faces that no longer exist.
            judge = (_ClaimJudge(copies, tolerance=tolerance, grid=grid, face_index=face_index)
                     if triangle_model is None else None)
            box = gmsh.model.occ.addBox(
                lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            )
            gmsh.model.occ.synchronize()
            _out, out_map = gmsh.model.occ.intersect(
                [(2, surface) for surface in cut_surfaces],
                [(3, box)],
                removeObject=True,
                removeTool=True,
            )
            box = None
            retry_copies = []  # consumed; their tags can now name real children
            gmsh.model.occ.synchronize()
            mapping = {
                surface: [tag for dim, tag in (out_map[index] if index < len(out_map) else []) if dim == 2]
                for index, surface in enumerate(cut_parents)
            }
            copy_tags = set(copies.values())
            remaining = [
                tag for _dim, tag in sorted(gmsh.model.getEntities(2))
                if tag not in copy_tags and tag not in inside and tag not in outside
            ]
            mapping, undecided, disproved = _verify_cut_parentage(
                mapping, copies, remaining, tolerance=tolerance, grid=grid, judge=judge
            )
            uncovered = _uncovered_cut_parents(
                mapping, {parent: copies[parent] for parent in cut_parents}, planes,
                tolerance=tolerance, grid=grid,
                parent_samples=parent_samples if triangle_model is None else None,
            )
            if not uncovered:
                break
            if triangle_model is not None:
                # Standalone retry copies lose edge sharing with the untouched
                # inside faces, so the triangle path never retries.
                raise TriangleCutRefused(
                    f"OCC cut lost retained portions of surfaces {uncovered}")
            if attempt:
                raise RuntimeError(f"OCC cut lost retained portions of surfaces {uncovered}")
            attempt += 1
            # OCC can lose a periodic analytic face when its seam meets the
            # clipping plane. Converting that carrier to rational B-splines
            # avoids the periodic boolean path without approximating the
            # surface. Retry the whole boundary together to share cut edges;
            # adding a repaired face alone would leave a disconnected mesh.
            repaired = uncovered
            gmsh.model.occ.remove([(2, tag) for tag in remaining], recursive=True)
            retry_copies = [
                tag for _dim, tag in gmsh.model.occ.copy(
                    [(2, copies[parent]) for parent in cut_parents]
                )
            ]
            gmsh.model.occ.convertToNURBS([
                (2, retry_copies[index])
                for index, parent in enumerate(cut_parents) if parent in uncovered
            ])
            cut_surfaces = retry_copies

        if triangle_model is not None:
            expected = inside | set(remaining)
            _remove_temporary_geometry([*sorted(outside), *copies.values()], None)
            actual = {tag for _dim, tag in gmsh.model.getEntities(2)}
            if actual != expected:
                raise RuntimeError("OCC could not remove the discarded triangle faces")
            if _loose_entities() != (set(), set()):
                raise TriangleCutRefused("triangle cut left stray curves or points")
            remaining = sorted(actual)
            mapping = {surface: ([surface] if surface in inside else mapping.get(surface, []))
                       for surface in surfaces}
        route = ", then ".join(routes) or "faces"
        cut_succeeded = True
    finally:
        try:
            _remove_temporary_geometry([*copies.values(), *retry_copies], box)
        except Exception:
            # Raise a cleanup failure after a successful cut (leftover copies
            # would be meshed); never mask an exception already in flight.
            if cut_succeeded:
                raise
    stats = {
        "planes": list(planes),
        "half_space_box_step_units": [float(value) for value in lo + hi],
        "surfaces_before": len(surfaces),
        "surfaces_after": len(remaining),
        "surfaces_dropped": sum(not children for children in mapping.values()),
        "surfaces_split": sum(len(children) > 1 for children in mapping.values()),
        "residual_volumes": len(gmsh.model.getEntities(3)),
        "parentage_claims_disproved": disproved,
        "parentage_claims_undecided": len(undecided),
        **({"route": route} if report_route else {}),
    }
    if repaired:
        stats["coverage_repaired_parents"] = repaired
        stats["cut_boundary_vertices_aligned"] = _align_cut_boundary_vertices(
            remaining, planes, tolerance=tolerance,
            noise=64 * np.finfo(float).eps * max(span, 1.0),
        )
    return mapping, undecided, stats


@dataclass(frozen=True)
class CadMirrorCheck:
    """The one CAD mirror decision's result (``check_cad_mirror_planes``).

    ``verdicts`` are ``PlaneSymmetryVerdict.to_dict()`` reports, each with its
    ``quiet_residual_step_units``; ``face_index`` is the forward tessellation
    when one was built (the auto-cut's cut reuses it); ``stats`` are the fast
    check's per-plane counts.
    """

    samples: dict[int, np.ndarray]
    diagonal: float
    tolerance: float
    quiet_residual: float
    face_index: occ_face_index.FaceIndex | None
    verdicts: dict[str, dict[str, Any]]
    stats: dict[str, dict[str, int]]


def check_cad_mirror_planes(
    surfaces: Iterable[int],
    roles: Mapping[int, str],
    planes: Iterable[str],
    *,
    grid: int = DEFAULT_AUTO_CUT_GRID,
    tolerance_rel: float = DEFAULT_AUTO_CUT_TOLERANCE_REL,
    span_rel: float | None = None,
    fast_check: bool = True,
    feature_check: bool = True,
    role_boundaries: "_OccTriangleRoleBoundaries | None" = None,
    index_needed: bool = False,
    index_diagonal: float | None = None,
) -> CadMirrorCheck | None:
    """The one mirror decision for a model from CAD, per plane.

    Every caller that decides whether CAD geometry mirrors (the auto-cut, FEM
    region models) goes through here, so each gets the same rule: the CAD
    tolerance (``TOLERANCES["fitted"]``, ``tolerance_rel`` of the samples'
    diagonal) as mirror slack and as straddle span (``span_rel`` overrides the
    span, for replays of historical cuts only), the certified fast check, the
    one-sided small-feature check (R1) and the quiet residual each verdict
    carries (``CAD_MIRROR_NOTE_REL`` of the diagonal). ``roles`` names every
    surface's caller role. None when no surface can be sampled.

    ``fast_check=False`` is the exact-scan test oracle: every sample projected
    by OCC, distance and roles only, with no small-feature check (R1 needs the
    forward tessellation's normals). No production caller uses it; at the 1 %
    tolerance it accepts one-sided features the live check refuses.
    ``index_needed`` builds the forward tessellation even with no plane to
    test (the cut reuses it); ``index_diagonal`` sizes it (default: the
    surfaces' joint box).
    """
    surfaces = [int(surface) for surface in surfaces]
    planes = list(planes)
    trims: dict[int, Any] | None = None
    face_index: occ_face_index.FaceIndex | None = None
    # The general CAD path tessellates its faces for the mirror test first:
    # the trim polygons, once they match OCC's area for a face, also answer
    # the sampling's trim queries. Skipped when there is nothing to test and
    # the cut would not use it.
    if role_boundaries is None and fast_check and (planes or index_needed):
        if index_diagonal is None:
            boxes = np.asarray([gmsh.model.getBoundingBox(2, s) for s in surfaces], dtype=float)
            index_diagonal = float(np.linalg.norm(boxes[:, 3:].max(0) - boxes[:, :3].min(0)))
        face_index, trims = occ_face_index.build_face_index(
            surfaces, diagonal=index_diagonal, tolerance=AUTO_CUT_BAND_REL * index_diagonal,
            nudge_rel=AUTO_CUT_TRIM_NUDGE_REL, trims={},
        )
    sampled = {
        surface: _sample_occ_surface(surface, grid=grid, trims=trims) for surface in surfaces
    }
    samples = {surface: points for surface, (points, _uv) in sampled.items() if len(points)}
    if not samples:
        return None
    normals: dict[int, np.ndarray | None] | None = None
    if face_index is not None and feature_check and planes:
        normals = {}
        for surface in samples:
            uv = sampled[surface][1]
            if uv is None:
                normals[surface] = None
                continue
            try:
                values = np.asarray(gmsh.model.getNormal(surface, uv.ravel().tolist()),
                                    dtype=float).reshape(-1, 3)
            except Exception:
                normals[surface] = None
                continue
            lengths = np.linalg.norm(values, axis=1)
            values = values / np.where(lengths > 0, lengths, 1.0)[:, None]
            values[~(lengths > 0)] = np.nan
            normals[surface] = values
    bboxes = {
        surface: tuple(float(value) for value in gmsh.model.getBoundingBox(2, surface))
        for surface in samples
    }
    stacked = np.concatenate(list(samples.values()))
    diagonal = float(np.linalg.norm(np.max(stacked, axis=0) - np.min(stacked, axis=0)))
    tolerance = replace(TOLERANCES["fitted"], relative=tolerance_rel).resolve(diagonal)
    quiet_residual = CAD_MIRROR_NOTE_REL * diagonal
    span = tolerance if span_rel is None else float(span_rel) * diagonal
    options: dict[str, Any] = dict(samples=samples, roles=dict(roles), bboxes=bboxes,
                                   tolerance=tolerance, span_tolerance=span)
    if role_boundaries is not None:
        options["_role_boundaries"] = role_boundaries
    if face_index is not None and planes:
        options["_face_index"] = face_index
        if normals is not None:
            options["_normals"] = normals
            options["_feature_edges"] = _FeatureEdges(
                samples, diagonal=diagonal, tolerance=float(tolerance), quiet=quiet_residual,
                roles=roles)
    verdicts: dict[str, dict[str, Any]] = {}
    oracle: dict[str, dict[str, int]] = {}
    for plane in planes:
        stats: dict[str, int] = {}
        verdict = evaluate_occ_plane_symmetry(plane, **options, _stats=stats)
        # Up to which residual the verdict is exact enough to pass quietly:
        # an accepted plane measured above it passed only because of the CAD
        # slack, and WG says so (with the measured residual). A replay of a
        # historical file cut strips this key (WG ``file_cut``).
        verdicts[plane] = {**verdict.to_dict(), "quiet_residual_step_units": quiet_residual}
        if stats:
            oracle[plane] = stats
    return CadMirrorCheck(samples, diagonal, float(tolerance), quiet_residual, face_index,
                          verdicts, oracle)


def auto_cut_occ_geometry(
    groups: Iterable[OccSurfaceGroup],
    *,
    grid: int = DEFAULT_AUTO_CUT_GRID,
    tolerance_rel: float = DEFAULT_AUTO_CUT_TOLERANCE_REL,
    span_rel: float | None = None,
    planes: Iterable[str] | None = None,
    triangle_surface_mesh: bool = False,
    known_verdicts: Mapping[str, Mapping[str, Any]] | None = None,
    fast_check: bool = True,
    feature_check: bool = True,
    solid_cut: bool = True,
    shell_cut: bool = False,
) -> OccAutoCutResult:
    """Mirror-test explicit caller groups and open-cut all accepted planes.

    Group names and roles are never interpreted. Every selected surface must
    occur exactly once so role symmetry cannot silently use a default role.

    ``planes`` restricts the candidate set. It exists because cutting a plane
    the caller's solver cannot mirror is worse than not cutting at all: the
    geometry is physically halved here and refused several stages later, with
    nothing in between able to tell that the domain no longer matches the
    model. A caller that supports only x0 and y0 says so.

    ``triangle_surface_mesh`` identifies a model built as one OCC face per
    input triangle. Its straight, nonintersecting facets are checked before
    the cut. The general CAD path is used unless the caller opts in.

    ``known_verdicts`` are verdicts (``to_dict`` form) the caller already has
    for this very geometry -- the same model, placed and healed the same way
    -- keyed by plane; those planes are not tested again.

    ``solid_cut`` (with ``fast_check``) cuts a model of solids as its solids
    -- the same faces, but renumbered, so the mesh is not byte-identical to
    the face-by-face cut's; ``False`` keeps the face-by-face cut.
    ``shell_cut=True`` (with ``fast_check``) cuts what is not cut as solids (open
    shells, a solid cut that fails) as one shell, in one boolean whose only
    argument wraps all faces; a face that split loses (a periodic face) is
    converted to B-splines alone and glued back. The same kept faces as the
    face-by-face cut, renumbered (and that face as a B-spline, as the
    face-by-face cut's retry makes it), so not byte-identical; the default
    ``False`` keeps the face-by-face cut there, so a caller that does not ask
    builds what it built before. Faces that touch without shared
    topology always take the face-by-face cut, which glues them.

    The mirror decision is :func:`check_cad_mirror_planes` (the one CAD
    rule; ``tolerance_rel`` and ``span_rel`` as there). ``fast_check`` (the
    default on the general CAD path) decides most mirror samples from a
    forward tessellation of the faces (``occ_face_index``) and leaves the rest
    to OCC's exact projection; ``False`` is the exact-scan test oracle, which
    projects every sample with OCC and has no small-feature check, so no
    production caller uses it. ``feature_check`` (with ``fast_check``) adds
    the one-sided small-feature check: mirrored samples must land on faces
    facing the same way, and sharp edges on edges.

    A cut that fails raises ``RuntimeError`` with ``accepted_planes`` (the
    planes the mirror test accepted and the cut was for) and ``report``.
    """
    groups = tuple(groups)
    if not groups:
        raise ValueError("at least one OCC surface group is required")
    candidate_planes = (
        tuple(SYMMETRY_AXIS_FOR_PLANE)
        if planes is None
        else tuple(dict.fromkeys(str(plane) for plane in planes))
    )
    unknown = [plane for plane in candidate_planes if plane not in SYMMETRY_AXIS_FOR_PLANE]
    if unknown:
        raise ValueError(f"unknown symmetry planes: {unknown}")
    roles: dict[int, str] = {}
    for group in groups:
        for surface in group.selector.surface_tags:
            if surface in roles:
                raise ValueError(f"surface {surface} occurs in more than one group")
            roles[surface] = group.role.name
    surfaces = list(roles)
    # The cut below intersects EVERY surface in the model, so a surface no
    # group names would be halved without ever having been mirror-tested, and
    # would then be missing from every returned group.
    unselected = sorted(
        {int(tag) for _dim, tag in gmsh.model.getEntities(2)}.difference(roles)
    )
    if unselected:
        raise ValueError(
            "auto-cut needs every model surface in a group (the cut halves them all); "
            f"surfaces in no group: {unselected[:12]}"
            + (" and more" if len(unselected) > 12 else "")
        )
    triangle_model = _triangle_model(surfaces) if triangle_surface_mesh else None
    role_boundaries = (_OccTriangleRoleBoundaries(triangle_model, roles)
                       if triangle_model is not None else None)
    known = {str(plane): dict(verdict) for plane, verdict in (known_verdicts or {}).items()}
    untested = [plane for plane in candidate_planes if plane not in known]
    may_cut_solids = (solid_cut or shell_cut) and any(
        known[plane].get("accepted") for plane in candidate_planes if plane in known)
    box = gmsh.model.getBoundingBox(-1, -1)
    check = check_cad_mirror_planes(
        surfaces, roles, untested, grid=grid, tolerance_rel=tolerance_rel, span_rel=span_rel,
        fast_check=fast_check, feature_check=feature_check, role_boundaries=role_boundaries,
        index_needed=may_cut_solids,
        index_diagonal=float(np.linalg.norm(np.asarray(box[3:]) - np.asarray(box[:3]))),
    )
    if check is None:
        report = {
            "mode": "auto-cut",
            "cut_planes": [],
            "note": "no sampleable selected surfaces; auto reduction skipped",
        }
        return OccAutoCutResult((), groups, {}, report)
    samples, face_index, diagonal = check.samples, check.face_index, check.diagonal
    tolerance = check.tolerance
    cut_band = AUTO_CUT_BAND_REL * diagonal
    oracle = check.stats
    plane_reports = {
        plane: known[plane] if plane in known else check.verdicts[plane]
        for plane in candidate_planes
    }
    accepted_planes = tuple(
        plane for plane in candidate_planes if plane_reports[plane].get("accepted")
    )
    report: dict[str, object] = {
        "mode": "auto-cut",
        "candidate_planes": list(candidate_planes),
        "tolerance_rel": float(tolerance_rel),
        "tolerance_step_units": float(tolerance),
        "cut_band_step_units": float(cut_band),
        "model_diagonal_step_units": diagonal,
        "sample_grid": int(grid),
        **({"reused_verdict_planes": [p for p in candidate_planes if p in known]} if known else {}),
        "sampled_surfaces": len(samples),
        "sample_points": int(sum(len(points) for points in samples.values())),
        "planes": plane_reports,
        "cut_planes": list(accepted_planes),
        **({"mirror_check_points": oracle} if oracle else {}),
    }
    if not accepted_planes:
        report["cut"] = None
        return OccAutoCutResult((), groups, {}, report)
    try:
        return _cut_accepted_planes(
            groups, accepted_planes, report, tolerance=cut_band, grid=grid,
            triangle_model=triangle_model, parent_samples=samples, face_index=face_index,
            solid_cut=solid_cut, shell_cut=shell_cut, fast_check=fast_check,
        )
    except RuntimeError as exc:
        # The caller learns which planes the refused cut was for, and what the
        # mirror test found, without testing again.
        exc.accepted_planes = accepted_planes  # type: ignore[attr-defined]
        exc.report = report  # type: ignore[attr-defined]
        raise


def _cut_accepted_planes(
    groups: tuple[OccSurfaceGroup, ...],
    accepted_planes: tuple[str, ...],
    report: dict[str, object],
    *,
    tolerance: float,
    grid: int,
    triangle_model: Any,
    parent_samples: Mapping[int, np.ndarray] | None = None,
    face_index: occ_face_index.FaceIndex | None = None,
    solid_cut: bool = True,
    shell_cut: bool = False,
    fast_check: bool = False,
) -> OccAutoCutResult:
    model_bbox = tuple(float(value) for value in gmsh.model.getBoundingBox(-1, -1))
    cut_options: dict[str, Any] = dict(bbox=model_bbox, tolerance=tolerance, grid=grid)
    owners = {
        int(surface): group.name
        for group in groups
        for surface in group.selector.surface_tags
    }
    if triangle_model is None and fast_check:
        cut_options["report_route"] = True
    if face_index is not None:
        cut_options["face_index"] = face_index
        cut_options["solid_cut"] = solid_cut
        cut_options["shell_cut"] = shell_cut
        cut_options["owners"] = owners
    if triangle_model is not None:
        cut_options["triangle_model"] = triangle_model
    if parent_samples is not None:
        cut_options["parent_samples"] = parent_samples
    parentage, undecided, cut_stats = _cut_occ_geometry_to_positive_side(
        accepted_planes, **cut_options
    )
    # A claim the geometry could not decide is harmless inside one group, but
    # it must not hand a surface to a second group -- not even one of the same
    # role, since two sources share a role and are still two sources.
    claimants: dict[int, set[str]] = {}
    for parent, children in parentage.items():
        for child in children:
            claimants.setdefault(child, set()).add(owners.get(parent, ""))
    for parent, child in sorted(undecided):
        if len(claimants[child]) > 1:
            raise RuntimeError(
                f"OCC cut reports surface {child} as a piece of surface {parent} "
                f"(group {owners.get(parent, '')!r}), which the geometry cannot confirm, "
                f"while other groups also claim it: {sorted(claimants[child])}"
            )
    remapped_groups = tuple(
        OccSurfaceGroup(
            group.name,
            OccSurfaceSelector(remap_surface_tags(group.selector.surface_tags, parentage)),
            group.role,
        )
        for group in groups
    )
    report["cut"] = cut_stats
    return OccAutoCutResult(accepted_planes, remapped_groups, parentage, report)
