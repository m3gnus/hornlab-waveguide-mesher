"""Shared array operations for generated and imported mesh repair."""

from __future__ import annotations

import numpy as np

from .edges import build_edge_table

WELD_TOLERANCE_MM = 5.0e-3  # 5 micrometres; closes near-duplicate patch nodes
DEGENERATE_MIN_QUALITY = 1.0e-4  # drops needle slivers that make dense solves singular


def _remove_degenerate_triangles(
    points: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    *,
    eps: float = 1e-18,
    min_quality: float = 0.0,
    preserve_empty: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop zero-area triangles and, optionally, needle slivers.

    ``min_quality`` is a scale-invariant shape threshold: a triangle whose area
    falls below ``min_quality * longest_edge**2`` is removed. Fine OCC meshes
    carry micrometre-wide needles bridging near-duplicate patch-boundary nodes
    whose quadrature-degenerate rows make the dense metal-bem solve singular
    (LAPACK info > 0).
    """
    if preserve_empty and len(triangles) == 0:
        return triangles, tags, 0
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]
    area2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    keep = area2 > eps
    if min_quality > 0.0:
        longest_sq = np.maximum(
            np.maximum(
                np.sum((p1 - p0) ** 2, axis=1),
                np.sum((p2 - p1) ** 2, axis=1),
            ),
            np.sum((p0 - p2) ** 2, axis=1),
        )
        keep &= (0.5 * area2) > (min_quality * longest_sq)
    return triangles[keep], tags[keep], int(np.count_nonzero(~keep))


def _is_needle(corners: np.ndarray, min_quality: float) -> bool:
    _, _, removed = _remove_degenerate_triangles(
        corners, np.asarray([[0, 1, 2]]), np.zeros(1), min_quality=min_quality
    )
    return bool(removed)


def _flip_needles(
    points: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    *,
    min_quality: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip the long edge of each needle into its neighbour.

    Deleting a needle A-B-C, with C almost on the long edge A-B, opens a hole:
    the neighbour across A-B no longer meets the two edges A-C and C-B.
    Splitting that neighbour at C instead closes the surface and moves no
    vertex. Both halves take the neighbour's tag. A needle is left for the
    caller to delete when it has no single neighbour across its long edge, when
    that neighbour stays a needle, or when a half would fold back against it.
    """
    # Collapsed rows (welding makes them) are no neighbour to anything.
    distinct = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 2] != triangles[:, 0])
    )
    triangles, tags = triangles[distinct].copy(), tags[distinct].copy()

    def normal(row):
        p, q, r = points[row]
        return np.cross(q - p, r - p)

    while True:
        _, kept, removed = _remove_degenerate_triangles(
            points, triangles, np.arange(len(triangles)), min_quality=min_quality
        )
        flips = 0
        for needle in np.setdiff1d(np.arange(len(triangles)), kept).tolist():
            corners = triangles[needle]
            # An earlier flip in this pass may have replaced this row.
            if not _is_needle(points[corners], min_quality):
                continue
            a, b, c = max(
                (np.roll(corners, -k).tolist() for k in range(3)),
                key=lambda t: float(np.sum((points[t[1]] - points[t[0]]) ** 2)),
            )
            across = np.flatnonzero(
                (triangles == a).any(axis=1) & (triangles == b).any(axis=1)
            )
            across = across[across != needle]
            if len(across) != 1 or c in triangles[across[0]]:
                continue
            other = int(across[0])
            row = triangles[other].copy()
            # A needle's own normal is no guide to which way the surface faces;
            # a later pass can use this neighbour once it has been flipped.
            if _is_needle(points[row], min_quality):
                continue
            halves = np.where(row == a, c, row), np.where(row == b, c, row)
            facing = normal(row)
            if any(normal(half) @ facing <= 0.0 for half in halves):
                continue
            triangles[needle], triangles[other] = halves
            tags[needle] = tags[other]
            flips += 1
        # Each useful pass leaves fewer needles; stop when one does not.
        remaining = _remove_degenerate_triangles(
            points, triangles, np.arange(len(triangles)), min_quality=min_quality
        )[2]
        if not flips or not remaining or remaining >= removed:
            return triangles, tags


def _edge_keys(triangles: np.ndarray, *, uses: str) -> set[tuple[int, int]]:
    table = build_edge_table(triangles, drop_degenerate=True)
    mask = table.count == 1 if uses == "free" else table.count > 2
    return set(zip(table.lo[mask].tolist(), table.hi[mask].tolist()))


def _remove_degenerate_triangles_closed(
    points: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    *,
    min_quality: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop degenerate triangles without opening a surface that was closed.

    The plain removal stands whenever it opens no new edge, so meshes it
    already handled are returned unchanged.
    """
    kept, kept_tags, removed = _remove_degenerate_triangles(
        points, triangles, tags, min_quality=min_quality
    )
    if not removed:
        return kept, kept_tags, removed
    free = _edge_keys(triangles, uses="free")
    opened = _edge_keys(kept, uses="free") - free
    if not opened:
        return kept, kept_tags, removed
    flipped, flipped_tags = _flip_needles(
        points, triangles, tags, min_quality=min_quality
    )
    closed, closed_tags, closed_removed = _remove_degenerate_triangles(
        points, flipped, flipped_tags, min_quality=min_quality
    )
    if len(_edge_keys(closed, uses="free") - free) >= len(opened) or (
        _edge_keys(closed, uses="shared") - _edge_keys(triangles, uses="shared")
    ):
        return kept, kept_tags, removed
    return closed, closed_tags, closed_removed


_WELD_FORWARD_NEIGHBOR_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


def _weld_near_duplicate_vertices(
    points: np.ndarray,
    triangles: np.ndarray,
    *,
    tol_mm: float = WELD_TOLERANCE_MM,
    merge_when_unordered: bool = False,
) -> np.ndarray:
    """Remap triangle indices so vertices closer than ``tol_mm`` coincide.

    Uses a spatial hash with cells of the weld tolerance; clusters merge to
    the lowest vertex index. Orphaned duplicate vertices become unused and
    are dropped by the final compaction. Returns the remapped triangles.

    STEP repair historically requires ``distance <= tolerance``; the
    generated-mesh path rejects only ``distance > tolerance``. The option
    preserves that distinction when NaN makes the comparison unordered.
    """

    if len(points) == 0 or len(triangles) == 0:
        return triangles
    cells = np.floor(points / tol_mm).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, key in enumerate(map(tuple, cells)):
        buckets.setdefault(key, []).append(index)

    parent = np.arange(len(points))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    tol_sq = tol_mm * tol_mm

    def merge_if_close(i: int, j: int) -> None:
        delta = points[j] - points[i]
        distance_sq = float(delta @ delta)
        if not (distance_sq <= tol_sq or (merge_when_unordered and not distance_sq > tol_sq)):
            return
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for key, indices in buckets.items():
        for position, i in enumerate(indices):
            for j in indices[position + 1 :]:
                merge_if_close(i, j)
        # Visit each pair of neighboring cells once. The old all-neighbor
        # traversal visited every pair from both cells and discarded half of
        # the candidates by vertex index.
        for dx, dy, dz in _WELD_FORWARD_NEIGHBOR_OFFSETS:
            others = buckets.get((key[0] + dx, key[1] + dy, key[2] + dz))
            if others is None:
                continue
            for i in indices:
                for j in others:
                    merge_if_close(i, j)

    roots = np.fromiter(
        (find(i) for i in range(len(points))), dtype=np.int64, count=len(points)
    )
    if np.array_equal(roots, np.arange(len(points))):
        return triangles
    return roots[triangles]


def _compact_unused_vertices(
    points: np.ndarray,
    triangles: np.ndarray,
    *,
    preserve_empty: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop unreferenced vertices and renumber triangles to the survivors."""
    if preserve_empty and len(triangles) == 0:
        return points, triangles
    used = np.unique(triangles)
    if len(used) == len(points):
        return points, triangles
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return points[used], remap[triangles]
