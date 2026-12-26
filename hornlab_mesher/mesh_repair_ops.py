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


def _vertex_rows(triangles: np.ndarray) -> dict[int, set[int]]:
    """Index the incident triangle rows so each repair only visits its neighbours."""
    rows_of: dict[int, set[int]] = {}
    for index, row in enumerate(triangles.tolist()):
        for vertex in row:
            rows_of.setdefault(vertex, set()).add(index)
    return rows_of


def _flip_needles(
    points: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    *,
    min_quality: float,
) -> tuple[np.ndarray, np.ndarray, dict[int, set[int]]]:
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

    rows_of: dict[int, set[int]] = {}

    def normal(row):
        p, q, r = points[row]
        return np.cross(q - p, r - p)

    while True:
        _, kept, removed = _remove_degenerate_triangles(
            points, triangles, np.arange(len(triangles)), min_quality=min_quality
        )
        if not removed:
            return triangles, tags, rows_of
        if not rows_of:
            rows_of = _vertex_rows(triangles)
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
            across = (rows_of[a] & rows_of[b]) - {needle}
            if len(across) != 1:
                continue
            other = across.pop()
            if c in triangles[other]:
                continue
            row = triangles[other].copy()
            # A needle's own normal is no guide to which way the surface faces;
            # a later pass can use this neighbour once it has been flipped.
            if _is_needle(points[row], min_quality):
                continue
            halves = np.where(row == a, c, row), np.where(row == b, c, row)
            facing = normal(row)
            if any(normal(half) @ facing <= 0.0 for half in halves):
                continue
            # The first half loses a and gains the opposite vertex. The
            # second loses b and gains c. Keep the index live for chains.
            rows_of[a].remove(needle)
            rows_of[b].remove(other)
            rows_of[c].add(other)
            for vertex in row.tolist():
                if vertex not in (a, b):
                    rows_of[vertex].add(needle)
            triangles[needle], triangles[other] = halves
            tags[needle] = tags[other]
            flips += 1
        # Each useful pass leaves fewer needles; stop when one does not.
        remaining = _remove_degenerate_triangles(
            points, triangles, np.arange(len(triangles)), min_quality=min_quality
        )[2]
        if not flips or not remaining or remaining >= removed:
            return triangles, tags, rows_of


def _collapse_needles(
    points: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    *,
    min_quality: float,
    rows_of: dict[int, set[int]] | None = None,
    on_plane: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge the two ends of the shortest edge of each needle no flip repaired.

    The needle and the triangle across that edge disappear and their other
    neighbours close up. A vertex moves only when the surface it leaves stays
    within the needle's own allowed thickness and no triangle turns over. A
    vertex on an open border (a symmetry plane) or between two tags moves only
    along that line, and only where the line runs straight on. Also returns the
    vertex each vertex now stands for.
    """
    triangles, tags = triangles.copy(), tags.copy()
    moved_to = np.arange(len(points))
    alive = np.ones(len(triangles), dtype=bool)
    if not rows_of:
        rows_of = _vertex_rows(triangles)
    moves: list[tuple[int, int]] = []

    def line_neighbours(vertex):
        """Vertices joined to this one by a border or tag line, or None if unsafe."""
        around: dict[int, list[int]] = {}
        for index in rows_of[vertex]:
            for other in triangles[index].tolist():
                if other != vertex:
                    around.setdefault(other, []).append(index)
        if any(len(uses) > 2 for uses in around.values()):
            return None
        return [
            other for other, uses in around.items()
            if len(uses) == 1 or np.any(tags[uses[0]] != tags[uses[1]])
        ]

    def may_merge(gone, kept, allowed):
        # A corner belongs to both cuts. Keep every plane it lies on,
        # even if the offset passes the straight-line tolerance below.
        if on_plane is not None and np.any(on_plane[gone] & ~on_plane[kept]):
            return False
        on_line = line_neighbours(gone)
        if on_line is None:
            return False
        if on_line:
            if len(on_line) != 2 or kept not in on_line:
                return False
            onward = on_line[0] if on_line[1] == kept else on_line[1]
            along = points[onward] - points[kept]
            offset = points[gone] - points[kept]
            length_sq = float(along @ along)
            position = float(offset @ along)
            if not 0.0 <= position <= length_sq or length_sq == 0.0:
                return False
            if np.linalg.norm(offset - along * (position / length_sq)) > allowed:
                return False
        shared = rows_of[gone] & rows_of[kept]
        # Any other common neighbour would leave two sheets sharing one edge.
        opposite = {v for i in shared for v in triangles[i].tolist()} - {gone, kept}
        common = (
            {v for i in rows_of[gone] for v in triangles[i].tolist()}
            & {v for i in rows_of[kept] for v in triangles[i].tolist()}
        ) - {gone, kept}
        if len(opposite) != len(shared) or common != opposite:
            return False
        for index in rows_of[gone] - shared:
            before = points[triangles[index]]
            after = points[np.where(triangles[index] == gone, kept, triangles[index])]
            if _is_needle(before, min_quality):
                # Its normal says nothing, so it must not become a real triangle.
                if not _is_needle(after, min_quality):
                    return False
                continue
            normal = np.cross(before[1] - before[0], before[2] - before[0])
            turned = np.cross(after[1] - after[0], after[2] - after[0])
            if _is_needle(after, min_quality) or normal @ turned <= 0.0:
                return False
            height = abs((points[kept] - before[0]) @ normal) / np.linalg.norm(normal)
            if height > allowed:
                return False
        return True

    _, kept_rows, _ = _remove_degenerate_triangles(
        points, triangles, np.arange(len(triangles)), min_quality=min_quality
    )
    pending = np.setdiff1d(np.arange(len(triangles)), kept_rows).tolist()
    progress = True
    while progress:
        progress = False
        for needle in pending:
            if not alive[needle]:
                continue
            corners = triangles[needle].tolist()
            edges = sorted(
                (float(np.linalg.norm(points[a] - points[b])), a, b)
                for a, b in zip(corners, corners[1:] + corners[:1])
            )
            # The needle's thickness at the size limit: its area over half its length.
            allowed = 2.0 * min_quality * edges[-1][0]
            _, a, b = edges[0]
            for gone, kept in ((max(a, b), min(a, b)), (min(a, b), max(a, b))):
                if not may_merge(gone, kept, allowed):
                    continue
                shared = rows_of[gone] & rows_of[kept]
                for index in shared:
                    alive[index] = False
                    for vertex in triangles[index].tolist():
                        rows_of[vertex].discard(index)
                for index in rows_of.pop(gone):
                    triangles[index][triangles[index] == gone] = kept
                    rows_of[kept].add(index)
                moves.append((gone, kept))
                progress = True
                break
    # Resolve chains in reverse order, once per merge instead of scanning
    # every mesh vertex for every merge.
    for gone, kept in reversed(moves):
        moved_to[gone] = moved_to[kept]
    return triangles[alive], tags[alive], moved_to


def _edge_keys(triangles: np.ndarray, *, uses: str) -> set[tuple[int, int]]:
    table = build_edge_table(triangles, drop_degenerate=True)
    mask = table.count == 1 if uses == "free" else table.count > 2
    return set(zip(table.lo[mask].tolist(), table.hi[mask].tolist()))


def _duplicate_faces(triangles: np.ndarray) -> dict[tuple[int, int, int], int]:
    """Count repeated faces independent of winding and starting corner."""
    faces, counts = np.unique(np.sort(triangles, axis=1), axis=0, return_counts=True)
    repeated = counts > 1
    return dict(zip(map(tuple, faces[repeated].tolist()), counts[repeated].tolist()))


def _moved_edges(
    edges: set[tuple[int, int]], moved_to: np.ndarray
) -> set[tuple[int, int]]:
    ends = ((int(moved_to[a]), int(moved_to[b])) for a, b in edges)
    return {(min(a, b), max(a, b)) for a, b in ends}


def _opened_edges(
    points: np.ndarray,
    triangles: np.ndarray,
    kept: np.ndarray,
    *,
    min_quality: float,
    on_plane: np.ndarray | None,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Return new holes and the allowed border, including harmless trims.

    Removing needles that reach an open border only trims that border, by less
    than their thickness, so it opens nothing. The exception is a needle whose
    border edge lies on a symmetry plane and whose third corner does not
    (``on_plane`` marks the vertices): without it the border leaves the plane.
    """
    free = _edge_keys(triangles, uses="free")
    opened = _edge_keys(kept, uses="free") - free
    if not opened or not free:
        return opened, free
    _, kept_rows, _ = _remove_degenerate_triangles(
        points, triangles, np.arange(len(triangles)), min_quality=min_quality
    )
    dropped = np.setdiff1d(np.arange(len(triangles)), kept_rows)
    needles = [row for row in triangles[dropped].tolist() if len(set(row)) == 3]
    edges = [
        {(min(a, b), max(a, b)) for a, b in zip(row, row[1:] + row[:1])}
        for row in needles
    ]
    trimmed: set[tuple[int, int]] = set()
    reached = set(free)
    remaining = []
    for row, sides in zip(needles, edges):
        if on_plane is not None:
            common = on_plane[row].all(axis=0)
            if any(np.any(on_plane[a] & on_plane[b] & ~common) for a, b in sides & free):
                # Even the other free edge of a corner needle must not
                # allow the border to leave the first edge's plane.
                continue
        remaining.append(sides)
    while True:
        touching = [sides for sides in remaining if sides & reached]
        if not touching:
            return opened - trimmed, free | (opened & trimmed)
        remaining = [sides for sides in remaining if not sides & reached]
        for sides in touching:
            trimmed |= sides
            reached |= sides


def _remove_degenerate_triangles_closed(
    points: np.ndarray,
    triangles: np.ndarray,
    tags: np.ndarray,
    *,
    min_quality: float,
    on_plane: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop degenerate triangles without opening a surface that was closed.

    The plain removal stands whenever it opens no new edge, so meshes it
    already handled are returned unchanged. Otherwise each needle is flipped
    into its neighbour, and where a flip cannot close the surface its short
    edge is merged. ``on_plane`` has one row per vertex and one column per
    symmetry plane, so a cut border stays on its own plane.
    """
    kept, kept_tags, removed = _remove_degenerate_triangles(
        points, triangles, tags, min_quality=min_quality
    )
    if not removed:
        return kept, kept_tags, removed
    opened, free = _opened_edges(
        points, triangles, kept, min_quality=min_quality, on_plane=on_plane
    )
    if not opened:
        return kept, kept_tags, removed
    shared = _edge_keys(triangles, uses="shared")
    flipped, flipped_tags, rows_of = _flip_needles(
        points, triangles, tags, min_quality=min_quality
    )
    closed, closed_tags, _ = _remove_degenerate_triangles(
        points, flipped, flipped_tags, min_quality=min_quality
    )
    still_open = len(_edge_keys(closed, uses="free") - free)
    if still_open:
        merged, merged_tags, moved_to = _collapse_needles(
            points, flipped, flipped_tags, min_quality=min_quality, rows_of=rows_of,
            on_plane=on_plane,
        )
        # A merge can bring a neighbour within reach of a flip.
        del rows_of
        merged, merged_tags, _ = _flip_needles(
            points, merged, merged_tags, min_quality=min_quality
        )
        merged, merged_tags, _ = _remove_degenerate_triangles(
            points, merged, merged_tags, min_quality=min_quality
        )
        border = _moved_edges(free, moved_to)
        if len(_edge_keys(merged, uses="free") - border) < still_open:
            closed, closed_tags = merged, merged_tags
            free = border
            shared = _moved_edges(shared, moved_to)
    if len(_edge_keys(closed, uses="free") - free) >= len(opened) or (
        _edge_keys(closed, uses="shared") - shared
    ):
        return kept, kept_tags, removed
    # A flip or collapse can flatten a thin tetrahedron into opposite
    # copies of one face. Edge counts alone call that a closed surface.
    duplicates = _duplicate_faces(closed)
    if duplicates:
        before = _duplicate_faces(kept)
        if any(count > before.get(face, 0) for face, count in duplicates.items()):
            return kept, kept_tags, removed
    return closed, closed_tags, len(triangles) - len(closed)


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
