"""Compatibility of the generated and imported mesh repair callers."""

import meshio
import numpy as np
import pytest

from hornlab_mesher import mesh_repair, mesh_repair_ops, mesher, normals


def test_weld_keeps_transitive_lowest_index_across_cells():
    points = np.asarray([
        [0.008, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.004, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    triangles = np.asarray([[0, 3, 4], [1, 3, 4], [2, 3, 4]])
    expected = [[0, 3, 4], [0, 3, 4], [0, 3, 4]]
    for weld in (mesher._weld_near_duplicate_vertices, mesh_repair._weld_near_duplicate_vertices):
        assert weld(points, triangles).tolist() == expected


def test_weld_preserves_the_callers_nonfinite_distance_behavior():
    points = np.asarray([[np.nan, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]])
    triangles = np.asarray([[0, 1, 2]])
    with np.errstate(invalid="ignore", over="ignore"):
        assert mesher._weld_near_duplicate_vertices(points, triangles).tolist() == [[0, 0, 2]]
        assert mesh_repair._weld_near_duplicate_vertices(points, triangles).tolist() == [[0, 1, 2]]


def test_empty_triangles_keep_each_callers_compaction_and_filter_contract():
    points = np.asarray([[1.0, 2.0, 3.0]])
    triangles = np.empty((0, 3), dtype=np.int64)
    tags = np.empty(0, dtype=np.int32)

    imported_points, imported_triangles = mesh_repair._compact_unused_vertices(points, triangles)
    generated_points, generated_triangles = mesher._compact_unused_vertices(points, triangles)
    assert imported_points is points and imported_triangles is triangles
    assert generated_points.shape == (0, 3) and generated_triangles.shape == (0, 3)

    imported, imported_tags, removed = mesh_repair._remove_degenerate_triangles(points, triangles, tags)
    generated, generated_tags, generated_removed = normals.remove_degenerate_triangles(points, triangles, tags)
    assert imported is triangles and imported_tags is tags and removed == 0
    assert generated is not triangles and generated_tags is not tags and generated_removed == 0
    _, extra_tags, _ = normals.remove_degenerate_triangles(points, triangles, np.asarray([7]))
    assert extra_tags.size == 0


def test_filter_keeps_triangle_order_and_matching_tags():
    points = np.asarray([[0., 0., 0.], [2., 0., 0.], [1., 0.0001, 0.], [0., 2., 0.]])
    triangles = np.asarray([[0, 1, 3], [0, 1, 2], [0, 0, 3], [1, 3, 0]], dtype=np.int64)
    tags = np.asarray([10, 20, 30, 40], dtype=np.int32)
    for remove in (mesh_repair._remove_degenerate_triangles, normals.remove_degenerate_triangles):
        kept, kept_tags, removed = remove(points, triangles, tags, min_quality=1.0e-4)
        assert kept.tolist() == [[0, 1, 3], [1, 3, 0]]
        assert kept_tags.tolist() == [10, 40] and kept_tags.dtype == np.int32
        assert removed == 2
        _, paired_tags, _ = remove(
            points, triangles, np.column_stack((tags, tags + 1)), min_quality=1.0e-4
        )
        assert paired_tags.tolist() == [[10, 11], [40, 41]]


def _closed_box_with_a_needle():
    """A tetrahedron whose edge 0-1 is split at 4 on one side only, by a needle."""
    points = np.asarray([
        [0., 0., 0.], [10., 0., 0.], [5., 8., 0.], [5., 3., 7.], [4., 1.0e-5, 0.],
    ])
    triangles = np.asarray([
        [0, 2, 4], [4, 2, 1],            # base, split at 4
        [0, 4, 1],                       # needle on the base's edge 0-1
        [0, 1, 3], [1, 2, 3], [2, 0, 3],
    ], dtype=np.int64)
    return points, triangles, np.asarray([1, 1, 1, 2, 3, 3], dtype=np.int32)


def test_closed_removal_flips_a_needle_instead_of_opening_the_surface():
    points, triangles, tags = _closed_box_with_a_needle()
    plain, _, removed = normals.remove_degenerate_triangles(points, triangles, tags, min_quality=1e-4)
    assert removed == 1
    assert mesh_repair._edge_direction_stats(plain)["free_edges"] == 3

    kept, kept_tags, _ = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4
    )
    stats = mesh_repair._edge_direction_stats(kept)
    assert (stats["free_edges"], stats["nonmanifold_edges"], stats["inconsistent_edges"]) == (0, 0, 0)
    assert len(kept) == len(triangles)
    assert mesh_repair_ops._remove_degenerate_triangles(
        points, kept, kept_tags, min_quality=1e-4)[2] == 0
    # The neighbour on tag 2 was split, so both halves belong to tag 2.
    assert sorted(kept_tags.tolist()) == [1, 1, 2, 2, 3, 3]
    assert np.isclose(mesh_repair._signed_volume(points, kept),
                      mesh_repair._signed_volume(points, triangles), rtol=1e-5)


def test_closed_removal_matches_the_plain_one_when_no_edge_opens():
    # A needle on the free border: nothing lies across its long edge.
    points = np.asarray([[0., 0., 0.], [2., 0., 0.], [1., 0.0001, 0.], [0., 2., 0.]])
    triangles = np.asarray([[0, 1, 2], [0, 0, 3], [0, 2, 3]], dtype=np.int64)
    tags = np.asarray([1, 2, 3], dtype=np.int32)
    args = dict(min_quality=1e-4)
    plain = normals.remove_degenerate_triangles(points, triangles, tags, **args)
    closed = mesh_repair_ops._remove_degenerate_triangles_closed(points, triangles, tags, **args)
    assert plain[0].tolist() == closed[0].tolist() and plain[1].tolist() == closed[1].tolist()


def _closed_removal(points, triangles, tags):
    kept, kept_tags, removed = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4
    )
    assert removed == len(triangles) - len(kept)
    return kept, kept_tags, mesh_repair._edge_direction_stats(kept)


def test_closed_removal_ignores_collapsed_rows_and_keeps_paired_tags():
    points, triangles, tags = _closed_box_with_a_needle()
    triangles = np.vstack((triangles, [[0, 0, 1]]))
    tags = np.append(tags, 9).astype(np.int32)
    kept, kept_tags, stats = _closed_removal(points, triangles, np.column_stack((tags, tags + 10)))
    assert (stats["free_edges"], stats["nonmanifold_edges"]) == (0, 0)
    assert kept_tags.shape == (len(kept), 2)
    assert (kept_tags[:, 1] == kept_tags[:, 0] + 10).all() and 9 not in kept_tags


def test_closed_removal_repairs_a_chain_of_needles():
    n = 20
    line = [[10.0 * k / (n + 1), 1.0e-5 * (k % 2 + 1), 0.0] for k in range(1, n + 1)]
    points = np.asarray([[0., 0., 0.], [10., 0., 0.], [5., 8., 0.], [5., 3., 7.], *line])
    chain = [0, *range(4, 4 + n), 1]
    base = [[p, 2, q] for p, q in zip(chain, chain[1:])]
    needles = [[0, q, r] for q, r in zip(chain[1:], chain[2:])]
    triangles = np.asarray(base + needles + [[0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    assert mesh_repair._edge_direction_stats(triangles)["free_edges"] == 0
    _, _, stats = _closed_removal(points, triangles, np.ones(len(triangles), dtype=np.int32))
    assert (stats["free_edges"], stats["nonmanifold_edges"], stats["inconsistent_edges"]) == (0, 0, 0)


def test_closed_removal_does_not_fold_the_neighbour():
    # The neighbour's angle at A is almost straight, so C lies outside it.
    points = np.asarray([
        [0., 0., 0.], [20., 0., 0.], [-10., -.3, 0.], [.05, .0039, 0.], [5., 2., -8.],
    ])
    neighbour = np.asarray([0, 2, 1])
    triangles = np.asarray([
        [0, 1, 3], neighbour, [0, 3, 4], [3, 1, 4], [1, 2, 4], [2, 0, 4],
    ], dtype=np.int64)
    # Built with the needle first; every edge is shared by two triangles.
    assert mesh_repair._edge_direction_stats(triangles)["free_edges"] == 0
    kept, _, stats = _closed_removal(points, triangles, np.ones(6, dtype=np.int32))
    # A flip would fold it, so the needle's short edge 0-3 is merged instead.
    assert stats["free_edges"] == stats["inconsistent_edges"] == 0
    assert 3 not in kept
    row = kept[(kept[:, None, :] == np.asarray([0, 1, 2])[None, :, None]).any(axis=2).all(axis=1)][0]
    p = points[row]
    assert np.cross(p[1] - p[0], p[2] - p[0])[2] > 0.0


def test_generated_closed_meshes_use_the_closed_removal(monkeypatch, tmp_path):
    from hornlab_mesher.config_builder import build_from_config

    calls = []
    original = mesher._remove_degenerate_triangles_closed
    monkeypatch.setattr(mesher, "_remove_degenerate_triangles_closed",
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    config = {"formula": "OSSE", "profile": {"L": 60, "r0": 12.7, "a0": 15.5, "a": 45, "k": 1, "s": 0},
              "mesh": {"quadrants": "1", "angular_segments": 16, "length_segments": 8,
                       "wall_thickness_mm": 5}}
    build_from_config({**config, "mode": "freestanding"}, tmp_path / "closed.msh")
    assert calls == [1]
    build_from_config({**config, "mode": "bare"}, tmp_path / "bare.msh")
    assert calls == [1]


def test_closed_removal_does_not_flip_into_an_inverted_needle():
    # Two needles share edge 0-1 and the second one is already inverted.
    points = np.asarray([
        [0., 0., 0.], [100., 0., 0.], [.5, .001, 0.], [.6, .018, 0.],
        [50., -50., 0.], [50., 50., 0.], [50., 0., -60.],
    ])
    triangles = np.asarray([
        [0, 1, 2], [1, 0, 3], [0, 2, 5], [2, 1, 5], [0, 4, 3], [3, 4, 1],
        [4, 0, 6], [1, 4, 6], [5, 1, 6], [0, 5, 6],
    ], dtype=np.int64)
    assert mesh_repair._edge_direction_stats(triangles)["free_edges"] == 0
    kept, _, stats = _closed_removal(points, triangles, np.ones(10, dtype=np.int32))
    # Both needles go by merging their short edges.
    assert stats["free_edges"] == stats["inconsistent_edges"] == 0
    corners = points[kept]
    top = (corners[:, :, 2] == 0.0).all(axis=1)
    normal_z = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]
    assert (normal_z[top] > 0.0).all()


def _sphere(n_lat=8, n_lon=16, *, half=False):
    """A sphere of radius 50 with two tags; ``half`` keeps x >= 0, open on x = 0."""
    columns = n_lon // 2 + 1 if half else n_lon
    lon = -np.pi / 2 + 2 * np.pi * np.arange(columns) / n_lon
    points = [[0.0, 0.0, 50.0], [0.0, 0.0, -50.0]]
    for i in range(1, n_lat):
        lat = np.pi * i / n_lat
        points += [[50 * np.sin(lat) * np.cos(a), 50 * np.sin(lat) * np.sin(a), 50 * np.cos(lat)]
                   for a in lon]
    points = np.asarray(points)
    if half:
        points[np.abs(points[:, 0]) < 1e-9, 0] = 0.0
    triangles, tags = [], []
    for j in range(columns - 1 if half else columns):
        k = (j + 1) % columns
        ring = lambda i, c: 2 + (i - 1) * columns + c  # noqa: E731
        triangles.append([0, ring(1, j), ring(1, k)])
        tags.append(1)
        for i in range(1, n_lat - 1):
            triangles += [[ring(i, j), ring(i + 1, j), ring(i + 1, k)],
                          [ring(i, j), ring(i + 1, k), ring(i, k)]]
            tags += [1 if i < n_lat // 2 else 2] * 2
        triangles.append([1, ring(n_lat - 1, k), ring(n_lat - 1, j)])
        tags.append(2)
    return points, np.asarray(triangles, dtype=np.int64), np.asarray(tags, dtype=np.int32)


def _with_needles(points, triangles, tags, rng, count, *, border=False):
    """Split triangles beside an edge at a point just off it, and fill in the needle.

    The point lies anywhere along the edge, most often close to one end, so
    some needles need a flip and others a merge.
    """
    points, triangles, tags = points.tolist(), triangles.tolist(), tags.tolist()
    directed = {(row[k], row[(k + 1) % 3]) for row in triangles for k in range(3)}
    touched: set[int] = set()
    added = 0
    for index in rng.permutation(len(triangles)).tolist():
        row = triangles[index]
        for k in range(3):
            a, b, x = row[k], row[(k + 1) % 3], row[(k + 2) % 3]
            if ((b, a) in directed) == border or touched & {a, b, x}:
                continue
            pa, pb, px = (np.asarray(points[v]) for v in (a, b, x))
            length = np.linalg.norm(pb - pa)
            along = rng.choice([rng.uniform(0.2, 0.8), 1.2e-4, 1.0 - 1.2e-4])
            foot = pa + along * (pb - pa)
            inward = (px - pa) - ((px - pa) @ (pb - pa)) / length**2 * (pb - pa)
            c = foot + inward / np.linalg.norm(inward) * length * rng.uniform(1e-6, 1e-4)
            points.append(c.tolist())
            new = len(points) - 1
            triangles[index] = [a, new, x]
            triangles += [[new, b, x], [a, b, new]]
            tags += [tags[index], tags[index]]
            touched |= {a, b, x}
            added += 1
            break
        if added == count:
            break
    assert added
    return np.asarray(points), np.asarray(triangles, dtype=np.int64), np.asarray(tags, dtype=np.int32)


def _tag_areas(points, triangles, tags):
    p = points[triangles]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    return np.asarray([area[tags == tag].sum() for tag in (1, 2)])


def _needles(points, triangles, tags):
    return mesh_repair_ops._remove_degenerate_triangles(
        points, triangles, tags, min_quality=1e-4)[2]


@pytest.mark.parametrize("half", [False, True], ids=["closed", "half"])
@pytest.mark.parametrize("seed", range(12))
def test_closed_removal_keeps_random_surfaces_closed(seed, half):
    rng = np.random.default_rng(seed)
    clean = _sphere(half=half)
    points, triangles, tags = _with_needles(*clean, rng, count=int(rng.integers(1, 9)))
    order = rng.permutation(len(triangles))
    triangles, tags = triangles[order], tags[order]
    before = mesh_repair._edge_direction_stats(triangles)
    plain = normals.remove_degenerate_triangles(points, triangles, tags, min_quality=1e-4)[0]
    assert mesh_repair._edge_direction_stats(plain)["free_edges"] > before["free_edges"]

    on_plane = points[:, 0] == 0.0 if half else None
    kept, kept_tags, _ = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4, on_plane=on_plane)
    after = mesh_repair._edge_direction_stats(kept)
    assert after["nonmanifold_edges"] == after["inconsistent_edges"] == 0
    assert after["free_edges"] == before["free_edges"]
    assert not _needles(points, kept, kept_tags)
    assert np.allclose(_tag_areas(points, kept, kept_tags), _tag_areas(*clean), rtol=2e-4)
    assert mesh_repair._signed_volume(points, kept) == pytest.approx(
        mesh_repair._signed_volume(*clean[:2]), rel=2e-4)
    if half:
        table = mesh_repair_ops.build_edge_table(kept)
        rim = np.concatenate((table.lo[table.count == 1], table.hi[table.count == 1]))
        assert (points[rim, 0] == 0.0).all()


@pytest.mark.parametrize("seed", range(6))
def test_a_needle_on_the_symmetry_border_leaves_the_border_on_the_plane(seed):
    points, triangles, tags = _with_needles(
        *_sphere(half=True), np.random.default_rng(seed), count=1, border=True)
    ends = (triangles[-1][0], triangles[-1][1])
    # Only a needle beside one of the border's corners can be merged into it.
    near = min(np.linalg.norm(points[-1] - points[v]) for v in ends) < 0.1
    kept, kept_tags, _ = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4, on_plane=points[:, 0] == 0.0)
    table = mesh_repair_ops.build_edge_table(kept)
    rim = np.concatenate((table.lo[table.count == 1], table.hi[table.count == 1]))
    assert (points[rim, 0] == 0.0).all() or not near
    # Without a plane the trimmed border of the plain removal stands.
    plain = normals.remove_degenerate_triangles(points, triangles, tags, min_quality=1e-4)
    trimmed = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4)
    assert trimmed[0].tolist() == plain[0].tolist()


@pytest.mark.parametrize("half", [False, True], ids=["closed", "half"])
def test_a_surface_without_needles_comes_back_byte_for_byte(half):
    points, triangles, tags = _sphere(half=half)
    kept, kept_tags, removed = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4, on_plane=points[:, 0] == 0.0)
    assert removed == 0
    assert kept.tobytes() == triangles.tobytes() and kept.dtype == triangles.dtype
    assert kept_tags.tobytes() == tags.tobytes() and kept_tags.dtype == tags.dtype


def test_a_merge_leaves_a_corner_of_a_tag_line_in_place():
    # Point 0 sits on the tag line 5-0-1 between tags 1 and 2; 4 is just beside it.
    points = np.asarray([
        [0., 0., 0.], [100., 0., 0.], [40., 80., 0.], [40., -80., 0.], [.012, 1.0e-3, 0.],
        [-100., 0., 0.],
    ])
    triangles = np.asarray([[4, 1, 2], [0, 1, 4], [0, 4, 2], [0, 3, 1], [0, 2, 5], [0, 5, 3]],
                           dtype=np.int64)
    tags = np.asarray([1, 1, 1, 2, 1, 2], dtype=np.int32)
    for bend, numbering in ((0.0, [0, 1, 2, 3, 4, 5]), (50.0, [4, 1, 2, 3, 0, 5])):
        where = points.copy()
        where[5, 1] = bend  # a straight line, then a corner at point 0
        order = np.argsort(numbering)
        merged, _, moved_to = mesh_repair_ops._collapse_needles(
            where[order], np.asarray(numbering)[triangles], tags, min_quality=1e-4)
        beside, corner = numbering[4], numbering[0]
        assert moved_to[beside] == corner and moved_to[corner] == corner
        assert len(merged) == 4 and beside not in merged


def test_an_imported_closed_mesh_stays_closed_without_its_needle():
    points, triangles, tags = _closed_box_with_a_needle()
    mesh = meshio.Mesh(points, [("triangle", triangles)], cell_data={"gmsh:physical": [tags]})
    repaired, repair, topology = mesh_repair.postprocess_mesh(
        mesh, [], symmetry_planes=(), tolerance=5.0e-3)
    assert topology["free_edges"] == topology["nonmanifold_edges"] == 0
    assert len(repaired.cells_dict["triangle"]) == len(triangles)


def test_unrelated_border_trims_do_not_hide_a_repairable_hole():
    points, triangles, tags = _closed_box_with_a_needle()
    for offset in (20., 40., 60.):
        triangles = np.vstack((triangles, len(points) + np.array([[0, 1, 2], [0, 2, 3]])))
        tags = np.append(tags, [1, 1])
        patch = np.array([[0., 0., 0.], [2., 0., 0.], [1., .0001, 0.], [0., 2., 0.]])
        points = np.vstack((points, patch + [offset, 0., 0.]))
    kept, _, _ = _closed_removal(points, triangles, tags)
    assert len(kept) == len(triangles) - 3
    assert mesh_repair._edge_direction_stats(kept[:6])["free_edges"] == 0


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 1, 0, 3]])
def test_imported_quarter_corner_stays_on_both_planes(order):
    # Both short-edge endpoints are on y=0, but only the corner is on x=0.
    # Dropping the needle instead of merging it opens a 0.006 mm slit.
    points = np.array([[0., 0., 0.], [0., 100., 0.], [.006, 0., 0.], [100., 0., 0.]])
    triangles = np.asarray(order)[[[0, 2, 1], [2, 3, 1]]]
    mesh = meshio.Mesh(points[order], [("triangle", triangles)],
                       cell_data={"gmsh:physical": [np.ones(2, dtype=np.int32)]})
    repaired, repair, topology = mesh_repair.postprocess_mesh(
        mesh, [], symmetry_planes=("x0", "y0"), tolerance=5.e-3)
    assert repair["degenerate_triangles_removed"] == 1
    assert topology["unexpected_free_edges"] == 1  # only the outer diagonal
    assert np.any((repaired.points == 0.).all(axis=1))


@pytest.mark.parametrize("tip", [[0., 0., .009], [.006, .006, .003]], ids=["merge", "flip"])
def test_a_thin_tetrahedron_cannot_close_as_two_coincident_faces(tip):
    points = np.array([[0., 0., 0.], tip, [100., 0., 0.], [0., 100., 0.]])
    triangles = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    tags = np.ones(4, dtype=np.int32)
    plain, plain_tags, removed = mesh_repair_ops._remove_degenerate_triangles(
        points, triangles, tags, min_quality=1.e-4)
    kept, kept_tags, stats = _closed_removal(points, triangles, tags)
    assert np.array_equal(kept, plain)
    assert np.array_equal(kept_tags, plain_tags)
    assert stats["free_edges"] > 0
    mesh = meshio.Mesh(points, [("triangle", triangles)], cell_data={"gmsh:physical": [tags]})
    _, repair, topology = mesh_repair.postprocess_mesh(
        mesh, [], symmetry_planes=(), tolerance=5.e-3)
    assert topology["unexpected_free_edges"] == stats["free_edges"]
    assert repair["degenerate_triangles_removed"] == removed
