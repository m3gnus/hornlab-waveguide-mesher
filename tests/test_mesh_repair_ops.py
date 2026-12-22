"""Compatibility of the generated and imported mesh repair callers."""

import numpy as np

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
    kept, kept_tags, _ = mesh_repair_ops._remove_degenerate_triangles_closed(
        points, triangles, tags, min_quality=1e-4
    )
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
    plain = normals.remove_degenerate_triangles(
        points, triangles, np.ones(6, dtype=np.int32), min_quality=1e-4)[0]
    assert kept.tolist() == plain.tolist()
    assert stats["free_edges"] == 3  # the closed-shell check still refuses it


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
    assert stats["free_edges"] > 0  # refused by the closed-shell check, as before
    corners = points[kept]
    top = (corners[:, :, 2] == 0.0).all(axis=1)
    normal_z = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]
    assert (normal_z[top] > 0.0).all()
