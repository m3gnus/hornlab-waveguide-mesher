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
