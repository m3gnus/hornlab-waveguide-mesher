"""Stage-M3 FREEFORM acoustic-loop, guard, and end-to-end build coverage."""

from __future__ import annotations

import copy
import json

import meshio
import numpy as np
import pytest

from hornlab_mesher import build_from_config, build_geometry_params
from hornlab_mesher.config_builder import (
    MAX_EFFECTIVE_AXIAL_RINGS,
    MAX_EFFECTIVE_CONTROL_POINTS,
    MAX_EFFECTIVE_PHI_PROFILES,
)
from hornlab_mesher.freeform import (
    _polyline_cannot_self_intersect,
    _polyline_self_intersects_2d,
    build_freeform_geometry,
    validate_outer_offset_grid,
)
from hornlab_mesher.normals import validate_orientation
from hornlab_mesher.profile_sampling import build_point_grid


def _owner_config(*, quadrants: str = "1234") -> dict:
    return {
        "formula": "FREEFORM",
        "mode": "bare",
        "profile": {
            "profileH": {
                "points": [[0.0, 12.7], [60.0, 80.0], [120.0, 160.0]],
                "throatAngleDeg": 15.5,
                "mouthAngleDeg": 70.0,
            },
            "profileV": {
                "points": [[0.0, 12.7], [60.0, 60.0], [120.0, 110.0]],
                "throatAngleDeg": 15.5,
                "mouthAngleDeg": 60.0,
            },
            "crossSections": [
                {"t": 0.0, "shape": "circle"},
                {"t": 0.4, "shape": "rounded_rectangle", "cornerRadiusMm": 5.9},
                {"t": 1.0, "shape": "rounded_rectangle", "cornerRadiusMm": 5.9},
            ],
        },
        "mesh": {
            "angularSegments": 32,
            "lengthSegments": 8,
            "samplingMode": "uniform",
            "quadrants": quadrants,
            "throat_res_mm": 8.0,
            "mouth_res_mm": 20.0,
            "rear_res_mm": 20.0,
            "enc_front_res_mm": 25.0,
            "enc_back_res_mm": 25.0,
            "max_triangles": 100_000,
            "allow_large_mesh": True,
        },
    }


def _assert_closed_valid_mesh(result, *, require_positive_volume: bool) -> None:
    mesh = meshio.read(result.mesh_path)
    points = np.asarray(mesh.points, dtype=np.float64)
    triangles = np.asarray(mesh.cells_dict["triangle"], dtype=np.int64)
    tags = np.asarray(
        mesh.cell_data_dict["gmsh:physical"]["triangle"], dtype=np.int32
    )
    report = validate_orientation(
        points,
        triangles,
        tags,
        source_axis="z",
        require_watertight=True,
        require_edge_consistency=True,
        require_positive_volume=require_positive_volume,
        require_source_normal=True,
    )
    assert report.watertight
    assert report.inconsistent_edges == 0


def _build_with_deviation_identity(config, tmp_path, monkeypatch):
    import hornlab_mesher.mesher as mesher

    def unexpected_probe(*args, **kwargs):
        pytest.fail("the default build must not call the deviation probe")

    with monkeypatch.context() as patch:
        patch.setattr(mesher, "_freeform_profile_deviation_mm", unexpected_probe)
        default = build_from_config(config, tmp_path / "default.msh")
    assert "freeformProfileDeviationMm" not in default.metadata

    measured = build_from_config(
        config, tmp_path / "measured.msh", measure_profile_deviation=True
    )
    assert 0.0 <= measured.metadata["freeformProfileDeviationMm"] < 0.25
    assert default.mesh_path.read_bytes() == measured.mesh_path.read_bytes()
    default_stats = default.as_dict()
    measured_stats = measured.as_dict()
    for stats in (default_stats, measured_stats):
        stats.pop("mesh_path")
        # as_dict retains the metadata mapping; copy it before removing the
        # sole permitted difference so the returned result keeps the probe.
        stats["metadata"] = dict(stats["metadata"])
        stats["metadata"].pop("freeformProfileDeviationMm", None)
    assert json.dumps(default_stats, sort_keys=True) == json.dumps(
        measured_stats, sort_keys=True
    )
    return measured


def _build_measured(config, tmp_path):
    result = build_from_config(
        config, tmp_path / "measured.msh", measure_profile_deviation=True
    )
    assert 0.0 <= result.metadata["freeformProfileDeviationMm"] < 0.25
    return result


@pytest.mark.parametrize(
    "mode,extra,require_positive_volume",
    [
        ("freestanding", {"wall_thickness_mm": 5.0}, True),
        ("enclosure", None, True),
        ("infinite-baffle", None, False),
    ],
)
def test_owner_freeform_closed_acoustic_builds_are_watertight(
    tmp_path, monkeypatch, mode, extra, require_positive_volume
):
    config = _owner_config()
    config["mode"] = mode
    if extra:
        config["mesh"].update(extra)
    if mode == "enclosure":
        config["enclosure"] = {"depth": 150.0}

    # Measuring must not change the mesh; the full and reduced free-standing
    # horns and the shifted baffle model compare it with a default build.
    if mode == "enclosure":
        result = _build_measured(config, tmp_path)
    else:
        result = _build_with_deviation_identity(config, tmp_path, monkeypatch)

    _assert_closed_valid_mesh(
        result, require_positive_volume=require_positive_volume
    )
    assert result.metadata["freeformProfileDeviationMm"] < 0.25
    assert result.metadata["freeformReport"]["throatRadiusMm"] == pytest.approx(12.7)


def test_owner_freeform_bare_build_has_open_mouth_and_expected_groups(tmp_path):
    config = _owner_config()
    config["mesh"].update(throat_res_mm=40.0, mouth_res_mm=40.0)

    result = _build_measured(config, tmp_path)

    mesh = meshio.read(result.mesh_path)
    points = np.asarray(mesh.points, dtype=np.float64)
    triangles = np.asarray(mesh.cells_dict["triangle"], dtype=np.int64)
    edges = np.sort(
        np.concatenate(
            (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
        ),
        axis=1,
    )
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    mouth_z = float(np.max(points[:, 2]))

    assert result.mode == "bare"
    assert result.physical_groups == {1: "SD1G0", 2: "SD1D1001"}
    assert result.native_check_open_edges is False
    assert boundary_edges.size > 0
    assert np.any(
        np.all(np.isclose(points[boundary_edges, 2], mouth_z, atol=1.0e-9), axis=1)
    )


def test_freeform_acoustic_refinement_retargets_full_sample_zmap(tmp_path):
    config = _owner_config()
    config["mesh"].update(
        lengthSegments=8,
        samplingMode="zmap",
        zMapPoints=[0.0, 0.02, 0.08, 0.18, 0.32, 0.5, 0.68, 0.84, 1.0],
        throat_res_mm=40.0,
        mouth_res_mm=40.0,
    )

    result = build_from_config(config, tmp_path / "freeform-full-zmap.msh")

    assert result.mode == "bare"
    assert result.n_triangles > 0


def test_owner_freeform_quadrant_reduced_freestanding_build_succeeds(tmp_path, monkeypatch):
    config = _owner_config(quadrants="1")
    config["mode"] = "freestanding"
    config["mesh"]["wall_thickness_mm"] = 1.0

    result = _build_with_deviation_identity(config, tmp_path, monkeypatch)

    assert result.n_triangles > 0
    assert result.native_symmetry_plane == "yz+xz"
    assert result.metadata["freeformProfileDeviationMm"] < 0.25
    # The bore and its 1 mm offset shell must not cross: no facet repair.
    assert "shellFacetValidation" not in result.metadata


def test_owner_mouth_grid_ring_uses_absolute_corner_radius_at_end_of_hold():
    params, _formula, _mode = build_geometry_params(_owner_config())
    geometry = build_freeform_geometry(params)
    grid = build_point_grid(params)
    inner = np.asarray(grid["inner_points"], dtype=np.float64).reshape(
        int(grid["grid_n_phi"]), int(grid["grid_n_length"]) + 1, 3
    )
    phi = np.asarray(grid["phi_grid"], dtype=np.float64)[:, -1]

    np.testing.assert_allclose(
        np.linalg.norm(inner[:, -1, :2], axis=1),
        geometry.cross_section_radius(phi, 1.0),
        rtol=0.0,
        atol=5.0e-13,
    )


def test_small_corner_large_mouth_acoustic_fit_stays_within_caps(tmp_path):
    config = _owner_config()
    config["profile"]["profileH"]["points"][-1][1] = 200.0
    config["profile"]["profileV"]["points"][-1][1] = 140.0
    config["profile"]["crossSections"] = [
        {"t": 0.0, "shape": "circle"},
        {"t": 0.5, "shape": "superellipse", "exponent": 16.0},
        {"t": 1.0, "shape": "rounded_rectangle", "cornerRadiusMm": 2.8},
    ]
    config["mesh"]["mouth_res_mm"] = 15.0

    result = build_from_config(config, tmp_path / "freeform-small-corner.msh")

    metadata = result.metadata
    assert metadata["geometrySamplePhiProfiles"] <= MAX_EFFECTIVE_PHI_PROFILES
    assert metadata["geometrySampleAxialRings"] <= MAX_EFFECTIVE_AXIAL_RINGS
    assert metadata["geometrySampleControlPoints"] <= MAX_EFFECTIVE_CONTROL_POINTS


def test_concave_meridian_thick_wall_builds_with_exterior_envelope(tmp_path):
    config = _owner_config()
    config["mode"] = "freestanding"
    config["mesh"]["wall_thickness_mm"] = 20.0
    config["profile"]["crossSections"] = [
        {"t": 0.0, "shape": "circle"},
        {"t": 0.5, "shape": "superellipse", "exponent": 16.0},
        {"t": 1.0, "shape": "rounded_rectangle", "cornerRadiusMm": 2.2},
    ]

    result = build_from_config(config, tmp_path / "thick-envelope.msh")
    assert not result.metadata.get("outerOffsetFold")
    _assert_closed_valid_mesh(result, require_positive_volume=True)
    # wall*kappa peaks at 0.54, past the 0.4 FREEFORM used to refuse: the
    # certified exterior envelope replaces the normal offset.
    assert 20.0 <= result.metadata["outerEnvelopeClearance"]["lowerBoundMm"] <= 20.11


def test_generated_outer_offset_grid_guard_rejects_a_normal_flip():
    phi = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    z = np.linspace(0.0, 40.0, 5)
    radius = 12.0 + 0.5 * z
    inner = np.empty((phi.size, z.size, 3), dtype=np.float64)
    inner[:, :, 0] = np.cos(phi)[:, None] * radius[None, :]
    inner[:, :, 1] = np.sin(phi)[:, None] * radius[None, :]
    inner[:, :, 2] = z[None, :]
    outer = inner.copy()
    outer[:, :, :2] *= (radius + 1.0)[None, :, None] / radius[None, :, None]
    outer[[3, 4]] = outer[[4, 3]]

    with pytest.raises(ValueError, match="outer offset grid has a normal flip"):
        validate_outer_offset_grid(inner, outer, full_circle=True)


@pytest.mark.parametrize("side", ["inner", "outer", "inner and outer"])
def test_generated_outer_offset_grid_names_degenerate_normal(side):
    inner = np.asarray([
        [[0., 0., 0.], [0., 0., 1.], [0., 0., 2.]],
        [[1., 0., 0.], [1., 0., 1.], [1., 0., 2.]],
    ])
    outer = inner.copy()
    if "inner" in side:
        inner[0, 2] = inner[0, 1]
    if "outer" in side:
        outer[0, 2] = outer[0, 1]
    normals = "normals" if side == "inner and outer" else "normal"
    with pytest.raises(ValueError, match=rf"degenerate {side} {normals} near azimuth row 0, axial interval 1"):
        validate_outer_offset_grid(inner, outer, full_circle=False, label="OSSE")


@pytest.mark.parametrize("first", ["degenerate", "flip"])
def test_generated_outer_offset_grid_reports_the_first_invalid_cell(first):
    inner = np.asarray([
        [[0., 0., 0.], [0., 0., 1.], [0., 0., 2.]],
        [[1., 0., 0.], [1., 0., 1.], [1., 0., 2.]],
    ])
    outer = inner.copy()
    if first == "degenerate":
        outer[0, 1] = outer[0, 0]
        outer[0, 2, 2] = -1.
        message = "degenerate outer normal"
    else:
        outer[0, 1, 2] = -1.
        outer[0, 2] = outer[0, 1]
        message = "normal flip"
    with pytest.raises(ValueError, match=rf"{message} near azimuth row 0, axial interval 0"):
        validate_outer_offset_grid(inner, outer, full_circle=False)


@pytest.mark.parametrize(
    "points,closed,expected",
    [
        ([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], False, True),
        ([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], True, True),
        ([[0.0, 0.0], [1.0, 0.2], [2.0, 0.5], [3.0, 1.0]], False, False),
        ([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], True, False),
    ],
)
def test_polyline_intersection_sweep_preserves_strict_crossing_contract(
    points, closed, expected
):
    assert _polyline_self_intersects_2d(np.asarray(points), closed=closed) is expected


def _random_polylines(seed: int = 20260811, count: int = 2000):
    """Monotone profiles, near-convex rings, quantised ties and random soup."""

    rng = np.random.default_rng(seed)
    for trial in range(count):
        size = int(rng.integers(4, 40))
        closed = bool(rng.integers(0, 2))
        family = trial % 4
        if family == 0:
            points = rng.normal(size=(size, 2))
        elif family == 1:
            ordinate = np.sort(rng.normal(size=size))
            points = np.column_stack((ordinate, rng.normal(size=size) * 0.3))
        elif family == 2:
            angle = np.sort(rng.uniform(0.0, 2.0 * np.pi, size))
            radius = 1.0 + rng.normal(size=size) * 0.25
            points = np.column_stack(
                (radius * np.cos(angle), radius * np.sin(angle))
            )
        else:
            # Repeated coordinates: ties defeat every strict comparison, so the
            # fast path must decline rather than clear them.
            points = np.round(rng.normal(size=(size, 2)) * 3.0) / 3.0
        yield points, closed


def test_intersection_fast_path_never_clears_a_crossing_the_sweep_would_report(
    monkeypatch,
):
    """The cheap proof is one-sided: it may decline, it may never be wrong.

    Clearing a polyline that really does cross would turn a rejected offset
    shell into a silently accepted one, so this compares the shipped predicate
    against the exact sweep it is allowed to skip.
    """

    for points, closed in _random_polylines():
        fast = _polyline_self_intersects_2d(points, closed=closed)
        with monkeypatch.context() as patched:
            patched.setattr(
                "hornlab_mesher.freeform._polyline_cannot_self_intersect",
                lambda points, *, closed: False,
            )
            exact = _polyline_self_intersects_2d(points, closed=closed)
        assert fast is exact, (closed, points.tolist())


def test_intersection_fast_path_clears_an_ordinary_offset_shell():
    """The shapes a preview actually builds must not reach the exact sweep."""

    phi = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    z = np.linspace(0.0, 40.0, 9)
    radius = 12.0 + 0.5 * z
    outer = np.empty((phi.size, z.size, 3), dtype=np.float64)
    outer[:, :, 0] = np.cos(phi)[:, None] * (radius + 1.0)[None, :]
    outer[:, :, 1] = np.sin(phi)[:, None] * (radius + 1.0)[None, :]
    outer[:, :, 2] = z[None, :]

    meridians = np.stack(
        (outer[:, :, 2], np.linalg.norm(outer[:, :, :2], axis=2)), axis=2
    )
    assert all(
        _polyline_cannot_self_intersect(meridian, closed=False)
        for meridian in meridians
    )
    assert all(
        _polyline_cannot_self_intersect(outer[:, ring, :2], closed=True)
        for ring in range(outer.shape[1])
    )
