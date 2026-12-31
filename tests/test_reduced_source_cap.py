"""The domed source cap of a full, half or quarter model lies on the source sphere."""

import math
from types import SimpleNamespace

import gmsh
import meshio
import numpy as np
import pytest

from hornlab_mesher.builders import point_grid_freestanding
from hornlab_mesher.builders.point_grid_sources import (
    _add_geo_outline_cap_surfaces, _closed_cap_directions, _open_cap_constraint_points,
)
from hornlab_mesher.builders.point_grid_surfaces import _GeoSurfaceBuilder
from hornlab_mesher.config_builder import build_from_config
from hornlab_mesher.config_parser import parse_text_config
from hornlab_mesher.tags import PhysicalGroup

R0 = 12.7
SPHERE_RADIUS = 3.75 * R0


FREEFORM_CORNER = {
    "profileH": {"points": [{"z": 0, "r": R0}, {"z": 60, "r": R0 + 20, "join": "corner"},
                            {"z": 120, "r": R0 + 70}]},
    "profileV": {"points": [{"z": 0, "r": R0}, {"z": 60, "r": R0 + 20, "join": "corner"},
                            {"z": 120, "r": R0 + 70}]},
    "crossSections": [{"t": 0, "shape": "circle"}, {"t": 1, "shape": "circle"}],
}
# mode, and what differs from a plain OSSE horn
BUILDERS = {
    "bare": ("bare", {}),
    "freestanding": ("freestanding", {}),
    "enclosure": ("enclosure", {}),
    "infinite-baffle": ("infinite-baffle", {}),
    "faceted": ("bare", {"mesh": {"topology": "legacy", "preserve_grid": True}}),
    "legacy-freestanding": ("freestanding", {"mesh": {"topology": "legacy"}}),
    "corner-wall": ("bare", {"formula": "FREEFORM", "profile": FREEFORM_CORNER}),
}


def _config(builder, curv, quadrants, *, r0=R0):
    mode, changes = BUILDERS[builder]
    config = {
        "formula": "OSSE", "mode": mode,
        "profile": {"L": 60, "r0": r0, "a0": 15.5, "a": 45, "k": 1, "s": 0},
        "source": {"source_shape": 1, "source_radius_mm": SPHERE_RADIUS, "source_curv": curv},
        **{key: value for key, value in changes.items() if key != "mesh"},
        "mesh": {"quadrants": quadrants, "angular_segments": 32, "length_segments": 8,
                 "throat_res_mm": 3, "mouth_res_mm": 15, "wall_thickness_mm": 5,
                 "allow_large_mesh": True, "scale_to_metres": False, **changes.get("mesh", {})},
    }
    if mode == "enclosure":
        config["enclosure"] = {"depth_mm": 200, "edge_mm": 0, **{
            f"space_{side}_mm": 40 for side in "lrtb"}}
    return config


def _cap_triangles(path):
    mesh = meshio.read(path)
    triangles = mesh.cells_dict["triangle"]
    tags = mesh.cell_data_dict["gmsh:physical"]["triangle"]
    return mesh.points, triangles[tags == int(PhysicalGroup.PRIMARY_SOURCE)]


def _steepest_slope_deg(points, triangles):
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return np.degrees(np.arccos((normals[:, 2] / np.linalg.norm(normals, axis=1)).min()))


def _sharpest_edge_deg(points, triangles):
    """Largest angle between neighbours of a cap that nowhere folds over."""
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals *= np.sign(normals[:, 2])[:, None]
    neighbours = {}
    for number, triangle in enumerate(triangles):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((int(triangle[a]), int(triangle[b]))))
            neighbours.setdefault(edge, []).append(number)
    pairs = np.array([pair for pair in neighbours.values() if len(pair) == 2])
    cosines = np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]])
    return np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0))).max()


def _cap_distance_to_sphere(path, sign):
    points, cap = _cap_triangles(path)
    points = points[np.unique(cap)]
    radii = np.hypot(points[:, 0], points[:, 1])
    rim_z = points[radii > R0 - 0.01, 2].mean()
    centre_z = rim_z - sign * np.sqrt(SPHERE_RADIUS**2 - R0**2)
    assert (radii < 0.9 * R0).any()
    return np.abs(np.linalg.norm(points - [0, 0, centre_z], axis=1) - SPHERE_RADIUS).max()


@pytest.mark.parametrize("quadrants", ["1234", "12", "14", "1"])
@pytest.mark.parametrize("builder,curv", [("bare", -1), *((name, 1) for name in BUILDERS)])
def test_a_reduced_cap_follows_the_sphere_like_the_full_one(builder, curv, quadrants, tmp_path):
    path = tmp_path / "horn.msh"
    build_from_config(_config(builder, curv, quadrants), path)
    # The full model's cap is within 0.05 mm; without points inside it a half
    # model's cap sagged by 0.58 mm and a quarter model's by 0.28 mm.
    # A faceted throat is a polygon, so its cap starts off further from the sphere
    # (0.07 mm on the full model).
    assert _cap_distance_to_sphere(path, curv) < (0.15 if builder == "faceted" else 0.1)


@pytest.mark.parametrize("quadrants", ["1234", "12", "14", "1"])
@pytest.mark.parametrize("builder,ovality", [
    ("bare", 0.5), ("freestanding", 0.5), ("enclosure", 0.5), ("faceted", 0.42),
    ("legacy-freestanding", 0.4),
])
def test_a_cap_on_an_oval_throat_does_not_fold(builder, ovality, quadrants, tmp_path):
    """The throat is about three times as wide as it is high."""
    path = tmp_path / "horn.msh"
    build_from_config(_config(builder, 1, quadrants, r0=f"{R0}*(1+{ovality}*cos(2*p))"), path)
    points, cap = _cap_triangles(path)
    assert _steepest_slope_deg(points, cap) < 36.8
    # It never dips behind the throat.
    rim_z = points[cap.ravel(), 2][np.argmax(np.hypot(*points[cap.ravel(), :2].T))]
    assert points[cap.ravel(), 2].min() > rim_z - 0.01


@pytest.mark.parametrize("builder", [
    "bare", "freestanding", "enclosure", "infinite-baffle", "faceted", "legacy-freestanding"])
def test_a_full_cap_on_an_oval_throat_has_no_crease(builder, tmp_path):
    """The dome is 20 degrees steep at most here; creased it reached 34 to 52."""
    path = tmp_path / "horn.msh"
    build_from_config(_config(builder, 1, "1234", r0=f"{R0}*(1+0.3*cos(2*p))"), path)
    assert _steepest_slope_deg(*_cap_triangles(path)) < 25


def _imported_config(feature, quadrants, ovality):
    """An ATH import whose cap is built with gmsh's own kernel."""
    if feature == "opus-rear":
        profile = ("R-OSSE = {\nR = 140\nr = 0.4\nb = 0.2\nm = 0.85\ntmax = 1\n"
                   f"r0 = {R0}*(1+{ovality}*cos(2*p))\na0 = 15.5\na = 45\nk = 1.5\nq = 3.4\n}}\n"
                   "Mesh.RearShape = 3\n")
    else:
        profile = (f"OSSE = {{\nL = 100\nr0 = {R0}\na0 = 15.5\na = 45\nk = 1.5\ns = 0.9\nn = 4\nq = 0.99\n}}\n"
                   "Mesh.Roundover = {\nRadius = 10\nSegments = 5\n}\n")
    config = parse_text_config(
        profile + "Mesh.AngularSegments = 32\nMesh.LengthSegments = 20\nMesh.ThroatResolution = 3\n"
        f"Mesh.MouthResolution = 30\nABEC.SimType = 2\nMesh.Quadrants = {quadrants}\n"
        f"Source.Shape = 1\nSource.Radius = {SPHERE_RADIUS}\n")
    # An import reads only the leading number of an OSSE throat radius, as ATH does.
    config["profile"]["r0"] = f"{R0}*(1+{ovality}*cos(2*p))"
    return config


@pytest.mark.parametrize("quadrants", ["1234", "12", "14", "1"])
@pytest.mark.parametrize("feature", ["opus-rear", "roundover"])
def test_an_imported_cap_on_an_oval_throat_has_no_crease(feature, quadrants, tmp_path):
    """Creased, the dome reached 37 to 67 degrees and dipped 0.5 to 1.5 mm behind the throat."""
    path = tmp_path / "horn.msh"
    build_from_config(_imported_config(feature, quadrants, 0.3), path)
    points, cap = _cap_triangles(path)
    points = points * (1000.0 if np.ptp(points, axis=0).max() < 5 else 1.0)
    assert _steepest_slope_deg(points, cap) < 30
    heights = points[cap.ravel(), 2]
    rim_z = heights[np.argmax(np.hypot(*points[cap.ravel(), :2].T))]
    assert heights.min() > rim_z - 0.01
    assert heights.max() - rim_z == pytest.approx(
        SPHERE_RADIUS - math.sqrt(SPHERE_RADIUS**2 - R0**2), abs=0.1)


@pytest.mark.parametrize("sweep", [math.pi / 2, math.pi])
@pytest.mark.parametrize("ovality", [0.0, 0.3])
def test_points_inside_a_cap_do_not_depend_on_the_rings_direction(sweep, ovality):
    angles = np.linspace(0.0, sweep, 17)
    radii = R0 * (1 + ovality * np.cos(2 * angles))
    ring = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), 0 * angles])
    forward, backward = (
        np.array(_open_cap_constraint_points(
            points, np.array([0.0, 0.0, -45.0]),
            radius=SPHERE_RADIUS, throat_radius=R0, sign=1.0,
        ))
        for points in (ring, ring[::-1])
    )
    half = len(forward) // 2
    for start in (0, half):  # one ring of points at a time
        np.testing.assert_allclose(
            backward[start:start + half][::-1], forward[start:start + half], atol=1e-12
        )
    assert (forward[:, 1] > 0).all()


def test_a_full_cap_follows_the_throats_outline_and_a_round_one_keeps_its_points():
    angles = np.linspace(0.0, math.tau, 48, endpoint=False)
    steps = [math.tau * step / 12 for step in range(12)]

    def directions(radii):
        ring = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), 0 * angles])
        return _closed_cap_directions(ring, np.zeros(3), R0)

    # Exactly: saved designs with a round throat rebuild identically.
    assert directions(np.full(48, R0)) == [(azimuth, 1.0) for azimuth in steps]
    # Not symmetric, and widest where the ring starts and ends.
    radii = R0 * (1 + 0.2 * np.cos(angles) + 0.1 * np.sin(3 * angles))
    np.testing.assert_allclose(
        directions(radii),
        [(a, 1 + 0.2 * math.cos(a) + 0.1 * math.sin(3 * a)) for a in steps], atol=1e-12,
    )


def test_a_fine_cap_on_an_oval_throat_has_no_ridges(tmp_path):
    """Sectors filled in one piece from pole to rim met at 13 degrees along their borders."""
    config = _config("legacy-freestanding", 1, "1234", r0=f"{R0}*(1+0.3*cos(2*p))")
    config["mesh"]["throat_res_mm"] = 1.0
    path = tmp_path / "horn.msh"
    build_from_config(config, path)
    assert _sharpest_edge_deg(*_cap_triangles(path)) < 9.5


@pytest.mark.parametrize("closed", [True, False])
def test_a_round_throat_keeps_the_sphere_patches(closed):
    """Only a throat that is not round gets a cap built along its outline."""
    angles = np.linspace(0.0, math.tau if closed else math.pi, 33)[: 32 if closed else None]
    geometry = SimpleNamespace(
        closed=closed, source_shape=1, source_curv=1, source_radius_mm=SPHERE_RADIUS,
        source_auto_angle_deg=None)

    def outline_cap(radii):
        ring = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), 0 * angles])
        builder = _GeoSurfaceBuilder()
        builder.add_grid("inner", np.stack([ring, ring * 1.1 + [0, 0, 5]], axis=1))
        return _add_geo_outline_cap_surfaces(
            builder, ring, np.zeros(3), geometry,
            throat_radius=R0, cap_height=1.7, mesh_size=0.0)

    gmsh.initialize(interruptible=False)
    try:
        assert outline_cap(np.full(len(angles), R0)) == []
        assert len(outline_cap(R0 * (1 + 0.3 * np.cos(2 * angles)))) == (16 if closed else 4)
    finally:
        gmsh.finalize()


def test_the_symmetry_snap_leaves_a_small_oval_cap_alone(tmp_path):
    """Its first node beside the pole is under 1 mm away; snapped, triangles stood on edge."""
    path = tmp_path / "horn.msh"
    build_from_config(
        _config("legacy-freestanding", 1, "12", r0="8*(1+0.3*cos(2*p))"), path)
    assert _steepest_slope_deg(*_cap_triangles(path)) < 30


@pytest.mark.parametrize("shape,ovality,snap_mm", [(1, 0.3, 1.0e-6), (0, 0.3, 1.0), (1, 0.0, 1.0)])
def test_only_a_cap_along_the_outline_narrows_the_symmetry_snap(
    shape, ovality, snap_mm, monkeypatch, tmp_path
):
    """Flat sources and round throats rebuild saved designs identically."""
    build = point_grid_freestanding._build_wg_freestanding_point_grid
    snaps = []

    def record(*args):
        built = build(*args)
        snaps.append(built.symmetry_snap_tol_mm)
        return built

    monkeypatch.setattr(point_grid_freestanding, "_build_wg_freestanding_point_grid", record)
    config = _config("legacy-freestanding", 1, "12", r0=f"{R0}*(1+{ovality}*cos(2*p))")
    config["source"]["source_shape"] = shape
    build_from_config(config, tmp_path / "horn.msh")
    assert snaps and set(snaps) == {snap_mm}
