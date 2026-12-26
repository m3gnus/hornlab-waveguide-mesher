"""Boxed horns whose mouth is not flat, or not centred on the horn's axis."""

import numpy as np
import pytest

from hornlab_mesher.config_builder import build_from_config
from test_point_grid_contract import _boundary_edges, _triangles_and_tags


def _config(quadrants, *, length=100, angle=45, preserve_grid=False):
    config = {
        "formula": "OSSE", "mode": "enclosure",
        "profile": {"L": length, "r0": 12.7, "a": angle, "a0": 10,
                    "k": 1, "s": 0.7, "n": 4, "q": 0.995},
        "mesh": {"quadrants": quadrants, "angularSegments": 24, "lengthSegments": 12,
                 "wallThickness": 0, "throatResolution": 3.175, "mouthResolution": 12.25,
                 "rearResolution": 24.5, "encFrontResolution": 12.25, "encBackResolution": 24.5},
        "enclosure": {"depth": 200, "edge": 9, **{f"space_{side}": 10 for side in "lrtb"}},
    }
    if preserve_grid:
        config["mesh"].update(preserve_grid=True, topology="legacy")
    return config


def _assert_open_only_on_cut(config, path, cut_axis):
    import meshio

    mesh = meshio.read(build_from_config(config, path).mesh_path)
    triangles, tags = _triangles_and_tags(mesh)
    assert {1, 2, 3} <= set(tags)
    boundary = _boundary_edges(triangles)
    if cut_axis is None:
        assert not boundary
    else:
        assert boundary
        assert np.abs(mesh.points[np.array(list(boundary)), cut_axis]).max() < 1e-7


@pytest.mark.parametrize("quadrants,length,cut_axis", [
    ("1234", "100+8*sin(p)", None),
    ("14", "100+8*sin(p)", 0),
    ("12", "100+8*cos(p)", 1),
])
@pytest.mark.parametrize("preserve_grid", [False, True])
def test_box_meets_the_whole_mouth_of_a_horn_with_uneven_depth(
    tmp_path, quadrants, length, cut_axis, preserve_grid,
):
    config = _config(quadrants, length=length, preserve_grid=preserve_grid)
    _assert_open_only_on_cut(config, tmp_path / "uneven.msh", cut_axis)


@pytest.mark.parametrize("quadrants,angle,cut_axis", [
    ("14", "45-9*sin(p)", 0),
    ("14", "45+9*sin(p)", 0),
    ("12", "45-9*cos(p)", 1),
])
def test_half_box_around_an_off_centre_mouth_has_its_whole_baffle(
    tmp_path, quadrants, angle, cut_axis,
):
    _assert_open_only_on_cut(_config(quadrants, angle=angle), tmp_path / "half.msh", cut_axis)
