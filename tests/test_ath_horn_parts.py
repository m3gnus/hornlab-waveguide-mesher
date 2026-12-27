"""Two-profile horns (Horn.Adapter and Horn.Part) against walls exported by ATH V2026-09a."""
import collections
import json
from pathlib import Path

import meshio
import numpy as np
import pytest

from hornlab_mesher.ath_horn_parts import FORMULA, HornParts, full_grid, sector_columns, uses_horn_parts
from hornlab_mesher.config_builder import build_from_config, build_geometry_params, resolve_geometry
from hornlab_mesher.config_parser import ConfigError, collect_ignored_ath_items, parse_text_config
from hornlab_mesher.errors import UserRefusal
from hornlab_mesher.preview.api import build_preview_geometry

WALLS = json.loads((Path(__file__).parent / "fixtures" / "ath_horn_parts.json").read_text(encoding="utf-8"))
PLAIN = WALLS["straight walls"]["text"]
CURVED = WALLS["curved walls and a throat angle"]["text"]


def wall(text: str) -> np.ndarray:
    return full_grid(HornParts.from_payload(parse_text_config(text)["horn_parts"]))


@pytest.mark.parametrize("name", WALLS)
def test_wall_is_the_one_ath_exports(name: str) -> None:
    expected = np.array(WALLS[name]["quarter"])
    grid = wall(WALLS[name]["text"]).transpose(1, 0, 2)
    columns = expected.shape[1]
    assert grid.shape == (len(expected), 4 * (columns - 1), 3)
    np.testing.assert_allclose(grid[:, :columns], expected, rtol=0, atol=1e-6)
    # The other quarters are mirror images.
    np.testing.assert_allclose(grid[:, columns - 1:2 * columns - 1], expected[:, ::-1] * (-1, 1, 1), rtol=0, atol=1e-6)
    np.testing.assert_allclose(grid[:, 2 * columns - 2:3 * columns - 2], expected * (-1, -1, 1), rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["curved walls and a throat angle", "matched slopes that cannot be met", "flat board"])
@pytest.mark.parametrize("mode", ["infinite-baffle", "bare"])
def test_mesh_lies_on_the_wall_and_is_closed_up_to_the_mouth(name: str, mode: str, tmp_path: Path) -> None:
    config = {**parse_text_config(WALLS[name]["text"]), "mode": mode}
    config["mesh"] = {"throat_res_mm": 8.0, "mouth_res_mm": 20.0}
    horn = HornParts.from_payload(config["horn_parts"])
    grid = full_grid(horn)
    result = build_from_config(config, tmp_path / "horn.msh")
    mesh = meshio.read(result.mesh_path)
    points = mesh.points * 1000.0
    if mode == "infinite-baffle":
        points[:, 2] += grid[0, -1, 2]
    triangles = np.vstack([cells.data for cells in mesh.cells if cells.type == "triangle"])
    groups = np.concatenate([data for cells, data in zip(mesh.cells, mesh.cell_data["gmsh:physical"]) if cells.type == "triangle"])
    assert len(set(groups)) == (3 if mode == "infinite-baffle" else 2)

    edges = collections.Counter(tuple(sorted(edge)) for a, b, c in triangles for edge in ((a, b), (b, c), (c, a)))
    assert max(edges.values()) == 2
    rim = [edge for edge, count in edges.items() if count == 1]
    assert bool(rim) == (mode == "bare")
    assert all(np.allclose(points[list(edge), 2], grid[0, -1, 2], atol=1e-6) for edge in rim)

    # Behind the adapter every wall point is on the exact rectangle.
    z = grid[0, horn.adapter.segments:, 2]
    nodes = points[np.unique(triangles[groups == 1])]
    nodes = nodes[nodes[:, 2] > z[0] + 1e-6]
    half_width = np.interp(nodes[:, 2], z, grid[0, horn.adapter.segments:, 0])
    half_height = np.interp(nodes[:, 2], z, grid[horn.quarter_segments, horn.adapter.segments:, 1])
    off = np.maximum(np.abs(nodes[:, 0]) / half_width, np.abs(nodes[:, 1]) / half_height)
    np.testing.assert_allclose(off, 1.0, atol=1e-7)
    # The source is a flat disc at z = 0.
    np.testing.assert_allclose(points[np.unique(triangles[groups == 2]), 2], 0.0, atol=1e-7)


def test_sides_start_at_every_axis_and_corner() -> None:
    horn = HornParts.from_payload(parse_text_config(PLAIN)["horn_parts"])
    sides = sector_columns(horn)
    assert [side[0] for side in sides] == [0, 1, 4, 7, 8, 9, 12, 15]
    assert sides[-1][-1] == 0


def test_preview_shows_the_wall_and_its_size() -> None:
    config = parse_text_config(CURVED)
    preview = build_preview_geometry(config)
    assert [surface.role for surface in preview.surfaces] == ["horn.inner", "source_cap"]
    grid = wall(CURVED)
    size = np.ptp(grid, axis=(0, 1))
    np.testing.assert_allclose(np.ptp(preview.surfaces[0].positions, axis=0), size, rtol=1e-12)
    np.testing.assert_allclose(preview.metadata["dimensions_mm"]["horn_overall"], size)
    assert preview.metadata["fidelity"]["horn.inner"]["max_chord_error_mm"] < 0.05


def test_payload_survives_json_and_refuses_changes() -> None:
    config = json.loads(json.dumps(parse_text_config(CURVED)))
    np.testing.assert_array_equal(resolve_geometry(config).geometry.inner_points, wall(CURVED))
    for change in ({"contract_revision": 2}, {"parts": []}, {"unknown": 1}, {"throat_radius": float("nan")}, {"angular_segments": 6},
                   {"throat_radius": "12.7"}, {"angular_segments": 16.0}, {"throat_angle": True}):
        with pytest.raises(ConfigError):
            build_geometry_params({**config, "horn_parts": {**config["horn_parts"], **change}})
    whole = {**config["horn_parts"], "throat_angle": 8}  # an editor may write 8 for 8.0
    assert HornParts.from_payload(whole).fingerprint == HornParts.from_payload(config["horn_parts"]).fingerprint
    with pytest.raises(ConfigError):
        build_geometry_params({**config, "formula": "OSSE"})
    with pytest.raises(ConfigError, match="mesh.wall_thickness_mm"):
        build_geometry_params({**config, "mesh": {"wall_thickness_mm": 5}})


def test_settings_that_ath_ignores_are_named() -> None:
    extra = "Scale = 2\nMorph.TargetShape = 1\nMEH = 1\nMatchSlopes = 1\nMesh.WallThickness = 5\nMesh.Enclosure = {\nDepth = 100\n}\n"
    with collect_ignored_ath_items() as ignored:
        text = PLAIN.replace("a = 30\n", "a = 30\nMatchSlopes = 1\n") + extra
        np.testing.assert_array_equal(wall(text), wall(PLAIN))
    assert {"Scale", "Morph.TargetShape", "MEH", "MatchSlopes", "Mesh.WallThickness", "Mesh.Enclosure",
            "Horn.Part:1.H.MatchSlopes"} == {name for name, _value, _reason in ignored}


@pytest.mark.parametrize(("old", "new", "named"), [
    ("H = {", "D = {\nR = 60\nr0 = 15\na = 50\n}\nH = {", "Horn.Part:1.D"),
    ("a = 30\n", "a = 30\nE = {\nSd = 100\n}\n", "Horn.Part:1.H.E"),
    ("a = 30\n", "a = 30\nh = 3\n", "Horn.Part:1.H.h"),
    ("a = 30\n", "a = 30 + 2*cos(p)\n", "Horn.Part:1.H.a"),
    ("a = 30\n", "a = 30\ns = 0.5\nq = 1\n", "Horn.Part:1.H.q"),
    ("a = 30\n", "a = -80\n", "narrows to nothing"),
    ("L = 1\n", "", "Horn.Part:1.L"),
    ("L = 1\n", "L = -0.2\n", "Horn.Part:1.L"),
    ("Width = 30\n", "", "Horn.Adapter.Width"),
    ("L = 10\n", "L = 0\n", "Horn.Adapter.Segments"),
    ("Width = 30\n", "Width = 30\nNC = 4\n", "Horn.Adapter.NC"),
    ("Width = 30\n", "Width = 30\nWidth = 31\n", "given twice"),
    ("Width = 30\n", "Width = 3000\n", "Mesh.AngularSegments"),
    ("HornGeometry = 2\n", "", "HornGeometry"),
    ("Length = 100\n", "", "Length"),
    ("Length = 100\n", "Length = 100\nThroat.Ext.Length = 5\n", "Throat.Ext.Length"),
    ("Length = 100\n", "Length = 100\nMesh.SubdomainSlices = 3\n", "Mesh.SubdomainSlices"),
    ("Length = 100\n", "Length = 100\nABEC.SimType = 2\n", "Mesh.WallThickness"),
    ("Length = 100\n", "Length = 100\nABEC.SimType = 2\nMesh.WallThickness = 0\nMesh.Enclosure = {\nDepth = 100\n}\n", "Mesh.Enclosure"),
])
def test_what_is_not_shown_to_match_is_refused_by_name(old: str, new: str, named: str) -> None:
    with pytest.raises(UserRefusal) as caught:
        parse_text_config(PLAIN.replace(old, new, 1))
    assert named in str(caught.value)


@pytest.mark.parametrize(("line", "own_reader"), [
    ("HornGeometry = 2", True), ("HornGeometry=2.0 ; two profiles", True), ("Horn.Part:1 = {", True),
    ("HornGeometry = 1", False), ("HornGeometry = 2-1", False), ("HornGeometry = 20", False), ("; HornGeometry = 2", False),
])
def test_only_a_horn_of_parts_goes_to_its_reader(line: str, own_reader: bool) -> None:
    assert uses_horn_parts(f"Length = 100\r\n{line}\r\n") is own_reader


def test_an_adapter_written_as_a_value_is_named() -> None:
    with pytest.raises(UserRefusal, match="Horn.Adapter given without HornGeometry = 2"):
        parse_text_config("Length = 100\nHorn.Adapter = 1\n")


def test_free_standing_without_a_wall_is_an_open_horn() -> None:
    config = parse_text_config(PLAIN + "ABEC.SimType = 2\nMesh.WallThickness = 0\n")
    assert (config["formula"], config["mode"]) == (FORMULA, "bare")


def test_a_vertical_offset_that_moves_the_horn_is_refused() -> None:
    free = PLAIN + "ABEC.SimType = 2\nMesh.WallThickness = 0\n"
    with pytest.raises(UserRefusal, match=r"Mesh\.VerticalOffset = 20 moves .* Set it to 0"):
        parse_text_config(free + "Mesh.VerticalOffset = 20\n")
    for nothing in ("0", "0mm", "\"0\""):
        assert np.array_equal(wall(free + f"Mesh.VerticalOffset = {nothing}\n"), wall(PLAIN))


def test_settings_inside_a_report_are_not_the_horn() -> None:
    assert not uses_horn_parts("OSSE = {\nL = 120\n}\nReport = {\nHornGeometry = 2\n}\n")
    assert np.array_equal(wall(PLAIN + "Report = {\nHornGeometry = 1\n}\n"), wall(PLAIN))
