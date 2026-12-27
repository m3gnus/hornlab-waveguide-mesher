"""An enclosure shares the whole mouth edge, also when one side ends further back."""
import meshio
import numpy as np
import pytest
from test_point_grid_contract import _boundary_edges, _triangles_and_tags

from hornlab_mesher.config_builder import build_from_config, resolve_enclosure_bounds, resolve_geometry
from hornlab_mesher.config_parser import parse_text_config
from hornlab_mesher.errors import ConfigError
from hornlab_mesher.shell_facets import CrossingIndex


def _config(length="120-20*cos(p)", quadrants="1234", *, angle=45, margins=(25, 25, 25, 25), edge=10, edge_type=1):
    left, top, right, bottom = margins
    return {
        "formula": "OSSE", "mode": "enclosure",
        "profile": {"L": length, "r0": 12.7, "a0": 10, "a": angle, "k": 1.5, "s": 0.9, "n": 4, "q": 0.99},
        "enclosure": {"depth": 180, "edge": edge, "edge_type": edge_type, "space_l": left, "space_t": top,
                      "space_r": right, "space_b": bottom},
        # An edge shorter than the mesh size is left out, so the mesh must be finer than the edge.
        "mesh": {"angularSegments": 32, "lengthSegments": 20, "throatResolution": 8, "mouthResolution": 14,
                 "rearResolution": 30, "quadrants": quadrants},
    }


def _build(config, path):
    mesh = meshio.read(build_from_config(config, path / "box.msh").mesh_path)
    triangles, tags = _triangles_and_tags(mesh)
    return mesh.points * 1000, triangles, tags


def _assert_closed(points, triangles, cut_axes=()):
    boundary = _boundary_edges(triangles)
    assert bool(boundary) is bool(cut_axes)
    for a, b in boundary:
        assert any(abs(points[a, axis]) < 1e-4 and abs(points[b, axis]) < 1e-4 for axis in cut_axes)
    edges = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    assert np.unique(edges, axis=0, return_counts=True)[1].max() <= 2


@pytest.mark.parametrize("length", ["120-20*cos(p)", "120-20*cos(p)-10*sin(p)", "120-3*cos(p)"])
@pytest.mark.parametrize("edge,edge_type", [(10, 1), (10, 2), (0, 1)], ids=["round", "cut", "sharp"])
def test_box_closes_on_an_uneven_mouth(tmp_path, length, edge, edge_type):
    config = _config(length, edge=edge, edge_type=edge_type)
    points, triangles, _ = _build(config, tmp_path)
    _assert_closed(points, triangles)
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    low, high = points.min(axis=0), points.max(axis=0)
    assert low == pytest.approx([bounds["bx0"], bounds["by0"], bounds["z_back"]], abs=1e-3)
    assert high[:2] == pytest.approx([bounds["bx1"], bounds["by1"]], abs=1e-3)
    side = points[points[:, 0] > bounds["bx1"] - 1e-3]
    assert side[:, 2].max() == pytest.approx(bounds["z_front"] - edge, abs=1e-3)  # the edge itself is built
    assert 0 <= high[2] - bounds["z_front"] < 0.5  # the filled front may bulge a little between its curves


@pytest.mark.parametrize("length,quadrants,axis", [
    ("120-20*cos(p)", "12", 1), ("120-20*sin(p)", "14", 0),
    ("120-60*cos(p)", "12", 1), ("120-60*sin(p)", "14", 0),
])
def test_half_model_is_open_on_its_cut_only(tmp_path, length, quadrants, axis):
    points, triangles, _ = _build(_config(length, quadrants), tmp_path)
    _assert_closed(points, triangles, (axis,))


@pytest.mark.parametrize("quadrants,trig,axis", [("12", "cos", 1), ("14", "sin", 0)])
def test_half_model_of_a_flat_lopsided_mouth(tmp_path, quadrants, trig, axis):
    """The front seam used to cross such a mouth, which left a sector without triangles."""
    points, triangles, _ = _build(_config("120", quadrants, angle=f"45-25*{trig}(p)"), tmp_path)
    _assert_closed(points, triangles, (axis,))


def test_front_leaves_the_horn_free(tmp_path):
    """The slanting front meets the wall at the mouth and nowhere else."""
    config = _config("120-20*cos(p)-10*sin(p)")
    grid = np.asarray(resolve_geometry(config).geometry.inner_points)[:, :-1]
    points, triangles, _ = _build(config, tmp_path)
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    corners = points[triangles]
    radius = np.linalg.norm(corners.mean(axis=1)[:, :2], axis=1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    front = (corners[:, :, 2].min(axis=1) > bounds["z_back"] + 60) & (radius > np.linalg.norm(grid[:, -1, :2], axis=1).max()) & (np.abs(normal[:, 2]) > 0.2 * np.linalg.norm(normal, axis=1))
    assert front.sum() > 20
    wall = np.arange(grid.shape[0] * grid.shape[1]).reshape(grid.shape[:2])
    wall = np.concatenate([wall, wall[:1]])
    a, b, c, d = wall[:-1, :-1], wall[1:, :-1], wall[1:, 1:], wall[:-1, 1:]
    facets = grid.reshape(-1, 3)[np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]).reshape(-1, 3)]
    assert not CrossingIndex(facets).hits(corners[front])


@pytest.mark.parametrize("quadrants,trig,axis", [("12", "cos", 1), ("14", "sin", 0)])
def test_half_model_whose_mouth_barely_reaches_past_the_seam(tmp_path, quadrants, trig, axis):
    config = _config("120", quadrants, angle=f"45-15*{trig}(p)", edge=18)
    config["mesh"]["rearResolution"] = 25
    points, triangles, _ = _build(config, tmp_path)
    _assert_closed(points, triangles, (axis,))


def _ath_text(length, quadrants, box="", *, fresh=True):
    marker = "" if fresh else "; Waveguide Generator geometry-interpretation: ath-2026-09a-v5\n"
    return (f"{marker}OSSE = {{\nL = {length}\nr0 = 12.7\na0 = 10\na = 45\nk = 1.5\ns = 0.9\nn = 4\nq = 0.99\n}}\n"
            f"Mesh.Enclosure = {{\nEdgeRadius = 5\nEdgeType = 1\nSpacing = 30,30,30,30\n{box}}}\n"
            "Mesh.AngularSegments = 32\nMesh.LengthSegments = 20\nMesh.ThroatResolution = 8\n"
            f"Mesh.MouthResolution = 30\nMesh.RearResolution = 40\nABEC.SimType = 2\nMesh.Quadrants = {quadrants}\n")


# Box corners in the .geo files that ATH V2026-09a writes for these texts.
_ATH_BOXES = [
    ("120-20*cos(p)", "1234", [-239.0, -212.0, -100.0], [180.0, 212.0, 100.0]),
    ("120-20*cos(p)", "12", [-239.0, 0.0, -100.0], [180.0, 212.0, 100.0]),
    ("120-20*sin(p)", "14", [0.0, -239.0, -100.0], [212.0, 180.0, 120.0]),
    ("120-12*sin(p)", "1234", [-209.0, -227.0, -100.0], [209.0, 192.0, 120.0]),
    ("120+35*cos(p)-15*sin(p)", "1234", [-160.0, -238.0, -100.0], [262.0, 195.0, 155.0]),
    ("120+20*cos(3*p)", "1234", [-185.0, -222.0, -100.0], [239.0, 222.0, 140.0]),
    ("120-20*sin(p)^2", "1", [0.0, 0.0, -100.0], [209.0, 180.0, np.float64(120.0)]),
]


@pytest.mark.parametrize("length,quadrants,low,high", _ATH_BOXES)
def test_new_import_gets_the_box_of_ath(length, quadrants, low, high):
    config = parse_text_config(_ath_text(length, quadrants))
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    assert [bounds["bx0"], bounds["by0"], bounds["z_back"]] == pytest.approx(low, abs=1e-6)
    assert [bounds["bx1"], bounds["by1"], bounds["z_front"]] == pytest.approx(high, abs=1e-6)


def test_new_import_with_a_mouth_past_its_front_is_closed(tmp_path):
    config = parse_text_config(_ath_text("120-20*cos(p)", "1234"))
    points, triangles, _ = _build(config, tmp_path)
    _assert_closed(points, triangles)
    assert points[:, 2].max() == pytest.approx(140, abs=0.1)


def test_saved_design_keeps_its_box():
    """Only a new import follows ATH; a stored text keeps the most forward point as its front."""
    config = parse_text_config(_ath_text("120-20*cos(p)", "1234", "Depth = 240\n", fresh=False))
    assert "front_at_first_profile" not in config["enclosure"]
    assert resolve_enclosure_bounds(config, warn_prefix=None)["z_front"] == pytest.approx(140)


def test_even_mouth_needs_no_correction():
    config = parse_text_config(_ath_text("120", "1234"))
    assert "front_at_first_profile" not in config["enclosure"]
    assert [config["enclosure"][f"space_{side}_mm"] for side in "ltrb"] == [30, 30, 30, 30]


def test_saved_import_keeps_the_front_of_ath():
    text = _ath_text("120-20*cos(p)", "1234", "Depth = 200\nFrontAtFirstProfile = 1\n", fresh=False)
    config = parse_text_config(text)
    assert config["enclosure"]["front_at_first_profile"] is True
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    assert (bounds["z_back"], bounds["z_front"]) == pytest.approx((-100, 100))


def test_front_setting_of_a_saved_import_is_unknown_in_an_ath_file():
    with pytest.raises(ConfigError, match="FrontAtFirstProfile"):
        parse_text_config(_ath_text("120-20*cos(p)", "1234", "FrontAtFirstProfile = 1\n"))


def test_both_sides_of_a_cut_get_the_same_correction():
    """The mirrored side has no box face here, but a caller may build the whole horn from this config."""
    half = parse_text_config(_ath_text("120-12*sin(p)", "14"))["enclosure"]
    whole = parse_text_config(_ath_text("120-12*sin(p)", "1234"))["enclosure"]
    assert half == whole
    assert half["space_l_mm"] == half["space_r_mm"] == 29


@pytest.mark.parametrize("length,box,back,front", [
    ("120-20*cos(p)", "", -100, 100), ("120-12*sin(p)", "", -100, 120), ("120-12*sin(p)", "Depth = 200\n", -80, 120)])
@pytest.mark.parametrize("quadrants", ["1", "12", "14", "1234"])
def test_front_and_back_of_ath_do_not_depend_on_the_built_part(length, box, back, front, quadrants):
    """Also where the named part, taken alone, looks as if its first profile were the furthest."""
    config = parse_text_config(_ath_text(length, quadrants, box))
    for part in (quadrants, 1234):
        built = {**config, "mesh": {**config["mesh"], "quadrants": part}}
        bounds = resolve_enclosure_bounds(built, warn_prefix=None)
        assert (bounds["z_back"], bounds["z_front"]) == pytest.approx((back, front), abs=1e-6)


_ROSSE = """R-OSSE = {{
R = {radius}
r0 = 14
a0 = 8
a = 48
k = 1.6
r = 0.4
b = 0.25
m = 0.84
q = 3.4
}}
Mesh.Enclosure = {{
EdgeRadius = 5
Depth = 230
Spacing = 30,30,30,30
}}
Mesh.AngularSegments = 32
Mesh.LengthSegments = 20
ABEC.SimType = 2
"""


# Left, right, bottom and top of the box in the .geo files of ATH V2026-09a.
@pytest.mark.parametrize("radius,extra,expected", [
    ("150", "", (-180, 181, -180, 181)), ("133", "", (-163, 164, -163, 164)),
    ("127.5", "", (-158, 158, -158, 158)), ("149.9999", "", (-180, 180, -180, 180)),
    ("150.0001", "", (-181, 181, -181, 181)), ("150-10*sin(p)^2", "", (-180, 181, -170, 171)),
    ("150", "Morph.TargetShape = 1\nMorph.TargetWidth = 420\nMorph.TargetHeight = 360\n", (-240, 241, -210, 211)),
])
@pytest.mark.parametrize("quadrants", ["1234", "1"])
def test_ath_goes_to_the_next_millimetre_right_and_up(radius, extra, expected, quadrants):
    config = parse_text_config(_ROSSE.format(radius=radius) + extra + f"Mesh.Quadrants = {quadrants}\n")
    for part in (quadrants, "1234"):
        bounds = resolve_enclosure_bounds({**config, "mesh": {**config["mesh"], "quadrants": part}}, warn_prefix=None)
        left, right, bottom, top = expected
        if quadrants == "1":  # ATH mirrors the quarter, so the whole box is even
            left, bottom = -right, -top
        assert (bounds["bx1"], bounds["by1"]) == (right, top)
        assert (bounds["bx0"], bounds["by0"]) == ((0, 0) if part == "1" else (left, bottom))


def test_a_saved_box_keeps_its_own_rounding():
    text = _ROSSE.format(radius="150")
    for version in ("v2", "v3", "v4", "v5"):
        saved = parse_text_config(f"; Waveguide Generator geometry-interpretation: ath-2026-09a-{version}\n" + text)
        assert resolve_enclosure_bounds(saved, warn_prefix=None)["bx1"] == 180


@pytest.mark.parametrize("quadrants,left,bottom", [("", 31, 31), ("1", 31, 31), ("12", 30, 31), ("14", 31, 30), ("1234", 30, 30)])
def test_a_side_behind_a_cut_has_the_margin_of_the_side_it_mirrors(quadrants, left, bottom):
    line = f"Mesh.Quadrants = {quadrants}\n" if quadrants else ""
    box = parse_text_config(_ROSSE.format(radius="150") + line)["enclosure"]
    assert [box[f"space_{side}_mm"] for side in "lrbt"] == [left, 31, bottom, 31]


def _disc(quadrants="1234", spacing="30,30,30,30", box="", extra=""):
    return (f"R-OSSE = {{\nR = 150\nr0 = 14\na0 = 8\na = 48\nk = 1.6\nr = 0.4\nb = 0.25\nm = 0.84\nq = 3.4\n}}\n"
            f"Mesh.Enclosure = {{\nEdgeRadius = 5\nDepth = 230\nSpacing = {spacing}\n{box}}}\n"
            f"Mesh.AngularSegments = 32\nABEC.SimType = 2\nMesh.Quadrants = {quadrants}\n{extra}")


@pytest.mark.parametrize("quadrants,spacing,right_top,left_bottom", [
    ("1", "30,30,20,20", [181.0, 181.0], [-181.0, -181.0]),
    ("1", "30,30,0,0", [181.0, 181.0], [-181.0, -181.0]),
    ("12", "30,30,30,0", [181.0, 181.0], [-180.0, -181.0]),
    ("14", "30,30,0,30", [181.0, 181.0], [-181.0, -180.0]),
    ("1234", "0,30,30,30", [151.0, 181.0], [-180.0, -180.0]),
])
def test_a_mirrored_side_takes_the_margin_of_the_side_ath_builds(quadrants, spacing, right_top, left_bottom):
    config = parse_text_config(_disc(quadrants, spacing))
    config["mesh"]["quadrants"] = "1234"
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    assert [bounds["bx1"], bounds["by1"], bounds["bx0"], bounds["by0"]] == right_top + left_bottom


def test_a_mirrored_side_may_have_as_little_room_as_the_built_side():
    config = parse_text_config(_disc("1", "0.2,0.2,30,30").replace("R = 150", "R = 147.3"))
    config["mesh"]["quadrants"] = "1234"
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    assert [bounds["bx0"], bounds["bx1"], bounds["by0"], bounds["by1"]] == pytest.approx([-148.2, 148.2, -148.2, 148.2])


def test_a_guiding_curve_without_a_margin_keeps_a_box():
    text = _ath_text(120, "1", "Depth = 230\n").replace("30,30,30,30", "0,40,0,40")
    enclosure = parse_text_config(text + "GCurve.Type = 1\nGCurve.Width = 300\nGCurve.AspectRatio = 1\nGCurve.Dist = 1\n")["enclosure"]
    assert [enclosure[f"space_{side}_mm"] for side in "rtlb"] == [1.0, 40.0, 1.0, 40.0]


def test_the_mirrored_side_of_a_lopsided_horn_is_not_narrower_than_the_built_one():
    """ATH builds the half x >= 0, whose edge is at 150 mm."""
    config = parse_text_config(_disc("14", "20,20,40,40").replace("R = 150", "R = 140+10*cos(p)"))
    config["mesh"]["quadrants"] = "1234"
    bounds = resolve_enclosure_bounds(config, warn_prefix=None)
    assert [bounds["bx0"], bounds["bx1"]] == [-171.0, 171.0]


@pytest.mark.parametrize("quadrants,low", [("1", [-181.0, -301.0]), ("12", [-180.0, -301.0]), ("1234", [-180.0, -300.0])])
def test_a_woofer_does_not_change_which_side_ath_mirrors(quadrants, low):
    woofer = "LFSource.A = {\nSpacing = 10\nRadius = 40\nSID = 2\n}\n"
    bounds = resolve_enclosure_bounds(parse_text_config(_disc(quadrants, "30,150,30,150", woofer)), warn_prefix=None)
    assert [bounds["bx0"], bounds["by0"]] == low
    assert [bounds["bx1"], bounds["by1"]] == [181.0, 301.0]


@pytest.mark.parametrize("spacing", ["30,30,0,30", "0,0,0,0", "-0.5,30,30,30"])
def test_margins_stay_as_written_where_one_is_missing(spacing):
    enclosure = parse_text_config(_disc(spacing=spacing))["enclosure"]
    assert [enclosure[f"space_{side}_mm"] for side in "rtlb"] == [float(value) for value in spacing.split(",")]


@pytest.mark.parametrize("quadrants", ["1", "12"])
def test_a_woofer_below_a_quarter_horn_keeps_its_room(quadrants):
    woofer = "LFSource.B = {\nSpacing = 20\nRadius = 50\nSID = 2\n}\n"
    config = parse_text_config(_disc(quadrants, "30,30,30,150", woofer))
    assert config["enclosure"]["space_b_mm"] == 151.0
    resolve_enclosure_bounds(config, warn_prefix=None)


def test_a_morph_on_a_guiding_curve_ends_where_ath_ends_it():
    text = (_ath_text(120, "1234", "Depth = 230\n") + "GCurve.Type = 1\nGCurve.Width = 300\nGCurve.AspectRatio = 0.8\n"
            "GCurve.Dist = 1\nMorph.TargetShape = 1\nMorph.TargetWidth = 420\nMorph.TargetHeight = 360\n")
    bounds = resolve_enclosure_bounds(parse_text_config(text), warn_prefix=None)
    assert [bounds["bx0"], bounds["bx1"], bounds["by0"], bounds["by1"]] == [-240.0, 241.0, -210.0, 211.0]


@pytest.mark.parametrize("quadrants", ["1", "1234"])
def test_a_guiding_curve_keeps_an_even_box(quadrants):
    """Not ATH's box: rounding noise decides there, and it can be 1 mm larger."""
    text = _ath_text(120, quadrants, "Depth = 230\n") + "GCurve.Type = 1\nGCurve.Width = 300\nGCurve.AspectRatio = 1\nGCurve.Dist = 1\n"
    enclosure = parse_text_config(text)["enclosure"]
    assert {enclosure[f"space_{side}_mm"] for side in "ltrb"} == {30.0}
