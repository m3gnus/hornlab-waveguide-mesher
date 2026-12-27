"""A new ATH import gives ATH's wall, or is refused by the name of a setting."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pytest

from hornlab_mesher.ath_text_values import read_ath_text_values
from hornlab_mesher.config_builder import _source_auto_angle_deg, build_geometry_params, resolve_enclosure_bounds
from hornlab_mesher.config_parser import ConfigError, parse_text_config
from hornlab_mesher.profile_formulas import calculate_osse, calculate_osse_curve, calculate_rosse, calculate_rosse_curve
from hornlab_mesher.profile_sampling import build_point_grid_arrays
from hornlab_mesher.text_import import TEXT_IMPORT_VERSION, TEXT_IMPORT_VERSION_KEY

FIXTURES = Path(__file__).parent / "fixtures/ath_import/match-or-refuse"
CASES = sorted(path.stem for path in FIXTURES.glob("*.cfg"))
STAMP = "; Waveguide Generator geometry-interpretation: {}\n"

OSSE = "OSSE = {\n  L = 120\n  r0 = 12.7\n  a0 = 10\n  a = 45\n  k = 1.5\n  s = 0.9\n  n = 4\n  q = 0.99\n%s}\n"
ROSSE = "R-OSSE = {\n  R = 180\n  r0 = 15\n  a0 = 8\n  a = 48\n  k = 1.8\n  r = 0.4\n  b = 0.25\n  m = 0.84\n  q = 3.4\n%s}\n"
OLDER = "; Ath version V2025-06\n"
ARC = OLDER + "Throat.Profile = 3\nThroat.Diameter = 25.4\nLength = 120\nCoverage.Angle = 50\n"
RECTANGLE = "Morph.TargetShape = 1\nMorph.TargetWidth = 500\nMorph.TargetHeight = 400\nMorph.CornerRadius = 30\n"


def _text(name: str) -> str:
    return (FIXTURES / f"{name}.cfg").read_text(encoding="utf-8")


def _wall(config) -> np.ndarray:
    return np.asarray(build_point_grid_arrays(build_geometry_params(config)[0])["inner_grid"])


def _ath(name: str) -> np.ndarray:
    blocks = (FIXTURES / f"{name}.csv").read_text(encoding="utf-8").strip().split("\n\n")
    return np.array([[[float(v) for v in row.split(";")] for row in block.splitlines()] for block in blocks])


@pytest.mark.parametrize("name", CASES)
def test_new_import_is_the_wall_ath_exports(name: str) -> None:
    actual, expected = _wall(parse_text_config(_text(name))), _ath(name)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-4)


@pytest.mark.parametrize("name", CASES)
def test_reopening_an_import_with_its_stamp_keeps_the_wall(name: str) -> None:
    config = parse_text_config(_text(name))
    assert config[TEXT_IMPORT_VERSION_KEY] == TEXT_IMPORT_VERSION == "ath-2026-09a-v5"
    if name not in {"circular_arc_with_settings_it_ignores", "older_flat_misspelt_os_k", "settings_beside_a_profile_block",
                    "leading_numbers_and_limits", "names_ath_passes_over", "older_flat_extension_rows",
                    "superformula_list", "superformula_members"}:  # a saved design holds what ATH read, not the author's text
        echo = OLDER if name == "older_flat" else ""  # as Waveguide Generator writes it
        np.testing.assert_array_equal(_wall(parse_text_config(STAMP.format(TEXT_IMPORT_VERSION) + echo + _text(name))),
                                      _wall(config))


#: Sum of all wall coordinates of these designs, built before V5 existed.
SAVED = {
    "extension_morph_start": 28746.031273, "lopsided_osse_enlarged_mouth": 22323.403307, "older_block": 21548.799068,
    "rotated_osse_rectangle": 23188.392356, "slot_fixed_part_rosse": 29460.974886, "steep_rosse": 3642.438428,
    "varying_length_extension": 31284.673164,
    "corner_takes_the_height": 8877.51303, "guide_near_ninety_degrees": 2663.253909, "uneven_cone_a_hair_outside_its_target": 17966.861211,
}


@pytest.mark.parametrize("name", sorted(SAVED))
def test_a_design_saved_as_v4_keeps_its_own_wall(name: str) -> None:
    saved = _wall(parse_text_config(STAMP.format("ath-2026-09a-v4") + _text(name)))
    assert float(np.sum(saved)) == pytest.approx(SAVED[name], abs=1e-6)
    assert np.abs(saved - _ath(name)).max() > 0.1


@pytest.mark.parametrize("header,name,places,total", [
    (STAMP.format("ath-2026-09a-v4"), "mouth_enlarged_once", 32, 63144.351566),
    (STAMP.format("ath-2026-09a-v4"), "one_point_for_a_side", 28, 50820.40303),
    (STAMP.format("ath-2026-09a-v4"), "points_for_the_corner_only", 24, 43213.314869),
    (STAMP.format("ath-2026-09a-v4"), "corner_takes_the_width", 24, 42891.262898),
    (STAMP.format("ath-2026-09a-v4"), "corner_takes_a_side_of_an_enlarged_mouth", 32, 67041.612034),
    ("; Parameter config\n", "corner_takes_the_height", 24, 38994.43994),
    ("; Parameter config\n", "mouth_enlarged_once", 40, 64885.63051),
    ("; Parameter config\n", "one_point_for_a_side", 32, 51133.972702),
    ("; Parameter config\n", "points_for_the_corner_only", 24, 39099.962637),
])
def test_a_saved_rectangle_keeps_its_places_and_its_mouth(header: str, name: str, places: int, total: float) -> None:
    # "; Parameter config" is how the first Waveguide Generator began a saved design. It reads like ATH's text, but is not one.
    saved = _wall(parse_text_config(header + _text(name)))
    assert len(saved) == places
    assert float(np.abs(saved).sum()) == pytest.approx(total, abs=1e-5)


@pytest.mark.parametrize("name", ["steep_rosse", "rotated_osse_rectangle", "slot_fixed_part_rosse"])
def test_scalar_and_array_profiles_agree(name: str) -> None:
    params = build_geometry_params(parse_text_config(_text(name)))[0]
    if params["type"] == "OSSE":
        stations, scalar, curve = np.linspace(0, 120, 9), calculate_osse, calculate_osse_curve
    else:
        stations, scalar, curve = np.linspace(0, 1, 9), calculate_rosse, calculate_rosse_curve
    np.testing.assert_allclose(np.column_stack(curve(stations, 0.3, params)),
                               np.array([scalar(t, 0.3, params) for t in stations]), rtol=0, atol=1e-9)


@pytest.mark.parametrize("quadrants", ["1", "12", "14"])
@pytest.mark.parametrize("name", ["steep_rosse", "rotated_osse_rectangle", "varying_rotation_enlarged_mouth", "short_side",
                                  "lopsided_osse_sized_all_around", "lopsided_rosse_enlarged_mouth"])
def test_a_part_of_the_horn_is_cut_from_the_same_wall(name: str, quadrants: str) -> None:
    text = _text(name)
    part = _wall(parse_text_config(text.replace("Mesh.Quadrants = 1234", f"Mesh.Quadrants = {quadrants}")))
    whole = _ath(name)
    distance = np.abs(part[:, None] - whole[None]).max(axis=(2, 3)).min(axis=1)
    assert len(part) < len(whole) and distance.max() < 5e-4


@pytest.mark.parametrize("text,message", [
    (OSSE % "" + RECTANGLE + "Morph.CornerRadius = 201\n", r"Morph\.CornerRadius = 201 is more than half of Morph\.TargetHeight = 400"),
    (OSSE % "" + "Morph.TargetShape = 1\nMorph.TargetWidth = 60\n", r"Morph\.CornerRadius = 35 \(ATH's value when it is left out\)"),
    ((OSSE % "").replace("L = 120", "L = 30").replace("a = 45", "a = 10").replace("r0 = 12.7", "r0 = 8")
     + "Morph.TargetShape = 1\n", r"Morph\.CornerRadius = 35 is more than half of the .* mm mouth"),
    ((OSSE % "").replace("L = 120", "L = 120 + cos(p)") + RECTANGLE, "length"),
    ((OSSE % "").replace("L = 120", "L = 120 + cos(p)") + "Morph.TargetShape = 2\n", "length"),
    ((ROSSE % "").replace("R = 180", "R = 170 - 25*cos(p-0.7)") + RECTANGLE, "Its depth changes"),
    ((OSSE % "").replace("k = 1.5", "k = 0.5 - 0.8*cos(p)"), r"OSSE\.k = .* is below 0"),
    ((OSSE % "").replace("s = 0.9", "s = -3"), "the OSSE wall crosses the axis"),
    ((OSSE % "").replace("a = 45", "a = 10").replace("a0 = 10", "a0 = 0") + "Rot = -20\n", "the OSSE wall crosses the axis"),
    ((ROSSE % "").replace("b = 0.25", "b = -2") + RECTANGLE, r"R-OSSE\.b = -2 is below 0"),
    (OSSE % "" + "Throat.Ext.Length = 10\nThroat.Ext.Angle = -90\n", r"Throat\.Ext\.Angle = -90 must stay between"),
    (OSSE % "" + "Slot.Length = -4\n", r"Slot\.Length = -4 is below 0"),
    (ROSSE % "  tmax = 0.9 + 0.01*cos(p)\n", r"R-OSSE\.tmax .* changes around the horn"),
    (OSSE % "" + "Scale = 1 + 0.1*cos(p)\n", "Scale = .* changes around the horn"),
    (OSSE % "" + "Scale.Z = 1 + 0.1*cos(p)\n", r"Scale\.Z = .* changes around the horn"),
    (OLDER + OSSE % "" + "Scale.Z = 1.2\n", r"Scale\.Z: the file says that ATH V2025-06 or earlier wrote it"),
    (OLDER + OSSE % "  s1 = 0.3\n  s2 = 0.2\n", r"OSSE\.s1 and OSSE\.s2: the file says"),
    ((OSSE % "").replace("12.7", "-12.7"), r"OSSE\.r0 = -12\.7 must start with a number above 0"),
    (OSSE % "" + "Rot = 2**2\n", r"ATH cannot read Rot = 2\*\*2: it does not know \*\*"),
    (OSSE % "" + "Rot = +2\n", "does not accept a \\+ sign"),
    (OSSE % "" + "Rot = foo(p)\n", "it does not know foo"),
    (OSSE % "" + "Rot = 5 if p > 1 else 0\n", "it does not know if and else"),
    (OSSE % "" + "Rot = 5*(p > 1)\n", "cannot calculate with the answer of a comparison"),
    (OSSE % "" + "Rot = p > 1\n", "gives the answer of a comparison and not a number"),
    (OSSE % "" + "Rot = p > 1 and 45\n", "gives the answer of a comparison and not a number"),
    (OSSE % "" + "Rot = p and 45 or 40\n", r"ATH takes p in front of .* for a yes also where it is 0, .* for example p > 0"),
    (OSSE % "" + "Rot = 0 < p < 2 and 5 or 0\n", "it compares only two values at a time"),
    (OSSE % "" + "Rot = p != 1 and 5 or 0\n", "it does not know !="),
    (OSSE % "" + "Rot = 1_0 + 2\n", "a number written like that"),
    (OSSE % "" + "Rot = 0b11 + 2\n", "a number written like that"),
    (OSSE % "" + "Rot = 5 # turned\n", "it does not know #"),
    ((OSSE % "").replace("a = 45", "a = \uff14\uff15"), "a space or digit that is not an ordinary one"),
    ((OSSE % "").replace("a = 45", "a = 45\u00a0"), "The line a = 45 holds a space or digit that is not an ordinary one"),
    (OSSE % "" + "Mesh.AngularSegments = \uff16\uff14\n", "a space or digit that is not an ordinary one"),
    (OSSE % "" + RECTANGLE + "Mesh.CornerSegments = x\n", r"Mesh\.CornerSegments = x needs a whole number"),
    (OSSE % "" + "Mesh.AngularSegments = 32.5\n", r"Mesh\.AngularSegments = 32\.5 needs a whole number"),
    (OSSE % "" + "GCurve.Type = 1\nGCurve.Width = 60\n", r"GCurve\.Width = 60 is too narrow for this horn: .* Set GCurve\.Width to \d+ or more"),
    (OSSE % "" + "GCurve.Type = 1\n", r"GCurve\.Width must be above 0"),
    (OSSE % "" + "GCurve.Type = 3\nGCurve.Width = 200\n", r"GCurve\.Type = 3 is not supported"),
    (ARC + "Throat.Profile = 4\n", r"Throat\.Profile = 4 is not supported: ATH knows 1 \(OS-SE\) and 3"),
    (ARC + "GCurve.Type = 1\nGCurve.Width = 300\n", r"GCurve\.Type with a circular-arc throat"),
    (ARC + "CircArc.TermAngle = 45\n", r"CircArc\.TermAngle = 45 must stay above 0 and below 90 minus Coverage\.Angle"),
    (ARC + "CircArc.TermAngle = 5 - 6*cos(p)\n", r"CircArc\.TermAngle = .* must stay above 0"),
    (ARC + "CircArc.Radius = 93\n", r"CircArc\.Radius = 93 is too small to reach .* Use \d+ or more"),
    (ARC + "CircArc.Radius = 94\n", r"CircArc\.Radius = 94 turns the wall past a right angle .* Use 146 or more"),
    (ARC.replace("= 50", "= 0"), r"Coverage\.Angle = 0 must stay between 0 and 90 degrees"),
    (ARC.replace("= 50", "= 50 - 45*cos(2*p)"), "closes the horn behind its throat"),
    (OSSE % "" + "Morph.TargetShape = 4\n", r"Morph\.TargetShape = 4 is not supported"),
])
def test_what_cannot_match_is_refused_by_name(text: str, message: str) -> None:
    with pytest.raises((ConfigError, ValueError), match=message):
        _wall(parse_text_config(text))


GUIDE = "GCurve.Type = 1\nGCurve.Width = 300\nGCurve.AspectRatio = 0.8\nMorph.TargetShape = 1\nMorph.CornerRadius = 20\n"
SQUARE = "Morph.TargetShape = 1\nMorph.TargetWidth = 300\nMorph.TargetHeight = 300\nMesh.CornerSegments = 6\n"
UNEVEN = (OSSE % "").replace("a0 = 10", "a0 = 10 + 8*cos(p)")
CONE = "OSSE = {\n  L = 100\n  r0 = 12.5\n  a0 = 45\n  a = 45\n  k = 1\n  s = 0\n  n = 4\n  q = 0.99\n}\n"
WHOLE = CONE.replace("12.5", "35")  # the mouth radius is 135 mm
WHOLE_FLAT = ("Length = 100\nThroat.Diameter = 70\nThroat.Angle = 45\nCoverage.Angle = 45\nOS.k = 1\nTerm.s = 0\n"
              "Term.n = 4\nTerm.q = 0.99\n")
TIE = r"The corners of the mouth \(Mesh\.CornerSegments\) leave an odd number of points for two equal sides, .* Set Mesh\.CornerSegments to 7"


@pytest.mark.parametrize("text,message", [
    (OSSE % "" + RECTANGLE + "Mesh.AngularSegments = 24\nMesh.CornerSegments = 8\n",
     r"Each corner of the mouth takes 7 intervals .* Set Mesh\.AngularSegments to 32 or more"),
    (OSSE % "" + GUIDE + "Morph.TargetHeight = 260\n", r"Morph\.TargetWidth is not given, .* whether ATH takes 300 or 302 mm"),
    (OSSE % "" + GUIDE + "Morph.TargetWidth = 310\n", r"Morph\.TargetHeight is not given, .* whether ATH takes 240 or 242 mm"),
    ((OSSE % "").replace("a = 45", "a = 45 + 0.0000001*cos(2*p)") + SQUARE + "Mesh.AngularSegments = 32\n", TIE),
    # The bulge on the diagonal enlarges both sides alike, but for a rounding error.
    ((OSSE % "").replace("a = 45", "a = 45 - 30*cos(4*p)") + SQUARE + "Mesh.AngularSegments = 32\n", TIE),
    # The 270 mm mouth enlarges both to 280 x 280. ATH changed sides between r0 = 34.9999999, 35 and 35.0000001.
    *((WHOLE.replace("r0 = 35", f"r0 = {r0}") + SQUARE.replace("Width = 300", f"Width = {width}").replace("Height = 300", f"Height = {height}")
       + "Morph.CornerRadius = 20\nMesh.AngularSegments = 32\n", TIE + "$")
      for r0 in ("34.9999999", "35", "35.0000001") for width, height in ((280, 260), (260, 280))),
    (OSSE % "" + RECTANGLE.replace("500", "400").replace("= 30", "= 200"),
     r"Morph\.CornerRadius = 200 is half of both sides of the mouth, and ATH builds no wall then\. Use 199\.99 or less"),
    (OSSE % "" + RECTANGLE.replace("500", "200").replace("400", "200").replace("= 30", "= 100"), "is half of both sides"),
    (CONE + "Morph.TargetShape = 1\nMorph.CornerRadius = 113\n" + "Morph.TargetWidth = 226\n", "is half of both sides"),
    (UNEVEN + GUIDE + "Morph.TargetWidth = 300\nMorph.TargetHeight = 260\nMesh.AngularSegments = 32\n",
     r"Morph\.TargetWidth puts the mouth exactly on the guiding curve of a horn .* Set Morph\.TargetWidth to 301"),
    (UNEVEN + GUIDE + "Morph.TargetWidth = 310\nMorph.TargetHeight = 240.00004\nMesh.AngularSegments = 32\n",
     r"Set Morph\.TargetHeight to 241"),
    (WHOLE + "Morph.TargetShape = 1\n",
     r"Morph\.TargetWidth and Morph\.TargetHeight are not given, and the mouth is exactly 270 mm\. .* takes 270 or 272 mm"),
    (WHOLE.replace("a = 45", "a = 45 - 3*(1-cos(p))") + "Morph.TargetShape = 1\n",
     r"Morph\.TargetWidth is not given, .* Give Morph\.TargetWidth a value, for example 272"),
    (WHOLE + "Morph.TargetShape = 1\nMorph.TargetHeight = 300\nMorph.AllowShrinkage = 1\n", r"Morph\.TargetWidth is not given"),
    (WHOLE_FLAT + "Morph.TargetShape = 1\n", "the mouth is exactly 270 mm"),
])
def test_a_rectangle_ath_breaks_or_leaves_to_rounding_is_refused_at_import(text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_text_config(text)
    assert np.isfinite(_wall(parse_text_config(STAMP.format("ath-2026-09a-v4") + text))).all()


def test_corners_with_too_few_points_come_before_a_varying_depth() -> None:
    text = (ROSSE % "").replace("R = 180", "R = 170 - 25*cos(p-0.7)") + RECTANGLE + "Mesh.AngularSegments = 12\n"
    with pytest.raises(ConfigError, match="Each corner of the mouth takes 5 intervals .* to 24 or more"):
        parse_text_config(text)


@pytest.mark.parametrize("text", [
    OSSE % "" + RECTANGLE + "Mesh.AngularSegments = 32\nMesh.CornerSegments = 8\n",
    OSSE % "" + GUIDE + "Morph.TargetWidth = 310\nMorph.TargetHeight = 260\n",
    (OSSE % "").replace("a = 45", "a = 45 + 0.0000001*cos(2*p)") + SQUARE.replace("= 6", "= 7") + "Mesh.AngularSegments = 32\n",
    OSSE % "" + SQUARE + "Mesh.AngularSegments = 32\n",
    WHOLE + SQUARE.replace("300", "260") + "Morph.CornerRadius = 20\nMesh.AngularSegments = 32\n",
    WHOLE + SQUARE.replace("Width = 300", "Width = 280").replace("Height = 300", "Height = 260").replace("= 6", "= 7")
    + "Morph.CornerRadius = 20\nMesh.AngularSegments = 32\n",
    OSSE % "" + RECTANGLE.replace("500", "400").replace("= 30", "= 199.99"),
    UNEVEN + GUIDE + "Morph.TargetWidth = 301\nMorph.TargetHeight = 260\nMesh.AngularSegments = 32\n",
    UNEVEN + GUIDE + "Morph.TargetWidth = 300.0001\nMorph.TargetHeight = 260\nMesh.AngularSegments = 32\n",
    OSSE % "" + GUIDE + "Morph.TargetWidth = 300\nMorph.TargetHeight = 260\n",  # the same on both sides
    WHOLE + "Morph.TargetShape = 1\nMorph.TargetWidth = 270\nMorph.TargetHeight = 270\n",
    WHOLE + "Morph.TargetShape = 1\nMorph.TargetWidth = 272\nMorph.TargetHeight = 272\n",
    WHOLE + "Morph.TargetShape = 2\n",
    WHOLE.replace("r0 = 35", "r0 = 35.000000001") + "Morph.TargetShape = 1\n",
    (ROSSE % "").replace("R = 180", "R = 150") + "Morph.TargetShape = 1\n",
])
def test_what_those_refusals_ask_for_opens(text: str) -> None:
    assert np.isfinite(_wall(parse_text_config(text))).all()


def test_foreign_characters_outside_the_settings_do_not_matter() -> None:
    text = OSSE % "" + "; caf\u00e9\u00a0\u2013 45\u00b0\nReport = {\nTitle = \uff14\u00a05\n}\n"
    np.testing.assert_array_equal(_wall(parse_text_config("\ufeff" + text)), _wall(parse_text_config(OSSE % "")))


def test_a_guiding_curve_just_wide_enough_opens() -> None:
    guide = OSSE % "" + "GCurve.Type = 1\nGCurve.AspectRatio = 0.7\nGCurve.Width = "
    with pytest.raises(ConfigError, match="is too narrow") as refused:
        parse_text_config(guide + f"{100}\n")
    width = int(re.search(r"GCurve\.Width\W? to (\d+)", str(refused.value))[1])
    mouth = np.abs(_wall(parse_text_config(guide + f"{width}\n"))[:, -1, :2]).max(axis=0)
    np.testing.assert_allclose(mouth, [width / 2, 0.35 * width], rtol=0, atol=1e-6)
    with pytest.raises(ConfigError, match="is too narrow"):
        parse_text_config(guide + f"{width - 1}\n")


@pytest.mark.parametrize("quadrants", ["1", "12", "14", "1234"])
@pytest.mark.parametrize("length", ["120", "120 - 20*cos(p)", "120 + 20*cos(p)", "120 - 20*sin(p)"])
def test_the_back_of_a_box_without_a_depth_is_100_mm_behind_the_throat(length: str, quadrants: str) -> None:
    config = parse_text_config((OSSE % "").replace("L = 120", f"L = {length}") + "Mesh.Enclosure = {\n  EdgeRadius = 5\n}\n"
                               f"ABEC.SimType = 2\nMesh.Quadrants = {quadrants}\n")
    assert resolve_enclosure_bounds(config, warn_prefix=None)["z_back"] == pytest.approx(-100.0, abs=1e-6)


@pytest.mark.parametrize("version", ["ath-2026-09a-v4", "ath-2026-09a-v5"])
def test_only_a_new_import_checks_how_a_formula_is_written(version: str) -> None:
    text = STAMP.format(version) + (OSSE % "").replace("a = 45", "a = 45 if p > 9 else 45") + RECTANGLE
    assert np.isfinite(_wall(parse_text_config(text))).all()


def test_settings_only_the_newer_ath_reads_are_harmless_when_they_change_nothing() -> None:
    plain = _wall(parse_text_config(OLDER + OSSE % ""))
    text = OLDER + OSSE % "  s1 = 0\n  s2 = 0.2\n" + "Scale.Z = 1\n"
    np.testing.assert_array_equal(_wall(parse_text_config(text)), plain)


@pytest.mark.parametrize("flat,expected", [
    ({"Morph.TargetWidth": "300+100"}, {"Morph.TargetWidth": "300"}),
    ({"Morph.TargetWidth": "2000"}, {"Morph.TargetWidth": "1000"}),
    ({"Morph.CornerRadius": "0"}, {"Morph.CornerRadius": "1"}),
    ({"Morph.Rate": "0.5"}, {"Morph.Rate": "1.01"}),
    ({"Morph.AllowShrinkage": "2"}, {"Morph.AllowShrinkage": "0"}),
    ({"Morph.AllowShrinkage": "yes"}, {"Morph.AllowShrinkage": "1"}),
    ({"Rot": "4 -- a remark"}, {"Rot": "4"}),
    ({"Rot": "pow(2,2), 7"}, {"Rot": "pow(2,2)"}),
    ({"Scale": "0.5+0.5"}, {"Scale": "1"}),
    ({"Throat.Ext.Length": "x"}, {"Throat.Ext.Length": "0"}),
    ({"Rot": "p > 1 and 45 or 40"}, {"Rot": "p > 1 and 45 or 40"}),
    ({"Rot": "40 + (p >= 1 and p < 2 and 5 or 0)"}, {"Rot": "40 + (p >= 1 and p < 2 and 5 or 0)"}),
    ({"Rot": "7 % 4 + 9 // 2 - 1e1 + .5"}, {"Rot": "7 % 4 + 9 // 2 - 1e1 + .5"}),
])
def test_values_are_read_as_ath_reads_them(flat: dict[str, str], expected: dict[str, str]) -> None:
    items = {"Morph.TargetShape": "1", **flat}
    blocks = {"OSSE": {"L": "120", "a": "45"}}
    notes = read_ath_text_values(items, blocks)
    assert {key: items[key] for key in expected} == expected
    again = dict(items)
    assert read_ath_text_values(again, blocks) == [] and again == items
    assert all(key in flat and value == flat[key] for key, value, _note in notes)


@pytest.mark.parametrize("extra", ["", "Throat.Ext.Length = 20\nThroat.Ext.Angle = 5\n", "Slot.Length = 7\n"])
@pytest.mark.parametrize("profile", [OSSE, ROSSE], ids=["OSSE", "R-OSSE"])
@pytest.mark.parametrize("section", [{"exponent": 4.0}, {"aspectRatio": 0.7}], ids=["exponent", "aspect"])
def test_a_tiny_turn_barely_moves_a_morphed_horn_with_another_cross_section(profile: str, extra: str, section: dict) -> None:
    params = {**build_geometry_params(parse_text_config(profile % "" + RECTANGLE + extra))[0], "profileSystem": {"crossSection": section}}
    still, turned = (np.asarray(build_point_grid_arrays({**params, "rot": rot})["inner_grid"]) for rot in (0.0, 1e-9))
    np.testing.assert_allclose(turned, still, rtol=0, atol=1e-6)


def test_only_a_new_import_refuses_an_rosse_wall_across_the_axis() -> None:
    text = (ROSSE % "").replace("a0 = 8", "a0 = -30").replace("k = 1.8", "k = 8")
    assert np.isfinite(_wall(parse_text_config(STAMP.format("ath-2026-09a-v4") + text))).all()
    with pytest.raises(ConfigError, match="crosses the axis"):
        _wall(parse_text_config(text))


def test_an_incomplete_superformula_typed_into_an_import_is_refused() -> None:
    params = build_geometry_params(parse_text_config(OSSE % "" + "GCurve.Type = 2\nGCurve.Width = 300\n"))[0]
    with pytest.raises(ValueError, match="needs six values"):
        build_point_grid_arrays({**params, "gcurveSf": "1,1,8"})


@pytest.mark.parametrize("extra", [
    "Morph.TargetShape = 0\nMorph.Rate = \"3\"\nMorph.TargetWidth = 300\n", "GCurve.Type = 0\nGCurve.SF = \"1,1,4,4,4,4\"\n"])
def test_settings_of_a_switch_that_is_off_do_not_matter(extra: str) -> None:
    np.testing.assert_array_equal(_wall(parse_text_config(OSSE % "  _k = 9\n" + extra)), _wall(parse_text_config(OSSE % "")))


@pytest.mark.parametrize("line", ["Morph.TargetShape = 1e999", "GCurve.Type = 1e999", "Scale = 1e200*1e200", "Rot = 1e200*1e200",
                                  "GCurve.Type = 2\nGCurve.Width = 200\nGCurve.SF = 1e999,1,4,1,1,1"])
def test_a_number_without_end_is_refused_by_name(line: str) -> None:
    with pytest.raises(ConfigError, match=line.splitlines()[-1].split(" =")[0] + " = .* finite number"):
        parse_text_config(OSSE % "" + line + "\n")


def test_a_shape_factor_formula_that_comes_out_as_zero_is_zero() -> None:
    zero = _wall(parse_text_config((OSSE % "").replace("k = 1.5", "k = 0")))
    rounded = _wall(parse_text_config((OSSE % "").replace("k = 1.5", "k = 1-cos(p)^2-sin(p)^2")))
    np.testing.assert_allclose(rounded, zero, rtol=0, atol=1e-9)


def test_a_saved_design_keeps_the_sampling_rule_it_states() -> None:
    def saved(echo: str) -> np.ndarray:
        return _wall(parse_text_config(STAMP.format(TEXT_IMPORT_VERSION) + echo + "OSSE = {\n}\n" + _text("older_flat")))
    newer = saved("")
    assert not np.allclose(newer, saved(OLDER))
    np.testing.assert_allclose(newer, _wall(parse_text_config((OSSE % "") + "Mesh.AngularSegments = 32\nMesh.LengthSegments = 10\n"
                                                              "Mesh.Quadrants = 1234\n")), rtol=0, atol=1e-9)


def test_a_slot_formula_that_comes_out_as_zero_is_no_slot() -> None:
    np.testing.assert_allclose(_wall(parse_text_config(OSSE % "" + "Slot.Length = cos(p)^2+sin(p)^2-1\n")),
                               _wall(parse_text_config(OSSE % "")), rtol=0, atol=1e-9)


def test_an_arc_names_the_curve_settings_it_ignores(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        config = parse_text_config(ARC + "CircArc.TermAngle = 12\nTerm.n = 4\nSlot.Length = 9\n")
    np.testing.assert_array_equal(_wall(config), _wall(parse_text_config(ARC + "CircArc.TermAngle = 12\n")))
    for key in ("Term.n", "Slot.Length"):
        assert f"ATH does not use {key} with Throat.Profile = 3" in caplog.text
    assert "CircArc.TermAngle" not in caplog.text


@pytest.mark.parametrize(("coverage", "extra", "angle"), [
    ("50", "", 11.001), ("50", "Throat.Angle = 25\n", 11.001), ("30", "", -28.998), ("50 + 8*sin(p)^4", "", 17.0),
    ("50", "CircArc.TermAngle = 12+5*sin(p)^4\n", 23.873), ("50+9*sin(p)^2", "CircArc.Radius = 300\n", 34.185),
    ("50", "Rot = 4+3*sin(p)^2\n", 16.501), ("50", "Throat.Ext.Length = 20\nThroat.Ext.Angle = 5\nRot = 6\n", 5.0),
])
def test_the_source_cap_of_an_arc_is_the_one_ath_builds(coverage: str, extra: str, angle: float) -> None:
    text = OLDER + f"Throat.Profile = 3\nThroat.Diameter = 40\nLength = 120\nCoverage.Angle = {coverage}\n" + extra
    params = build_geometry_params(parse_text_config(text))[0]
    # ATH's cap heights, read from its mesh as angles; it writes them to 0.001 mm.
    assert _source_auto_angle_deg(params, "OSSE") == pytest.approx(angle, abs=0.005)


def test_an_arc_saved_before_v5_stays_refused() -> None:
    for version in ("ath-2026-09a-v3", "ath-2026-09a-v4"):
        with pytest.raises(ConfigError, match="active flat circular-arc"):
            parse_text_config(STAMP.format(version) + ARC)


def test_a_setting_ath_does_not_use_is_named_and_changes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        config = parse_text_config(ROSSE % "  L = 90\n" + "GCurve.Type = 1\nGCurve.Width = 300\nMorph.Rate = 4\n")
    np.testing.assert_array_equal(_wall(config), _wall(parse_text_config(ROSSE % "")))
    for sentence in ("ATH does not read L inside the R-OSSE block", "ATH uses no guiding curve on an R-OSSE horn",
                     "ATH builds no morph without Morph.TargetShape"):
        assert sentence in caplog.text

@pytest.mark.parametrize("value", ["foo", "0.3, 3"])
def test_the_flat_form_passes_over_s1_whatever_it_holds(value: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        config = parse_text_config(_text("older_flat") + f"s1 = {value}\n")
    np.testing.assert_array_equal(_wall(config), _wall(parse_text_config(_text("older_flat"))))
    assert "ATH does not read s1" in caplog.text
    assert "uses 0.3" not in caplog.text


def test_a_superellipse_guide_passes_over_superformula_values() -> None:
    guide = OSSE % "" + "GCurve.Type = 1\nGCurve.Width = 260\n"
    np.testing.assert_array_equal(_wall(parse_text_config(guide + "GCurve.SF = 1,1,4,4,4,4\nGCurve.SF.m1 = 4\n")),
                                  _wall(parse_text_config(guide)))


def _with_named_values(text: str, refusal: Exception) -> str:
    """The text with every value that a refusal names, as a person would type it."""
    said = " ".join((str(refusal), getattr(refusal, "user_message", ""), getattr(refusal, "next_step", "")))
    said = said.replace("\u201c", "").replace("\u201d", "")
    number, setting = r"([\d.]*\d)", r"((?:(?:Morph|Mesh|GCurve|Slot|R-OSSE)\.\w+|L))"
    named = [found for one in re.findall(rf"Set ({setting[1:-1]} to {number}(?: and {setting[1:-1]} to {number})*)", said)
             for found in re.findall(rf"{setting} to {number}", one[0])]
    named += re.findall(rf"{setting} a value, for example {number}", said)
    named += re.findall(rf"{setting} = \S+ needs a whole number, for example {number}", said)
    named += [("Morph.CornerRadius", value) for value in re.findall(rf"Use (?:at most )?{number}", said)]
    assert named, said
    for name, value in named:
        member = name.removeprefix("R-OSSE.")
        if name == "L" or member != name:
            text = re.sub(rf"(?m)^(\s*){member} = .*$", rf"\g<1>{member} = {value}", text)
        else:
            text = re.sub(rf"(?m)^{re.escape(name)} = .*\n", "", text) + f"{name} = {value}\n"
    return text


GUIDE_300 = "GCurve.Type = 1\nGCurve.Width = {}\nMorph.TargetShape = 1\n"
ALMOST_SQUARE = "Morph.TargetShape = 1\nMorph.TargetWidth = 400\nMorph.TargetHeight = 400.00001\nMorph.CornerRadius = 200\n"
LIFTED = (ROSSE % "").replace("R = 180", "R = 180 + 0.1*cos(2*p)")


@pytest.mark.parametrize("text,settings", [
    # Three at once: the corner, the points for it, and the odd one left over.
    (OSSE % "" + SQUARE.replace("= 6", "= 8") + "Morph.CornerRadius = 160\nMesh.AngularSegments = 24\n",
     ["Morph.CornerRadius", "Mesh.AngularSegments", "Mesh.CornerSegments"]),
    (OSSE % "" + ALMOST_SQUARE, ["Morph.CornerRadius", "Mesh.CornerSegments"]),
    (WHOLE + "Morph.TargetShape = 1\nMorph.CornerRadius = 150\n", ["Morph.TargetWidth", "Morph.TargetHeight", "Morph.CornerRadius"]),
    (OSSE % "" + "Morph.TargetShape = 1\nMorph.TargetWidth = 60\nMorph.TargetHeight = 50\n", ["Morph.CornerRadius"]),
    (OSSE % "" + GUIDE_300.format(60) + "Morph.CornerRadius = 100\n", ["GCurve.Width", "Morph.CornerRadius"]),
    ((OSSE % "").replace("a0 = 10", "a0 = -30") + "GCurve.Type = 1\nGCurve.Width = 100\n", ["GCurve.Width"]),
    (UNEVEN + GUIDE + "Morph.TargetWidth = 300\nMorph.TargetHeight = 240\nMesh.AngularSegments = 32\n",
     ["Morph.TargetWidth", "Morph.TargetHeight"]),
])
def test_doing_what_one_refusal_says_opens_the_file(text: str, settings: list[str]) -> None:
    with pytest.raises(ConfigError) as refused:
        parse_text_config(text)
    assert all(name in str(refused.value) for name in settings)
    assert np.isfinite(_wall(parse_text_config(_with_named_values(text, refused.value)))).all()


def test_a_morph_start_between_two_rows_names_a_start_that_opens() -> None:
    for fixed in range(5, 90):
        text = LIFTED + RECTANGLE + f"Morph.FixedPart = {fixed / 100}\nMesh.LengthSegments = 40\nMesh.AngularSegments = 32\n"
        try:
            parse_text_config(text)
        except ConfigError as refusal:
            assert "falls between two mesh rows" in str(refusal)
            assert np.isfinite(_wall(parse_text_config(_with_named_values(text, refusal)))).all()
            return
    pytest.fail("no start fell between two rows")


def test_every_fault_of_the_text_is_named_at_once() -> None:
    text = ((OSSE % "").replace("a = 45", "a = 2**5").replace("12.7", "-3") + "Rot = foo(p)\nMesh.LengthSegments = 9.5\n"
            "GCurve.Type = 1\nMorph.TargetShape = 4\n")
    with pytest.raises(ConfigError) as refused:
        parse_text_config(text)
    said = str(refused.value)
    for name in ("OSSE.a =", "OSSE.r0 =", "Rot =", "Mesh.LengthSegments =", "GCurve.Width", "Morph.TargetShape ="):
        assert said.count(name) == 1, name
    assert "Make all 6 changes" in refused.value.next_step


def test_sides_count_as_equal_by_one_measure() -> None:
    # ATH's wall is met from 0.0001 mm on; its answer for a much smaller difference hangs on a rounding error.
    for corner_segments in (6, 7):
        with pytest.raises(ConfigError, match=r"is half of both sides of the mouth.* Use 199\.99 or less"):
            parse_text_config(OSSE % "" + ALMOST_SQUARE + f"Mesh.CornerSegments = {corner_segments}\n")
        parse_text_config(OSSE % "" + ALMOST_SQUARE.replace("400.00001", "400.0001") + f"Mesh.CornerSegments = {corner_segments}\n")
    odd = ALMOST_SQUARE.replace("= 200", "= 30")
    with pytest.raises(ConfigError, match="leave an odd number of points for two equal sides"):
        parse_text_config(OSSE % "" + odd)
    parse_text_config(OSSE % "" + odd.replace("400.00001", "400.0001"))


@pytest.mark.parametrize("morph", ["", "Morph.TargetShape = 0\n", "Morph.TargetShape = 2\n"], ids=["none", "off", "circle"])
def test_corner_segments_do_not_matter_without_a_rectangle(morph: str, caplog: pytest.LogCaptureFixture) -> None:
    plain = _wall(parse_text_config(OSSE % "" + morph))
    for value in ("x", "4.5", "4", "12"):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            wall = _wall(parse_text_config(OSSE % "" + morph + f"Mesh.CornerSegments = {value}\n"))
        np.testing.assert_array_equal(wall, plain)
        assert ("ATH uses Mesh.CornerSegments only for a rectangular mouth" in caplog.text) == (value in {"x", "4.5"})


@pytest.mark.parametrize("text,settings", [
    # The length alone is left to the build; with a second fault the import names both.
    ((OSSE % "").replace("L = 120", "L = 120 - 10*sin(p)^2") + RECTANGLE.replace("= 30", "= 210"), ["L", "Morph.CornerRadius"]),
    ((ROSSE % "").replace("R = 180", "R = 180 - 20*sin(p)^2") + RECTANGLE.replace("= 30", "= 210"), ["R-OSSE.R", "Morph.CornerRadius"]),
    (OSSE % "" + SQUARE.replace("= 6", "= 4.5") + "Morph.CornerRadius = 160\nMesh.AngularSegments = 32.5\n",
     ["Mesh.CornerSegments", "Mesh.AngularSegments", "Morph.CornerRadius"]),
    # The first width that is wide enough cannot be reached either: only the one that works is named.
    ("OSSE = {\n  L = 104.7\n  r0 = 21\n  a0 = 11\n  a = 45\n  k = 1.7\n  s = 0.9\n  n = 4\n  q = 0.99\n}\n"
     "GCurve.Type = 1\nGCurve.Width = 60\nMorph.TargetShape = 1\nMorph.CornerRadius = 150\n",
     ["GCurve.Width", "Morph.CornerRadius", "Mesh.CornerSegments"]),
])
def test_every_setting_is_named_once_with_the_value_that_opens(text: str, settings: list[str]) -> None:
    with pytest.raises(ConfigError) as refused:
        parse_text_config(text)
    said = refused.value.user_message.replace("\u201c", "").replace("\u201d", "") + " " + refused.value.next_step
    for name in settings:
        assert len(re.findall(rf"(?:Set|and) {re.escape(name)} to \d|{re.escape(name)} = [^.]*(?:\.\d)?[^.]* (?:Use at most|for example) \d", said)) <= 1
        assert name in said
    assert f"Make all {len(settings)} changes" in refused.value.next_step
    assert np.isfinite(_wall(parse_text_config(_with_named_values(text, refused.value)))).all()


def test_a_morph_start_within_a_thousandth_of_a_row_is_refused() -> None:
    # The row stands at 0.611283 of the depth. ATH's walls started on two rows at 0.610283 and 0.612283, on one at 0.609283.
    text = ("R-OSSE = {\n  R = 171.3 + 0.86*cos(2*p)\n  r0 = 18.7\n  a0 = 10.6\n  a = 45\n  k = 1.24\n  r = 0.6\n  b = 0.16\n"
            "  m = 0.84\n  q = 4.25\n}\nMorph.TargetShape = 1\nMorph.CornerRadius = 100\nMorph.Rate = 4\nMesh.AngularSegments = 64\n"
            "Mesh.LengthSegments = 33\nMesh.CornerSegments = 4\nMorph.FixedPart = ")
    for fixed in (0.610283, 0.612283):
        with pytest.raises(ConfigError, match="falls between two mesh rows"):
            parse_text_config(text + f"{fixed}\n")
    for fixed in (0.607283, 0.615283):
        parse_text_config(text + f"{fixed}\n")


@pytest.mark.parametrize("length,angle,diameter,radius,least", [
    (150, 25, 36, 70, 95), (150, 8, 20, 60, 160), (150, 25, 36, 93, 95), (100, 40, 25.4, 60, None),
])
def test_the_radius_an_arc_refusal_names_is_the_first_that_opens(length, angle, diameter, radius, least) -> None:
    text = (f"Throat.Profile = 3\nLength = {length}\nCoverage.Angle = {angle}\nThroat.Diameter = {diameter}\n"
            "CircArc.Radius = {}\n")
    with pytest.raises(ConfigError, match=r"Use \d+ or more") as refused:
        parse_text_config(text.format(radius))
    named = int(re.search(r"Use (\d+) or more", str(refused.value))[1])
    assert least is None or named == least
    assert np.isfinite(_wall(parse_text_config(text.format(named)))).all()
    with pytest.raises(ConfigError):
        parse_text_config(text.format(named - 1))
