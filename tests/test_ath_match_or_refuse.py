"""A new ATH import gives ATH's wall, or is refused by the name of a setting."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from hornlab_mesher.ath_text_values import read_ath_text_values
from hornlab_mesher.config_builder import build_geometry_params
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
    if name not in {"leading_numbers_and_limits", "names_ath_passes_over", "older_flat_extension_rows",
                    "superformula_list", "superformula_members"}:  # a saved design holds what ATH read, not the author's text
        echo = OLDER if name == "older_flat" else ""  # as Waveguide Generator writes it
        np.testing.assert_array_equal(_wall(parse_text_config(STAMP.format(TEXT_IMPORT_VERSION) + echo + _text(name))),
                                      _wall(config))


#: Sum of all wall coordinates of these designs, built before V5 existed.
SAVED = {
    "extension_morph_start": 28746.031273, "lopsided_osse_enlarged_mouth": 22323.403307, "older_block": 21548.799068,
    "rotated_osse_rectangle": 23188.392356, "slot_fixed_part_rosse": 29460.974886, "steep_rosse": 3642.438428,
    "varying_length_extension": 31284.673164,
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
    (OSSE % "" + "GCurve.Type = 1\n", r"GCurve\.Width must be above 0"),
    (OSSE % "" + "GCurve.Type = 3\nGCurve.Width = 200\n", r"GCurve\.Type = 3 is not supported"),
    (OSSE % "" + "Morph.TargetShape = 4\n", r"Morph\.TargetShape = 4 is not supported"),
])
def test_what_cannot_match_is_refused_by_name(text: str, message: str) -> None:
    with pytest.raises((ConfigError, ValueError), match=message):
        _wall(parse_text_config(text))


GUIDE = "GCurve.Type = 1\nGCurve.Width = 300\nGCurve.AspectRatio = 0.8\nMorph.TargetShape = 1\nMorph.CornerRadius = 20\n"
SQUARE = "Morph.TargetShape = 1\nMorph.TargetWidth = 300\nMorph.TargetHeight = 300\nMesh.CornerSegments = 6\n"
TIE = r"The corners of the mouth \(Mesh\.CornerSegments\) leave an odd number of points for two equal sides, .* Set Mesh\.CornerSegments to 7"


@pytest.mark.parametrize("text,message", [
    (OSSE % "" + RECTANGLE + "Mesh.AngularSegments = 24\nMesh.CornerSegments = 8\n",
     r"Each corner of the mouth takes 7 intervals .* Set Mesh\.AngularSegments to 32 or more"),
    (OSSE % "" + GUIDE + "Morph.TargetHeight = 260\n", r"Morph\.TargetWidth is not given, .* whether ATH takes 300 or 302 mm"),
    (OSSE % "" + GUIDE + "Morph.TargetWidth = 310\n", r"Morph\.TargetHeight is not given, .* whether ATH takes 240 or 242 mm"),
    ((OSSE % "").replace("a = 45", "a = 45 + 0.000001*cos(2*p)") + SQUARE + "Mesh.AngularSegments = 32\n", TIE),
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
    (OSSE % "").replace("a = 45", "a = 45 + 0.000001*cos(2*p)") + SQUARE.replace("= 6", "= 7") + "Mesh.AngularSegments = 32\n",
    OSSE % "" + SQUARE + "Mesh.AngularSegments = 32\n",
])
def test_what_those_refusals_ask_for_opens(text: str) -> None:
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
