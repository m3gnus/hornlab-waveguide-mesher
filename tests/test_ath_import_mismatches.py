"""ATH V2026-09a import witnesses and native authoring boundaries."""
from pathlib import Path
import json
import re

import meshio
import numpy as np
import pytest

from hornlab_mesher.config_parser import ConfigError, parse_text_config
from hornlab_mesher.errors import UserRefusal
from hornlab_mesher.config_builder import build_geometry_params, resolve_geometry, build_from_config
from hornlab_mesher.profile_sampling import build_point_grid_arrays
from hornlab_mesher.profile_formulas import calculate_osse, calculate_osse_curve
from hornlab_mesher.preview import build_preview_geometry, PreviewOptionsV1
from hornlab_mesher.text_import import (TEXT_IMPORT_VERSION_KEY, TEXT_IMPORT_V1, TEXT_IMPORT_V2,
                                        TEXT_IMPORT_V3, TEXT_IMPORT_VERSION)

#: A design saved before fresh imports followed ATH's own reading of the text.
SAVED = '; Waveguide Generator geometry-interpretation: ath-2026-09a-v4\n'

FIXTURES = Path(__file__).parent / 'fixtures/ath_import/ath-v2026-09a'
GRID_CASES = ['m3_rosse_nomorph', 'm4_enc', 'm5_osse_omit_a_s', 'm5_rosse_omit_all',
              'm6_var_wall', 'm7_rot_none', 'm7_rot_in', 'm7_rot_top', 'm7_rot_both', 'm10_ext_rot']
# Morph and angular-sampling rules; see the fixture README for what each pins.
MORPH_CASES = ['m3_rosse_morph', 'rm_fp0', 'rm_fp05', 'rm_fp1', 'rm_rate1', 'rm_ls10', 'rm_tmax095',
               'rm_circ_var', 'rm_implicit', 'rm_cap', 'rm_wh', 'rm_cs8', 'rm_na100',
               'rm_wall', 'ao_cs4', 'ao_fp1', 'ao_rate1']


def config(name):
    return parse_text_config((FIXTURES / f'{name}.cfg').read_text())


def reference(name):
    return np.array([[[float(v) for v in row.split(';')] for row in block.splitlines()]
                     for block in (FIXTURES / f'{name}.csv').read_text().strip().split('\n\n')])


@pytest.mark.parametrize('name', GRID_CASES + MORPH_CASES)
@pytest.mark.parametrize('quadrants', ['1', '1234'])
def test_grid_matches_ath_v2026_09a(name, quadrants):
    cfg = config(name)
    cfg['mesh']['quadrants'] = quadrants
    actual = build_point_grid_arrays(build_geometry_params(cfg)[0])['inner_grid']
    expected = reference(name)
    if quadrants == '1':
        expected = expected[:len(expected)//4 + 1]
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)


def _grid(cfg):
    return build_point_grid_arrays(build_geometry_params(cfg)[0])['inner_grid']


@pytest.mark.parametrize('extra', [
    'block_rot', 'top_arcterm', 'top_trunc', 'scale_one', 'scale_expr', 'scale_func',
])
def test_rosse_noop_item_grid_matches_ath(extra):
    # ATH V2026-09a exported these variants byte-identically to the
    # captured m3_rosse_nomorph profile; the active placements differ.
    text = (FIXTURES / 'm3_rosse_nomorph.cfg').read_text()
    if extra == 'block_rot':
        assert text.count('q = 3.4\n}') == 1
        text = text.replace('q = 3.4\n}', 'q = 3.4\nRot = 30\n}')
    else:
        text += {'top_arcterm': '\narcterm = 160\n',
                 'top_trunc': '\ntrunc = 20\n',
                 'scale_one': '\nScale.Z = 1\n',
                 'scale_expr': '\nScale.Z = 0.5+0.5\n',
                 'scale_func': '\nScale.Z = sin(pi/2)\n'}[extra]
    np.testing.assert_allclose(_grid(parse_text_config(text)), reference('m3_rosse_nomorph'),
                               rtol=0, atol=2e-4)


def test_rosse_morph_starting_on_the_rollback_matches_ath():
    # FixedPart 0.9 starts beyond the mouth's z, where factors turn negative
    # and cross the axis; ATH amplifies its 1e-6 mm CSV rounding there.
    np.testing.assert_allclose(_grid(config('rm_fp09')), reference('rm_fp09'), rtol=0, atol=2e-3)


def test_rosse_rollback_start_with_fractional_rate_is_refused_by_name():
    # ATH writes NaN rows for this: a negative blend has no real 2.5th power.
    text = (FIXTURES / 'rm_fp09.cfg').read_text().replace('Morph.FixedPart = 0.9', 'Morph.FixedPart = 0.9\nMorph.Rate = 2.5')
    with pytest.raises(ValueError, match='beyond the mouth'):
        _grid(parse_text_config(text))


def _assert_wg_morph_on_target(grid):
    x, y = np.abs(grid[:, -1, 0]), np.abs(grid[:, -1, 1])
    on_side = np.minimum(np.abs(x - 160), np.abs(y - 160))
    corner = np.hypot(np.maximum(x - 140, 0), np.maximum(y - 140, 0))
    assert np.all((on_side < 1e-9) | (np.abs(corner - 20) < 1e-9))
    # WG's own morph never carries the rollback past the mouth's radius.
    radius = np.hypot(grid[..., 0], grid[..., 1])
    assert np.all(radius.max(axis=1) <= radius[:, -1] + 1e-9)


def test_rosse_morph_with_slightly_varying_depth_matches_ath():
    np.testing.assert_allclose(_grid(config('rm_var_small')), reference('rm_var_small'), rtol=0, atol=2e-4)


def _varying(extra='', **terms):
    text = (FIXTURES / 'rm_var_small.cfg').read_text().replace('R = 150 - 2*cos(p)^2', 'R = 150')
    for key, value in terms.items():
        text, count = re.subn(rf'(?m)^{key} = .*$', lambda _: f'{key} = {value}', text)
        assert count == 1, key
    return text + extra


# The last variation ATH V2026-09a still morphed and the first it refused
# ("attempt to stretch a variable-length profile!"), found by bisection.
@pytest.mark.parametrize('term,shape,morphs,refuses', [
    ('R', '150 - {}*cos(p)^2', 2.10371, 2.10379),
    ('R', '150 - {}*sin(p)^2', 2.10371, 2.10379),
    ('a', '50 - {}*cos(p)^2', 0.08096, 0.08102),
    ('R', '100 - {}*cos(p)^2', 2.43048, 2.43056),
])
def test_rosse_rectangle_morph_limit_is_aths(term, shape, morphs, refuses):
    assert _grid(parse_text_config(_varying(**{term: shape.format(morphs)}))).size
    with pytest.raises(ConfigError, match='same whole millimetre'):
        parse_text_config(_varying(**{term: shape.format(refuses)}))


def test_rosse_rectangle_ath_builds_unmorphed_is_refused():
    with pytest.raises(ConfigError, match='from about 50 to 98 mm.*ATH builds no rectangle'):
        config('rm_var_large')


@pytest.mark.parametrize('extra,terms,name', [
    ('Throat.Ext.Length = 8\n', {}, 'Throat.Ext.Length'),
    ('Slot.Length = 4\n', {}, 'Slot.Length'), ('', {'m': '0.85 + 0.0001*sin(p)^2'}, 'm'),
    ('', {'q': '3.4\ntmax = 0.95'}, 'tmax')])
def test_rosse_rectangle_with_varying_depth_refuses_unproven_settings(extra, terms, name):
    with pytest.raises(UserRefusal, match='match with ATH has not been shown together with ') as refused:
        parse_text_config(_varying(extra, R='150 - 2*cos(p)^2', **terms))
    assert f'together with “{name}”.' in refused.value.user_message
    if name != 'm':
        parse_text_config(_varying(extra, **terms))  # constant depth is unaffected


def test_rosse_rectangle_with_an_ambiguous_morph_start_is_refused():
    # ATH starts this morph on different rows around the mouth (5.19 mm apart).
    text = _varying('Morph.Rate = 2\n', R=197.1473, r0=8.3248, a0=14.0979, a=58.318, k=1.5578,
                    r='0.2737 - 0.000882*sin(p)^2', b=0.3416, m=0.9287, q=3.1588)
    text = text.replace('TargetWidth = 320', 'TargetWidth = 444').replace('TargetHeight = 320', 'TargetHeight = 452')
    with pytest.raises(ConfigError, match='start of the morph falls between two mesh rows'):
        parse_text_config(text)


@pytest.mark.parametrize('term', ['2.12*sin(4*p)^2', '20*abs(sin(4*p))^150'])
def test_rosse_rectangle_variation_between_mesh_rows_is_refused(term):
    # ATH V2026-09a refuses both, although its own meridians miss the first.
    with pytest.raises(ConfigError, match='same whole millimetre'):
        parse_text_config(_varying(R=f'150 - {term}'))


@pytest.mark.parametrize('terms', [{'R': '1e999*cos(p)^2'}, {'b': '1e999'}, {'r': '1e999'}])
def test_non_finite_rosse_rectangle_fails_instead_of_searching_forever(terms):
    with pytest.raises((ValueError, ConfigError)):
        _grid(parse_text_config(_varying(**terms)))


def test_varying_depth_is_the_same_wall_in_either_ath_version():
    # ATH V2025-06 and V2026-09a export the same R-OSSE rectangle.
    text = _varying(R='150 - 2*cos(p)^2')
    np.testing.assert_array_equal(_grid(parse_text_config('; Ath version V2025-06\n' + text)),
                                  _grid(parse_text_config(text)))


@pytest.mark.parametrize('echo', ['', '; Ath version V2025-06\n'])
def test_varying_slot_on_a_constant_body_is_refused_at_import(echo):
    with pytest.raises(ConfigError, match='a match with ATH has not been shown'):
        parse_text_config(echo + _varying('Slot.Length = 4*cos(p)^2\n'))


def test_saved_older_ath_design_edited_to_a_varying_depth_is_refused():
    cfg = parse_text_config(SAVED + '; Ath version V2025-06\n' + _varying())
    cfg['profile']['R'] = '150 - 2*cos(p)^2'
    with pytest.raises(ConfigError, match='V2025-06 or earlier'):
        _grid(cfg)


def _quarter(**terms):
    # sqrt(sin(p)) and cos(p)^2.5 exist only in part of the circle.
    return _varying('Mesh.Quadrants = 1\n', **terms)


@pytest.mark.parametrize('terms', [{'q': '3.4 + 0.5*cos(p)^2.5'}, {'q': '3.4+0.1*sqrt(sin(p))'}])
def test_constant_depth_quarter_model_may_use_expressions_valid_in_its_part(terms):
    assert _grid(parse_text_config(_quarter(**terms))).size


@pytest.mark.parametrize('terms', [{'R': '150 - 2*cos(p)^2.5'}, {'r': '0.4 + 0*sqrt(sin(p))'}])
def test_a_depth_only_valid_in_a_quarter_is_refused_at_import(terms):
    # ATH finds no depth for such a horn and builds it without the rectangle.
    with pytest.raises(ConfigError, match='not valid all the way around'):
        parse_text_config(_quarter(**terms))


def test_rounding_noise_in_m_is_not_a_varying_m():
    parse_text_config(_varying(R='150 - 2*cos(p)^2', m='0.85*(cos(p)^2 + sin(p)^2)'))


def test_no_shrink_target_opens_on_any_angle_count_ath_can_build():
    # ATH enlarges the target from its own azimuths; the import has the same ones.
    small = dict(R='150 - 2*cos(p)^2')
    text = _varying(**small).replace('TargetWidth = 320', 'TargetWidth = 240')
    assert _grid(parse_text_config(text)).size
    text = text.replace('Mesh.AngularSegments = 32', 'Mesh.AngularSegments = 24')
    assert len(_grid(parse_text_config(text.replace('Mesh.Quadrants = 1\n', 'Mesh.Quadrants = 1234\n')))) == 24
    assert _grid(parse_text_config(text.replace('Morph.TargetShape', 'Morph.AllowShrinkage = 1\nMorph.TargetShape'))).size


def test_varying_depth_refusal_survives_a_dictionary_edit():
    # A panel edit reaches the grid without a text import.
    cfg = config('rm_var_small')
    cfg['profile']['R'] = '150 - 20*cos(p)^2'
    with pytest.raises(ConfigError, match='same whole millimetre'):
        _grid(cfg)


@pytest.mark.parametrize('version', [TEXT_IMPORT_V2, TEXT_IMPORT_V3])
@pytest.mark.parametrize('name', ['rm_var_small', 'rm_var_large'])
def test_saved_rosse_morph_with_varying_depth_keeps_wg_morph(name, version):
    # Saved V2/V3 designs keep WG's own morph for any varying depth.
    stamp = f'; Waveguide Generator geometry-interpretation: {version}\n'
    grid = _grid(parse_text_config(stamp + (FIXTURES / f'{name}.cfg').read_text()))
    _assert_wg_morph_on_target(grid)
    if name == 'rm_var_small':
        ath = reference(name)
        np.testing.assert_allclose(grid[:, -1], ath[:, -1], rtol=0, atol=2e-4)
        assert np.abs(grid - ath).max() > 1


def test_rosse_superellipse_morph_uses_wg_morph():
    # ATH builds none, so a file cannot ask for it. A user can, after importing.
    cfg = config('m3_rosse_morph')
    cfg['morph']['morphTarget'] = 3
    grid = _grid(cfg)
    radius = np.hypot(grid[..., 0], grid[..., 1])
    assert np.all(radius.max(axis=1) <= radius[:, -1] + 1e-9)
    assert np.abs(grid[:, -1, :2]).max(axis=0) == pytest.approx([160, 160], abs=1e-9)


def test_acoustic_refinement_keeps_the_ath_rosse_morph_start():
    from hornlab_mesher.profile_sampling import (
        ACOUSTIC_AXIAL_STATIONS_KEY,
        ACOUSTIC_ROSSE_MORPH_STATION_KEY,
    )
    params = build_geometry_params(config('rm_fp0'))[0]
    base = build_point_grid_arrays(params)
    station = base['rosse_morph_start_station']
    fine = build_point_grid_arrays({**params, 'lengthSegments': 40, ACOUSTIC_AXIAL_STATIONS_KEY: [station],
                                    ACOUSTIC_ROSSE_MORPH_STATION_KEY: station})
    t_base = np.asarray(base['slice_map']) / base['slice_map'][-1]
    t_fine = np.asarray(fine['slice_map']) / fine['slice_map'][-1]
    shared = [(i, int(np.argmin(np.abs(t_fine - t)))) for i, t in enumerate(t_base)
              if np.min(np.abs(t_fine - t)) < 1e-12]
    assert len(shared) > 3
    for i, j in shared:
        np.testing.assert_array_equal(fine['inner_grid'][:, j], base['inner_grid'][:, i])


@pytest.mark.parametrize('fixed', ['0', '0.5*sin(p)^2'])
def test_acoustic_pin_reproduces_every_meridian_start(fixed):
    from hornlab_mesher.profile_sampling import ACOUSTIC_ROSSE_MORPH_STATION_KEY
    text = (FIXTURES / 'rm_fp0.cfg').read_text().replace('Morph.FixedPart = 0', 'Morph.FixedPart = ' + fixed)
    params = build_geometry_params(parse_text_config(text))[0]
    base = build_point_grid_arrays(params)
    pinned = build_point_grid_arrays({**params, ACOUSTIC_ROSSE_MORPH_STATION_KEY: base['rosse_morph_start_station']})
    np.testing.assert_array_equal(pinned['inner_grid'], base['inner_grid'])


def test_rosse_circle_morph_leaves_the_throat_extension_round():
    text = ((FIXTURES / 'rm_fp0.cfg').read_text().replace('R = 150', 'R = 150 + 20*cos(p)^2')
            .replace('Morph.TargetShape = 1', 'Morph.TargetShape = 2') + 'Throat.Ext.Length = 40\nThroat.Ext.Angle = 0\n')
    grid = _grid(parse_text_config(text))
    radius = np.hypot(grid[..., 0], grid[..., 1])
    assert np.ptp(radius[grid[..., 2] <= 40 + 1e-9]) < 1e-9


def test_native_morph_crossing_the_axis_keeps_its_sign():
    cfg = config('rm_fp0')
    cfg.pop(TEXT_IMPORT_VERSION_KEY)
    cfg['morph'].update(morphRate=0, morphAllowShrinkage=1, morphWidth=20, morphHeight=20, morphCorner=2)
    # Rate 0 jumps every blended station to a 20 mm target: the native blend
    # crosses the axis, and only ATH's R-OSSE construction takes |r|.
    assert _grid(cfg)[..., 0].min() == pytest.approx(-125.833554, abs=1e-6)


def test_native_rosse_morph_is_unchanged_by_the_import_rules():
    cfg = config('m3_rosse_morph')
    cfg.pop(TEXT_IMPORT_VERSION_KEY)
    native = _grid(cfg)
    assert native.shape == reference('m3_rosse_morph').shape
    assert np.abs(native - reference('m3_rosse_morph')).max() > 1


def test_normalised_ath_v2026_09a_fixtures():
    for name in GRID_CASES + MORPH_CASES + ['rm_fp09']:
        for suffix in ['cfg', 'csv']:
            data = (FIXTURES / f'{name}.{suffix}').read_bytes()
            assert b'\r' not in data, (name, suffix)
            assert data.endswith(b'\n') and not data.endswith(b'\n\n'), (name, suffix)


@pytest.mark.parametrize('name', GRID_CASES)
def test_windows_crlf_cfg_text_imports_identically(name):
    # A Windows user's ATH .cfg has CRLF; text reaching parse_text_config
    # without universal-newline translation must import the same geometry.
    text = (FIXTURES / f'{name}.cfg').read_bytes().decode('utf-8')
    lf, crlf = parse_text_config(text), parse_text_config(text.replace('\n', '\r\n'))
    assert crlf == lf
    grids = [build_point_grid_arrays(build_geometry_params(cfg)[0])['inner_grid'] for cfg in (lf, crlf)]
    assert grids[0].shape == reference(name).shape
    np.testing.assert_array_equal(grids[1], grids[0])


def test_import_spacing_matches_ath_v2026_09a_enclosure_bounds():
    from hornlab_mesher.builders.enclosure import measure_enclosure_box_bounds
    cfg = config('m4_enc')
    geometry = resolve_geometry(cfg).geometry
    points = np.loadtxt(FIXTURES / 'm4_enc-enclosure.csv', delimiter=';', skiprows=1)
    assert (points[:, 0].min(), points[:, 0].max()) == (-196, 186)
    assert (geometry.enclosure.space_l_mm, geometry.enclosure.space_r_mm) == (35, 25)
    # Native left/right margins are -x/+x, including saved native text.
    native_text = '; Waveguide Generator geometry-interpretation: native-v1\n' + (FIXTURES / 'm4_enc.cfg').read_text()
    native = parse_text_config(native_text)
    assert (native['enclosure']['space_l_mm'], native['enclosure']['space_r_mm']) == (25, 35)
    result = measure_enclosure_box_bounds(geometry.inner_points, geometry.enclosure, closed=True)
    assert result['bx0'] == pytest.approx(points[:, 0].min(), abs=2e-3)
    assert result['bx1'] == pytest.approx(points[:, 0].max(), abs=2e-3)


@pytest.mark.parametrize('name,expected', [
    ('m5_osse_omit_a_s', {'a': 45, 's': .5}),
    ('m5_rosse_omit_all', {'R': 200, 'a': 40, 'a0': 0, 'r': .25, 'm': .9, 'b': .4, 'q': 3.5}),
])
def test_sparse_import_defaults_and_native_defaults(name, expected):
    cfg = config(name)
    for key in expected:
        cfg['profile'].pop(key, None)
    params = build_geometry_params(cfg)[0]
    for key, value in expected.items():
        assert params[key] == value
    actual = build_point_grid_arrays(params)['inner_grid']
    np.testing.assert_allclose(actual, reference(name), rtol=0, atol=2e-4)
    cfg.pop(TEXT_IMPORT_VERSION_KEY)
    native = build_geometry_params(cfg)[0]
    assert native['a'] == 60 and native['a0'] == (10 if name.startswith('m5_osse') else 15.5)
    if name.startswith('m5_rosse'):
        assert native['R'] == 150 and native['q'] == 1
        assert not any(key in native for key in ['r', 'm', 'b'])
    else:
        assert native['s'] == 0


def test_osse_block_rotation_is_ignored_with_named_warning(caplog):
    assert config('m7_rot_in') == config('m7_rot_none')
    assert config('m7_rot_both') == config('m7_rot_top')
    assert 'ignoring OSSE.Rot = 10' in caplog.text
    assert 'ignoring Rot = 5' not in caplog.text
    for suffix in ['in', 'both']:
        other = 'none' if suffix == 'in' else 'top'
        np.testing.assert_array_equal(reference('m7_rot_' + suffix), reference('m7_rot_' + other))


@pytest.mark.parametrize('literal', ['12.7', '+12.7', '1.27e1', '.127E+2', '12.'])
def test_literal_osse_block_radius_is_accepted(literal):
    text = (FIXTURES / 'm7_rot_none.cfg').read_text().replace('r0 = 12.7', 'r0 = ' + literal)
    assert parse_text_config(text)['profile']['r0'] == float(literal)


@pytest.mark.parametrize('expression', ['25.4/2', '(12.7)', '2*6.35', '20+4*cos(p)^2'])
@pytest.mark.parametrize('prefix', [SAVED, '; Waveguide Generator geometry-interpretation: ath-2026-09a-v2\n'])
def test_nonliteral_osse_block_radius_is_refused_by_name(expression, prefix):
    text = (FIXTURES / 'm7_rot_none.cfg').read_text().replace('r0 = 12.7', 'r0 = ' + expression)
    with pytest.raises(ConfigError, match=r'OSSE.r0.*literal number'):
        parse_text_config(prefix + text)
    saved = parse_text_config('; Waveguide Generator geometry-interpretation: native-v1\n' + text)
    assert saved['profile']['r0'] == expression
    rosse = (FIXTURES / 'm3_rosse_nomorph.cfg').read_text().replace('r0 = 12.7', 'r0 = ' + expression)
    assert parse_text_config(rosse)['profile']['r0'] == expression


def test_extension_rotation_scalar_vector_and_ath_stations():
    params = build_geometry_params(config('m10_ext_rot'))[0]
    stations = np.array([0, 1, 9, 10, 11, 80, 130.])
    vector = np.column_stack(calculate_osse_curve(stations, 0, params))
    scalar = np.array([calculate_osse(z, 0, params) for z in stations])
    np.testing.assert_allclose(vector, scalar, rtol=0, atol=1e-12)
    unrotated = dict(params, rot=0)
    np.testing.assert_array_equal(vector[:4], np.array([calculate_osse(z, 0, unrotated) for z in stations[:4]]))
    np.testing.assert_array_equal(reference('m10_ext_rot')[0, :11, 2], np.arange(11))


@pytest.mark.parametrize('quadrants', ['1', '14', '1234'])
@pytest.mark.parametrize('topology', ['acoustic', 'legacy', 'faceted'])
def test_warped_rear_mesh_and_preview_share_measured_ring(tmp_path, quadrants, topology):
    cfg = config('m6_var_wall')
    cfg['mesh'].update(quadrants=quadrants, topology='legacy' if topology == 'faceted' else topology,
                       preserve_grid=topology == 'faceted', max_triangles=100000)
    geometry = resolve_geometry(cfg).geometry
    ring = geometry.ath_warped_rear_points
    assert np.ptp(ring[:, 2]) == pytest.approx(.258, abs=2e-3)
    expected = np.loadtxt(FIXTURES / 'm6_var_wall-rear.csv', delimiter=';', skiprows=1)
    if quadrants == '1':
        expected = expected[(expected[:, 0] >= 0) & (expected[:, 1] >= 0)]
    elif quadrants == '14':
        expected = expected[expected[:, 0] >= 0]
    # The shell's denser meridians interpolate the authored ATH rear ring.
    from hornlab_mesher.rear_compatibility import resample_rear_ring
    actual = resample_rear_ring(ring, expected, closed=geometry.closed)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)
    preview = build_preview_geometry(cfg, PreviewOptionsV1(lod='coarse'))
    cap = next(s for s in preview.surfaces if s.role == 'wall.rear_cap')
    assert np.ptp(cap.positions[:, 2]) > .25
    np.testing.assert_array_equal(cap.positions[-1], geometry.ath_warped_rear_apex)
    result = build_from_config(cfg, tmp_path / 'warped.msh')
    mesh = meshio.read(result.mesh_path)
    triangles = np.concatenate([cell.data for cell in mesh.cells if cell.type == 'triangle'])
    from hornlab_mesher.mesher import _validate_closed_shell_contract
    physical = np.concatenate([mesh.cell_data['gmsh:physical'][i] for i,cell in enumerate(mesh.cells) if cell.type == 'triangle'])
    _validate_closed_shell_contract(mesh.points, triangles, physical,
        symmetry_snap_axes=geometry.symmetry_planes, symmetry_snap_tol_mm=1e-6, is_open_shell=False)


@pytest.mark.parametrize('suffix', ['none', 'in', 'top', 'both'])
def test_rotation_matches_ath_v2025_12(suffix):
    root = FIXTURES.parent / 'ath-v2025-12'
    name = 'm7_rot_' + suffix
    cfg = parse_text_config((root / f'{name}.cfg').read_text())
    expected = np.array([[[float(v) for v in row.split(';')] for row in block.splitlines()]
                         for block in (root / f'{name}.csv').read_text().strip().split('\n\n')])
    np.testing.assert_allclose(build_point_grid_arrays(build_geometry_params(cfg)[0])['inner_grid'], expected, rtol=0, atol=2e-4)


def test_warped_rear_step_is_a_reopenable_solid(tmp_path):
    import gmsh
    from hornlab_mesher.cad import write_step_from_config
    cfg = config('m6_var_wall')
    path, info = write_step_from_config(cfg, tmp_path / 'warped.step')
    assert info.body == 'solid' and info.throat_opened
    geometry = resolve_geometry(cfg).geometry
    expected = geometry.ath_warped_rear_points[::len(geometry.ath_warped_rear_points)//4]
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.add('warped-step-reopened')
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        volumes = gmsh.model.getEntities(3)
        assert len(volumes) == 1
        assert gmsh.model.occ.getMass(*volumes[0]) > 0
        vertices = np.array([gmsh.model.getValue(0, tag, []) for _,tag in gmsh.model.getEntities(0)])
        # Cardinal rear seams retain their measured coordinates after sewing,
        # opening the bore and STEP round trip. OCC control-pole boxes are
        # conservative bounds, not extrema of the actual curved faces.
        distance = np.linalg.norm(expected[:, None]-vertices[None, :], axis=-1)
        assert distance.min(axis=1).max() <= 2e-3
    finally:
        gmsh.finalize()


@pytest.mark.parametrize('quadrants', ['1', '14', '1234'])
def test_warped_preview_vertical_offset_is_a_rigid_translation(quadrants):
    cfg = config('m6_var_wall')
    cfg['mesh']['quadrants'] = quadrants
    original = build_preview_geometry(cfg, PreviewOptionsV1(lod='coarse'))
    cfg['mesh']['verticalOffset'] = 20
    shifted = build_preview_geometry(cfg, PreviewOptionsV1(lod='coarse'))
    for role in ['wall.rear_cap', 'wall.rear_return']:
        a = next(s for s in original.surfaces if s.role == role)
        b = next(s for s in shifted.surfaces if s.role == role)
        np.testing.assert_allclose(b.positions, a.positions + [0,20,0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(b.indices, a.indices)


@pytest.mark.parametrize('topology', ['acoustic', 'legacy'])
def test_warped_rear_preserves_analytic_body_and_outer_shell(topology, monkeypatch):
    import hornlab_mesher.config_builder as builder
    from hornlab_mesher.rear_compatibility import freestanding_rear_ring
    cfg = config('m6_var_wall')
    cfg['mesh']['topology'] = topology
    warped = resolve_geometry(cfg).geometry
    monkeypatch.setattr(builder, 'freestanding_rear_ring',
                        lambda inner, outer, wall, **kw: freestanding_rear_ring(inner, outer, wall))
    monkeypatch.setattr(builder, '_certify_imported_rear_route_agreement', lambda *a: None)
    body = resolve_geometry(cfg).geometry
    np.testing.assert_array_equal(warped.inner_points, body.inner_points)
    np.testing.assert_array_equal(warped.outer_points, body.outer_points)



def test_warped_rear_options_against_ath_v2026_09a_at_matching_azimuths():
    from hornlab_mesher.rear_compatibility import resample_rear_ring
    from hornlab_mesher.builders.point_grid_freestanding import _restored_outer_throat_points
    geometry = resolve_geometry(config('m6_var_wall')).geometry
    expected = np.loadtxt(FIXTURES / 'm6_var_wall-rear.csv', delimiter=';', skiprows=1)
    analytic = _restored_outer_throat_points(geometry.inner_points, geometry.outer_points,
                                           wall_thickness_mm=geometry.wall_thickness_mm)[:, 0].copy()
    analytic[:, 2] -= geometry.wall_thickness_mm
    a = resample_rear_ring(analytic, expected, closed=True)
    b = resample_rear_ring(geometry.ath_warped_rear_points, expected, closed=True)
    assert np.linalg.norm(a-expected, axis=1).max() == pytest.approx(.398502347, abs=2e-3)
    assert np.linalg.norm(b-expected, axis=1).max() <= 2e-3


V1_CASES = ['m4_enc', 'm5_osse_omit_a_s', 'm5_rosse_omit_all', 'm6_var_wall',
            'm7_rot_in', 'm7_rot_both', 'm10_ext_rot', 'm3_rosse_morph']


# Written out: these are the versions already stored in saved designs.
SAVED_V2_V3 = ['ath-2026-09a-v2', 'ath-2026-09a-v3', 'ath-2026-09a-v4']


def saved_config(name, version=TEXT_IMPORT_V1):
    return parse_text_config('; Waveguide Generator geometry-interpretation: ' + version + '\n'
                             + (FIXTURES / f'{name}.cfg').read_text())


def assert_v1_grid(cfg, key):
    from test_rear_import_compatibility import assert_pinned
    grid = build_point_grid_arrays(build_geometry_params(cfg)[0])['inner_grid']
    assert_pinned(grid, 'ath-mismatches-v1.npz', key)


@pytest.mark.parametrize('name', V1_CASES)
@pytest.mark.parametrize('roundtrip', [False, True])
def test_saved_v1_mismatch_geometry_matches_pinned_contract(name, roundtrip):
    # a515334 geometry, with Term.s=0.5 explicitly supplied for the omitted-s
    # case: that separately qualified default precedes the v2 coefficient rules.
    cfg = saved_config(name)
    if roundtrip:
        cfg = json.loads(json.dumps(cfg))
    assert cfg[TEXT_IMPORT_VERSION_KEY] == TEXT_IMPORT_V1
    assert_v1_grid(cfg, name + '/grid')
    if name == 'm6_var_wall':
        # v1 could not build/save a warped wall through this resolver. Keep
        # its grid and refusal; only v2 has a qualified warped rear cap.
        with pytest.raises(ConfigError, match='nonplanar rear ring'):
            resolve_geometry(cfg)
        with pytest.raises(ValueError, match='nonplanar rear ring'):
            build_preview_geometry(cfg, PreviewOptionsV1(lod='coarse'))
        return
    # These profile-only ATH probes explicitly disable their wall.
    if cfg.get('mesh', {}).get('wallThickness') == 0:
        cfg['mode'] = 'bare'
    geometry = resolve_geometry(cfg).geometry
    from test_rear_import_compatibility import assert_pinned
    for field in ('inner', 'outer'):
        assert_pinned(getattr(geometry, field + '_points'), 'ath-mismatches-v1.npz', name + '/' + field)
    if name == 'm4_enc':
        from hornlab_mesher.builders.enclosure import measure_enclosure_box_bounds
        assert (geometry.enclosure.space_l_mm, geometry.enclosure.space_r_mm) == (25, 35)
        bounds = measure_enclosure_box_bounds(geometry.inner_points, geometry.enclosure, closed=True)
        assert_pinned(np.array([bounds[k] for k in ['bx0', 'bx1', 'by0', 'by1']]),
                      'ath-mismatches-v1.npz', name + '/bounds')


@pytest.mark.parametrize('name,keys', [
    ('m5_osse_omit_a_s', ['a', 's']),
    ('m5_rosse_omit_all', ['R', 'a', 'a0', 'r', 'm', 'b', 'q']),
])
def test_sparse_v1_import_defaults_match_pinned_contract(name, keys):
    cfg = saved_config(name)
    for key in keys:
        cfg['profile'].pop(key, None)
    assert_v1_grid(cfg, name + '/sparse-grid')


@pytest.mark.parametrize('expression', ['25.4/2', '(12.7)', '2*6.35', '20+4*cos(p)^2'])
@pytest.mark.parametrize('roundtrip', [False, True])
def test_saved_v1_nonliteral_osse_radius_matches_pinned_contract(expression, roundtrip):
    text = (FIXTURES / 'm7_rot_none.cfg').read_text().replace('r0 = 12.7', 'r0 = ' + expression)
    cfg = parse_text_config('; Waveguide Generator geometry-interpretation: ' + TEXT_IMPORT_V1 + '\n' + text)
    if roundtrip:
        cfg = json.loads(json.dumps(cfg))
    assert cfg['profile']['r0'] == expression
    assert_v1_grid(cfg, 'r0/' + expression)


@pytest.mark.parametrize('name', GRID_CASES)
@pytest.mark.parametrize('version', SAVED_V2_V3)
def test_saved_v2_and_v3_cfg_keep_measured_ath_grid(name, version):
    cfg = saved_config(name, version)
    assert cfg[TEXT_IMPORT_VERSION_KEY] == version
    grid = build_point_grid_arrays(build_geometry_params(cfg)[0])['inner_grid']
    np.testing.assert_allclose(grid, reference(name), rtol=0, atol=2e-4)


@pytest.mark.parametrize('name', ['m7_rot_in', 'm7_rot_both'])
@pytest.mark.parametrize('version', SAVED_V2_V3)
def test_v2_and_v3_but_not_v1_warn_that_osse_block_rotation_is_ignored(name, version, caplog):
    assert saved_config(name)[TEXT_IMPORT_VERSION_KEY] == TEXT_IMPORT_V1
    assert 'ignoring OSSE.Rot' not in caplog.text
    caplog.clear()
    assert saved_config(name, version)[TEXT_IMPORT_VERSION_KEY] == version
    assert 'ignoring OSSE.Rot = 10' in caplog.text


def test_saved_v1_extension_rotation_scalar_and_vector_match_pinned_contract():
    from test_rear_import_compatibility import assert_pinned
    params = build_geometry_params(saved_config('m10_ext_rot'))[0]
    stations = np.array([0, 1, 9, 10, 11, 80, 130.])
    scalar = np.array([[calculate_osse(z, p, params) for z in stations] for p in [0, .3, np.pi/2]])
    vector = np.array([np.column_stack(calculate_osse_curve(stations, p, params)) for p in [0, .3, np.pi/2]])
    assert_pinned(scalar, 'ath-mismatches-v1.npz', 'm10_ext_rot/scalar')
    assert_pinned(vector, 'ath-mismatches-v1.npz', 'm10_ext_rot/vector')


@pytest.mark.parametrize('version', [TEXT_IMPORT_V1, TEXT_IMPORT_VERSION])
@pytest.mark.parametrize('echo', ['V2025-06', 'V2026-09a'])
def test_rosse_morph_follows_geometry_stamp_and_sampling_echo(version, echo):
    text = ('; Ath version ' + echo + '\n; Waveguide Generator geometry-interpretation: ' + version + '\n'
            + (FIXTURES / 'm3_rosse_morph.cfg').read_text())
    if version != TEXT_IMPORT_VERSION:
        assert_v1_grid(parse_text_config(text), 'm3_rosse_morph/grid')
    elif echo == 'V2026-09a':
        np.testing.assert_allclose(_grid(parse_text_config(text)), reference('m3_rosse_morph'), rtol=0, atol=2e-4)
    else:
        # The V2025-06 echo keeps the historical sampler and morph rules.
        assert _grid(parse_text_config(text)).shape == reference('m3_rosse_morph').shape
