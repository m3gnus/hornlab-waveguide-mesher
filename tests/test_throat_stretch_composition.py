"""Numeric composition boundaries, independent of any azimuth zero probe."""
import itertools
import math
import re
import sys

import numpy as np
import pytest

from hornlab_mesher.config_builder import build_geometry_params, resolve_geometry
from hornlab_mesher.config_parser import ConfigError, load_config, parse_text_config
from hornlab_mesher.profile_formulas import (
    calculate_osse, calculate_osse_curve, calculate_rosse, calculate_rosse_curve,
)
from hornlab_mesher.throat_stretch import COMPOSITION_PROFILE_KEYS, COMPOSITION_GUIDE_KEYS
from test_throat_stretch_review import PUBLIC, consume

# The guard asks only whether the value is a number, so two texts stand for all:
# one that evaluates to zero everywhere and one that cannot be evaluated.
EXPRESSIONS = ['0*p', '1/0']
REVIEW_EXPRESSIONS = ['10000*(cos(p)^2+sin(p)^2-1)', '20*sin(720*p)^2',
                      '20 if abs(p-pi/64)<0.001 else 0']
KEYS = {**COMPOSITION_PROFILE_KEYS, **COMPOSITION_GUIDE_KEYS}
SAVED = '; Waveguide Generator geometry-interpretation: ath-2026-09a-v4\n'


def text_config(family, key, value):
    dimension = 'L = 160' if family == 'OSSE' else 'R = 200'
    return f'{family} = {{\n{dimension}\ns1 = .5\ns2 = .2\n}}\n{KEYS[key][0]} = {value}'


@pytest.mark.parametrize('family', ['OSSE', 'R-OSSE'])
@pytest.mark.parametrize('key', KEYS)
@pytest.mark.parametrize('expression', EXPRESSIONS)
def test_active_composition_expressions_refuse_from_native_text_and_evaluators(family, key, expression):
    p = {'L': 160, 'R': 200, 's1': .5, 's2': .2, key: expression}
    if family == 'R-OSSE':
        p.pop('L')
    config = {'formula': family, 'profile': {k: v for k, v in p.items() if k not in COMPOSITION_GUIDE_KEYS},
              'gcurve': {k: v for k, v in p.items() if k in COMPOSITION_GUIDE_KEYS}}
    scalar, vector = (calculate_osse, calculate_osse_curve) if family == 'OSSE' else (calculate_rosse, calculate_rosse_curve)
    errors = []
    # ATH takes the leading number of most of these from a new file, which leaves nothing to refuse.
    for call in [lambda: parse_text_config(SAVED + text_config(family, key, expression)),
                 lambda: build_geometry_params(config),
                 lambda: scalar(.25, math.pi/1440, p),
                 lambda: vector(np.array([.25, .5]), math.pi/1440, p)]:
        with pytest.raises(ConfigError, match=f'throat stretch does not support per-azimuth {KEYS[key][0]} yet') as error:
            call()
        errors.append(str(error.value))
    assert len(set(errors)) == 1


@pytest.mark.parametrize('family', ['OSSE', 'R-OSSE'])
def test_a_new_file_stretches_with_the_leading_number_ath_reads(family):
    read, plain = (resolve_geometry(parse_text_config(text_config(family, 'throatExtLength', value))).geometry
                   for value in ('12*p', '12'))
    np.testing.assert_array_equal(read.inner_points, plain.inner_points)


@pytest.mark.parametrize('key,value', [
    *itertools.product(KEYS, ['0', float('inf')]),
    *itertools.product(['rot'], ['', None, True, float('nan')]),
])
def test_active_compositions_require_plain_finite_native_inputs(key, value):
    section = 'gcurve' if key in COMPOSITION_GUIDE_KEYS else 'profile'
    config = {'profile': {'L': 160, 's1': .5, 's2': .2}, section: {key: value}}
    config.setdefault('profile', {}).update(L=160, s1=.5, s2=.2)
    with pytest.raises(ConfigError, match='plain finite number'):
        build_geometry_params(config)


@pytest.mark.parametrize('expression', REVIEW_EXPRESSIONS)
@pytest.mark.parametrize('key', ['rot', 'slotLength'])
def test_review_expressions_refuse_in_ath_text(expression, key):
    expression = expression.replace('20 if abs(p-pi/64)<0.001 else 0', '(abs(p-pi/64)<0.001 and 20 or 0)')  # as ATH writes it
    with pytest.raises(ConfigError, match=f'throat stretch does not support per-azimuth {KEYS[key][0]} yet'):
        parse_text_config(text_config('OSSE', key, expression) + '\nThroat.Ext.Length = 20')


@pytest.mark.parametrize('expression', REVIEW_EXPRESSIONS)
@pytest.mark.parametrize('key', ['rot', 'slotLength'])
@pytest.mark.parametrize('path', PUBLIC)
@pytest.mark.parametrize('entry', ['native', 'json', 'toml'])
def test_review_expressions_refuse_before_every_consumer(expression, key, path, entry, tmp_path):
    p = {'L': 160, 's1': .5, 's2': .2, 'throatExtLength': 20, key: expression}
    config = {'profile': p, 'mode': 'bare'}
    expected = f'throat stretch does not support per-azimuth {KEYS[key][0]} yet'
    if entry in ('json', 'toml'):
        import json
        file = tmp_path / ('config.' + entry)
        content = json.dumps(config) if entry == 'json' else 'mode = "bare"\n[profile]\n' + '\n'.join(f'{k} = {json.dumps(v)}' for k, v in p.items())
        file.write_text(content)
        config = load_config(file)
    with pytest.raises(ConfigError, match=expected):
        consume(path, config, tmp_path)
    assert not list(tmp_path.glob('*.msh')) and not list(tmp_path.glob('*.step'))


@pytest.mark.parametrize('family,prefix,rot,guide', list(itertools.product(
    ['OSSE', 'R-OSSE'], [{}, {'throatExtLength': 12, 'throatExtAngle': -3},
                          {'slotLength': 8}, {'throatExtLength': 12, 'slotLength': 8}],
    [0, 10], [False, True])))
@pytest.mark.parametrize('phi', [0, math.pi/1440, math.pi/64, math.pi/2])
def test_scalar_vector_acceptance_and_values_agree_for_compositions(family, prefix, rot, guide, phi):
    p = {'r0': 10, 'a': 40, 'a0': 7.9, 'k': 1.38, 'q': 4, 's1': .5, 's2': .2,
         'rot': rot, **prefix}
    p.update({'L': 160, 'n': 4, 's': .7} if family == 'OSSE' else {'R': 200, 'm': .84, 'r': .37, 'b': .2})
    if guide:
        p.update(gcurveType=1, gcurveWidth=400, gcurveAspectRatio=1, gcurveDist=1)
    scalar, vector = (calculate_osse, calculate_osse_curve) if family == 'OSSE' else (calculate_rosse, calculate_rosse_curve)
    stations = np.linspace(0, 160 if family == 'OSSE' else 1, 33)
    refused = (family == 'OSSE' and prefix.get('slotLength', 0) != 0 or
               rot != 0 and (family == 'R-OSSE' or bool(prefix)) or
               guide and (bool(prefix) or rot != 0))
    if refused:
        with pytest.raises(ConfigError) as verror:
            vector(stations, phi, p)
        for station in stations:
            with pytest.raises(ConfigError) as serror:
                scalar(float(station), phi, p)
            assert str(serror.value) == str(verror.value)
    else:
        actual = np.column_stack(vector(stations, phi, p))
        expected = np.array([scalar(float(station), phi, p) for station in stations])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize('key', ['rot', 'slotLength', 'gcurveType', 'gcurveWidth'])
def test_tiny_numeric_compositions_use_exact_zero(key):
    p = {'L': 160, 's1': .5, 's2': .2, 'throatExtLength': 12,
         'gcurveType': 1 if key == 'gcurveWidth' else 0,
         'gcurveWidth': 400 if key == 'gcurveType' else 0, key: 1e-13}
    with pytest.raises(ConfigError, match='unverified'):
        calculate_osse(20, 0, p)
    p[key] = 0
    calculate_osse(20, 0, p)


def test_active_rosse_numeric_zero_rotation_matches_ath_v2026_09a_defaults():
    imported = parse_text_config('R-OSSE = {\nR = 200\ns1 = .5\ns2 = .2\n}\nRot = 0')
    # m5_rosse_omit_all measures these imported defaults (and an absent
    # CornerSegments is ATH's 6); native inputs must state them explicitly to
    # describe the same horn.
    native = {'formula': 'R-OSSE', 'profile': {'R': 200, 'a': 40, 'a0': 0, 'r': .25, 'm': .9, 'b': .4, 'q': 3.5, 's1': .5, 's2': .2, 'rot': 0, '_athLengthMode': 'total'},
              'mesh': {**imported['mesh'], 'cornerSegments': 6}, 'simType': imported['simType']}
    from hornlab_mesher.text_import import TEXT_IMPORT_VERSION_KEY, TEXT_IMPORT_VERSION, ATH_AXIAL_RULE_KEY, ATH_AXIAL_CURRENT
    native_params, formula, mode = build_geometry_params(native)
    assert build_geometry_params(imported) == (
        {**native_params, TEXT_IMPORT_VERSION_KEY: TEXT_IMPORT_VERSION,
         ATH_AXIAL_RULE_KEY: ATH_AXIAL_CURRENT}, formula, mode
    )


@pytest.mark.parametrize('dimension', ['L', 'L_mm', 'Length'])
def test_direct_rosse_length_composition_refuses_in_both_evaluators(dimension):
    p = {'R': 200, 's1': .5, 's2': .2, dimension: 0}
    with pytest.raises(ConfigError) as scalar:
        calculate_rosse(.5, 0, p)
    with pytest.raises(ConfigError) as vector:
        calculate_rosse_curve([.5], 0, p)
    assert str(scalar.value) == str(vector.value)


# Written out rather than read from the production alias table: a spelling
# dropped there must fail here instead of silently leaving the test.
NATIVE_SPELLINGS = [
    ('profile', 'Slot.Length', ['slot_length_mm', 'slotLength']),
    ('profile', 'Rot', ['rot_deg', 'rot']),
    ('profile', 'Throat.Ext.Length', ['throat_ext_length_mm', 'throatExtLength']),
    ('profile', 'Throat.Ext.Angle', ['throat_ext_angle_deg', 'throatExtAngle']),
    ('gcurve', 'GCurve.Type', ['gcurve_type', 'gcurveType']),
    ('gcurve', 'GCurve.Width', ['gcurve_width_mm', 'gcurveWidth']),
    ('gcurve', 'GCurve.AspectRatio', ['gcurve_aspect_ratio', 'gcurveAspectRatio']),
    ('gcurve', 'GCurve.Dist', ['gcurve_dist', 'gcurveDist']),
    ('gcurve', 'GCurve.Rot', ['gcurve_rot_deg', 'gcurveRot']),
    ('gcurve', 'GCurve.SF', ['gcurve_sf', 'gcurveSf', 'gcurveSF']),
    ('gcurve', 'GCurve.SE.n', ['gcurve_se_n', 'gcurveSeN']),
    ('gcurve', 'GCurve.SF.a', ['gcurve_sf_a', 'gcurveSfA']),
    ('gcurve', 'GCurve.SF.b', ['gcurve_sf_b', 'gcurveSfB']),
    ('gcurve', 'GCurve.SF.m1', ['gcurve_sf_m1', 'gcurveSfM1']),
    ('gcurve', 'GCurve.SF.m2', ['gcurve_sf_m2', 'gcurveSfM2']),
    ('gcurve', 'GCurve.SF.n1', ['gcurve_sf_n1', 'gcurveSfN1']),
    ('gcurve', 'GCurve.SF.n2', ['gcurve_sf_n2', 'gcurveSfN2']),
    ('gcurve', 'GCurve.SF.n3', ['gcurve_sf_n3', 'gcurveSfN3']),
]


@pytest.mark.parametrize('section,name,alias', [
    (section, name, alias) for section, name, aliases in NATIVE_SPELLINGS for alias in aliases])
def test_native_composition_alias_cannot_hide_an_expression(section, name, alias):
    # Numeric text counts too: normalisation would turn '0' into a number.
    for text in ('0*p', '0'):
        config = {'profile': {'L': 160, 's1': .5, 's2': .2}}
        config.setdefault(section, {})[alias] = text
        with pytest.raises(ConfigError, match=f'per-azimuth {re.escape(name)} yet'):
            build_geometry_params(config)


@pytest.mark.parametrize('family', ['OSSE', 'R-OSSE'])
@pytest.mark.parametrize('s1,s2', list(itertools.product(
    [0, sys.float_info.min, 1e-13, .05, .2, 1, 5, np.nextafter(10., 0), 10.], repeat=2)))
@pytest.mark.parametrize('station', [0., sys.float_info.min, .25, .5, .999])
def test_scalar_vector_acceptance_at_adjacent_stations_across_coefficient_range(family, s1, s2, station):
    p = {('L' if family == 'OSSE' else 'R'): 160, 's1': s1, 's2': s2}
    scalar, vector = (calculate_osse, calculate_osse_curve) if family == 'OSSE' else (calculate_rosse, calculate_rosse_curve)
    stations = np.array([station, np.nextafter(station, math.inf)])
    expected = np.array([scalar(float(t), 0, p) for t in stations])
    actual = np.column_stack(vector(stations, 0, p))
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize('family', ['OSSE', 'R-OSSE'])
@pytest.mark.parametrize('key', ['s1', 's2'])
@pytest.mark.parametrize('value', [np.nextafter(10., math.inf), 11., 10000., 1e300, 1e307])
def test_above_ten_refused_by_both_evaluators_and_native_normalization(family, key, value):
    value = float(value)
    p = {('L' if family == 'OSSE' else 'R'): 160, 's1': .5, 's2': .2, key: value}
    scalar, vector = (calculate_osse, calculate_osse_curve) if family == 'OSSE' else (calculate_rosse, calculate_rosse_curve)
    errors = []
    for call in [lambda: scalar(.5, 0, p), lambda: vector([.5], 0, p),
                 lambda: build_geometry_params({'formula': family, 'profile': p}),
                 lambda: parse_text_config(f'{family} = {{\n{key} = {value!r}\n}}')]:
        with pytest.raises(ConfigError, match=key + r'.*<= 10(?:,|$)') as error:
            call()
        errors.append(str(error.value))
    assert len(set(errors[:3])) == 1
    if value in (11., 1e300, 1e307):
        # The zero station and a nested profile formula take their own routes in.
        nested = {'formula': family, 's1': .5, 's2': .2, key: value}
        for call in [lambda: scalar(0, 0, nested), lambda: vector(np.array([0]), 0, nested),
                     lambda: resolve_geometry({'profile': nested, 'mode': 'bare'})]:
            with pytest.raises(ConfigError, match=key + '.*<= 10'):
                call()
